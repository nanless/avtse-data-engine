"""Zero-untar O(1) cold-storage `conformed` tar reader & zero-drift 25fps/16kHz media decoder.

Reads verified uncompressed tar volumes from:
  `/aispeech-cfs/voiceprint/data/multimodal/_local_overflow_20261118/.../avspeech_scaled_v1/conformed`
using byte-offset `os.pread()` + SHA-256 verification directly into a persistent project staging directory, keeping raw
cold storage 100% read-only and enforcing `1 video frame == 640 audio samples (40.0 ms @ 25fps/16kHz)`.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import zlib

import av
import cv2
import numpy as np
import scipy.signal as sig
import soundfile as sf

VOLUME_RE = re.compile(r"^(train|test)-([0-9a-f]{2})-([0-9a-f]{2})$")
CLIP_ID_RE = re.compile(r"^([A-Za-z0-9_-]{11})_(\d+\.\d{6})-(\d+\.\d{6})$")
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
PREAD_BLOCK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class ConformedMember:
    rel_name: str
    offset: int
    size: int
    sha256: str


@dataclass
class DecodedAVClip:
    clip_key: str               # e.g. "train/shard_00/u5MPyrRJPmc_108.240000-111.240000"
    youtube_id: str
    start_sec: float
    end_sec: float
    frames_rgb: np.ndarray      # uint8 (T_frames, H, W, 3) @ exact 25.0 fps
    audio_16k: np.ndarray       # float32 (T_frames * 640,) @ exact 16,000 Hz mono
    orig_audio_sr: int
    orig_video_fps: float
    mp4_sha256: str
    wav_sha256: str

    @property
    def num_frames(self) -> int:
        return int(self.frames_rgb.shape[0])

    @property
    def duration_s(self) -> float:
        return float(self.num_frames) / 25.0


def parse_clip_stem(stem: str) -> tuple[str, float, float]:
    """Parse `{youtube_id}_{start_sec:.6f}-{end_sec:.6f}` into `(youtube_id, start_sec, end_sec)`."""
    m = CLIP_ID_RE.fullmatch(stem)
    if not m:
        raise ValueError(f"Unrecognized AVSpeech clip stem: {stem!r}")
    st, ed = float(m.group(2)), float(m.group(3))
    if ed < st:
        raise ValueError(f"Invalid clip stem with end_sec < start_sec: {stem!r}")
    return m.group(1), st, ed


def check_shm_free_space(shm_dir: str | Path, min_free_mb: int = 2048) -> Path:
    """Verify the configured staging directory free capacity before staging cold media."""
    base = Path(shm_dir)
    probe = base
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_mb = usage.free // (1024 * 1024)
    if free_mb < int(min_free_mb):
        raise RuntimeError(
            f"Insufficient staging disk free space at {probe}: {free_mb} MiB < required {min_free_mb} MiB"
        )
    base.mkdir(parents=True, exist_ok=True)
    return base


class ConformedColdSnapshot:
    """Authenticated byte-offset random-access reader over the 161 `conformed` tar volumes."""

    def __init__(self, root: str | Path, *, verify_retirement: bool = True) -> None:
        self.root = Path(root)
        receipt_path = self.root / "receipt.json"
        if not receipt_path.is_file():
            raise FileNotFoundError(f"Conformed snapshot receipt missing: {receipt_path}")
        raw_receipt = receipt_path.read_bytes()
        self.receipt_sha256 = hashlib.sha256(raw_receipt).hexdigest()
        proof = json.loads(raw_receipt)
        if not proof.get("all_verified"):
            raise ValueError(f"Snapshot receipt all_verified is false in {receipt_path}")

        ret_path = self.root / "retirement.json"
        if verify_retirement and ret_path.is_file():
            ret = json.loads(ret_path.read_bytes())
            if ret.get("receipt_sha256") != self.receipt_sha256:
                raise ValueError("Conformed retirement.json receipt_sha256 mismatch")

        self.volumes: dict[str, dict] = {}
        self.shard_to_volume: dict[str, str] = {}
        for row in proof["volumes"]:
            label = row["inventory"]["label"]
            if label == "metadata":
                continue
            m = VOLUME_RE.fullmatch(label)
            if not m:
                raise ValueError(f"Unexpected volume label: {label}")
            split, first_hex, last_hex = m.groups()
            self.volumes[label] = row
            for idx in range(int(first_hex, 16), int(last_hex, 16) + 1):
                self.shard_to_volume[f"{split}/shard_{idx:02x}"] = label

    def list_volumes(self, split: str | None = None) -> list[str]:
        labels = sorted(self.volumes.keys())
        if split is not None:
            labels = [lb for lb in labels if lb.startswith(f"{split}-")]
        return labels

    def read_volume_index(self, volume_label: str) -> dict[str, ConformedMember]:
        if volume_label not in self.volumes:
            raise KeyError(f"Unknown conformed volume label: {volume_label!r}")
        row = self.volumes[volume_label]
        idx_bytes = (self.root / row["index"]).read_bytes()
        if hashlib.sha256(idx_bytes).hexdigest() != row["index_sha256"]:
            raise ValueError(f"Index SHA-256 mismatch for volume {volume_label}")
        members: dict[str, ConformedMember] = {}
        for line in zlib.decompress(idx_bytes, wbits=31).splitlines():
            name, offset, size, digest = json.loads(line)
            if not SHA256_RE.fullmatch(digest) or offset < 512 or offset % 512 != 0:
                raise ValueError(f"Corrupt member entry in {volume_label}: {name}")
            members[name] = ConformedMember(name, int(offset), int(size), str(digest))
        return members

    def list_paired_clips(self, volume_label: str, shard_filter: str | None = None) -> list[str]:
        """Return sorted `split/shard_xx/clip_stem` keys having both valid MP4 and WAV payloads."""
        index = self.read_volume_index(volume_label)
        by_clip: dict[str, dict[str, ConformedMember]] = {}
        for rel_name, mem in index.items():
            parts = rel_name.split("/")
            if len(parts) != 4:
                continue
            kind, split, shard, fname = parts
            scope = f"{split}/{shard}"
            if shard_filter is not None and scope != shard_filter:
                continue
            if kind in ("mp4", "wav") and fname.endswith(f".{kind}") and mem.size > 128:
                clip_key = f"{scope}/{fname[:-4]}"
                by_clip.setdefault(clip_key, {})[kind] = mem
        return sorted(k for k, d in by_clip.items() if "mp4" in d and "wav" in d)

    @contextmanager
    def open_volume(
        self,
        volume_label: str,
        *,
        shm_dir: str | Path = "/root/group-shared/voiceprint/work/avtse_engine_staging",
        min_shm_free_mb: int = 2048,
    ) -> Iterator[VolumeMediaReader]:
        if volume_label not in self.volumes:
            raise KeyError(f"Unknown conformed volume label: {volume_label!r}")
        row = self.volumes[volume_label]
        index = self.read_volume_index(volume_label)
        shm_path = check_shm_free_space(shm_dir, min_free_mb=min_shm_free_mb)
        tar_path = self.root / row["tar"]
        with tar_path.open("rb") as fp:
            st = os.fstat(fp.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_size != int(row["tar_bytes"]):
                raise ValueError(f"Archive byte-size mismatch on {tar_path}")
            yield VolumeMediaReader(fp.fileno(), index, shm_path)


class VolumeMediaReader:
    """Stages individual MP4 + WAV pairs from an open tar descriptor into the configured staging directory via `pread`."""

    def __init__(self, fd: int, index: dict[str, ConformedMember], shm_dir: Path) -> None:
        self.fd = fd
        self.index = index
        self.shm_dir = shm_dir

    def _pread_verified(self, member: ConformedMember, dst_file) -> str:
        remaining = member.size
        offset = member.offset
        hasher = hashlib.sha256()
        while remaining > 0:
            chunk = os.pread(self.fd, min(PREAD_BLOCK_BYTES, remaining), offset)
            if not chunk:
                raise OSError(f"Short os.pread on {member.rel_name} at offset {offset}")
            dst_file.write(chunk)
            hasher.update(chunk)
            remaining -= len(chunk)
            offset += len(chunk)
        digest = hasher.hexdigest()
        if digest != member.sha256:
            raise ValueError(
                f"SHA-256 mismatch for {member.rel_name}: expected {member.sha256}, got {digest}"
            )
        dst_file.flush()
        return digest

    @contextmanager
    def stage_pair(self, clip_key: str) -> Iterator[tuple[Path, Path, str, str]]:
        """Materialize `(mp4_path, wav_path, mp4_sha256, wav_sha256)` in the configured staging directory and unlink on exit."""
        mp4_k = f"mp4/{clip_key}.mp4"
        wav_k = f"wav/{clip_key}.wav"
        if mp4_k not in self.index or wav_k not in self.index:
            raise KeyError(f"Clip {clip_key!r} missing MP4 or WAV member in volume index")
        mp4_mem = self.index[mp4_k]
        wav_mem = self.index[wav_k]
        with ExitStack() as stack:
            tmp_mp4 = stack.enter_context(
                tempfile.NamedTemporaryFile(dir=self.shm_dir, prefix="avtse_", suffix=".mp4")
            )
            tmp_wav = stack.enter_context(
                tempfile.NamedTemporaryFile(dir=self.shm_dir, prefix="avtse_", suffix=".wav")
            )
            d_mp4 = self._pread_verified(mp4_mem, tmp_mp4)
            d_wav = self._pread_verified(wav_mem, tmp_wav)
            yield Path(tmp_mp4.name), Path(tmp_wav.name), d_mp4, d_wav

    def _pread_bytes_verified(self, member: ConformedMember) -> tuple[bytes, str]:
        """Read & SHA-256-verify a tar member directly into RAM via stateless `os.pread` (zero disk writes)."""
        remaining = member.size
        offset = member.offset
        buf = bytearray(member.size)
        view = memoryview(buf)
        pos = 0
        hasher = hashlib.sha256()
        while remaining > 0:
            chunk = os.pread(self.fd, min(PREAD_BLOCK_BYTES, remaining), offset)
            if not chunk:
                raise OSError(f"Short os.pread on {member.rel_name} at offset {offset}")
            n = len(chunk)
            view[pos : pos + n] = chunk
            hasher.update(chunk)
            pos += n
            remaining -= n
            offset += n
        digest = hasher.hexdigest()
        if digest != member.sha256:
            raise ValueError(
                f"SHA-256 mismatch for {member.rel_name}: expected {member.sha256}, got {digest}"
            )
        return bytes(buf), digest

    def read_pair_bytes(self, clip_key: str) -> tuple[bytes, bytes, str, str]:
        """Read verified `(mp4_bytes, wav_bytes, mp4_sha256, wav_sha256)` directly into RAM (thread-safe)."""
        mp4_k = f"mp4/{clip_key}.mp4"
        wav_k = f"wav/{clip_key}.wav"
        if mp4_k not in self.index or wav_k not in self.index:
            raise KeyError(f"Clip {clip_key!r} missing MP4 or WAV member in volume index")
        mp4_b, d_mp4 = self._pread_bytes_verified(self.index[mp4_k])
        wav_b, d_wav = self._pread_bytes_verified(self.index[wav_k])
        return mp4_b, wav_b, d_mp4, d_wav

    def decode_clip_25fps_16k(self, clip_key: str, *, use_memory_io: bool = True) -> DecodedAVClip:
        """Decode a conformed pair with strict `1 frame == 640 samples` zero-drift alignment (zero-disk RAM default)."""
        if use_memory_io:
            mp4_b, wav_b, d_mp4, d_wav = self.read_pair_bytes(clip_key)
            return decode_pair_bytes_25fps_16k(
                mp4_b, wav_b, clip_key=clip_key, mp4_sha256=d_mp4, wav_sha256=d_wav
            )
        with self.stage_pair(clip_key) as (mp4_p, wav_p, d_mp4, d_wav):
            return decode_local_pair_25fps_16k(
                mp4_p, wav_p, clip_key=clip_key, mp4_sha256=d_mp4, wav_sha256=d_wav
            )


def decode_pair_bytes_25fps_16k(
    mp4_bytes: bytes,
    wav_bytes: bytes,
    *,
    clip_key: str,
    mp4_sha256: str = "",
    wav_sha256: str = "",
    target_fps: int = 25,
    target_sr: int = 16000,
    window_start_sec: float = 0.0,
    window_end_sec: float | None = None,
    allow_generic_stem: bool = False,
    group_id_override: str | None = None,
    audio_already_aligned_to_v0: bool = False,
    audio_window_pre_sliced: bool = False,
) -> DecodedAVClip:
    """Zero-disk in-memory `io.BytesIO` decoder onto the exact PTS-locked 25fps/16kHz (640 spf) grid."""
    return _decode_av_sources_25fps_16k(
        io.BytesIO(mp4_bytes),
        io.BytesIO(wav_bytes),
        src_desc=clip_key,
        clip_key=clip_key,
        mp4_sha256=mp4_sha256,
        wav_sha256=wav_sha256,
        target_fps=target_fps,
        target_sr=target_sr,
        window_start_sec=window_start_sec,
        window_end_sec=window_end_sec,
        allow_generic_stem=allow_generic_stem,
        group_id_override=group_id_override,
        audio_already_aligned_to_v0=audio_already_aligned_to_v0,
        audio_window_pre_sliced=audio_window_pre_sliced,
    )


def decode_local_pair_25fps_16k(
    mp4_path: str | Path,
    wav_path: str | Path,
    *,
    clip_key: str,
    mp4_sha256: str = "",
    wav_sha256: str = "",
    target_fps: int = 25,
    target_sr: int = 16000,
    window_start_sec: float = 0.0,
    window_end_sec: float | None = None,
    allow_generic_stem: bool = False,
    group_id_override: str | None = None,
    audio_already_aligned_to_v0: bool = False,
    audio_window_pre_sliced: bool = False,
) -> DecodedAVClip:
    """Decode local MP4 + WAV onto an exact PTS-synchronized 25fps / 16kHz (640 samples/frame) grid."""
    return _decode_av_sources_25fps_16k(
        str(mp4_path),
        str(wav_path),
        src_desc=str(mp4_path),
        clip_key=clip_key,
        mp4_sha256=mp4_sha256,
        wav_sha256=wav_sha256,
        target_fps=target_fps,
        target_sr=target_sr,
        window_start_sec=window_start_sec,
        window_end_sec=window_end_sec,
        allow_generic_stem=allow_generic_stem,
        group_id_override=group_id_override,
        audio_already_aligned_to_v0=audio_already_aligned_to_v0,
        audio_window_pre_sliced=audio_window_pre_sliced,
    )


def _decode_av_sources_25fps_16k(
    mp4_src: str | io.BytesIO,
    wav_src: str | io.BytesIO,
    *,
    src_desc: str,
    clip_key: str,
    mp4_sha256: str = "",
    wav_sha256: str = "",
    target_fps: int = 25,
    target_sr: int = 16000,
    window_start_sec: float = 0.0,
    window_end_sec: float | None = None,
    allow_generic_stem: bool = False,
    group_id_override: str | None = None,
    audio_already_aligned_to_v0: bool = False,
    audio_window_pre_sliced: bool = False,
) -> DecodedAVClip:
    if int(target_fps) <= 0 or int(target_sr) <= 0 or (int(target_sr) % int(target_fps) != 0):
        raise ValueError(f"target_sr ({target_sr}) must be a positive integer multiple of target_fps ({target_fps})")

    stem = clip_key.split("/")[-1]
    if allow_generic_stem:
        try:
            yt_id, start_s, end_s = parse_clip_stem(stem)
        except ValueError:
            yt_id = group_id_override or stem
            start_s = max(0.0, float(window_start_sec))
            end_s = float(window_end_sec) if window_end_sec is not None else 0.0
    else:
        yt_id, start_s, end_s = parse_clip_stem(stem)

    if group_id_override is not None:
        yt_id = group_id_override

    win_s0 = max(0.0, float(window_start_sec))
    win_s1 = float(window_end_sec) if window_end_sec is not None else None
    if win_s1 is not None and win_s1 <= win_s0:
        raise ValueError(f"window_end_sec ({win_s1}) must exceed window_start_sec ({win_s0})")

    samples_per_frame = int(target_sr) // int(target_fps)  # 640

    # 1. Decode audio (supports both filesystem path and in-memory BytesIO)
    with sf.SoundFile(wav_src) as sfile:
        sr_in = int(sfile.samplerate)
        total_sf_frames = int(sfile.frames)
        if audio_window_pre_sliced:
            aud_start_frame = 0
            aud_stop_frame = int(round((win_s1 - win_s0) * sr_in)) if win_s1 is not None else total_sf_frames
        else:
            aud_start_frame = int(round(win_s0 * sr_in))
            aud_stop_frame = int(round(win_s1 * sr_in)) if win_s1 is not None else total_sf_frames
        s0_clamped = min(max(0, aud_start_frame), total_sf_frames)
        s1_clamped = min(max(s0_clamped, aud_stop_frame), total_sf_frames)
        sfile.seek(s0_clamped)
        wav_raw = sfile.read(frames=s1_clamped - s0_clamped, dtype="float32", always_2d=True)
    mono = wav_raw.mean(axis=1, dtype=np.float32)
    if not np.all(np.isfinite(mono)):
        mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if sr_in != int(target_sr) and mono.size > 0:
        g = np.gcd(sr_in, int(target_sr))
        mono = sig.resample_poly(mono, int(target_sr) // g, sr_in // g).astype(np.float32)

    # 2. Decode video via PyAV using exact PTS timestamps -> resample onto 40.0ms CFR grid
    raw_frames: list[np.ndarray] = []
    pts_sec: list[float] = []
    orig_fps = float(target_fps)
    with av.open(mp4_src) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {src_desc}")
        vstream = container.streams.video[0]
        vstream.thread_type = "AUTO"
        if vstream.average_rate is not None and float(vstream.average_rate) > 0:
            orig_fps = float(vstream.average_rate)

        stream_v0: float | None = None
        if vstream.start_time is not None and vstream.time_base is not None:
            stream_v0 = float(vstream.start_time * vstream.time_base)

        clock_rebase: float | None = None
        if stream_v0 is not None:
            if audio_already_aligned_to_v0:
                clock_rebase = stream_v0
            elif stream_v0 < 0.0 or stream_v0 > 0.50:
                clock_rebase = stream_v0
            else:
                clock_rebase = 0.0

        if win_s0 >= 2.0 and vstream.time_base is not None:
            base_off = clock_rebase if clock_rebase is not None else 0.0
            seek_sec = max(base_off, base_off + win_s0 - 0.5)
            seek_ts = int(seek_sec / float(vstream.time_base))
            container.seek(seek_ts, stream=vstream, backward=True, any_frame=False)

        for idx, frame in enumerate(container.decode(vstream)):
            t_cur = float(frame.time) if frame.time is not None else (idx / orig_fps)
            if clock_rebase is None:
                if audio_already_aligned_to_v0 and win_s0 < 2.0:
                    clock_rebase = t_cur
                else:
                    clock_rebase = t_cur if (win_s0 < 2.0 and (t_cur < 0.0 or t_cur > 0.50)) else 0.0
            t_rel = t_cur - clock_rebase
            if t_rel + (0.5 / max(orig_fps, 1.0)) < win_s0:
                continue
            if win_s1 is not None and t_rel > win_s1 + (1.0 / max(orig_fps, 1.0)):
                break
            raw_frames.append(frame.to_ndarray(format="rgb24"))
            pts_sec.append(max(0.0, t_rel - win_s0))

    if not raw_frames:
        raise ValueError(f"Zero video frames decoded from {src_desc} in window [{win_s0}, {win_s1}]")

    aud_dur_s = len(mono) / float(target_sr)
    vid_dur_s = pts_sec[-1] + (1.0 / max(orig_fps, 1.0))
    common_dur_s = min(aud_dur_s, vid_dur_s)
    if win_s1 is not None:
        common_dur_s = min(common_dur_s, win_s1 - win_s0)
    n_cfr_frames = int(common_dur_s * target_fps)
    if n_cfr_frames < 12:
        raise ValueError(f"Clip too short after A/V alignment ({n_cfr_frames} frames < 12): {clip_key}")

    # Nearest-PTS mapping onto uniform 25.0 Hz grid: t_k = k / 25.0
    pts_arr = np.asarray(pts_sec, dtype=np.float64)
    target_grid = np.arange(n_cfr_frames, dtype=np.float64) / float(target_fps)
    idx_right = np.clip(np.searchsorted(pts_arr, target_grid, side="left"), 0, len(raw_frames) - 1)
    idx_left = np.clip(idx_right - 1, 0, len(raw_frames) - 1)
    choose_left = np.abs(target_grid - pts_arr[idx_left]) <= np.abs(pts_arr[idx_right] - target_grid)
    nearest_idx = np.where(choose_left, idx_left, idx_right)

    h0, w0 = raw_frames[0].shape[:2]
    cfr_frames = np.empty((n_cfr_frames, h0, w0, 3), dtype=np.uint8)
    for out_i, src_i in enumerate(nearest_idx):
        fr = raw_frames[int(src_i)]
        if fr.shape[0] != h0 or fr.shape[1] != w0:
            fr = cv2.resize(fr, (w0, h0), interpolation=cv2.INTER_AREA)
        cfr_frames[out_i] = fr

    exact_samples = n_cfr_frames * samples_per_frame
    audio_locked = np.ascontiguousarray(mono[:exact_samples], dtype=np.float32)
    final_end_s = round(start_s + (n_cfr_frames / float(target_fps)), 6) if allow_generic_stem else end_s

    return DecodedAVClip(
        clip_key=clip_key,
        youtube_id=yt_id,
        start_sec=round(start_s, 6),
        end_sec=final_end_s,
        frames_rgb=cfr_frames,
        audio_16k=audio_locked,
        orig_audio_sr=sr_in,
        orig_video_fps=round(orig_fps, 3),
        mp4_sha256=mp4_sha256,
        wav_sha256=wav_sha256,
    )
