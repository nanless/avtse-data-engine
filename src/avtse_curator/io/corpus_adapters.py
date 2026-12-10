"""Pluggable Multi-Corpus Ingestion Adapter Registry for `avtse-data-engine`.

Unifies heterogeneous audio-visual corpora under a single zero-drift `25fps / 16kHz` (`1 frame == 640
samples`) streaming contract while keeping all raw datasets 100% read-only:

  1. `avspeech_conformed` : Byte-offset `os.pread` streaming from uncompressed cold-storage `.tar`
                            volumes into project staging storage + `(face_x, face_y)` CSV anchor binding.
  2. `directory_tree`     : General adapter for **VoxCeleb2 / VoxBlink2 / LRS2 / LRS3 / MuAViC /
                            Mandarin-AVSR / Chinese-Lips / WildVSR** directory hierarchies.
  3. `longform_dialog`    : Continuous long-form (`30s–60min+`) multi-party video adapter for
                            **CANDOR / RoomReader / MISP / UniTalk-ASD / Real-World-AVSE** slicing
                            long recordings into manageable single-session windows.
  4. `jsonl_manifest`     : Universal custom JSONL manifest adapter supporting sub-window slicing
                            `[start_sec, end_sec]` and optional `(face_x, face_y)` coordinates.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile
from typing import Any

import av
import numpy as np
import soundfile as sf

from avtse_curator.io.avspeech_meta import AVSpeechMetadataIndex
from avtse_curator.io.tos_conformed import (
    ConformedColdSnapshot,
    DecodedAVClip,
    check_shm_free_space,
    decode_local_pair_25fps_16k,
)


@dataclass(frozen=True)
class CorpusItemSpec:
    corpus_name: str               # e.g. "avspeech", "voxceleb2", "lrs3", "candor", "roomreader"
    item_key: str                  # Unique clip/window identifier
    group_id: str                  # Parent video ID or speaker+session ID for same-session stitching
    speaker_id: str | None = None
    video_path: str | None = None
    audio_path: str | None = None
    anchor_xy_norm: tuple[float, float] | None = None
    window_start_sec: float = 0.0
    window_end_sec: float | None = None


def extract_embedded_audio_to_wav(
    mp4_path: str | Path,
    dst_wav: str | Path,
    target_sr: int = 16000,
    *,
    window_start_sec: float = 0.0,
    window_end_sec: float | None = None,
) -> Path:
    """Decode embedded audio from `.mp4`/`.mkv`/`.webm` with sub-ms A/V start-PTS synchronization.

    Supports optional `[window_start_sec, window_end_sec]` seeking so long-form dialogs (30-60min)
    decode ONLY the requested audio window instead of re-decoding the entire recording!
    """
    out_p = Path(dst_wav)
    win_s0 = max(0.0, float(window_start_sec))
    win_s1 = float(window_end_sec) if window_end_sec is not None else None
    chunks: list[np.ndarray] = []
    v_t0: float | None = None
    a_t0: float | None = None
    first_chunk_t: float | None = None

    with av.open(str(mp4_path)) as container:
        if not container.streams.audio:
            raise ValueError(f"No embedded audio stream in {mp4_path}")
        if container.streams.video:
            vstream = container.streams.video[0]
            if vstream.start_time is not None and vstream.time_base is not None:
                v_t0 = float(vstream.start_time * vstream.time_base)
        astream = container.streams.audio[0]
        if astream.start_time is not None and astream.time_base is not None:
            a_t0 = float(astream.start_time * astream.time_base)

        origin_t = v_t0 if v_t0 is not None else (a_t0 if a_t0 is not None else 0.0)
        if win_s0 >= 2.0 and astream.time_base is not None:
            seek_sec = max(origin_t, origin_t + win_s0 - 0.5)
            container.seek(int(seek_sec / float(astream.time_base)), stream=astream, backward=True)

        resampler = av.AudioResampler(format="fltp", layout="mono", rate=int(target_sr))
        for frame in container.decode(astream):
            ft = float(frame.time) if frame.time is not None else None
            if a_t0 is None and ft is not None:
                a_t0 = ft
            if win_s1 is not None and ft is not None and (ft - origin_t) > (win_s1 + 0.5):
                break
            if first_chunk_t is None and ft is not None:
                first_chunk_t = ft
            for rframe in resampler.resample(frame):
                chunks.append(rframe.to_ndarray().reshape(-1).astype(np.float32))
        for rframe in resampler.resample(None):
            chunks.append(rframe.to_ndarray().reshape(-1).astype(np.float32))

    if not chunks:
        raise ValueError(f"Empty audio decoded from {mp4_path}")
    mono = np.concatenate(chunks, axis=0)

    if win_s0 > 0.0 or win_s1 is not None:
        base_t = first_chunk_t if first_chunk_t is not None else (a_t0 if a_t0 is not None else origin_t)
        target_start_t = origin_t + win_s0
        delta_samples = round((target_start_t - base_t) * float(target_sr))
        if delta_samples > 0:
            mono = mono[delta_samples:] if delta_samples < len(mono) else np.zeros(0, dtype=np.float32)
        elif delta_samples < 0:
            mono = np.pad(mono, (-delta_samples, 0), mode="constant")
        if win_s1 is not None:
            max_samps = max(0, round((win_s1 - win_s0 + 0.1) * float(target_sr)))
            mono = mono[:max_samps]
    elif v_t0 is not None and a_t0 is not None and abs(v_t0 - a_t0) <= 0.50:
        delta_samples = round((v_t0 - a_t0) * float(target_sr))
        if delta_samples > 0 and delta_samples < len(mono):
            mono = mono[delta_samples:]
        elif delta_samples < 0:
            mono = np.pad(mono, (-delta_samples, 0), mode="constant")

    sf.write(str(out_p), mono, int(target_sr), subtype="FLOAT")
    return out_p


def _extract_embedded_audio_with_flag(
    mp4_path: str | Path,
    dst_wav: str | Path,
    target_sr: int = 16000,
    *,
    window_start_sec: float = 0.0,
    window_end_sec: float | None = None,
) -> tuple[Path, bool]:
    out_p = extract_embedded_audio_to_wav(
        mp4_path,
        dst_wav,
        target_sr=target_sr,
        window_start_sec=window_start_sec,
        window_end_sec=window_end_sec,
    )
    use_subwin = (float(window_start_sec) > 0.0) or (window_end_sec is not None)
    aligned = False
    try:
        with av.open(str(mp4_path)) as c:
            vs = c.streams.video[0] if c.streams.video else None
            as_ = c.streams.audio[0] if c.streams.audio else None
            vt = float(vs.start_time * vs.time_base) if (vs and vs.start_time is not None and vs.time_base) else None
            at = float(as_.start_time * as_.time_base) if (as_ and as_.start_time is not None and as_.time_base) else None
            if use_subwin:
                aligned = vt is not None
            elif vt is not None and at is not None and abs(vt - at) <= 0.50:
                aligned = True
    except Exception:
        aligned = False
    return out_p, aligned


def decode_local_video_25fps_16k(
    video_path: str | Path,
    audio_path: str | Path | None = None,
    *,
    item_key: str | None = None,
    group_id: str | None = None,
    window_start_sec: float = 0.0,
    window_end_sec: float | None = None,
    shm_dir: str | Path = "/root/group-shared/voiceprint/work/avtse_engine_staging",
) -> DecodedAVClip:
    """Universal zero-drift 25fps/16kHz decoder for any local video (+ optional separate audio) file."""
    vp = Path(video_path)
    if not vp.is_file():
        raise FileNotFoundError(f"Video file not found: {vp}")
    key = item_key or vp.stem
    gid = group_id or key

    if audio_path is not None and Path(audio_path).is_file():
        return decode_local_pair_25fps_16k(
            vp,
            Path(audio_path),
            clip_key=key,
            window_start_sec=window_start_sec,
            window_end_sec=window_end_sec,
            allow_generic_stem=True,
            group_id_override=gid,
        )

    tmp_root = Path(shm_dir)
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=tmp_root, prefix="avtse_emb_", suffix=".wav") as tmp_w:
        use_subwin = (float(window_start_sec) > 0.0) or (window_end_sec is not None)
        _, aligned_to_v0 = _extract_embedded_audio_with_flag(
            vp,
            tmp_w.name,
            target_sr=16000,
            window_start_sec=window_start_sec if use_subwin else 0.0,
            window_end_sec=window_end_sec if use_subwin else None,
        )
        return decode_local_pair_25fps_16k(
            vp,
            Path(tmp_w.name),
            clip_key=key,
            window_start_sec=window_start_sec,
            window_end_sec=window_end_sec,
            allow_generic_stem=True,
            group_id_override=gid,
            audio_already_aligned_to_v0=aligned_to_v0,
            audio_window_pre_sliced=use_subwin,
        )


# Backward-compatible private alias imported by external inference pipelines
_decode_local_video_25fps_16k = decode_local_video_25fps_16k


def detect_hard_shot_cuts(frames_rgb: np.ndarray, hist_diff_thresh: float = 0.52) -> list[tuple[int, int]]:
    """Fast HSV color-histogram shot-boundary detector splitting long videos into single-shot spans."""
    import cv2

    T = int(frames_rgb.shape[0])
    if T <= 0:
        return []
    if T == 1:
        return [(0, 1)]
    hists: list[np.ndarray] = []
    for t in range(T):
        small = cv2.resize(frames_rgb[t], (64, 64), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(h, h, alpha=1.0, norm_type=cv2.NORM_L1)
        hists.append(h.reshape(-1))

    cuts = [0]
    for t in range(1, T):
        bc = float(np.sum(np.sqrt(np.maximum(hists[t - 1] * hists[t], 0.0))))
        bhatt = float(np.sqrt(max(0.0, 1.0 - min(1.0, bc))))
        if bhatt >= float(hist_diff_thresh):
            cuts.append(t)
    cuts.append(T)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if (cuts[i + 1] - cuts[i]) >= 25]


class BaseCorpusAdapter:
    """Abstract read-only multi-corpus adapter yielding `DecodedAVClip` + optional `(face_x, face_y)`."""

    corpus_name: str = "generic"

    def list_items(self, max_items: int | None = None) -> list[CorpusItemSpec]:
        raise NotImplementedError

    @contextmanager
    def open_session(self) -> Iterator[BaseCorpusAdapter]:
        yield self

    def decode_item(self, spec: CorpusItemSpec) -> DecodedAVClip:
        raise NotImplementedError


class AVSpeechConformedAdapter(BaseCorpusAdapter):
    """Adapter for cold-storage `conformed` tar volumes with byte-offset project staging storage streaming."""

    corpus_name = "avspeech"

    def __init__(
        self,
        tos_root: str | Path,
        annotations_dir: str | Path,
        *,
        volume_label: str,
        shm_dir: str | Path = "/root/group-shared/voiceprint/work/avtse_engine_staging",
        min_shm_free_mb: int = 2048,
    ) -> None:
        self.snapshot = ConformedColdSnapshot(tos_root)
        self.annotations_dir = Path(annotations_dir)
        self.volume_label = volume_label
        self.shm_dir = Path(shm_dir)
        self.min_shm_free_mb = int(min_shm_free_mb)
        self._reader: Any = None

    def list_items(self, max_items: int | None = None) -> list[CorpusItemSpec]:
        keys = self.snapshot.list_paired_clips(self.volume_label)
        if max_items is not None and max_items > 0:
            keys = keys[:max_items]
        stems = {k.split("/")[-1] for k in keys}
        split_name = self.volume_label.split("-")[0]
        meta = AVSpeechMetadataIndex.from_csv_files(
            self.annotations_dir, target_stems=stems, splits=(split_name,)
        )
        specs: list[CorpusItemSpec] = []
        for k in keys:
            ann = meta.lookup(k)
            stem = k.split("/")[-1]
            ytid = ann.youtube_id if ann is not None else stem[:11]
            anchor = (ann.face_x, ann.face_y) if ann is not None else None
            st_s = ann.start_sec if ann is not None else 0.0
            ed_s = ann.end_sec if ann is not None else None
            specs.append(
                CorpusItemSpec(
                    corpus_name="avspeech",
                    item_key=k,
                    group_id=ytid,
                    speaker_id=None,
                    anchor_xy_norm=anchor,
                    window_start_sec=st_s,
                    window_end_sec=ed_s,
                )
            )
        return specs

    @contextmanager
    def open_session(self) -> Iterator[AVSpeechConformedAdapter]:
        with self.snapshot.open_volume(
            self.volume_label, shm_dir=self.shm_dir, min_shm_free_mb=self.min_shm_free_mb
        ) as reader:
            self._reader = reader
            try:
                yield self
            finally:
                self._reader = None

    def decode_item(self, spec: CorpusItemSpec) -> DecodedAVClip:
        if self._reader is None:
            raise RuntimeError("Call `with adapter.open_session():` before decoding conformed items")
        return self._reader.decode_clip_25fps_16k(spec.item_key)


class DirectoryVideoCorpusAdapter(BaseCorpusAdapter):
    """Adapter for VoxCeleb2, VoxBlink2, LRS2, LRS3, MuAViC, Mandarin-AVSR, or any MP4/MKV directory tree."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        corpus_name: str = "voxceleb2",
        shm_dir: str | Path = "/root/group-shared/voiceprint/work/avtse_engine_staging",
        speaker_depth: int = 1,
    ) -> None:
        self.root_dir = Path(root_dir)
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"Corpus root directory not found: {self.root_dir}")
        self.corpus_name = str(corpus_name)
        self.shm_dir = check_shm_free_space(shm_dir, min_free_mb=256)
        self.speaker_depth = int(speaker_depth)

    def list_items(self, max_items: int | None = None) -> list[CorpusItemSpec]:
        video_files = sorted(
            p for p in self.root_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".mp4", ".mkv", ".webm")
        )
        if max_items is not None and max_items > 0:
            video_files = video_files[:max_items]
        specs: list[CorpusItemSpec] = []
        for vp in video_files:
            rel = vp.relative_to(self.root_dir)
            parts = rel.parts
            spk = parts[0] if len(parts) > self.speaker_depth else None
            # Group by true speaker_id when present (e.g. VoxCeleb2 `id00012/videoA` & `id00012/videoB`
            # MUST share `voxceleb2:id00012` so the same person is never mixed against themselves!)
            grp = spk if spk is not None else ("/".join(parts[:-1]) if len(parts) > 1 else vp.stem)
            sib_wav = vp.with_suffix(".wav")
            sib_flac = vp.with_suffix(".flac")
            aud_p = str(sib_wav) if sib_wav.is_file() else (str(sib_flac) if sib_flac.is_file() else None)
            specs.append(
                CorpusItemSpec(
                    corpus_name=self.corpus_name,
                    item_key=str(rel.with_suffix("")),
                    group_id=f"{self.corpus_name}:{grp}",
                    speaker_id=spk,
                    video_path=str(vp),
                    audio_path=aud_p,
                )
            )
        return specs

    def decode_item(self, spec: CorpusItemSpec) -> DecodedAVClip:
        if not spec.video_path:
            raise ValueError(f"Missing video_path in {spec}")
        return decode_local_video_25fps_16k(
            spec.video_path,
            spec.audio_path,
            item_key=spec.item_key,
            group_id=spec.group_id,
            window_start_sec=spec.window_start_sec,
            window_end_sec=spec.window_end_sec,
            shm_dir=self.shm_dir,
        )


class LongFormDialogCorpusAdapter(BaseCorpusAdapter):
    """Adapter slicing long multi-party videos (`CANDOR`, `RoomReader`, `MISP`, 30s–60min+) into windows."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        corpus_name: str = "candor",
        window_sec: float = 15.0,
        hop_sec: float = 15.0,
        shm_dir: str | Path = "/root/group-shared/voiceprint/work/avtse_engine_staging",
    ) -> None:
        self.root_dir = Path(root_dir)
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"Long-form dialog directory not found: {self.root_dir}")
        self.corpus_name = str(corpus_name)
        self.window_sec = max(3.0, float(window_sec))
        self.hop_sec = max(1.5, float(hop_sec))
        self.shm_dir = check_shm_free_space(shm_dir, min_free_mb=256)

    @staticmethod
    def _probe_duration_sec(video_path: Path) -> float:
        with av.open(str(video_path)) as container:
            if container.duration is not None and container.duration > 0:
                return float(container.duration) / 1_000_000.0
            if container.streams.video:
                vs = container.streams.video[0]
                if vs.duration is not None and vs.time_base is not None:
                    return float(vs.duration * vs.time_base)
        return 0.0

    def list_items(self, max_items: int | None = None) -> list[CorpusItemSpec]:
        videos = sorted(
            p for p in self.root_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".mp4", ".mkv", ".webm")
        )
        specs: list[CorpusItemSpec] = []
        for vp in videos:
            dur = self._probe_duration_sec(vp)
            rel = str(vp.relative_to(self.root_dir).with_suffix(""))
            sib_wav = vp.with_suffix(".wav")
            aud_p = str(sib_wav) if sib_wav.is_file() else None
            if dur <= self.window_sec * 1.25:
                specs.append(
                    CorpusItemSpec(
                        corpus_name=self.corpus_name,
                        item_key=rel,
                        group_id=f"{self.corpus_name}:{rel}",
                        video_path=str(vp),
                        audio_path=aud_p,
                    )
                )
            else:
                win_starts: list[float] = []
                n_w = max(1, int(math.floor((dur - self.window_sec) / self.hop_sec)) + 1)
                for w_i in range(n_w):
                    win_starts.append(round(w_i * self.hop_sec, 3))
                # Cover trailing tail (>= 1.0s) that `floor((dur - win) / hop) + 1` previously dropped!
                last_end = win_starts[-1] + self.window_sec
                if (dur - last_end) >= 1.0:
                    tail_s0 = round(max(0.0, dur - self.window_sec), 3)
                    if tail_s0 > win_starts[-1] + 0.5:
                        win_starts.append(tail_s0)

                for w_i, s0 in enumerate(win_starts):
                    s1 = round(min(dur, s0 + self.window_sec), 3)
                    if s1 - s0 < 2.0:
                        continue
                    specs.append(
                        CorpusItemSpec(
                            corpus_name=self.corpus_name,
                            item_key=f"{rel}__w{w_i:04d}_{s0:.1f}-{s1:.1f}",
                            group_id=f"{self.corpus_name}:{rel}",
                            video_path=str(vp),
                            audio_path=aud_p,
                            window_start_sec=s0,
                            window_end_sec=s1,
                        )
                    )
                    if max_items is not None and len(specs) >= max_items:
                        return specs
            if max_items is not None and len(specs) >= max_items:
                return specs
        return specs

    def decode_item(self, spec: CorpusItemSpec) -> DecodedAVClip:
        if not spec.video_path:
            raise ValueError(f"Missing video_path in {spec}")
        return decode_local_video_25fps_16k(
            spec.video_path,
            spec.audio_path,
            item_key=spec.item_key,
            group_id=spec.group_id,
            window_start_sec=spec.window_start_sec,
            window_end_sec=spec.window_end_sec,
            shm_dir=self.shm_dir,
        )


class JSONLManifestCorpusAdapter(BaseCorpusAdapter):
    """Universal JSONL manifest adapter (`CANDOR`, `RoomReader`, `Real-World-AVSE`, custom manifests)."""

    def __init__(
        self,
        manifest_jsonl: str | Path,
        *,
        corpus_name: str = "custom",
        shm_dir: str | Path = "/root/group-shared/voiceprint/work/avtse_engine_staging",
    ) -> None:
        self.manifest_path = Path(manifest_jsonl)
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"JSONL manifest not found: {self.manifest_path}")
        self.corpus_name = str(corpus_name)
        self.shm_dir = check_shm_free_space(shm_dir, min_free_mb=256)

    def list_items(self, max_items: int | None = None) -> list[CorpusItemSpec]:
        specs: list[CorpusItemSpec] = []
        with self.manifest_path.open("r", encoding="utf-8") as fp:
            for idx, line in enumerate(fp):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "video_path" not in row or not row["video_path"]:
                    raise ValueError(f"Missing 'video_path' on line {idx + 1} of {self.manifest_path}")
                vp = str(row["video_path"])
                key = str(row.get("item_key") or Path(vp).stem or f"item_{idx:06d}")
                anchor = (
                    (float(row["face_x"]), float(row["face_y"]))
                    if ("face_x" in row and "face_y" in row and row["face_x"] is not None and row["face_y"] is not None)
                    else None
                )
                specs.append(
                    CorpusItemSpec(
                        corpus_name=str(row.get("corpus_name") or self.corpus_name),
                        item_key=key,
                        group_id=str(row.get("group_id") or row.get("speaker_id") or key),
                        speaker_id=row.get("speaker_id"),
                        video_path=vp,
                        audio_path=row.get("audio_path"),
                        anchor_xy_norm=anchor,
                        window_start_sec=float(row.get("start_sec", 0.0)),
                        window_end_sec=float(row["end_sec"]) if row.get("end_sec") is not None else None,
                    )
                )
                if max_items is not None and len(specs) >= max_items:
                    break
        return specs

    def decode_item(self, spec: CorpusItemSpec) -> DecodedAVClip:
        if not spec.video_path:
            raise ValueError(f"Missing video_path in {spec}")
        return decode_local_video_25fps_16k(
            spec.video_path,
            spec.audio_path,
            item_key=spec.item_key,
            group_id=spec.group_id,
            window_start_sec=spec.window_start_sec,
            window_end_sec=spec.window_end_sec,
            shm_dir=self.shm_dir,
        )


def decode_synthetic_key_pair(
    mp4_path: Path,
    wav_path: Path,
    *,
    item_key: str,
    group_id: str,
    window_start_sec: float = 0.0,
    window_end_sec: float | None = None,
) -> DecodedAVClip:
    """Decode non-AVSpeech filenames cleanly onto the exact 25fps/16kHz (640 samples/frame) contract."""
    return decode_local_pair_25fps_16k(
        mp4_path,
        wav_path,
        clip_key=item_key,
        window_start_sec=window_start_sec,
        window_end_sec=window_end_sec,
        allow_generic_stem=True,
        group_id_override=group_id,
    )


SUPPORTED_ADAPTER_TYPES: Sequence[str] = (
    "avspeech_conformed",
    "directory_tree",
    "longform_dialog",
    "candor_zip",
    "roomreader",
    "jsonl_manifest",
)
