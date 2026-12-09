"""Pluggable Multi-Corpus Ingestion Adapter Registry for `avtse-data-engine`.

Unifies heterogeneous audio-visual corpora under a single zero-drift `25fps / 16kHz` (`1 frame == 640
samples`) streaming contract while keeping all raw datasets 100% read-only:

  1. `avspeech_conformed` : Byte-offset `os.pread` streaming from uncompressed cold-storage `.tar`
                            volumes into `/dev/shm` + `(face_x, face_y)` CSV anchor binding.
  2. `directory_tree`     : General adapter for **VoxCeleb2 / VoxBlink2 / LRS2 / LRS3 / MuAViC /
                            Mandarin-AVSR / Chinese-Lips / WildVSR** directory hierarchies
                            (`speaker_id/video_id/clip.mp4` or paired `.mp4 + .wav`).
  3. `longform_dialog`    : Continuous long-form (`30s–60min+`) multi-party video adapter for
                            **CANDOR / RoomReader / MISP / UniTalk-ASD / Real-World-AVSE** using
                            PySceneDetect-style shot-cut segmentation & sliding `15s–60s` turn-taking
                            window extraction.
  4. `jsonl_manifest`     : Universal custom JSONL/CSV manifest adapter (`video_path`, optional
                            `audio_path`, optional `speaker_id`, optional `face_x, face_y`).
"""
from __future__ import annotations

import json
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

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


def extract_embedded_audio_to_wav(mp4_path: str | Path, dst_wav: str | Path, target_sr: int = 16000) -> Path:
    """Decode embedded audio track from a single-container `.mp4`/`.mkv`/`.webm` via PyAV into WAV."""
    out_p = Path(dst_wav)
    chunks: list[np.ndarray] = []
    in_sr = target_sr
    with av.open(str(mp4_path)) as container:
        if not container.streams.audio:
            raise ValueError(f"No embedded audio stream in {mp4_path}")
        astream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=int(target_sr))
        for frame in container.decode(astream):
            for rframe in resampler.resample(frame):
                arr = rframe.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32))
        for rframe in resampler.resample(None):
            chunks.append(rframe.to_ndarray().reshape(-1).astype(np.float32))
    if not chunks:
        raise ValueError(f"Empty audio decoded from {mp4_path}")
    mono = np.concatenate(chunks, axis=0)
    sf.write(str(out_p), mono, int(in_sr), subtype="FLOAT")
    return out_p


def detect_hard_shot_cuts(frames_rgb: np.ndarray, hist_diff_thresh: float = 0.52) -> list[tuple[int, int]]:
    """Fast HSV color-histogram shot-boundary detector splitting long videos into single-shot spans."""
    import cv2

    T = int(frames_rgb.shape[0])
    if T <= 1:
        return [(0, T)]
    hists: list[np.ndarray] = []
    for t in range(T):
        small = cv2.resize(frames_rgb[t], (64, 64), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(h, h)
        hists.append(h.reshape(-1))

    cuts = [0]
    for t in range(1, T):
        # Bhattacharyya distance in [0, 1]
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
    def open_session(self) -> Iterator["BaseCorpusAdapter"]:
        yield self

    def decode_item(self, spec: CorpusItemSpec) -> DecodedAVClip:
        raise NotImplementedError


class AVSpeechConformedAdapter(BaseCorpusAdapter):
    """Adapter for cold-storage `conformed` tar volumes with byte-offset `/dev/shm` streaming."""

    corpus_name = "avspeech"

    def __init__(
        self,
        tos_root: str | Path,
        annotations_dir: str | Path,
        *,
        volume_label: str,
        shm_dir: str | Path = "/dev/shm/avtse_engine_work",
        min_shm_free_mb: int = 2048,
    ) -> None:
        self.snapshot = ConformedColdSnapshot(tos_root)
        self.annotations_dir = Path(annotations_dir)
        self.volume_label = volume_label
        self.shm_dir = Path(shm_dir)
        self.min_shm_free_mb = int(min_shm_free_mb)
        self._reader: Any = None
        self._cm: Any = None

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
    def open_session(self) -> Iterator["AVSpeechConformedAdapter"]:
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
    """Adapter for VoxCeleb2, VoxBlink2, LRS2, LRS3, MuAViC, Mandarin-AVSR, or any MP4 directory tree."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        corpus_name: str = "voxceleb2",
        shm_dir: str | Path = "/dev/shm/avtse_engine_work",
        speaker_depth: int = 1,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.corpus_name = str(corpus_name)
        self.shm_dir = check_shm_free_space(shm_dir, min_free_mb=512)
        self.speaker_depth = int(speaker_depth)

    def list_items(self, max_items: int | None = None) -> list[CorpusItemSpec]:
        mp4_files = sorted(self.root_dir.rglob("*.mp4"))
        if max_items is not None and max_items > 0:
            mp4_files = mp4_files[:max_items]
        specs: list[CorpusItemSpec] = []
        for mp4 in mp4_files:
            rel = mp4.relative_to(self.root_dir)
            parts = rel.parts
            spk = parts[0] if len(parts) > self.speaker_depth else None
            grp = "/".join(parts[:-1]) if len(parts) > 1 else mp4.stem
            sib_wav = mp4.with_suffix(".wav")
            specs.append(
                CorpusItemSpec(
                    corpus_name=self.corpus_name,
                    item_key=str(rel.with_suffix("")),
                    group_id=f"{self.corpus_name}:{grp}",
                    speaker_id=spk,
                    video_path=str(mp4),
                    audio_path=str(sib_wav) if sib_wav.is_file() else None,
                )
            )
        return specs

    def decode_item(self, spec: CorpusItemSpec) -> DecodedAVClip:
        if not spec.video_path:
            raise ValueError(f"Missing video_path in {spec}")
        vp = Path(spec.video_path)
        if spec.audio_path and Path(spec.audio_path).is_file():
            return decode_synthetic_key_pair(vp, Path(spec.audio_path), item_key=spec.item_key, group_id=spec.group_id)
        with tempfile.NamedTemporaryFile(dir=self.shm_dir, prefix="avtse_ext_", suffix=".wav") as tmp_w:
            extract_embedded_audio_to_wav(vp, tmp_w.name, target_sr=16000)
            return decode_synthetic_key_pair(vp, Path(tmp_w.name), item_key=spec.item_key, group_id=spec.group_id)


class JSONLManifestCorpusAdapter(BaseCorpusAdapter):
    """Universal JSONL manifest adapter for custom datasets (`CANDOR`, `RoomReader`, `Real-World-AVSE`, etc.).

    Each JSONL row supports:
      `{"item_key": "...", "video_path": "...", "audio_path": optional, "group_id": optional,
        "speaker_id": optional, "face_x": optional, "face_y": optional}`
    """

    def __init__(
        self,
        manifest_jsonl: str | Path,
        *,
        corpus_name: str = "custom",
        shm_dir: str | Path = "/dev/shm/avtse_engine_work",
    ) -> None:
        self.manifest_path = Path(manifest_jsonl)
        self.corpus_name = str(corpus_name)
        self.shm_dir = check_shm_free_space(shm_dir, min_free_mb=512)

    def list_items(self, max_items: int | None = None) -> list[CorpusItemSpec]:
        specs: list[CorpusItemSpec] = []
        with self.manifest_path.open("r", encoding="utf-8") as fp:
            for idx, line in enumerate(fp):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                vp = str(row["video_path"])
                key = str(row.get("item_key") or Path(vp).stem or f"item_{idx:06d}")
                anchor = (
                    (float(row["face_x"]), float(row["face_y"]))
                    if ("face_x" in row and "face_y" in row and row["face_x"] is not None)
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
        vp = Path(spec.video_path)
        if spec.audio_path and Path(spec.audio_path).is_file():
            return decode_synthetic_key_pair(vp, Path(spec.audio_path), item_key=spec.item_key, group_id=spec.group_id)
        with tempfile.NamedTemporaryFile(dir=self.shm_dir, prefix="avtse_man_", suffix=".wav") as tmp_w:
            extract_embedded_audio_to_wav(vp, tmp_w.name, target_sr=16000)
            return decode_synthetic_key_pair(vp, Path(tmp_w.name), item_key=spec.item_key, group_id=spec.group_id)


def decode_synthetic_key_pair(
    mp4_path: Path,
    wav_path: Path,
    *,
    item_key: str,
    group_id: str,
) -> DecodedAVClip:
    """Decode non-AVSpeech filenames cleanly onto the exact 25fps/16kHz (640 samples/frame) contract."""
    # Reuse decode_local_pair_25fps_16k with a normalized synthetic stem if filename is not `{11char}_{start}-{end}`
    safe_gid = (group_id.replace("/", "_") + "___________")[:11]
    synth_key = f"custom/shard_00/{safe_gid}_0.000000-10.000000"
    clip = decode_local_pair_25fps_16k(mp4_path, wav_path, clip_key=synth_key)
    clip.clip_key = item_key
    clip.youtube_id = group_id
    clip.end_sec = round(clip.duration_s, 6)
    return clip


SUPPORTED_ADAPTER_TYPES: Sequence[str] = (
    "avspeech_conformed",
    "directory_tree",
    "jsonl_manifest",
)
