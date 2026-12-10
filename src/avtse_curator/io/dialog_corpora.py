"""Dedicated read-only adapters for natural multi-party long-form dialogue corpora (`CANDOR`, `RoomReader`).

Fixes two structural defects of generic directory scanning on dialogue corpora:
  1. Preserves authentic cross-session speaker identities (CANDOR 24-hex Prolific user IDs and
     RoomReader `Pxxx`/`Txxx` participant/tutor IDs) as `speaker_id` & `group_id` so multi-session
     participants NEVER leak between train and test splits!
  2. Streams directly from read-only CANDOR `.zip` archives with per-session file caching (zero full
     dataset extraction, and extracts each 30-min participant MP4 at most once across all its windows).
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import re
import shutil
import tempfile
import threading
import zipfile

import av

from avtse_curator.io.corpus_adapters import (
    BaseCorpusAdapter,
    CorpusItemSpec,
    decode_local_video_25fps_16k,
)
from avtse_curator.io.tos_conformed import DecodedAVClip, check_shm_free_space

_PROLIFIC_ID_RE = re.compile(r"^[0-9a-f]{20,32}$", re.IGNORECASE)
_ROOMREADER_SPK_RE = re.compile(r"^S\d+_([PT]\d+)_", re.IGNORECASE)


def _probe_video_duration_sec(video_path: Path) -> float:
    try:
        with av.open(str(video_path)) as container:
            if container.duration is not None and container.duration > 0:
                return float(container.duration) / 1_000_000.0
            if container.streams.video:
                vs = container.streams.video[0]
                if vs.duration is not None and vs.time_base is not None:
                    return float(vs.duration * vs.time_base)
    except Exception:
        return 0.0
    return 0.0


def _build_tail_covered_windows(dur: float, window_sec: float, hop_sec: float) -> list[tuple[float, float]]:
    """Slice `[0, dur]` into `[s0, s1]` windows without dropping trailing audio >= 1.0s."""
    if dur <= window_sec * 1.25:
        return [(0.0, round(dur, 3))] if dur >= 1.5 else []
    starts: list[float] = []
    n_w = max(1, int(math.floor((dur - window_sec) / hop_sec)) + 1)
    for i in range(n_w):
        starts.append(round(i * hop_sec, 3))
    last_end = starts[-1] + window_sec
    if (dur - last_end) >= 1.0:
        tail_s0 = round(max(0.0, dur - window_sec), 3)
        if tail_s0 > starts[-1] + 0.5:
            starts.append(tail_s0)
    out: list[tuple[float, float]] = []
    for s0 in starts:
        s1 = round(min(dur, s0 + window_sec), 3)
        if (s1 - s0) >= 2.0:
            out.append((s0, s1))
    return out


class CANDORZipDialogAdapter(BaseCorpusAdapter):
    """Zero-extraction streaming adapter over CANDOR `.zip` conversation archives.

    Each CANDOR conversation `<conv_uuid>/processed/<prolific_id>.mp4` carries an isolated
    per-participant video + individual microphone audio track with authentic cross-session
    Prolific speaker identity (`group_id = f"candor:{prolific_id}"`).
    """

    corpus_name = "candor"

    def __init__(
        self,
        root_dir: str | Path,
        *,
        window_sec: float = 15.0,
        hop_sec: float = 15.0,
        default_session_dur_s: float = 1800.0,
        max_windows_per_video: int | None = 8,
        shm_dir: str | Path = "/root/group-shared/voiceprint/work/avtse_engine_staging",
        min_shm_free_mb: int = 1024,
    ) -> None:
        self.root_dir = Path(root_dir)
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"CANDOR root directory not found: {self.root_dir}")
        self.window_sec = max(3.0, float(window_sec))
        self.hop_sec = max(1.5, float(hop_sec))
        self.default_session_dur_s = float(default_session_dur_s)
        self.max_windows_per_video = max_windows_per_video
        self.shm_dir = check_shm_free_space(shm_dir, min_free_mb=min_shm_free_mb)
        self._cache_dir: Path | None = None
        self._cache_lock = threading.Lock()
        self._materialized: dict[str, Path] = {}

    def list_items(self, max_items: int | None = None) -> list[CorpusItemSpec]:
        zips = sorted(self.root_dir.rglob("*.zip"))
        specs: list[CorpusItemSpec] = []
        for zp in zips:
            with zipfile.ZipFile(zp, "r") as zf:
                for member in sorted(zf.namelist()):
                    parts = Path(member).parts
                    if len(parts) < 3 or parts[-2] != "processed" or not member.lower().endswith(".mp4"):
                        continue
                    stem = Path(member).stem
                    # Skip merged dual-view `<conv_uuid>.mp4` (contains hyphens); keep pure participant Prolific IDs
                    if "-" in stem or not _PROLIFIC_ID_RE.fullmatch(stem):
                        continue
                    conv_id = parts[0]
                    spk_id = stem.lower()
                    n_cap = self.max_windows_per_video or int(
                        max(1, math.ceil(self.default_session_dur_s / self.hop_sec))
                    )
                    for w_i in range(n_cap):
                        s0 = round(w_i * self.hop_sec, 3)
                        s1 = round(s0 + self.window_sec, 3)
                        specs.append(
                            CorpusItemSpec(
                                corpus_name=self.corpus_name,
                                item_key=f"{conv_id}__{spk_id}__w{w_i:04d}_{s0:.1f}-{s1:.1f}",
                                group_id=f"candor:{spk_id}",
                                speaker_id=spk_id,
                                video_path=f"{zp}::{member}",
                                audio_path=None,
                                window_start_sec=s0,
                                window_end_sec=s1,
                            )
                        )
                        if max_items is not None and len(specs) >= max_items:
                            return specs
        return specs

    @contextmanager
    def open_session(self) -> Iterator[CANDORZipDialogAdapter]:
        self._cache_dir = Path(tempfile.mkdtemp(dir=self.shm_dir, prefix="avtse_candor_"))
        self._materialized = {}
        try:
            yield self
        finally:
            if self._cache_dir is not None and self._cache_dir.exists():
                shutil.rmtree(self._cache_dir, ignore_errors=True)
            self._cache_dir = None
            self._materialized = {}

    def _materialize_zip_member(self, zip_member_spec: str) -> Path:
        if "::" not in zip_member_spec:
            return Path(zip_member_spec)
        with self._cache_lock:
            existing = self._materialized.get(zip_member_spec)
            if existing is not None and existing.is_file():
                return existing
            zp_str, member = zip_member_spec.split("::", 1)
            work_dir = self._cache_dir
            if work_dir is None:
                work_dir = Path(tempfile.mkdtemp(dir=self.shm_dir, prefix="avtse_candor_ephem_"))
                self._cache_dir = work_dir
            uniq = hashlib.sha256(zip_member_spec.encode("utf-8")).hexdigest()[:12]
            dst = work_dir / f"{uniq}_{Path(member).stem}.mp4"
            tmp_dst = work_dir / f".{uniq}_{Path(member).stem}.mp4.tmp"
            with zipfile.ZipFile(zp_str, "r") as zf, zf.open(member, "r") as src, tmp_dst.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)
            tmp_dst.replace(dst)
            self._materialized[zip_member_spec] = dst
            return dst

    def decode_item(self, spec: CorpusItemSpec) -> DecodedAVClip:
        if not spec.video_path:
            raise ValueError(f"Missing video_path in {spec}")
        local_mp4 = self._materialize_zip_member(spec.video_path)
        return decode_local_video_25fps_16k(
            local_mp4,
            None,
            item_key=spec.item_key,
            group_id=spec.group_id,
            window_start_sec=spec.window_start_sec,
            window_end_sec=spec.window_end_sec,
            shm_dir=self.shm_dir,
        )


class RoomReaderDialogAdapter(BaseCorpusAdapter):
    """Multi-party meeting adapter for `RoomReader` preserving true participant/tutor IDs (`Pxxx`/`Txxx`).

    Supports selecting either individual-audio participant videos (for clean target/silence curation)
    or all-audio participant videos (for real multi-party test benchmarks).
    """

    corpus_name = "roomreader"

    def __init__(
        self,
        root_dir: str | Path,
        *,
        audio_mode: str = "individual_audio",
        window_sec: float = 15.0,
        hop_sec: float = 15.0,
        shm_dir: str | Path = "/root/group-shared/voiceprint/work/avtse_engine_staging",
        min_shm_free_mb: int = 512,
    ) -> None:
        self.root_dir = Path(root_dir)
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"RoomReader root directory not found: {self.root_dir}")
        if audio_mode not in ("individual_audio", "audio_all", "any"):
            raise ValueError(f"Unsupported RoomReader audio_mode={audio_mode!r}")
        self.audio_mode = audio_mode
        self.window_sec = max(3.0, float(window_sec))
        self.hop_sec = max(1.5, float(hop_sec))
        self.shm_dir = check_shm_free_space(shm_dir, min_free_mb=min_shm_free_mb)

    def _find_participant_videos(self) -> list[Path]:
        all_mp4 = sorted(self.root_dir.rglob("*.mp4"))
        if self.audio_mode == "individual_audio":
            return [p for p in all_mp4 if "individual_audio" in str(p)]
        if self.audio_mode == "audio_all":
            return [p for p in all_mp4 if ("audio_all" in str(p) and "individual_audio" not in str(p))]
        return [p for p in all_mp4 if _ROOMREADER_SPK_RE.match(p.stem)] or all_mp4

    @staticmethod
    def parse_participant_speaker_id(video_path: Path) -> str:
        m = _ROOMREADER_SPK_RE.match(video_path.stem)
        if m:
            return m.group(1).upper()
        return video_path.stem

    def list_items(self, max_items: int | None = None) -> list[CorpusItemSpec]:
        specs: list[CorpusItemSpec] = []
        for vp in self._find_participant_videos():
            spk_id = self.parse_participant_speaker_id(vp)
            rel = str(vp.relative_to(self.root_dir).with_suffix(""))
            dur = _probe_video_duration_sec(vp)
            sib_wav = vp.with_suffix(".wav")
            aud_p = str(sib_wav) if sib_wav.is_file() else None
            windows = _build_tail_covered_windows(dur, self.window_sec, self.hop_sec)
            for w_i, (s0, s1) in enumerate(windows):
                specs.append(
                    CorpusItemSpec(
                        corpus_name=self.corpus_name,
                        item_key=f"{rel}__w{w_i:04d}_{s0:.1f}-{s1:.1f}",
                        group_id=f"roomreader:{spk_id}",
                        speaker_id=spk_id,
                        video_path=str(vp),
                        audio_path=aud_p,
                        window_start_sec=s0,
                        window_end_sec=s1,
                    )
                )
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
