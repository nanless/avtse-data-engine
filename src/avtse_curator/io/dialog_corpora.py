"""Dedicated read-only adapters for natural multi-party long-form dialogue corpora (`CANDOR`, `RoomReader`).

Fixes two structural defects of generic directory scanning on dialogue corpora:
  1. Preserves authentic cross-session speaker identities (CANDOR 24-hex Prolific user IDs and
     RoomReader `Pxxx`/`Txxx` participant/tutor IDs) as `speaker_id` & `group_id` so multi-session
     participants NEVER leak between train and test splits!
  2. Streams directly from read-only CANDOR `.zip` archives with per-session file caching (zero full
     dataset extraction, and extracts each 30-min participant MP4 at most once across all its windows).
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
import csv
import hashlib
import io
import json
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
        prefer_raw_mkv: bool = True,
        max_cached_videos: int = 4,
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
        self.prefer_raw_mkv = bool(prefer_raw_mkv)
        self.max_cached_videos = max(1, int(max_cached_videos))
        self.shm_dir = check_shm_free_space(shm_dir, min_free_mb=min_shm_free_mb)
        self._cache_dir: Path | None = None
        self._cache_lock = threading.Lock()
        self._materialized: OrderedDict[str, Path] = OrderedDict()

    @staticmethod
    def _parse_candor_conv_metadata(
        zf: zipfile.ZipFile,
        conv_id: str,
        name_set: set[str],
    ) -> tuple[dict[str, dict[str, object]], float]:
        """Parse `<conv_id>/metadata.json` for true join offsets, durations & 640x480 raw MKV paths."""
        meta_member = f"{conv_id}/metadata.json"
        if meta_member not in name_set:
            return {}, 0.0
        try:
            meta = json.loads(zf.read(meta_member).decode("utf-8", errors="ignore"))
        except Exception:
            return {}, 0.0
        spk_info: dict[str, dict[str, object]] = {}
        max_start_s = 0.0
        for spk in meta.get("speakers", []):
            uid = str(spk.get("user_id", "")).strip().lower()
            if not uid:
                continue
            files = spk.get("files") or []
            if not files:
                continue
            f0 = files[0]
            st_s = max(0.0, float(f0.get("startTimeOffset", 0.0)) / 1000.0)
            dur_ms = float(f0.get("duration_video_ms") or f0.get("duration_audio_ms") or 0.0)
            dur_s = max(0.0, dur_ms / 1000.0)
            raw_fn = str(f0.get("filename", "")).strip()
            raw_member = f"{conv_id}/raw/{raw_fn}" if raw_fn else ""
            if raw_member not in name_set:
                raw_member = ""
            max_start_s = max(max_start_s, st_s)
            spk_info[uid] = {
                "start_offset_s": st_s,
                "dur_s": dur_s,
                "raw_member": raw_member,
            }
        # Skip solo lobby waiting period before BOTH participants have joined (+15s warm-up)
        conv_active_start_s = (max_start_s + 15.0) if max_start_s > 0.0 else 0.0
        return spk_info, conv_active_start_s

    @staticmethod
    def _select_transcript_guided_windows(
        zf: zipfile.ZipFile,
        conv_id: str,
        spk_id: str,
        name_set: set[str],
        *,
        conv_active_start_s: float,
        stream_offset_s: float,
        stream_dur_s: float,
        window_sec: float,
        n_cap: int,
    ) -> list[tuple[float, float]]:
        """Use `transcription/transcript_audiophile.csv` to center windows on clean non-overlapping speech turns."""
        tr_member = f"{conv_id}/transcription/transcript_audiophile.csv"
        if tr_member not in name_set:
            return []
        try:
            txt = zf.read(tr_member).decode("utf-8", errors="ignore")
            rows = list(csv.DictReader(io.StringIO(txt)))
        except Exception:
            return []
        # Collect non-overlapping clean speech turns for `spk_id` after both joined
        candidates: list[tuple[float, float]] = []
        for r in rows:
            if str(r.get("speaker", "")).strip().lower() != spk_id:
                continue
            if str(r.get("overlap", "")).strip().lower() == "true":
                continue
            try:
                t0 = float(r["start"])
                t1 = float(r["stop"])
            except Exception:
                continue
            if t0 < conv_active_start_s or (t1 - t0) < 2.4:
                continue
            # Convert conversation timestamp -> local stream timestamp (raw MKV starts at stream_offset_s)
            lt0 = t0 - stream_offset_s
            lt1 = t1 - stream_offset_s
            if lt0 < 2.0 or (stream_dur_s > 0.0 and lt1 > stream_dur_s - 2.0):
                continue
            # Center a `window_sec` window on the speech turn with ~1.5s pre-context (also harvests State-B listening!)
            w0 = max(0.0, round(lt0 - 1.5, 3))
            w1 = round(min(stream_dur_s, w0 + window_sec) if stream_dur_s > 0.0 else (w0 + window_sec), 3)
            if (w1 - w0) < max(4.0, 0.5 * window_sec):
                continue
            # Keep non-overlapping windows spaced at least `window_sec` apart
            if not candidates or w0 >= candidates[-1][1] + 2.0:
                candidates.append((w0, w1))
        if not candidates:
            return []
        if len(candidates) <= n_cap:
            return candidates
        # Evenly spread selections across the whole 30-min conversation for rich topic & prosody diversity!
        idxs = [int(round(i * (len(candidates) - 1) / max(1, n_cap - 1))) for i in range(n_cap)]
        return [candidates[i] for i in sorted(set(idxs))][:n_cap]

    def list_items(self, max_items: int | None = None) -> list[CorpusItemSpec]:
        zips = sorted(self.root_dir.rglob("*.zip"))
        specs: list[CorpusItemSpec] = []
        for zp in zips:
            with zipfile.ZipFile(zp, "r") as zf:
                names = sorted(zf.namelist())
                name_set = set(names)
                meta_cache: dict[str, tuple[dict[str, dict[str, object]], float]] = {}
                for member in names:
                    parts = Path(member).parts
                    if len(parts) < 3 or parts[-2] != "processed" or not member.lower().endswith(".mp4"):
                        continue
                    stem = Path(member).stem
                    # Skip merged dual-view `<conv_uuid>.mp4` (contains hyphens); keep pure participant Prolific IDs
                    if "-" in stem or not _PROLIFIC_ID_RE.fullmatch(stem):
                        continue
                    conv_id = parts[0]
                    spk_id = stem.lower()
                    if conv_id not in meta_cache:
                        meta_cache[conv_id] = self._parse_candor_conv_metadata(zf, conv_id, name_set)
                    spk_meta_map, conv_active_start_s = meta_cache[conv_id]
                    sinfo = spk_meta_map.get(spk_id, {})
                    raw_member = str(sinfo.get("raw_member", "")) if self.prefer_raw_mkv else ""
                    use_raw = bool(raw_member)
                    chosen_member = raw_member if use_raw else member
                    stream_offset_s = float(sinfo.get("start_offset_s", 0.0)) if use_raw else 0.0
                    stream_dur_s = float(sinfo.get("dur_s", 0.0))

                    n_cap = self.max_windows_per_video or int(
                        max(1, math.ceil((stream_dur_s or self.default_session_dur_s) / self.hop_sec))
                    )
                    windows = self._select_transcript_guided_windows(
                        zf,
                        conv_id,
                        spk_id,
                        name_set,
                        conv_active_start_s=conv_active_start_s,
                        stream_offset_s=stream_offset_s,
                        stream_dur_s=stream_dur_s,
                        window_sec=self.window_sec,
                        n_cap=n_cap,
                    )
                    if not windows:
                        # Fallback when transcript CSV is absent: start right after lobby warm-up
                        base_s0 = max(0.0, conv_active_start_s - stream_offset_s)
                        avail_dur = (stream_dur_s - base_s0) if stream_dur_s > base_s0 + self.window_sec else self.default_session_dur_s
                        n_avail = max(1, int(math.floor(max(self.window_sec, avail_dur) / self.hop_sec)))
                        n_take = min(n_cap, n_avail)
                        for w_i in range(n_take):
                            s0 = round(base_s0 + w_i * self.hop_sec, 3)
                            s1 = round(s0 + self.window_sec, 3)
                            if stream_dur_s > 0.0 and s1 > stream_dur_s:
                                break
                            windows.append((s0, s1))

                    for w_i, (s0, s1) in enumerate(windows):
                        specs.append(
                            CorpusItemSpec(
                                corpus_name=self.corpus_name,
                                item_key=f"{conv_id}__{spk_id}__w{w_i:04d}_{s0:.1f}-{s1:.1f}",
                                group_id=f"candor:{spk_id}",
                                speaker_id=spk_id,
                                video_path=f"{zp}::{chosen_member}",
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
        self._materialized = OrderedDict()
        try:
            yield self
        finally:
            if self._cache_dir is not None and self._cache_dir.exists():
                shutil.rmtree(self._cache_dir, ignore_errors=True)
            self._cache_dir = None
            self._materialized = OrderedDict()

    def _materialize_zip_member(self, zip_member_spec: str) -> Path:
        if "::" not in zip_member_spec:
            return Path(zip_member_spec)
        with self._cache_lock:
            existing = self._materialized.get(zip_member_spec)
            if existing is not None and existing.is_file():
                self._materialized.move_to_end(zip_member_spec)
                return existing
            zp_str, member = zip_member_spec.split("::", 1)
            work_dir = self._cache_dir
            if work_dir is None:
                work_dir = Path(tempfile.mkdtemp(dir=self.shm_dir, prefix="avtse_candor_ephem_"))
                self._cache_dir = work_dir
            # Evict oldest cached video once LRU limit is reached so staging disk never fills up
            while len(self._materialized) >= self.max_cached_videos:
                _, old_p = self._materialized.popitem(last=False)
                old_p.unlink(missing_ok=True)
            uniq = hashlib.sha256(zip_member_spec.encode("utf-8")).hexdigest()[:12]
            ext = Path(member).suffix.lower() or ".mp4"
            dst = work_dir / f"{uniq}_{Path(member).stem}{ext}"
            tmp_dst = work_dir / f".{uniq}_{Path(member).stem}{ext}.tmp"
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
