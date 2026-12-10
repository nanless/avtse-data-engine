"""Measured Real-Room RIR Bank (OpenSLR28 / BUT / DNS-RIR) & Hybrid Real+Simulated RIR Sampler.

Closes the single-band shoebox ISM domain gap by:
  1. Indexing real measured room impulse responses (e.g. OpenSLR28 `real_rirs_isotropic_noises`)
     grouped by physical `room_id` so target & interferers share the SAME real room at distinct
     source/microphone positions.
  2. Enforcing deterministic room-disjoint `train` (80%) / `val` (10%) / `test` (10%) splits via
     SHA-256 hash of `room_id`, preventing acoustic room leakage into evaluation benchmarks.
  3. Providing `HybridRIRBank`: 55% real measured RIR + 35% enhanced simulated RIR + 10% near-field dry.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
from pathlib import Path
import re

import numpy as np
import scipy.signal as sig
import soundfile as sf

from avtse_curator.dataset.rir_acoustics import (
    RoomRIRBundle,
    _align_and_split_target_rir,
    _extract_diffuse_late_rir,
    _trim_and_unit_norm_rir,
    compute_rir_drr_db,
    sample_shared_room_rirs,
)

_RIR_LIST_RE = re.compile(r"--room-id\s+(\S+)\s+(\S+)")


def _split_bucket_for_id(item_id: str) -> str:
    h = int(hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 80:
        return "train"
    if h < 90:
        return "val"
    return "test"


def estimate_rt60_schroeder(rir: np.ndarray, sr: int = 16000) -> float:
    """Estimate room RT60 (seconds) via noise-floor-truncated Schroeder backward integration (T20)."""
    h = np.asarray(rir, dtype=np.float64).reshape(-1)
    if h.size < 64:
        return 0.25
    d_idx = int(np.argmax(np.abs(h)))
    tail = h[d_idx:] ** 2
    n_tail = tail.size
    if n_tail < 32:
        return 0.25
    # Lundeby-style noise-floor truncation so recorded tail noise in dry measured RIRs
    # (e.g. RWCP_type4 with DRR > +10 dB) does NOT falsely inflate EDC and clamp RT60 to 1.50s!
    floor_n = max(16, n_tail // 10)
    noise_floor = float(np.median(tail[-floor_n:])) if floor_n < n_tail else 0.0
    win = max(16, int(0.010 * sr))  # 10ms energy smoothing window
    if n_tail > win * 2 and noise_floor > 0.0:
        kern = np.ones(win, dtype=np.float64) / float(win)
        smooth_e = np.convolve(tail, kern, mode="same")
        below = np.flatnonzero(smooth_e[win:] <= max(3.5 * noise_floor, 1e-12))
        trunc = int(below[0] + win) if below.size > 0 else n_tail
        trunc = max(min(n_tail, int(0.060 * sr)), trunc)
        tail_clean = np.maximum(tail[:trunc] - noise_floor, 0.0)
    else:
        tail_clean = tail
    edc = np.cumsum(tail_clean[::-1])[::-1]
    e0 = float(edc[0])
    if e0 <= 1e-12:
        return 0.20
    edc_db = 10.0 * np.log10(np.maximum(edc / e0, 1e-12))
    idx_5 = np.flatnonzero(edc_db <= -5.0)
    idx_25 = np.flatnonzero(edc_db <= -25.0)
    if idx_5.size == 0 or idx_25.size == 0 or int(idx_25[0]) <= int(idx_5[0]):
        # Very dry/impulse-like room that already dropped >25dB within first few ms
        idx_20 = np.flatnonzero(edc_db <= -20.0)
        if idx_20.size > 0:
            return round(float(np.clip(3.0 * (int(idx_20[0]) / float(sr)), 0.10, 1.50)), 3)
        return 0.20
    t20 = (int(idx_25[0]) - int(idx_5[0])) / float(sr)
    return round(float(np.clip(3.0 * t20, 0.10, 1.50)), 3)


def _load_rir_mono(path: Path, target_sr: int = 16000) -> np.ndarray:
    wav, sr_in = sf.read(str(path), dtype="float32", always_2d=True)
    # Use channel 0 (or mean across multi-mic) cleanly
    mono = wav[:, 0].astype(np.float32) if wav.shape[1] > 0 else np.zeros(0, dtype=np.float32)
    if int(sr_in) != int(target_sr) and mono.size > 0:
        g = int(np.gcd(int(sr_in), int(target_sr)))
        mono = sig.resample_poly(mono, int(target_sr) // g, int(sr_in) // g).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


class RealMeasuredRIRBank:
    """Room-disjoint real measured RIR bank supporting OpenSLR28 `rir_list` and flat RIR folders."""

    def __init__(
        self,
        rir_root: str | Path,
        *,
        split: str = "train",
        sr: int = 16000,
    ) -> None:
        if split not in ("train", "val", "test", "all"):
            raise ValueError(f"split must be 'train', 'val', 'test', or 'all', got {split!r}")
        self.root = Path(rir_root)
        self.split = split
        self.sr = int(sr)
        self.rooms: dict[str, list[Path]] = {}
        self._room_rt60_cache: dict[str, float] = {}
        self._rt60_indexed = False
        self._load_index()
        self.room_ids = sorted(self.rooms.keys())

    def _ensure_room_rt60_index(self) -> None:
        if self._rt60_indexed:
            return
        for rid, files in self.rooms.items():
            # Probe up to 3 representative files per room to get accurate room RT60 without slow I/O
            probe_files = files[:3]
            vals: list[float] = []
            for p in probe_files:
                try:
                    raw = _load_rir_mono(p, target_sr=self.sr)
                    if raw.size >= 32 and float(np.max(np.abs(raw))) >= 1e-7:
                        vals.append(estimate_rt60_schroeder(raw, sr=self.sr))
                except Exception:
                    continue
            if vals:
                self._room_rt60_cache[rid] = float(np.median(vals))
        self._rt60_indexed = True

    def _load_index(self) -> None:
        if not self.root.is_dir():
            return
        by_room: dict[str, list[Path]] = defaultdict(list)
        rir_list_candidates = [
            self.root / "rir_list",
            self.root / "real_rirs_isotropic_noises" / "rir_list",
        ]
        rir_list_path = next((p for p in rir_list_candidates if p.is_file()), None)
        if rir_list_path is not None:
            base_dir = rir_list_path.parent
            parent_root = base_dir.parent.parent  # Handles `RIRS_NOISES/real_rirs_isotropic_noises/...`
            for line in rir_list_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                m = _RIR_LIST_RE.search(line)
                if not m:
                    continue
                room_id, rel_wav = m.group(1), m.group(2)
                cand = None
                for probe in (
                    parent_root / rel_wav,
                    self.root / rel_wav,
                    base_dir / rel_wav,
                    base_dir / Path(rel_wav).name,
                ):
                    if probe.is_file():
                        cand = probe
                        break
                if cand is not None:
                    by_room[room_id].append(cand)
        else:
            for wp in sorted(self.root.rglob("*.wav")):
                if "noise" in wp.name.lower():
                    continue
                room_id = wp.parent.name if wp.parent != self.root else wp.stem.rsplit("_", 1)[0]
                by_room[room_id].append(wp)

        for rid, files in by_room.items():
            if not files:
                continue
            if self.split == "all" or _split_bucket_for_id(rid) == self.split:
                self.rooms[rid] = sorted(files)

    def __len__(self) -> int:
        return sum(len(v) for v in self.rooms.values())

    def sample_room_bundle(
        self,
        rng: np.random.Generator,
        *,
        n_interferers: int = 1,
        rt60_range_s: tuple[float, float] | None = None,
        early_reflection_ms: float = 50.0,
    ) -> RoomRIRBundle:
        if not self.room_ids:
            return sample_shared_room_rirs(
                rng,
                n_interferers=n_interferers,
                rt60_range_s=rt60_range_s or (0.15, 0.70),
                early_reflection_ms=early_reflection_ms,
                sr=self.sr,
            )
        cand_rooms = list(self.room_ids)
        if rt60_range_s is not None:
            self._ensure_room_rt60_index()
            lo, hi = float(rt60_range_s[0]), float(rt60_range_s[1])
            cand_rooms = [
                r for r in cand_rooms
                if r in self._room_rt60_cache and (lo <= self._room_rt60_cache[r] <= hi)
            ]
        # Prefer rooms with >= 2 distinct mic/source RIRs when n_interferers >= 1 so target & interferer
        # occupy distinct spatial positions in the shared room (zero identical-RIR shortcut!)
        if int(n_interferers) >= 1:
            multi_rooms = [r for r in cand_rooms if len(self.rooms[r]) >= 2]
            if multi_rooms:
                cand_rooms = multi_rooms
        if not cand_rooms:
            return sample_shared_room_rirs(
                rng,
                n_interferers=n_interferers,
                rt60_range_s=rt60_range_s or (0.15, 0.70),
                early_reflection_ms=early_reflection_ms,
                sr=self.sr,
            )
        rid = cand_rooms[int(rng.integers(0, len(cand_rooms)))]
        files = self.rooms[rid]
        n_int = max(0, int(n_interferers))
        # Draw target + n_interferers + 2 extra room positions (for shared burst & BGM speaker RIRs!)
        need = 1 + n_int + 2
        if len(files) >= need:
            idxs = rng.choice(len(files), size=need, replace=False)
        else:
            idxs = rng.choice(len(files), size=need, replace=True)
        chosen = [files[int(i)] for i in idxs]
        try:
            loaded: list[tuple[float, np.ndarray]] = []
            for p in chosen:
                ri = _load_rir_mono(p, target_sr=self.sr)
                if ri.size >= 16 and float(np.max(np.abs(ri))) >= 1e-8:
                    loaded.append((compute_rir_drr_db(ri, sr=self.sr), ri))
            if not loaded:
                raise ValueError("Empty/silent measured RIRs")
            while len(loaded) < need:
                loaded.append(loaded[0])
            # Sort by DRR descending: HIGHEST DRR (closest to mic) -> near-field target;
            # medium DRR -> interfering speakers; LOWEST DRR (farthest) -> burst & BGM speaker!
            loaded.sort(key=lambda t: t[0], reverse=True)

            raw_tar = loaded[0][1]
            early_samps = round(float(early_reflection_ms) * 1e-3 * self.sr)
            max_lead = max(1, int(round(0.002 * self.sr)))
            h_tar, h_early = _align_and_split_target_rir(
                raw_tar, early_samps=early_samps, max_direct_lead_samps=max_lead
            )
            rt60 = estimate_rt60_schroeder(h_tar, sr=self.sr)
            tar_drr = compute_rir_drr_db(h_tar, sr=self.sr)

            # Trim excess pre-direct propagation dead-time on interferer, burst & BGM RIRs too!
            interfs = [_trim_and_unit_norm_rir(item[1], max_direct_lead_samps=48) for item in loaded[1 : 1 + n_int]]
            interf_drrs = [compute_rir_drr_db(r, sr=self.sr) for r in interfs]
            extra_rirs = [_trim_and_unit_norm_rir(item[1], max_direct_lead_samps=48) for item in loaded[1 + n_int :]]
            burst_rirs = extra_rirs[:2] if extra_rirs else [_trim_and_unit_norm_rir(h_tar, max_direct_lead_samps=48)]
            bgm_rir = extra_rirs[-1] if extra_rirs else burst_rirs[0]
            diff_rir = _extract_diffuse_late_rir(h_tar, sr=self.sr)
            return RoomRIRBundle(
                rt60_s=rt60,
                target_rir_full=h_tar,
                target_rir_early=h_early,
                interferer_rirs=interfs,
                burst_rirs=burst_rirs,
                bgm_speaker_rir=bgm_rir,
                diffuse_late_rir=diff_rir,
                target_drr_db=tar_drr,
                interferer_drrs_db=interf_drrs,
            )
        except Exception:
            return sample_shared_room_rirs(
                rng,
                n_interferers=n_interferers,
                rt60_range_s=rt60_range_s or (0.15, 0.70),
                early_reflection_ms=early_reflection_ms,
                sr=self.sr,
            )


class HybridRIRBank:
    """Blends measured real RIRs (55%) + simulated 3D shoebox RIRs (35%) + near-field dry (10%)."""

    def __init__(
        self,
        real_rir_root: str | Path | None = None,
        *,
        split: str = "train",
        sr: int = 16000,
        real_prob: float = 0.55,
        sim_prob: float = 0.35,
    ) -> None:
        self.sr = int(sr)
        self.real_prob = float(real_prob)
        self.sim_prob = float(sim_prob)
        self.real_bank = RealMeasuredRIRBank(real_rir_root, split=split, sr=sr) if real_rir_root else None

    def sample_bundle(
        self,
        rng: np.random.Generator,
        *,
        n_interferers: int = 1,
        rt60_range_s: tuple[float, float] = (0.15, 0.70),
        early_reflection_ms: float = 50.0,
        allow_dry: bool = True,
        target_dist_range_m: tuple[float, float] = (0.45, 1.35),
        interf_dist_range_m: tuple[float, float] = (1.5, 4.5),
    ) -> RoomRIRBundle | None:
        """Return a `RoomRIRBundle` (real or simulated), or `None` for the near-field dry branch."""
        u = float(rng.random())
        has_real = self.real_bank is not None and len(self.real_bank) > 0
        eff_real_p = self.real_prob
        eff_sim_p = self.sim_prob
        if not allow_dry:
            tot = max(eff_real_p + eff_sim_p, 1e-6)
            eff_real_p /= tot
            eff_sim_p /= tot
        if has_real and u < eff_real_p:
            return self.real_bank.sample_room_bundle(
                rng,
                n_interferers=n_interferers,
                rt60_range_s=rt60_range_s,
                early_reflection_ms=early_reflection_ms,
            )
        if (not allow_dry) or u < (eff_real_p + eff_sim_p) or (not has_real and u < 0.90):
            return sample_shared_room_rirs(
                rng,
                n_interferers=n_interferers,
                rt60_range_s=rt60_range_s,
                early_reflection_ms=early_reflection_ms,
                sr=self.sr,
                target_dist_range_m=target_dist_range_m,
                interf_dist_range_m=interf_dist_range_m,
            )
        return None
