"""PyTorch Long-Form (`15s–60s`) 4-State (`SS / SQ / QS / QQ`) Dynamic On-the-Fly Mixing Dataset.

Reviewed & hardened against three critical data-leakage and shortcut traps:
  1. **Zero Same-Speaker Interferer Leakage**: Requires `>= 2` distinct `speaker_group_id`s so a
     target speaker is NEVER mixed against their own voice as an interferer.
  2. **Zero Cross-Speaker Face-Splice Shortcut**: Silent target turns (`QS`/`QQ`) NEVER splice a
     different speaker's face from an untagged global `silent_face_pool` (which would create an
     identity-change mute shortcut!); instead uses only same-speaker `State B` clips or lowest-mouth-
     aperture micro-motion synthesis from the target speaker's own face.
  3. **Smooth 10ms Early-Reflection Turn-Offset Taper**: Applies a raised-cosine release ramp at
     active-to-silent boundaries so truncating `target_gt` introduces zero rectangular step clicks.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from avtse_curator.audio.dsp import apply_half_hann_fade
from avtse_curator.dataset.rir_acoustics import (
    convolve_rir_same_length,
    estimate_rt60_from_c50_db,
    sample_shared_room_rirs,
)
from avtse_curator.dataset.visual_augment import (
    OCCLUSION_BLACKOUT,
    OCCLUSION_FREEZE,
    OCCLUSION_SOURCE_DROPOUT,
    OCCLUSION_SOURCE_REAL,
    OCCLUSION_SOURCE_SYNTHETIC,
    apply_global_av_micro_jitter,
    apply_piecewise_freeze_with_mask,
    apply_post_lock_occlusion_event,
    compute_occlusion_elapsed_sec_25hz,
    palindrome_loop_frames,
    shift_1d_edge,
    synthesize_natural_micro_motion_from_closed_frame,
)
from avtse_curator.visual.face_lip_bridge import extract_avhubert_lip_from_112

REGIME_QQ = 0  # Target Quiet, Interferer Quiet (pure background noise, GT == 0)
REGIME_SQ = 1  # Target Speaking, Interferer Quiet (solo target + noise)
REGIME_SS = 2  # Target Speaking, Interferer(s) Speaking (1-3 overlap talkers + noise)
REGIME_QS = 3  # CRITICAL NEGATIVE: Target Quiet on-screen, Interferer Speaking loudly (GT == 0)


@dataclass
class CleanSpeechClipItem:
    """Single curated clean speaking segment (`Tier-Gold` or `Tier-Silver`) at 25fps / 16kHz."""

    clip_id: str
    speaker_group_id: str          # `youtube_id`, `global_speaker_cluster_id`, or `corpus:speaker_id`
    face_rgb: np.ndarray           # uint8 (T, H, W, 3) @ 25fps
    clean_audio_16k: np.ndarray    # float32 (T * 640,) @ 16kHz
    silent_face_rgb: np.ndarray | None = None
    brouhaha_c50_db: float | None = None
    real_occlusion_type_25hz: np.ndarray | None = None
    real_occlusion_severity_25hz: np.ndarray | None = None
    silent_static_face_rgb: np.ndarray | None = None
    silent_hard_motion_face_rgb: np.ndarray | None = None
    face_prototype: np.ndarray | None = None
    mar_curve: np.ndarray | None = None
    frame_states: np.ndarray | None = None


def load_curated_asset_bundle(
    assets_dir: str | Path,
    *,
    max_clips: int | None = None,
    min_frames: int = 25,
    dedup_manifest_path: str | Path | None = None,
) -> tuple[list[CleanSpeechClipItem], dict[str, list[np.ndarray]], dict[str, list[np.ndarray]]]:
    """Load `(clean_pool, silent_static_by_speaker, silent_hard_motion_by_speaker)` with anti-leakage dedup support.

    Strictly separates pure closed-mouth `STATE_B_STATIC` faces from `STATE_B_HARD_MOTION` faces so
    active/desynced speaking clips NEVER contaminate the quiet listening pool!
    """
    root = Path(assets_dir)
    pool: list[CleanSpeechClipItem] = []
    silent_by_spk: dict[str, list[np.ndarray]] = {}
    hard_motion_by_spk: dict[str, list[np.ndarray]] = {}
    if not root.is_dir():
        return pool, silent_by_spk, hard_motion_by_spk

    clip_to_cluster: dict[str, str] = {}
    quarantined_ids: set[str] = set()
    if dedup_manifest_path is not None:
        mp = Path(dedup_manifest_path)
        if mp.is_file():
            dm = json.loads(mp.read_text(encoding="utf-8"))
            clip_to_cluster = {str(k): str(v) for k, v in dm.get("clip_to_cluster_id", {}).items()}
            quarantined_ids = {str(x) for x in dm.get("quarantined_clip_ids", [])}

    npz_files = sorted(root.rglob("*.npz"))
    for npz_p in npz_files:
        if npz_p.name.endswith(".borderline.npz"):
            continue
        cid = npz_p.stem
        if cid in quarantined_ids:
            continue
        is_neg = npz_p.name.endswith(".neg.npz")
        if (not is_neg) and max_clips is not None and len(pool) >= int(max_clips):
            continue
        with np.load(str(npz_p)) as data:
            raw_grp = (
                str(data["group_id"].item())
                if "group_id" in data
                else (cid.split("__")[1] if "__" in cid else cid)
            )
            grp = clip_to_cluster.get(cid, clip_to_cluster.get(raw_grp, raw_grp))

            # Strictly load verified pure static closed-mouth spans into `silent_by_spk`!
            # In v2.2+ assets (which include `silent_static_face_rgb`), NEVER fall back to mixed `silent_face_rgb`
            # when `silent_static_face_rgb` is empty (that would pull STATE_B_HARD_MOTION talking frames!).
            if "silent_static_face_rgb" in data:
                if len(data["silent_static_face_rgb"]) >= 4:
                    silent_by_spk.setdefault(grp, []).append(
                        np.asarray(data["silent_static_face_rgb"], dtype=np.uint8)
                    )
            elif "silent_face_rgb" in data and len(data["silent_face_rgb"]) >= 4:
                # Legacy schema fallback (no `silent_static_face_rgb` key): block if `frame_states` has HARD_MOTION/STILL
                ok_legacy = True
                if "frame_states" in data and len(data["frame_states"]) == len(data["silent_face_rgb"]):
                    st_a = np.asarray(data["frame_states"], dtype=np.int32)
                    if bool(np.any(np.isin(st_a, [4, 5]))):
                        ok_legacy = False
                if ok_legacy:
                    silent_by_spk.setdefault(grp, []).append(np.asarray(data["silent_face_rgb"], dtype=np.uint8))

            # Load mined same-speaker hard lip-motion negatives into `hard_motion_by_spk`
            if "silent_hard_motion_face_rgb" in data and len(data["silent_hard_motion_face_rgb"]) >= 4:
                hard_motion_by_spk.setdefault(grp, []).append(
                    np.asarray(data["silent_hard_motion_face_rgb"], dtype=np.uint8)
                )

            if is_neg:
                continue
            if "is_clean_target" in data and not bool(data["is_clean_target"].item()):
                continue
            wav_p = npz_p.with_name(cid + ".target.wav")
            if not wav_p.is_file():
                continue

            wav, sr_in = sf.read(str(wav_p), dtype="float32")
            if int(sr_in) != 16000:
                continue
            if wav.ndim > 1:
                wav = wav.mean(axis=1, dtype=np.float32)

            face = np.asarray(data["face_rgb"], dtype=np.uint8)
            if len(face) < int(min_frames) or len(wav) < len(face) * 640:
                continue

            sil_static = (
                np.asarray(data["silent_static_face_rgb"], dtype=np.uint8)
                if ("silent_static_face_rgb" in data and len(data["silent_static_face_rgb"]) >= 4)
                else None
            )
            sil_motion = (
                np.asarray(data["silent_hard_motion_face_rgb"], dtype=np.uint8)
                if ("silent_hard_motion_face_rgb" in data and len(data["silent_hard_motion_face_rgb"]) >= 4)
                else None
            )
            c50_val: float | None = None
            if "brouhaha_c50_db" in data:
                v = float(np.asarray(data["brouhaha_c50_db"]).reshape(-1)[0])
                if math.isfinite(v):
                    c50_val = v
            occ_t = (
                np.asarray(data["occlusion_type_25hz"], dtype=np.uint8)
                if "occlusion_type_25hz" in data
                else None
            )
            occ_s = (
                np.asarray(data["occlusion_severity_25hz"], dtype=np.float32)
                if "occlusion_severity_25hz" in data
                else None
            )
            f_proto = (
                np.asarray(data["face_prototype"], dtype=np.float32)
                if "face_prototype" in data
                else None
            )
            mar_c = (
                np.asarray(data["mar_curve"], dtype=np.float32)
                if ("mar_curve" in data and len(data["mar_curve"]) >= len(face))
                else None
            )
            f_states = (
                np.asarray(data["frame_states"], dtype=np.int32)
                if ("frame_states" in data and len(data["frame_states"]) >= len(face))
                else None
            )
            pool.append(
                CleanSpeechClipItem(
                    clip_id=cid,
                    speaker_group_id=grp,
                    face_rgb=face,
                    clean_audio_16k=np.ascontiguousarray(wav[: len(face) * 640], dtype=np.float32),
                    silent_face_rgb=sil_static,
                    brouhaha_c50_db=c50_val,
                    real_occlusion_type_25hz=occ_t,
                    real_occlusion_severity_25hz=occ_s,
                    silent_static_face_rgb=sil_static,
                    silent_hard_motion_face_rgb=sil_motion,
                    face_prototype=f_proto,
                    mar_curve=mar_c[: len(face)] if mar_c is not None else None,
                    frame_states=f_states[: len(face)] if f_states is not None else None,
                )
            )
    return pool, silent_by_spk, hard_motion_by_spk


def load_curated_asset_pool(
    assets_dir: str | Path,
    *,
    max_clips: int | None = None,
    min_frames: int = 25,
    dedup_manifest_path: str | Path | None = None,
) -> tuple[list[CleanSpeechClipItem], dict[str, list[np.ndarray]]]:
    """Official loader reading curated `.npz` + `.target.wav` + `.neg.npz` assets with full metadata."""
    pool, silent_by_spk, _ = load_curated_asset_bundle(
        assets_dir,
        max_clips=max_clips,
        min_frames=min_frames,
        dedup_manifest_path=dedup_manifest_path,
    )
    return pool, silent_by_spk


def _rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def _scale_to_target_snr_db(signal_ref: np.ndarray, interferer: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale `interferer` so `10 * log10(P_ref / P_scaled_interferer) == snr_db`."""
    r_ref = _rms(signal_ref)
    r_int = _rms(interferer)
    if r_ref < 1e-7 or r_int < 1e-7:
        return interferer.copy()
    desired_rms = r_ref / (10.0 ** (float(snr_db) / 20.0))
    return (interferer * (desired_rms / r_int)).astype(np.float32)


def _sample_pink_or_babble_noise(rng: np.random.Generator, n_samples: int, noise_pool: Sequence[np.ndarray]) -> np.ndarray:
    if noise_pool:
        base = noise_pool[int(rng.integers(0, len(noise_pool)))]
        if len(base) >= n_samples:
            st = int(rng.integers(0, len(base) - n_samples + 1))
            return base[st : st + n_samples].astype(np.float32, copy=True)
        reps = (n_samples + len(base) - 1) // max(1, len(base))
        return np.tile(base, reps)[:n_samples].astype(np.float32)

    white = rng.standard_normal(n_samples).astype(np.float32)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / 16000.0)
    shaping = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    shaped = np.fft.irfft(np.fft.rfft(white) * shaping, n=n_samples).astype(np.float32)
    t_ax = np.arange(n_samples, dtype=np.float32) / 16000.0
    mod = 0.65 + 0.35 * np.sin(2.0 * np.pi * float(rng.uniform(0.2, 1.5)) * t_ax)
    shaped *= mod
    shaped /= max(_rms(shaped), 1e-6)
    return shaped * 0.02


def _closed_mouth_scores(
    face_rgb: np.ndarray,
    mar_curve: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-frame lower-is-better closed-mouth score combining inner-lip MAR, oral contrast & stability."""
    T, H, W = face_rgb.shape[:3]
    if T <= 0:
        return np.zeros(0, dtype=np.float32)
    # Tight inner-mouth slit box strictly inside lips (excludes nostrils above & beard/chin below!)
    y0, y1 = int(0.71 * H), max(int(0.71 * H) + 2, int(0.84 * H))
    x0, x1 = int(0.38 * W), max(int(0.38 * W) + 2, int(0.62 * W))
    mouth_gray = face_rgb[:, y0:y1, x0:x1].astype(np.float32).mean(axis=-1)
    # Open dark oral cavity OR bright white teeth stripe sharply increase (p90 - p10) inside the lip slit
    contrast = (np.percentile(mouth_gray, 90, axis=(1, 2)) - np.percentile(mouth_gray, 10, axis=(1, 2))).astype(np.float32)
    c_span = float(np.max(contrast) - np.min(contrast))
    c_norm = (contrast - float(np.min(contrast))) / c_span if c_span > 1.5 else np.zeros(T, dtype=np.float32)

    # Frame-to-frame stability inside mouth slit (penalizes frames caught mid-articulation)
    motion = np.zeros(T, dtype=np.float32)
    if T > 1:
        fd = np.mean(np.abs(mouth_gray[1:] - mouth_gray[:-1]), axis=(1, 2))
        motion[0] = fd[0]
        motion[-1] = fd[-1]
        if T > 2:
            motion[1:-1] = 0.5 * (fd[:-1] + fd[1:])
    m_span = float(np.max(motion) - np.min(motion))
    m_norm = (motion - float(np.min(motion))) / m_span if m_span > 0.5 else np.zeros(T, dtype=np.float32)

    if mar_curve is not None and len(mar_curve) >= T:
        m = np.asarray(mar_curve[:T], dtype=np.float32)
        finite = np.isfinite(m) & (m >= 0.0)
        if np.any(finite):
            fill_v = float(np.max(m[finite])) + 1.0
            safe_m = np.where(finite, m, fill_v)
            mar_span = float(np.max(safe_m) - np.min(safe_m))
            mar_norm = (safe_m - float(np.min(safe_m))) / mar_span if mar_span > 1e-5 else np.zeros(T, dtype=np.float32)
            # When face frames are visually flat/uniform (c_span <= 1.5), relies purely on mar_curve;
            # on real faces, jointly minimizes inner-lip MAR + inner-mouth teeth/cavity contrast + lip velocity!
            if c_span <= 1.5:
                return safe_m.astype(np.float32)
            return (0.45 * mar_norm + 0.45 * c_norm + 0.10 * m_norm).astype(np.float32)
    return (0.85 * c_norm + 0.15 * m_norm).astype(np.float32)


def _pick_most_closed_mouth_frame(
    face_rgb: np.ndarray,
    mar_curve: np.ndarray | None = None,
) -> np.ndarray:
    """Pick the most tightly sealed, stationary closed-mouth frame using joint MAR + oral-slit contrast."""
    T = int(face_rgb.shape[0])
    if T <= 1:
        return face_rgb[0]
    scores = _closed_mouth_scores(face_rgb, mar_curve=mar_curve)
    return face_rgb[int(np.argmin(scores))]


def _snap_turn_end_to_energy_valley(
    audio_16k: np.ndarray,
    desired_frames: int,
    *,
    clip_total_frames: int,
    spf: int = 640,
    min_frames: int = 12,
) -> int:
    """When truncating a clip before its natural end, snap cut to the lowest-RMS speech valley in the last 0.48s."""
    seg_f = min(int(desired_frames), int(clip_total_frames))
    if seg_f >= int(clip_total_frames) or seg_f <= min_frames + 4:
        return seg_f
    search_lo = max(min_frames, seg_f - 12)
    if search_lo >= seg_f:
        return seg_f
    best_f = seg_f
    best_rms = float("inf")
    for f in range(search_lo, seg_f + 1):
        s0 = max(0, (f - 1) * spf)
        s1 = min(len(audio_16k), f * spf)
        if s1 > s0:
            r = _rms(audio_16k[s0:s1])
            if r < best_rms:
                best_rms = r
                best_f = f
    return best_f


def _iter_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.asarray(mask, dtype=bool).reshape(-1)
    runs: list[tuple[int, int]] = []
    T = len(m)
    i = 0
    while i < T:
        if m[i]:
            j = i + 1
            while j < T and m[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _blend_video_boundary(vid: np.ndarray, boundary_idx: int, half_win: int = 2) -> None:
    """Apply a gentle 3-frame (120ms) visual cross-blend across a speaking <-> quiet boundary to eliminate jump cuts."""
    T = len(vid)
    b = int(boundary_idx)
    if b <= half_win or b >= T - half_win:
        return
    left_ref = vid[b - 1].astype(np.float32)
    right_ref = vid[b].astype(np.float32)
    # Softly ease the last frame before & first frame after the transition
    vid[b - 1] = np.clip(0.75 * left_ref + 0.25 * right_ref, 0, 255).astype(np.uint8)
    vid[b] = np.clip(0.30 * left_ref + 0.70 * right_ref, 0, 255).astype(np.uint8)
    if b + 1 < T:
        vid[b + 1] = np.clip(0.12 * left_ref + 0.88 * vid[b + 1].astype(np.float32), 0, 255).astype(np.uint8)


def _smooth_active_envelope(target_pvad_25hz: np.ndarray, spf: int = 640, taper_samples: int = 160) -> np.ndarray:
    """Build sample-rate active target envelope with 10ms raised-cosine edge tapers (zero chop clicks)."""
    env = np.repeat((target_pvad_25hz > 0.5).astype(np.float32), spf)
    n = len(env)
    if taper_samples <= 1 or n < taper_samples * 2:
        return env
    t = np.linspace(0.0, math.pi / 2.0, taper_samples, dtype=np.float32)
    fade_in = np.sin(t) ** 2
    fade_out = fade_in[::-1]

    # Detect binary transitions
    active_f = target_pvad_25hz > 0.5
    T_f = len(active_f)
    for f in range(T_f):
        if active_f[f]:
            if f == 0 or not active_f[f - 1]:
                s0 = f * spf
                env[s0 : min(n, s0 + taper_samples)] *= fade_in[: min(taper_samples, n - s0)]
            if f == T_f - 1 or not active_f[f + 1]:
                s1 = (f + 1) * spf
                st = max(0, s1 - taper_samples)
                env[st:s1] *= fade_out[taper_samples - (s1 - st) :]
    return env


def _compute_reverb_tail_collar_25hz(
    target_pvad_25hz: np.ndarray,
    *,
    tail_frames: int,
) -> np.ndarray:
    """Mark `tail_frames` quiet frames immediately following active target turn offsets as natural reverb decay collar."""
    act = np.asarray(target_pvad_25hz, dtype=np.float32) > 0.5
    T_f = len(act)
    collar = np.zeros(T_f, dtype=bool)
    tf = max(0, int(tail_frames))
    if tf <= 0 or T_f <= 1:
        return collar
    for t in range(1, T_f):
        if act[t - 1] and (not act[t]):
            end_c = min(T_f, t + tf)
            for k in range(t, end_c):
                if act[k]:
                    break
                collar[k] = True
    return collar


class LongFormAVTSEDataset(Dataset):
    """Dynamic On-the-Fly `15s–60s` 4-State (`SS/SQ/QS/QQ`) Audio-Visual Mixing Dataset.

    Supports:
      - `set_epoch(epoch)` for non-repeating multi-epoch dynamic mixing (`mode="train_dynamic"`)
        and bit-reproducible evaluation (`mode="eval_deterministic"`).
      - Active 4-state (`SS/SQ/QS/QQ`) timeline control & full target-absent (`0%` active) episodes.
      - Unified natural-reverb target contract (`reverb_target_policy="preserve_full"`) with
        turn-offset `reverb_tail_collar_25hz` and interferer acoustic-consistency RIR gating.
      - Label-synchronized A/V jitter, piecewise freeze masks, and clean 3-pathway post-lock occlusion.
    """

    def __init__(
        self,
        clean_pool: Sequence[CleanSpeechClipItem],
        *,
        silent_face_pool: Sequence[np.ndarray] = (),
        silent_face_by_speaker: Mapping[str, Sequence[np.ndarray]] | None = None,
        silent_hard_motion_by_speaker: Mapping[str, Sequence[np.ndarray]] | None = None,
        noise_pool: Sequence[np.ndarray] = (),
        rir_bank: Any | None = None,
        noise_bank: Any | None = None,
        occluder_bank: Any | None = None,
        mix_cfg: Mapping[str, Any] | None = None,
        epoch_length: int = 2000,
        fixed_duration_s: float | None = None,
        seed: int = 2026,
        mode: str = "train_dynamic",
    ) -> None:
        if len(clean_pool) < 2:
            raise ValueError("LongFormAVTSEDataset requires >= 2 items in `clean_pool` (target + interferer)")
        if mode not in ("train_dynamic", "eval_deterministic"):
            raise ValueError(f"mode must be 'train_dynamic' or 'eval_deterministic', got {mode!r}")
        self.clean_pool = list(clean_pool)
        self.silent_face_pool = list(silent_face_pool)
        self.noise_pool = list(noise_pool)
        self.rir_bank = rir_bank
        self.noise_bank = noise_bank
        self.occluder_bank = occluder_bank
        self.cfg = dict(mix_cfg or {})
        self.epoch_length = int(epoch_length)
        self.fixed_duration_s = fixed_duration_s
        self.base_seed = int(seed)
        self.mode = mode
        self._epoch = 0

        self.by_speaker: dict[str, list[int]] = {}
        self.silent_by_speaker: dict[str, list[np.ndarray]] = {}
        self.silent_hard_motion_by_speaker: dict[str, list[np.ndarray]] = {}
        for idx, item in enumerate(self.clean_pool):
            self.by_speaker.setdefault(item.speaker_group_id, []).append(idx)
            if item.silent_static_face_rgb is not None and item.silent_static_face_rgb.shape[0] >= 4:
                self.silent_by_speaker.setdefault(item.speaker_group_id, []).append(item.silent_static_face_rgb)
            elif item.silent_face_rgb is not None and item.silent_face_rgb.shape[0] >= 4:
                self.silent_by_speaker.setdefault(item.speaker_group_id, []).append(item.silent_face_rgb)
            if item.silent_hard_motion_face_rgb is not None and item.silent_hard_motion_face_rgb.shape[0] >= 4:
                self.silent_hard_motion_by_speaker.setdefault(item.speaker_group_id, []).append(
                    item.silent_hard_motion_face_rgb
                )

        if silent_face_by_speaker is not None:
            for spk, clips in silent_face_by_speaker.items():
                for c in clips:
                    if c.shape[0] >= 4:
                        self.silent_by_speaker.setdefault(spk, []).append(c)
        if silent_hard_motion_by_speaker is not None:
            for spk, clips in silent_hard_motion_by_speaker.items():
                for c in clips:
                    if c.shape[0] >= 4:
                        self.silent_hard_motion_by_speaker.setdefault(spk, []).append(c)

        self.speaker_groups = sorted(self.by_speaker.keys())
        if len(self.speaker_groups) < 2:
            raise ValueError(
                f"LongFormAVTSEDataset requires >= 2 distinct speaker_group_ids to prevent "
                f"same-speaker interferer leakage; got {self.speaker_groups}"
            )
        # Deterministic speaker permutation for fair round-robin speaker coverage in eval_deterministic mode
        init_rng = np.random.default_rng(self.base_seed)
        self._eval_speaker_order = [
            self.speaker_groups[int(i)] for i in init_rng.permutation(len(self.speaker_groups))
        ]
        # Prefer multi-clip / richer-duration speakers in train_dynamic weighted sampling (sqrt-capped)
        spk_durs = np.array(
            [sum(int(self.clean_pool[ci].face_rgb.shape[0]) for ci in self.by_speaker[g]) for g in self.speaker_groups],
            dtype=np.float64,
        )
        w = np.sqrt(np.maximum(spk_durs, 1.0))
        self._speaker_sample_probs = w / float(np.sum(w))

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch salt for `train_dynamic` mode so every epoch samples fresh mixes."""
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self.epoch_length

    def _pick_best_closed_frame_for_speaker(
        self, tar_grp: str, anchor_item: CleanSpeechClipItem
    ) -> np.ndarray:
        """Select the most tightly sealed closed-mouth frame across all clips of `tar_grp`."""
        best_frame: np.ndarray | None = None
        best_score = float("inf")
        for idx in self.by_speaker.get(tar_grp, ()):
            it = self.clean_pool[idx]
            if it.face_rgb.shape[1:3] != anchor_item.face_rgb.shape[1:3]:
                continue
            sc = _closed_mouth_scores(it.face_rgb, mar_curve=it.mar_curve)
            if sc.size > 0:
                bi = int(np.argmin(sc))
                # Favor clips whose actual inner-mouth contrast & MAR are genuinely low
                y0, y1 = int(0.71 * it.face_rgb.shape[1]), int(0.84 * it.face_rgb.shape[1])
                x0, x1 = int(0.38 * it.face_rgb.shape[2]), int(0.62 * it.face_rgb.shape[2])
                patch = it.face_rgb[bi, y0:y1, x0:x1].astype(np.float32).mean(axis=-1)
                raw_con = float(np.percentile(patch, 90) - np.percentile(patch, 10)) / 255.0
                raw_mar = (
                    float(it.mar_curve[bi])
                    if (it.mar_curve is not None and bi < len(it.mar_curve) and math.isfinite(float(it.mar_curve[bi])))
                    else 0.05
                )
                joint = 0.50 * raw_mar + 0.50 * raw_con
                if joint < best_score:
                    best_score = joint
                    best_frame = it.face_rgb[bi]
        if best_frame is not None:
            return best_frame
        return _pick_most_closed_mouth_frame(anchor_item.face_rgb, anchor_item.mar_curve)

    def _build_silent_visual_span(
        self,
        tar_grp: str,
        anchor_item: CleanSpeechClipItem,
        n_frames: int,
        rng: np.random.Generator,
        *,
        inject_hard_lip_motion: bool,
    ) -> np.ndarray:
        """Construct `n_frames` of target-silent visual frames strictly preserving target face identity."""
        if inject_hard_lip_motion:
            # 1. Prefer authentic mined same-speaker STATE_B_HARD_MOTION clips (zero synthetic artifacts)
            real_hm = self.silent_hard_motion_by_speaker.get(tar_grp, ())
            if real_hm:
                cand = real_hm[int(rng.integers(0, len(real_hm)))]
                if cand.shape[1:3] == anchor_item.face_rgb.shape[1:3]:
                    return palindrome_loop_frames(cand, n_frames)
            # 2. Next prefer another utterance of the SAME speaker played FORWARD (natural kinematics, desynced)
            alt_indices = [i for i in self.by_speaker.get(tar_grp, ()) if self.clean_pool[i] is not anchor_item]
            if alt_indices:
                alt = self.clean_pool[int(rng.choice(alt_indices))]
                if alt.face_rgb.shape[0] >= 8 and alt.face_rgb.shape[1:3] == anchor_item.face_rgb.shape[1:3]:
                    return palindrome_loop_frames(alt.face_rgb, n_frames)
            # 3. Fallback: reversed same-speaker speaking clip
            if anchor_item.face_rgb.shape[0] >= 8:
                reversed_clip = anchor_item.face_rgb[::-1]
                return palindrome_loop_frames(reversed_clip, n_frames)

        same_spk_sil = self.silent_by_speaker.get(tar_grp, ())
        if same_spk_sil:
            cand = same_spk_sil[int(rng.integers(0, len(same_spk_sil)))]
            if cand.shape[1:3] == anchor_item.face_rgb.shape[1:3]:
                return palindrome_loop_frames(cand, n_frames)

        # Identity-preserving fallback: pick target speaker's own true lowest-MAR closed-mouth frame + micro-sway
        closed_frame = self._pick_best_closed_frame_for_speaker(tar_grp, anchor_item)
        return synthesize_natural_micro_motion_from_closed_frame(closed_frame, n_frames, rng=rng)

    @staticmethod
    def _plan_desired_interferer_mask(
        tar_act: np.ndarray,
        p_int_given_s: float,
        p_int_given_q: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Two-stage exact timeline planner: allocate contiguous interferer intervals tightly matching
        `target_ratio_ss / sq / qs / qq` without 0.84s forced dead holes or multi-track miss collapse!
        """
        T = int(len(tar_act))
        mask = np.zeros(T, dtype=bool)
        for is_tar_speech, p_target in ((True, float(p_int_given_s)), (False, float(p_int_given_q))):
            p_t = float(np.clip(p_target, 0.0, 1.0))
            if p_t <= 1e-4:
                continue
            runs = _iter_true_runs(tar_act if is_tar_speech else (~tar_act))
            if not runs:
                continue
            tot_frames_r = sum(b - a for a, b in runs)
            need = int(round(tot_frames_r * p_t))
            if need <= 0:
                continue
            if p_t >= 0.995:
                for a, b in runs:
                    mask[a:b] = True
                continue
            # Distribute `need` across the runs proportionally with randomized offset inside each run
            assigned = 0
            order = list(rng.permutation(len(runs)))
            for k_ord, r_idx in enumerate(order):
                a, b = runs[int(r_idx)]
                rlen = b - a
                rem_runs_len = sum(runs[int(order[m])][1] - runs[int(order[m])][0] for m in range(k_ord, len(order)))
                rem_need = max(0, need - assigned)
                if rem_need <= 0 or rem_runs_len <= 0:
                    break
                # Proportional allocation with +-15% natural conversational variance
                ideal = rem_need * (float(rlen) / float(rem_runs_len))
                if k_ord < len(order) - 1:
                    ideal *= float(rng.uniform(0.85, 1.15))
                alloc = int(np.clip(round(ideal), 0, min(rlen, rem_need)))
                if alloc < 8 and rem_need >= 8 and rlen >= 8:
                    alloc = min(rlen, rem_need, 8)
                if alloc <= 0:
                    continue
                if alloc >= rlen:
                    mask[a:b] = True
                    assigned += rlen
                else:
                    # Place naturally at start, middle, or end of the run (models turn-taking & barge-in!)
                    mode_p = int(rng.integers(0, 3))
                    if mode_p == 0:
                        st = a
                    elif mode_p == 1:
                        st = b - alloc
                    else:
                        st = int(rng.integers(a, b - alloc + 1))
                    mask[st : st + alloc] = True
                    assigned += alloc
        return mask

    def __getitem__(self, index: int) -> dict[str, Any]:
        ep_salt = self._epoch if self.mode == "train_dynamic" else 0
        seed_seq = np.random.SeedSequence([self.base_seed, ep_salt, int(index)])
        rng = np.random.default_rng(seed_seq)
        spf = 640
        fps = 25

        if self.fixed_duration_s is not None:
            ep_dur_s = float(self.fixed_duration_s)
        else:
            ep_dur_s = float(
                rng.uniform(
                    float(self.cfg.get("episode_min_s", 15.0)),
                    float(self.cfg.get("episode_max_s", 45.0)),
                )
            )
        total_frames = max(75, round(ep_dur_s * fps))
        total_samples = total_frames * spf

        # Read & normalize 4-state ratio targets
        r_ss = max(0.0, float(self.cfg.get("target_ratio_ss", 0.42)))
        r_sq = max(0.0, float(self.cfg.get("target_ratio_sq", 0.23)))
        r_qs = max(0.0, float(self.cfg.get("target_ratio_qs", 0.23)))
        r_qq = max(0.0, float(self.cfg.get("target_ratio_qq", 0.12)))
        r_tot = max(r_ss + r_sq + r_qs + r_qq, 1e-6)
        p_tar_duty = (r_ss + r_sq) / r_tot
        p_int_given_s = r_ss / max(r_ss + r_sq, 1e-6)
        p_int_given_q = r_qs / max(r_qs + r_qq, 1e-6)

        full_ta_prob = float(self.cfg.get("full_ta_episode_prob", 0.0))
        is_full_ta = bool(full_ta_prob > 0.0 and rng.random() < full_ta_prob)
        active_budget = 0 if is_full_ta else max(25, int(round(total_frames * p_tar_duty)))

        req_unocc = bool(self.cfg.get("require_unoccluded_target", False))
        prefer_no_rep = bool(self.cfg.get("prefer_non_repeating_targets", True))
        min_uniq_ratio = float(self.cfg.get("min_target_unique_ratio", 0.85))

        def _eligible_clips(g: str) -> list[int]:
            cis = self.by_speaker[g]
            if req_unocc:
                u = [
                    ci for ci in cis
                    if self.clean_pool[ci].real_occlusion_type_25hz is None
                    or int(np.sum(self.clean_pool[ci].real_occlusion_type_25hz > 0)) == 0
                ]
                return u
            return cis

        def _unique_frames_for(g: str) -> int:
            return sum(int(self.clean_pool[ci].face_rgb.shape[0]) for ci in _eligible_clips(g))

        # Select target speaker: prioritize multi-utterance / sufficient-unique-speech speakers so episodes
        # NEVER mechanically loop the same sentence! Single-clip short speakers still serve as interferers & A2 silence!
        base_order = list(self._eval_speaker_order if self.mode == "eval_deterministic" else self.speaker_groups)
        cand_groups = [g for g in base_order if len(_eligible_clips(g)) > 0] or list(base_order)
        if prefer_no_rep and (not is_full_ta):
            need_uniq_f = int(round(active_budget * min_uniq_ratio))
            rich_full = [g for g in cand_groups if _unique_frames_for(g) >= need_uniq_f]
            if rich_full:
                cand_groups = rich_full
            else:
                rich_multi = [g for g in cand_groups if len(_eligible_clips(g)) >= 2]
                if rich_multi:
                    cand_groups = rich_multi

        if self.mode == "eval_deterministic":
            tar_grp = cand_groups[int(index) % len(cand_groups)]
        else:
            cw = np.array([math.sqrt(max(1.0, float(_unique_frames_for(g)))) for g in cand_groups], dtype=np.float64)
            cw /= float(np.sum(cw))
            tar_grp = cand_groups[int(rng.choice(len(cand_groups), p=cw))]

        tar_indices = list(_eligible_clips(tar_grp)) or list(self.by_speaker[tar_grp])
        anchor_item = self.clean_pool[tar_indices[0]]
        H, W = anchor_item.face_rgb.shape[1:3]

        # Per-clip sequential consumption cursor + non-repeating shuffled deck:
        #   - Each utterance is consumed sequentially without ever rewinding to frame 0;
        #   - Only wraps around if ALL unique utterances of `tar_grp` are 100% exhausted!
        def _make_deck(indices: list[int]) -> list[int]:
            return [indices[int(k)] for k in rng.permutation(len(indices))]

        tar_deck = _make_deck(tar_indices)
        tar_clip_cursor: dict[int, int] = {ci: 0 for ci in tar_indices}
        tar_clip_used_count: dict[int, int] = {ci: 0 for ci in tar_indices}
        last_tar_ci = -1
        target_repeated_clips = 0

        def _next_tar_slice() -> tuple[int, CleanSpeechClipItem, int]:
            nonlocal tar_deck, last_tar_ci, target_repeated_clips
            # 1. Prefer an untouched or unexhausted clip (different from last turn when possible)
            avail = [
                ci for ci in tar_deck
                if (int(self.clean_pool[ci].face_rgb.shape[0]) - tar_clip_cursor[ci]) >= 12
            ]
            if not avail:
                # All unique speech of this speaker has been consumed -> wrap deck & count repeat
                target_repeated_clips += 1
                tar_deck = _make_deck(tar_indices)
                for ci in tar_indices:
                    tar_clip_cursor[ci] = 0
                avail = list(tar_deck)
            # Prefer a brand-new untouched utterance first, and avoid back-to-back same clip
            untouched = [ci for ci in avail if tar_clip_cursor[ci] == 0 and ci != last_tar_ci]
            if untouched:
                ci = untouched[0]
            else:
                non_repeat = [ci for ci in avail if ci != last_tar_ci]
                ci = non_repeat[0] if non_repeat else avail[0]
            pos = tar_clip_cursor[ci]
            last_tar_ci = ci
            return ci, self.clean_pool[ci], pos

        target_dry = np.zeros(total_samples, dtype=np.float32)
        target_video = np.zeros((total_frames, H, W, 3), dtype=np.uint8)
        target_pvad = np.zeros(total_frames, dtype=np.float32)
        occ_type_25hz = np.zeros(total_frames, dtype=np.int64)
        occ_src_25hz = np.zeros(total_frames, dtype=np.int64)
        occ_sev_25hz = np.zeros(total_frames, dtype=np.float32)
        hard_neg_lip_25hz = np.zeros(total_frames, dtype=bool)
        turn_c50s: list[float] = []
        used_tar_clips: list[str] = []
        hard_neg_prob = float(self.cfg.get("qs_hard_lip_motion_prob", 0.20))
        fade_ms = float(self.cfg.get("crossfade_ms", 20.0))

        if not is_full_ta:
            quiet_budget = max(0, total_frames - active_budget)
            active_used = 0
            quiet_used = 0
            cursor_f = 0
            is_speaking_turn = bool(rng.random() < p_tar_duty)

            while cursor_f < total_frames:
                rem_f = total_frames - cursor_f
                if is_speaking_turn and active_used < active_budget:
                    ci, item, clip_pos = _next_tar_slice()
                    if item.face_rgb.shape[1:3] != (H, W):
                        clip_vid = np.stack(
                            [cv2.resize(fr, (W, H), interpolation=cv2.INTER_LINEAR) for fr in item.face_rgb], axis=0
                        )
                    else:
                        clip_vid = item.face_rgb
                    rem_in_clip = int(clip_vid.shape[0]) - clip_pos
                    rem_act_b = max(12, active_budget - active_used)
                    raw_seg = min(rem_f, rem_in_clip, rem_act_b)
                    sub_audio = item.clean_audio_16k[clip_pos * spf : (clip_pos + rem_in_clip) * spf]
                    seg_f = _snap_turn_end_to_energy_valley(
                        sub_audio, raw_seg, clip_total_frames=rem_in_clip, spf=spf, min_frames=12
                    )
                    if seg_f < 8:
                        tar_clip_cursor[ci] = int(clip_vid.shape[0])
                        is_speaking_turn = False
                        continue
                    tar_clip_cursor[ci] = clip_pos + seg_f
                    tar_clip_used_count[ci] += 1
                    target_video[cursor_f : cursor_f + seg_f] = clip_vid[clip_pos : clip_pos + seg_f]
                    s_wav = apply_half_hann_fade(
                        sub_audio[: seg_f * spf], fade_ms=fade_ms, sr=16000
                    )
                    target_dry[cursor_f * spf : (cursor_f + seg_f) * spf] = s_wav
                    turn_pv = np.ones(seg_f, dtype=np.float32)
                    if item.frame_states is not None and len(item.frame_states) >= clip_pos + seg_f:
                        sub_st = np.asarray(item.frame_states[clip_pos : clip_pos + seg_f], dtype=np.int32)
                        for p0, p1 in _iter_true_runs(sub_st == 3):
                            if (p1 - p0) >= 8:
                                turn_pv[p0:p1] = 0.0
                    target_pvad[cursor_f : cursor_f + seg_f] = turn_pv
                    used_tar_clips.append(item.clip_id)
                    if item.brouhaha_c50_db is not None and math.isfinite(float(item.brouhaha_c50_db)):
                        turn_c50s.append(float(item.brouhaha_c50_db))
                    if item.real_occlusion_type_25hz is not None and len(item.real_occlusion_type_25hz) >= clip_pos + seg_f:
                        rt = np.asarray(item.real_occlusion_type_25hz[clip_pos : clip_pos + seg_f], dtype=np.int64)
                        occ_type_25hz[cursor_f : cursor_f + seg_f] = rt
                        occ_src_25hz[cursor_f : cursor_f + seg_f] = np.where(rt > 0, OCCLUSION_SOURCE_REAL, 0)
                        if (
                            item.real_occlusion_severity_25hz is not None
                            and len(item.real_occlusion_severity_25hz) >= clip_pos + seg_f
                        ):
                            occ_sev_25hz[cursor_f : cursor_f + seg_f] = item.real_occlusion_severity_25hz[
                                clip_pos : clip_pos + seg_f
                            ]
                    cursor_f += seg_f
                    active_used += seg_f
                    if quiet_used < quiet_budget:
                        is_speaking_turn = False
                    elif len(tar_indices) == 1 and rem_f > seg_f + 16:
                        is_speaking_turn = False
                    else:
                        is_speaking_turn = active_used < active_budget
                else:
                    rem_q_b = max(12, quiet_budget - quiet_used)
                    # Estimate remaining turns so quiet budget is spread evenly across the whole episode
                    avg_clip_f = max(25, int(np.mean([self.clean_pool[i].face_rgb.shape[0] for i in tar_indices])))
                    est_rem_turns = max(1, int(math.ceil(max(0, active_budget - active_used) / float(avg_clip_f))))
                    target_sil_here = max(20, int(round(rem_q_b / float(est_rem_turns + (1 if active_used >= active_budget else 0)))))
                    lo_sil = min(rem_f, max(16, int(0.65 * target_sil_here)))
                    hi_sil = min(rem_f, max(lo_sil, min(140, int(1.35 * target_sil_here))))
                    if active_used >= active_budget:
                        sil_f = rem_f
                    else:
                        sil_f = min(rem_f, int(rng.integers(lo_sil, hi_sil + 1)))
                    if sil_f <= 0:
                        break
                    cursor_f += sil_f
                    quiet_used += sil_f
                    is_speaking_turn = active_used < active_budget

        other_groups = [g for g in self.speaker_groups if g != tar_grp]
        probs_k = list(self.cfg.get("interferer_count_probs", [0.75, 0.20, 0.05]))
        k_choices = [0, 1, 2, 3] if len(probs_k) == 4 else ([1, 2, 3] if len(probs_k) == 3 else list(range(len(probs_k))))
        p_norm = np.asarray(probs_k, dtype=np.float64)
        p_norm = p_norm / max(float(np.sum(p_norm)), 1e-8)
        n_interf = int(rng.choice(k_choices, p=p_norm))
        n_interf = min(n_interf, len(other_groups))

        rir_cfg = self.cfg.get("rir", {})
        use_rir = bool(rir_cfg.get("enabled", True))
        reverb_policy = str(rir_cfg.get("reverb_target_policy", "preserve_full"))
        c50_guard = float(rir_cfg.get("natural_reverb_c50_guard_db", 15.0))
        allow_dry_rir = bool(rir_cfg.get("allow_dry", True))
        target_is_nat_reverb = bool(turn_c50s and float(np.median(turn_c50s)) < c50_guard)
        target_used_synth_rir = False
        est_rt60 = 0.0
        if use_rir:
            rt_rng = tuple(rir_cfg.get("rt60_range_s", [0.15, 0.70]))
            early_ms = float(rir_cfg.get("early_reflection_ms", 50.0))
            if target_is_nat_reverb:
                # Match interferer fallback RT60 to target's estimated natural room acoustics (zero room-contrast shortcut!)
                eq_rt = estimate_rt60_from_c50_db(float(np.median(turn_c50s)))
                est_rt60 = eq_rt
                rir_bundle = sample_shared_room_rirs(
                    rng,
                    n_interferers=max(1, n_interf),
                    rt60_range_s=(max(0.15, eq_rt - 0.06), min(0.85, eq_rt + 0.06)),
                    early_reflection_ms=early_ms,
                    sr=16000,
                )
                target_mix_comp = target_dry.copy()
                target_gt = target_dry.copy()
            else:
                if self.rir_bank is not None:
                    rir_bundle = self.rir_bank.sample_bundle(
                        rng,
                        n_interferers=max(1, n_interf),
                        rt60_range_s=(float(rt_rng[0]), float(rt_rng[1])),
                        early_reflection_ms=early_ms,
                        allow_dry=allow_dry_rir,
                    )
                else:
                    rir_bundle = sample_shared_room_rirs(
                        rng,
                        n_interferers=max(1, n_interf),
                        rt60_range_s=(float(rt_rng[0]), float(rt_rng[1])),
                        early_reflection_ms=early_ms,
                        sr=16000,
                    )
                if rir_bundle is None:
                    target_mix_comp = target_dry.copy()
                    target_gt = target_dry.copy()
                else:
                    est_rt60 = float(rir_bundle.rt60_s)
                    if reverb_policy == "preserve_full":
                        h_unit = rir_bundle.target_rir_full_unit
                        target_mix_comp = convolve_rir_same_length(target_dry, h_unit)
                        target_gt = target_mix_comp.copy()
                    else:
                        target_mix_comp = convolve_rir_same_length(target_dry, rir_bundle.target_rir_full)
                        target_gt = convolve_rir_same_length(target_dry, rir_bundle.target_rir_early)
                    target_used_synth_rir = True
        else:
            rir_bundle = None
            target_mix_comp = target_dry.copy()
            target_gt = target_dry.copy()

        # Apply smooth 10ms release envelope so QS/QQ intervals are strictly 0.0 with zero chop clicks!
        smooth_act_env = _smooth_active_envelope(target_pvad, spf=spf, taper_samples=160)
        target_gt = (target_gt * smooth_act_env).astype(np.float32)

        # Mark natural room ring-down collar dynamically matched to actual RT60 (up to 0.60s for strong reverb!)
        collar_sec_cfg = float(rir_cfg.get("reverb_tail_collar_sec", 0.24))
        if reverb_policy == "preserve_full" and (target_used_synth_rir or target_is_nat_reverb):
            dyn_collar_sec = min(0.60, max(collar_sec_cfg, 0.70 * est_rt60))
            tail_f = max(4, int(round(min(dyn_collar_sec, max(0.16, 0.70 * est_rt60)) * fps)))
            reverb_tail_collar_25hz = _compute_reverb_tail_collar_25hz(target_pvad, tail_frames=tail_f)
        else:
            reverb_tail_collar_25hz = np.zeros(total_frames, dtype=bool)

        tar_act = target_pvad > 0.5
        active_sample_mask = np.repeat(tar_act, spf)
        interf_sum = np.zeros(total_samples, dtype=np.float32)
        interf_active_25hz = np.zeros(total_frames, dtype=bool)
        sir_lo, sir_hi = [float(x) for x in self.cfg.get("sir_db_range", [-10.0, 15.0])]
        ref_active_wav = target_mix_comp[active_sample_mask]
        if ref_active_wav.size < 640 or _rms(ref_active_wav) < 1e-6:
            ref_active_wav = np.full(6400, 0.08, dtype=np.float32)

        if n_interf > 0:
            # Stage-2 exact interferer schedule tightly honoring target_ratio_{ss,sq,qs,qq}!
            desired_int_mask = self._plan_desired_interferer_mask(
                tar_act,
                p_int_given_s=p_int_given_s,
                p_int_given_q=p_int_given_q,
                rng=rng,
            )
            int_runs = _iter_true_runs(desired_int_mask)
            chosen_igroups = list(rng.choice(other_groups, size=n_interf, replace=False))
            # Partition/overlap scheduled runs across the `n_interf` interferer tracks
            per_track_runs: list[list[tuple[int, int]]] = [[] for _ in range(n_interf)]
            for r_idx, (r0, r1) in enumerate(int_runs):
                primary = r_idx % n_interf
                per_track_runs[primary].append((r0, r1))
                # For 2-3 interferer episodes, overlap a second (and optional third) speaker inside long runs!
                if n_interf >= 2 and (r1 - r0) >= 20:
                    sec = (primary + 1) % n_interf
                    ov_len = max(12, int(round((r1 - r0) * float(rng.uniform(0.55, 0.90)))))
                    ov_st = int(rng.integers(r0, max(r0 + 1, r1 - ov_len + 1)))
                    per_track_runs[sec].append((ov_st, min(r1, ov_st + ov_len)))
                    if n_interf >= 3 and rng.random() < 0.55:
                        ter = (primary + 2) % n_interf
                        ov_len3 = max(12, int(round((r1 - r0) * float(rng.uniform(0.45, 0.80)))))
                        ov_st3 = int(rng.integers(r0, max(r0 + 1, r1 - ov_len3 + 1)))
                        per_track_runs[ter].append((ov_st3, min(r1, ov_st3 + ov_len3)))

            for k_i, igrp in enumerate(chosen_igroups):
                i_track = np.zeros(total_samples, dtype=np.float32)
                i_act_f = np.zeros(total_frames, dtype=bool)
                i_c50s: list[float] = []
                i_indices = list(self.by_speaker[igrp])
                i_deck = _make_deck(i_indices)
                i_pos = 0

                for r0, r1 in sorted(per_track_runs[k_i]):
                    cur = r0
                    while cur < r1:
                        rem = r1 - cur
                        if rem < 6:
                            break
                        if i_pos >= len(i_deck):
                            i_deck = _make_deck(i_indices)
                            i_pos = 0
                        i_item = self.clean_pool[i_deck[i_pos]]
                        i_pos += 1
                        seg_f = min(rem, i_item.face_rgb.shape[0])
                        seg_f = _snap_turn_end_to_energy_valley(
                            i_item.clean_audio_16k, seg_f, clip_total_frames=i_item.face_rgb.shape[0], spf=spf, min_frames=6
                        )
                        if seg_f < 6:
                            break
                        iwav = apply_half_hann_fade(
                            i_item.clean_audio_16k[: seg_f * spf], fade_ms=fade_ms, sr=16000
                        )
                        i_track[cur * spf : (cur + seg_f) * spf] = iwav
                        i_act_f[cur : cur + seg_f] = True
                        interf_active_25hz[cur : cur + seg_f] = True
                        if i_item.brouhaha_c50_db is not None and math.isfinite(float(i_item.brouhaha_c50_db)):
                            i_c50s.append(float(i_item.brouhaha_c50_db))
                        # Minimal 2-4 frame natural breath between back-to-back interferer clips inside a scheduled run
                        cur += seg_f + (int(rng.integers(2, 5)) if (r1 - (cur + seg_f)) >= 12 else 0)

                interf_is_nat_reverb = bool(i_c50s and float(np.median(i_c50s)) < c50_guard)
                if rir_bundle is not None and (not interf_is_nat_reverb):
                    i_track = convolve_rir_same_length(i_track, rir_bundle.interferer_rirs[k_i])
                if np.any(i_act_f):
                    sir_db = float(rng.uniform(sir_lo, sir_hi))
                    # Measure interferer RMS strictly over true active frames (NOT diluted by RIR ring-down!)
                    i_act_s = np.repeat(i_act_f, spf)
                    active_i = i_track[i_act_s]
                    gain = (_rms(ref_active_wav) / (10.0 ** (sir_db / 20.0))) / max(_rms(active_i), 1e-6)
                    interf_sum += (i_track * gain).astype(np.float32)

        snr_lo, snr_hi = [float(x) for x in self.cfg.get("snr_db_range", [-5.0, 20.0])]
        snr_db = float(rng.uniform(snr_lo, snr_hi))
        noise_meta: dict[str, Any] = {"has_real_ambient": False, "num_bursts": 0, "has_bgm": False}
        if self.noise_bank is not None:
            raw_noise, noise_meta = self.noise_bank.sample_episode_noise(
                rng,
                total_samples,
                bgm_prob_override=self.cfg.get("bgm_prob"),
                burst_prob_override=self.cfg.get("burst_prob"),
            )
        else:
            raw_noise = _sample_pink_or_babble_noise(rng, total_samples, self.noise_pool)
        scaled_noise = _scale_to_target_snr_db(ref_active_wav, raw_noise, snr_db)

        mixture_audio = target_mix_comp + interf_sum + scaled_noise
        peak = float(np.max(np.abs(mixture_audio))) if mixture_audio.size > 0 else 0.0
        if peak > 0.98:
            headroom = 0.95 / peak
            mixture_audio *= headroom
            target_gt *= headroom

        regime_25hz = np.zeros(total_frames, dtype=np.int64)
        regime_25hz[tar_act & (~interf_active_25hz)] = REGIME_SQ
        regime_25hz[tar_act & interf_active_25hz] = REGIME_SS
        regime_25hz[(~tar_act) & interf_active_25hz] = REGIME_QS
        regime_25hz[(~tar_act) & (~interf_active_25hz)] = REGIME_QQ

        # Populate silent visual spans STRICTLY per contiguous QQ / QS sub-run!
        # Invariant: QQ runs ALWAYS get genuinely closed-mouth listening (hard_neg == False);
        # hard-negative lip motion fires STRICTLY on genuine REGIME_QS frames!
        for q0, q1 in _iter_true_runs(regime_25hz == REGIME_QQ):
            target_video[q0:q1] = self._build_silent_visual_span(
                tar_grp, anchor_item, q1 - q0, rng, inject_hard_lip_motion=False
            )
        for q0, q1 in _iter_true_runs(regime_25hz == REGIME_QS):
            sil_f = q1 - q0
            use_hard_lip = bool(sil_f >= 4 and hard_neg_prob > 0.0 and rng.random() < hard_neg_prob)
            target_video[q0:q1] = self._build_silent_visual_span(
                tar_grp, anchor_item, sil_f, rng, inject_hard_lip_motion=use_hard_lip
            )
            if use_hard_lip:
                hard_neg_lip_25hz[q0:q1] = True

        # Smooth 3-frame visual cross-blend across speaking <-> quiet boundaries (eliminates 10x jump cuts!)
        for f_b in range(1, total_frames):
            if bool(tar_act[f_b]) != bool(tar_act[f_b - 1]):
                _blend_video_boundary(target_video, f_b)

        vid_aug = target_video
        if rng.random() < float(self.cfg.get("av_jitter_prob", 0.20)):
            max_jf = max(1, int(self.cfg.get("av_jitter_max_frames", 2)))
            nz_choices = [k for k in range(-max_jf, max_jf + 1) if k != 0]
            jf = int(rng.choice(nz_choices))
            vid_aug = apply_global_av_micro_jitter(vid_aug, jf)
            # Synchronize real occlusion metadata; strictly clamp hard_neg onto genuine QS frames!
            occ_type_25hz = shift_1d_edge(occ_type_25hz, jf)
            occ_src_25hz = shift_1d_edge(occ_src_25hz, jf)
            occ_sev_25hz = shift_1d_edge(occ_sev_25hz, jf)
            hard_neg_lip_25hz = shift_1d_edge(hard_neg_lip_25hz, jf) & (regime_25hz == REGIME_QS)

        vis_act_idx = np.flatnonzero((target_pvad > 0.5) & (occ_type_25hz == 0))
        req_lock = min(int(rng.integers(25, 50)), max(8, len(vis_act_idx) // 3)) if len(vis_act_idx) >= 8 else 0
        t_lock = (int(vis_act_idx[req_lock - 1]) + 1) if req_lock > 0 else total_frames

        # Configurable streaming piecewise freeze (default 0.05 in train, 0.0 in clean benchmarks),
        # applied strictly AFTER visual lock-in AND explicitly labeled OCCLUSION_FREEZE (5)!
        freeze_prob = float(self.cfg.get("piecewise_freeze_prob", 0.05))
        if freeze_prob > 0.0 and t_lock + 12 < total_frames and rng.random() < freeze_prob:
            sub_vid, sub_frz = apply_piecewise_freeze_with_mask(vid_aug[t_lock:], rng)
            if np.any(sub_frz):
                vid_aug[t_lock:] = sub_vid
                frz_global = np.zeros(total_frames, dtype=bool)
                frz_global[t_lock:] = sub_frz
                occ_type_25hz[frz_global] = OCCLUSION_FREEZE
                occ_src_25hz[frz_global] = OCCLUSION_SOURCE_DROPOUT
                occ_sev_25hz[frz_global] = 1.0

        if "post_lock_occlusion_prob" in self.cfg:
            p_occ = float(self.cfg["post_lock_occlusion_prob"])
        elif (
            float(self.cfg.get("visual_occlusion_prob", 0.35)) == 0.0
            and float(self.cfg.get("full_visual_dropout_prob", 0.10)) == 0.0
        ):
            p_occ = 0.0
        else:
            p_occ = 0.65

        if len(vis_act_idx) >= 8 and t_lock + 16 < total_frames and rng.random() < p_occ:
            rem_post = total_frames - t_lock
            if bool(self.cfg.get("stratify_occlusion_horizons", False)):
                hb = int(index) % 3
            else:
                hb = int(rng.choice([0, 1, 2], p=[0.30, 0.35, 0.35]))
            if hb == 2 and rem_post >= 132:
                olen = int(rng.integers(130, min(220, rem_post) + 1))
            elif hb >= 1 and rem_post >= 52:
                olen = int(rng.integers(50, min(126, rem_post) + 1))
            else:
                olen = int(rng.integers(20, min(50, rem_post) + 1))

            # Select placement [ost, ost+olen] that GUARANTEES strong overlap with active target speech!
            max_ost = max(t_lock, total_frames - olen)
            act_after_lock = (target_pvad > 0.5).astype(np.int32)
            csum = np.concatenate([[0], np.cumsum(act_after_lock)])
            best_cands: list[tuple[int, int]] = []
            max_ov = -1
            for cand_st in range(t_lock, max_ost + 1):
                ov = int(csum[cand_st + olen] - csum[cand_st])
                if ov > max_ov:
                    max_ov = ov
                    best_cands = [(cand_st, ov)]
                elif ov >= max(1, int(0.85 * max_ov)):
                    best_cands.append((cand_st, ov))
            if best_cands and max_ov > 0:
                # Sample uniformly among top active-speech-overlapping placements
                top_starts = [s for s, ov in best_cands if ov >= max(1, int(0.85 * max_ov))]
                ost = int(rng.choice(top_starts))
            else:
                ost = int(rng.integers(t_lock, max_ost + 1))
            oed = min(total_frames, ost + olen)

            if rng.random() < 0.25:
                osrc = OCCLUSION_SOURCE_DROPOUT
                otype = int(rng.choice([OCCLUSION_BLACKOUT, OCCLUSION_FREEZE]))
                vid_aug, osev = apply_post_lock_occlusion_event(
                    vid_aug, rng, start_frame=ost, end_frame=oed, occlusion_type=otype, occlusion_source=osrc
                )
            else:
                osrc = OCCLUSION_SOURCE_SYNTHETIC
                otype = int(rng.choice([1, 2, 3]))
                if (
                    self.occluder_bank is not None
                    and len(self.occluder_bank) > 0
                    and otype in (1, 2)
                ):
                    vid_aug, osev = self.occluder_bank.apply_real_rgba_occlusion(
                        vid_aug, rng, start_frame=ost, end_frame=oed, occlusion_type=otype
                    )
                else:
                    vid_aug, osev = apply_post_lock_occlusion_event(
                        vid_aug, rng, start_frame=ost, end_frame=oed, occlusion_type=otype, occlusion_source=osrc
                    )
            upd = osev >= occ_sev_25hz[ost:oed]
            occ_type_25hz[ost:oed] = np.where(upd, otype, occ_type_25hz[ost:oed])
            occ_src_25hz[ost:oed] = np.where(upd, osrc, occ_src_25hz[ost:oed])
            occ_sev_25hz[ost:oed] = np.maximum(occ_sev_25hz[ost:oed], osev)

        deg_prob = float(self.cfg.get("video_degradation_prob", 0.0))
        if deg_prob > 0.0 and rng.random() < deg_prob:
            from avtse_curator.dataset.visual_degradation import apply_compound_video_degradation

            vid_aug = apply_compound_video_degradation(vid_aug, rng)
        occ_mask = occ_type_25hz > 0
        occ_elapsed = compute_occlusion_elapsed_sec_25hz(occ_type_25hz)

        video_tensor = torch.from_numpy(np.ascontiguousarray(vid_aug)).permute(0, 3, 1, 2).float() / 255.0

        return {
            "mixture_audio": torch.from_numpy(np.ascontiguousarray(mixture_audio, dtype=np.float32)),
            "target_audio": torch.from_numpy(np.ascontiguousarray(target_gt, dtype=np.float32)),
            "target_video": video_tensor,
            "target_pvad": torch.from_numpy(np.ascontiguousarray(target_pvad, dtype=np.float32)),
            "regime_25hz": torch.from_numpy(regime_25hz),
            "reverb_tail_collar_25hz": torch.from_numpy(reverb_tail_collar_25hz),
            "hard_neg_lip_motion_25hz": torch.from_numpy(hard_neg_lip_25hz),
            "visual_occluded_25hz": torch.from_numpy(occ_mask),
            "occlusion_type_25hz": torch.from_numpy(occ_type_25hz),
            "occlusion_source_25hz": torch.from_numpy(occ_src_25hz),
            "occlusion_severity_25hz": torch.from_numpy(occ_sev_25hz),
            "occlusion_elapsed_sec_25hz": torch.from_numpy(occ_elapsed),
            "target_used_synthetic_rir": torch.tensor(target_used_synth_rir, dtype=torch.bool),
            "est_rt60_s": torch.tensor(float(est_rt60), dtype=torch.float32),
            "has_bgm": torch.tensor(bool(noise_meta.get("has_bgm", False)), dtype=torch.bool),
            "n_interferers": torch.tensor(int(n_interf), dtype=torch.long),
            "target_unique_clips_used": torch.tensor(len(set(used_tar_clips)), dtype=torch.long),
            "target_repeated_clips": torch.tensor(int(target_repeated_clips), dtype=torch.long),
        }


def collate_avtse_batch(batch: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
    """Pad variable-length 15s–60s episodes cleanly with zero padding (silent regions == 0!)."""
    B = len(batch)
    max_frames = max(int(item["target_video"].shape[0]) for item in batch)
    max_samples = max_frames * 640
    _, C, H, W = batch[0]["target_video"].shape

    mix_b = torch.zeros((B, max_samples), dtype=torch.float32)
    tar_b = torch.zeros((B, max_samples), dtype=torch.float32)
    vid_b = torch.zeros((B, max_frames, C, H, W), dtype=torch.float32)
    pvad_b = torch.zeros((B, max_frames), dtype=torch.float32)
    reg_b = torch.zeros((B, max_frames), dtype=torch.long)
    collar_b = torch.zeros((B, max_frames), dtype=torch.bool)
    hard_neg_b = torch.zeros((B, max_frames), dtype=torch.bool)
    occ_b = torch.zeros((B, max_frames), dtype=torch.bool)
    otype_b = torch.zeros((B, max_frames), dtype=torch.long)
    osrc_b = torch.zeros((B, max_frames), dtype=torch.long)
    osev_b = torch.zeros((B, max_frames), dtype=torch.float32)
    oel_b = torch.zeros((B, max_frames), dtype=torch.float32)
    used_rir_b = torch.zeros(B, dtype=torch.bool)
    valid_f = torch.zeros(B, dtype=torch.long)

    for i, item in enumerate(batch):
        tf = int(item["target_video"].shape[0])
        ts = tf * 640
        mix_b[i, :ts] = item["mixture_audio"][:ts]
        tar_b[i, :ts] = item["target_audio"][:ts]
        vid_b[i, :tf] = item["target_video"]
        pvad_b[i, :tf] = item["target_pvad"]
        reg_b[i, :tf] = item["regime_25hz"]
        if "reverb_tail_collar_25hz" in item:
            collar_b[i, :tf] = item["reverb_tail_collar_25hz"]
        if "hard_neg_lip_motion_25hz" in item:
            hard_neg_b[i, :tf] = item["hard_neg_lip_motion_25hz"]
        occ_b[i, :tf] = item["visual_occluded_25hz"]
        if "occlusion_type_25hz" in item:
            otype_b[i, :tf] = item["occlusion_type_25hz"]
            osrc_b[i, :tf] = item["occlusion_source_25hz"]
            osev_b[i, :tf] = item["occlusion_severity_25hz"]
            oel_b[i, :tf] = item["occlusion_elapsed_sec_25hz"]
        if "target_used_synthetic_rir" in item:
            used_rir_b[i] = bool(item["target_used_synthetic_rir"].item())
        valid_f[i] = tf

    return {
        "mixture_audio": mix_b,
        "target_audio": tar_b,
        "target_video": vid_b,
        "target_lip_avhubert": extract_avhubert_lip_from_112(
            vid_b,
            zero_padded_frames=(torch.arange(max_frames).unsqueeze(0) < valid_f.unsqueeze(1)),
        ),
        "target_pvad": pvad_b,
        "regime_25hz": reg_b,
        "reverb_tail_collar_25hz": collar_b,
        "hard_neg_lip_motion_25hz": hard_neg_b,
        "visual_occluded_25hz": occ_b,
        "occlusion_type_25hz": otype_b,
        "occlusion_source_25hz": osrc_b,
        "occlusion_severity_25hz": osev_b,
        "occlusion_elapsed_sec_25hz": oel_b,
        "target_used_synthetic_rir": used_rir_b,
        "valid_frames_25hz": valid_f,
    }
