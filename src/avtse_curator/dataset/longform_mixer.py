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
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from avtse_curator.audio.dsp import apply_half_hann_fade
from avtse_curator.dataset.acoustic_scenes import (
    apply_air_absorption_shelf,
    generate_ou_gain_envelope,
    sample_acoustic_scene,
)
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
    clean_tier: str = "TIER_GOLD"
    brouhaha_snr_db: float | None = None
    session_id: str | None = None


def _infer_session_id(clip_id: str, group_id: str) -> str:
    parts = clip_id.split("__")
    if len(parts) >= 3 and parts[0] in ("candor", "roomreader"):
        return f"{parts[0]}:{parts[1]}"
    return group_id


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

    # Deterministic SHA-256 ordering prevents alphabetical starvation when `max_clips` is set!
    npz_files = sorted(root.rglob("*.npz"), key=lambda p: hashlib.sha256(p.name.encode("utf-8")).hexdigest())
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
            snr_val: float | None = None
            if "brouhaha_snr_db" in data:
                sv = float(np.asarray(data["brouhaha_snr_db"]).reshape(-1)[0])
                if math.isfinite(sv):
                    snr_val = sv
            tier_val = str(data["clean_tier"].item()) if "clean_tier" in data else "TIER_GOLD"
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
                    clean_tier=tier_val,
                    brouhaha_snr_db=snr_val,
                    session_id=_infer_session_id(cid, grp),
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
    """Zero-ghost DIS Optical-Flow bidirectional morph across speaking <-> quiet transitions.

    Computes dense optical flow between `vid[b-1]` and `vid[b]` in <0.5ms; warps both frames smoothly
    along the true facial motion trajectory so head transitions NEVER show double-nose/four-eyes ghosting!
    """
    T = len(vid)
    b = int(boundary_idx)
    if b <= half_win or b >= T - half_win:
        return
    im_l = vid[b - 1]
    im_r = vid[b]
    H, W = im_l.shape[:2]
    try:
        g_l = cv2.cvtColor(im_l, cv2.COLOR_RGB2GRAY)
        g_r = cv2.cvtColor(im_r, cv2.COLOR_RGB2GRAY)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        f_lr = dis.calc(g_l, g_r, None)
        f_rl = dis.calc(g_r, g_l, None)
        med_disp = float(np.median(np.hypot(f_lr[..., 0], f_lr[..., 1])))
        if med_disp > 11.0:
            # Large pose jump: avoid ugly double-face ghosting completely
            return
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

        def _morph(alpha: float) -> np.ndarray:
            mx_l = np.clip(xx - alpha * f_lr[..., 0], 0, W - 1).astype(np.float32)
            my_l = np.clip(yy - alpha * f_lr[..., 1], 0, H - 1).astype(np.float32)
            mx_r = np.clip(xx - (1.0 - alpha) * f_rl[..., 0], 0, W - 1).astype(np.float32)
            my_r = np.clip(yy - (1.0 - alpha) * f_rl[..., 1], 0, H - 1).astype(np.float32)
            w_l = cv2.remap(im_l, mx_l, my_l, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            w_r = cv2.remap(im_r, mx_r, my_r, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            return np.clip((1.0 - alpha) * w_l + alpha * w_r, 0, 255).astype(np.uint8)

        vid[b - 1] = _morph(0.28)
        vid[b] = _morph(0.72)
    except Exception:
        left_ref = im_l.astype(np.float32)
        right_ref = im_r.astype(np.float32)
        vid[b - 1] = np.clip(0.78 * left_ref + 0.22 * right_ref, 0, 255).astype(np.uint8)
        vid[b] = np.clip(0.25 * left_ref + 0.75 * right_ref, 0, 255).astype(np.uint8)


def _smooth_active_envelope(
    target_pvad_25hz: np.ndarray,
    spf: int = 640,
    taper_samples: int = 160,
    release_taper_samples: int = 560,
) -> np.ndarray:
    """Build sample-rate active target envelope with 10ms crisp onset + 35ms natural release taper.

    Strictly keeps all `target_pvad <= 0.5` intervals mathematically `0.0` while eliminating the harsh
    10ms guillotine cutoff at phrase endings.
    """
    env = np.repeat((target_pvad_25hz > 0.5).astype(np.float32), spf)
    n = len(env)
    att_s = max(1, int(taper_samples))
    rel_s = max(att_s, int(release_taper_samples))
    if n < att_s * 2:
        return env
    fade_in = np.sin(np.linspace(0.0, math.pi / 2.0, att_s, dtype=np.float32)) ** 2
    fade_out = np.cos(np.linspace(0.0, math.pi / 2.0, rel_s, dtype=np.float32)) ** 2

    active_f = target_pvad_25hz > 0.5
    T_f = len(active_f)
    for f in range(T_f):
        if active_f[f]:
            if f == 0 or not active_f[f - 1]:
                s0 = f * spf
                ln = min(att_s, n - s0)
                env[s0 : s0 + ln] *= fade_in[:ln]
            if f == T_f - 1 or not active_f[f + 1]:
                s1 = (f + 1) * spf
                ln = min(rel_s, s1)
                env[s1 - ln : s1] *= fade_out[rel_s - ln :]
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
        # Shared integer across DataLoader persistent_workers so `set_epoch()` propagates to every worker!
        self._epoch_shared = multiprocessing.Value("i", 0)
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
        """Advance epoch salt across main & persistent DataLoader workers so every epoch samples fresh mixes."""
        self._epoch = int(epoch)
        self._epoch_shared.value = int(epoch)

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
    def _plan_natural_conversational_interferer_runs(
        tar_act: np.ndarray,
        *,
        r_ss: float,
        r_sq: float,
        r_qs: float,
        r_qq: float,
        n_interf: int,
        rng: np.random.Generator,
    ) -> list[list[tuple[int, int]]]:
        """Generate natural uncoupled conversational + cocktail-party interferer timelines (zero boundary lock-step!).

        Track 0 acts as an interactive conversational partner (natural turn-taking gaps, cross-boundary
        barge-ins spanning `SS -> QS`, target barge-in tails, and brief backchannels), while tracks
        `1..K-1` follow independent heavy-tailed Semi-Markov renewal processes. Selects the best of 16
        fast candidate realizations (<0.5ms) matching `(r_ss, r_sq, r_qs, r_qq)` organically!
        """
        T = int(len(tar_act))
        k_int = max(1, int(n_interf))
        r_tot = max(r_ss + r_sq + r_qs + r_qq, 1e-6)
        tgt_vec = np.array([r_qq, r_sq, r_ss, r_qs], dtype=np.float64) / r_tot
        tar_runs = _iter_true_runs(tar_act)
        quiet_runs = _iter_true_runs(~tar_act)
        is_all_quiet = not bool(np.any(tar_act))
        p_int_q = r_qs / max(r_qs + r_qq, 1e-6)
        p_int_s = r_ss / max(r_ss + r_sq, 1e-6)

        best_err = float("inf")
        best_tracks: list[list[tuple[int, int]]] = [[] for _ in range(k_int)]

        def _merge_runs(runs: list[tuple[int, int]]) -> list[tuple[int, int]]:
            if not runs:
                return []
            sr = sorted((max(0, a), min(T, b)) for a, b in runs if b > a)
            out: list[tuple[int, int]] = []
            for a, b in sr:
                if out and a <= out[-1][1] + 6:
                    out[-1] = (out[-1][0], max(out[-1][1], b))
                else:
                    out.append((a, b))
            return out

        for _ in range(18):
            tracks: list[list[tuple[int, int]]] = [[] for _ in range(k_int)]
            occ_union = np.zeros(T, dtype=bool)

            # Track 0: Interactive interlocutor (or Semi-Markov if 100% quiet target!)
            if is_all_quiet:
                # Heavy-tailed independent talker naturally matching p_int_q
                mean_on = float(rng.uniform(55.0, 125.0))  # 2.2 - 5.0s natural utterances
                mean_off = max(12.0, mean_on * (1.0 - min(0.92, p_int_q)) / max(0.08, p_int_q))
                cur = int(rng.integers(0, max(1, int(0.6 * mean_off))))
                while cur < T - 12:
                    on_f = int(np.clip(round(rng.lognormal(math.log(mean_on), 0.40)), 25, min(180, T - cur)))
                    tracks[0].append((cur, cur + on_f))
                    off_f = int(np.clip(round(rng.lognormal(math.log(max(12.0, mean_off)), 0.45)), 12, 120))
                    cur += on_f + off_f
            else:
                # 1. Cross-boundary turn-taking & barge-ins around target quiet runs!
                for qa, qb in quiet_runs:
                    qlen = qb - qa
                    if qlen < 10:
                        continue
                    if rng.random() < float(np.clip(p_int_q * 1.15, 0.15, 0.96)):
                        # Natural conversational offset: either early barge-in (-1.3s..-0.2s BEFORE qa)
                        # or relaxed turn-taking gap (+0.12s..+0.65s AFTER qa) — NEVER locked at 0ms!
                        if qa > 15 and rng.random() < float(np.clip(0.35 + 0.45 * p_int_s, 0.25, 0.80)):
                            st = max(0, qa - int(rng.integers(8, min(40, qa + 1))))
                        else:
                            st = min(qb - 8, qa + int(rng.integers(3, min(18, max(4, qlen // 2)))))
                        # Natural utterance length (1.8s - 4.8s), freely spilling past qb into target's next turn!
                        dur_f = int(np.clip(round(rng.lognormal(math.log(max(45.0, qlen * 1.15)), 0.35)), 35, 135))
                        ed = min(T, st + dur_f)
                        # Ensure we don't accidentally lock exact end == qb
                        if abs(ed - qb) <= 2 and ed + 10 <= T:
                            ed = min(T, ed + int(rng.integers(6, 22)))
                        if ed - st >= 18:
                            tracks[0].append((st, ed))

                # 2. Natural mid-monologue interjections / overlaps during longer target speaking turns
                for ta, tb in tar_runs:
                    tlen = tb - ta
                    if tlen < 30:
                        continue
                    # Check if already overlapped by a cross-boundary barge-in
                    already = any(min(b, tb) - max(a, ta) >= 15 for a, b in tracks[0])
                    p_ov = p_int_s * (0.45 if already else 1.10)
                    if rng.random() < float(np.clip(p_ov, 0.05, 0.95)):
                        # Start genuinely inside the speaking turn (away from exact edge ta!)
                        st = int(rng.integers(ta + 5, max(ta + 6, tb - 16)))
                        # Either a short natural backchannel (0.7-1.5s) or a real overlapping remark (1.8-4.2s)
                        if rng.random() < 0.35:
                            dur_f = int(rng.integers(18, 40))
                        else:
                            dur_f = int(rng.integers(45, 110))
                        ed = min(T, st + dur_f)
                        if ed - st >= 16:
                            tracks[0].append((st, ed))

            tracks[0] = _merge_runs(tracks[0])

            # Additional interferer tracks (k >= 1): Independent Semi-Markov cocktail-party talkers!
            for k in range(1, k_int):
                p_k = float(np.clip(0.5 * (p_int_s + p_int_q) * (0.85 if k == 1 else 0.65), 0.18, 0.75))
                mean_on = float(rng.uniform(45.0, 105.0))
                mean_off = max(20.0, mean_on * (1.0 - p_k) / max(0.10, p_k))
                cur = int(rng.integers(0, max(1, int(mean_off))))
                while cur < T - 18:
                    on_f = int(np.clip(round(rng.lognormal(math.log(mean_on), 0.42)), 25, min(150, T - cur)))
                    tracks[k].append((cur, cur + on_f))
                    off_f = int(np.clip(round(rng.lognormal(math.log(mean_off), 0.45)), 18, 125))
                    cur += on_f + off_f
                tracks[k] = _merge_runs(tracks[k])

            for trk in tracks:
                for a, b in trk:
                    occ_union[a:b] = True

            # Evaluate macro 4-state distribution closeness (L1 error)
            obs = np.array(
                [
                    float(np.mean((~tar_act) & (~occ_union))),
                    float(np.mean(tar_act & (~occ_union))),
                    float(np.mean(tar_act & occ_union)),
                    float(np.mean((~tar_act) & occ_union)),
                ],
                dtype=np.float64,
            )
            err = float(np.sum(np.abs(obs - tgt_vec)))
            if err < best_err:
                best_err = err
                best_tracks = tracks
                if best_err <= 0.07:
                    break
        return best_tracks

    def __getitem__(self, index: int) -> dict[str, Any]:
        ep_salt = int(self._epoch_shared.value) if self.mode == "train_dynamic" else 0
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

        # Sample a physically coherent joint acoustic scene (all explicit mix_cfg keys cleanly override scene defaults!)
        use_scenes = bool(self.cfg.get("use_acoustic_scenes", True))
        scene = (
            sample_acoustic_scene(rng, allowed_scenes=self.cfg.get("allowed_scenes"))
            if use_scenes
            else None
        )

        # Read & normalize 4-state ratio targets
        r_ss = max(0.0, float(self.cfg.get("target_ratio_ss", 0.42)))
        r_sq = max(0.0, float(self.cfg.get("target_ratio_sq", 0.23)))
        r_qs = max(0.0, float(self.cfg.get("target_ratio_qs", 0.23)))
        r_qq = max(0.0, float(self.cfg.get("target_ratio_qq", 0.12)))
        r_tot = max(r_ss + r_sq + r_qs + r_qq, 1e-6)
        p_tar_duty = (r_ss + r_sq) / r_tot

        full_ta_prob = float(self.cfg.get("full_ta_episode_prob", 0.0))
        is_full_ta = bool(full_ta_prob > 0.0 and rng.random() < full_ta_prob)
        active_budget = 0 if is_full_ta else max(25, int(round(total_frames * p_tar_duty)))

        req_unocc = bool(self.cfg.get("require_unoccluded_target", False))
        prefer_no_rep = bool(self.cfg.get("prefer_non_repeating_targets", True))
        min_uniq_ratio = float(self.cfg.get("min_target_unique_ratio", 1.0))

        def _eligible_clips(g: str) -> list[int]:
            cis = self.by_speaker[g]
            if req_unocc:
                return [
                    ci for ci in cis
                    if self.clean_pool[ci].real_occlusion_type_25hz is None
                    or int(np.sum(self.clean_pool[ci].real_occlusion_type_25hz > 0)) == 0
                ]
            return cis

        def _unique_frames_for(g: str) -> int:
            return sum(int(self.clean_pool[ci].face_rgb.shape[0]) for ci in _eligible_clips(g))

        base_order = list(self._eval_speaker_order if self.mode == "eval_deterministic" else self.speaker_groups)
        cand_groups = [g for g in base_order if len(_eligible_clips(g)) > 0] or list(base_order)
        if prefer_no_rep and (not is_full_ta):
            # Strictly require >=100% unique speech for the target budget so the deck NEVER wraps mid-episode!
            need_uniq_f = int(round(active_budget * max(1.0, min_uniq_ratio)))
            rich_full = [g for g in cand_groups if _unique_frames_for(g) >= need_uniq_f]
            if rich_full:
                cand_groups = rich_full
            else:
                # No speaker can fully cover budget: keep only the richest speakers (top unique duration)
                ranked = sorted(cand_groups, key=lambda g: -_unique_frames_for(g))
                best_u = max(1, _unique_frames_for(ranked[0]))
                cand_groups = [g for g in ranked if _unique_frames_for(g) >= int(0.90 * best_u)] or ranked[:1]

        if self.mode == "eval_deterministic":
            tar_grp = cand_groups[int(index) % len(cand_groups)]
        else:
            cw = np.array([math.sqrt(max(1.0, float(_unique_frames_for(g)))) for g in cand_groups], dtype=np.float64)
            cw /= float(np.sum(cw))
            tar_grp = cand_groups[int(rng.choice(len(cand_groups), p=cw))]

        tar_indices = list(_eligible_clips(tar_grp)) or list(self.by_speaker[tar_grp])
        # Session-affinity grouping: lock onto the richest single recording session of `tar_grp` first
        # so microphone timbre, lighting, background & room C50 stay 100% cohesive across turns!
        by_sess: dict[str, list[int]] = {}
        for ci in tar_indices:
            sid = self.clean_pool[ci].session_id or tar_grp
            by_sess.setdefault(sid, []).append(ci)
        if len(by_sess) > 1:
            best_sid = max(by_sess.keys(), key=lambda s: sum(int(self.clean_pool[c].face_rgb.shape[0]) for c in by_sess[s]))
            # Only lock onto a single session when that session ALONE can fully cover the target budget;
            # otherwise keep all sessions so long episodes never wrap/repeat a short session!
            if sum(int(self.clean_pool[c].face_rgb.shape[0]) for c in by_sess[best_sid]) >= int(active_budget):
                tar_indices = list(by_sess[best_sid])

        anchor_item = self.clean_pool[tar_indices[0]]
        H, W = anchor_item.face_rgb.shape[1:3]

        def _make_deck(indices: list[int]) -> list[int]:
            return [indices[int(k)] for k in rng.permutation(len(indices))]

        tar_deck = _make_deck(tar_indices)
        tar_clip_cursor: dict[int, int] = {ci: 0 for ci in tar_indices}
        last_tar_ci = -1
        target_repeated_clips = 0

        def _next_tar_slice() -> tuple[int, CleanSpeechClipItem, int]:
            nonlocal tar_deck, last_tar_ci, target_repeated_clips
            avail = [
                ci for ci in tar_deck
                if (int(self.clean_pool[ci].face_rgb.shape[0]) - tar_clip_cursor[ci]) >= 12
            ]
            if not avail:
                target_repeated_clips += 1
                tar_deck = _make_deck(tar_indices)
                for ci in tar_indices:
                    tar_clip_cursor[ci] = 0
                avail = list(tar_deck)
            untouched = [ci for ci in avail if tar_clip_cursor[ci] == 0 and ci != last_tar_ci]
            if untouched:
                ci = untouched[0]
            else:
                non_repeat = [ci for ci in avail if ci != last_tar_ci]
                ci = non_repeat[0] if non_repeat else avail[0]
            pos = tar_clip_cursor[ci]
            last_tar_ci = ci
            return ci, self.clean_pool[ci], pos

        # Unified active-speech reference loudness for target speaker (eliminates 8 dB clip-to-clip jumps!)
        ep_ref_dbfs = float(np.clip(rng.normal(-22.0, 2.2), -27.0, -17.0))
        ep_ref_rms = 10.0 ** (ep_ref_dbfs / 20.0)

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
        fade_ms = float(self.cfg.get("crossfade_ms", 25.0))

        if not is_full_ta:
            quiet_budget = max(0, total_frames - active_budget)
            active_used = 0
            quiet_used = 0
            cursor_f = 0
            is_speaking_turn = bool(rng.random() < p_tar_duty)

            # Pre-generate heavy-tailed natural pause slots (mix of brief 0.5-1.2s pauses & long 2.0-4.8s listens!)
            n_est_pauses = max(2, int(round(total_frames / 115.0)))
            pause_weights = rng.gamma(shape=1.3, scale=1.0, size=n_est_pauses + 3)
            pause_weights /= float(np.sum(pause_weights))
            pause_slot_idx = 0

            while cursor_f < total_frames:
                prev_cursor = cursor_f
                rem_f = total_frames - cursor_f
                if is_speaking_turn and active_used < active_budget:
                    if rem_f < 12:
                        # Remaining tail < 0.48s: finish episode cleanly as quiet listening
                        cursor_f = total_frames
                        break
                    # Heavy-tailed 3-mode target floor-hold: short reply / medium / multi-clause chained statement!
                    chain_clauses = 2 if (len(tar_indices) >= 3 and (active_budget - active_used) >= 110 and rng.random() < 0.30) else 1
                    for cl_i in range(chain_clauses):
                        rem_f = total_frames - cursor_f
                        if rem_f < 12 or active_used >= active_budget:
                            break
                        ci, item, clip_pos = _next_tar_slice()
                        if item.face_rgb.shape[1:3] != (H, W):
                            clip_vid = np.stack(
                                [cv2.resize(fr, (W, H), interpolation=cv2.INTER_LINEAR) for fr in item.face_rgb], axis=0
                            )
                        else:
                            clip_vid = item.face_rgb
                        rem_in_clip = int(clip_vid.shape[0]) - clip_pos
                        # Elastic +15% allowance so complete utterances finish naturally instead of mid-word chop!
                        rem_act_b = max(12, int(round((active_budget - active_used) * 1.15)))
                        raw_seg = min(rem_f, rem_in_clip, rem_act_b)
                        sub_audio = item.clean_audio_16k[clip_pos * spf : (clip_pos + rem_in_clip) * spf]
                        seg_f = _snap_turn_end_to_energy_valley(
                            sub_audio, raw_seg, clip_total_frames=rem_in_clip, spf=spf, min_frames=12
                        )
                        if seg_f < 8:
                            tar_clip_cursor[ci] = int(clip_vid.shape[0])
                            break
                        tar_clip_cursor[ci] = clip_pos + seg_f
                        target_video[cursor_f : cursor_f + seg_f] = clip_vid[clip_pos : clip_pos + seg_f]

                        # Match turn loudness consistently to `ep_ref_rms` with +-1.2 dB natural inflection!
                        raw_turn_wav = sub_audio[: seg_f * spf].astype(np.float32, copy=True)
                        t_rms = _rms(raw_turn_wav)
                        if t_rms > 1e-5:
                            turn_gain = (ep_ref_rms * (10.0 ** (float(rng.uniform(-1.2, 1.2)) / 20.0))) / t_rms
                            raw_turn_wav *= float(np.clip(turn_gain, 0.25, 4.0))
                        s_wav = apply_half_hann_fade(raw_turn_wav, fade_ms=fade_ms, sr=16000)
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
                        # Natural brief breath (0.20-0.44s) between chained clauses of a long statement
                        if cl_i + 1 < chain_clauses and (total_frames - cursor_f) > 25 and quiet_used + 8 < quiet_budget:
                            br_f = min(total_frames - cursor_f, int(rng.integers(5, 11)))
                            cursor_f += br_f
                            quiet_used += br_f

                    if cursor_f == prev_cursor:
                        # Safety progress guard if remaining clip/frame budget couldn't place a turn
                        cursor_f = total_frames
                        break
                    if quiet_used < quiet_budget:
                        is_speaking_turn = False
                    elif len(tar_indices) == 1 and (total_frames - cursor_f) > 16:
                        is_speaking_turn = False
                    else:
                        is_speaking_turn = active_used < active_budget
                else:
                    rem_q_b = max(12, quiet_budget - quiet_used)
                    if active_used >= active_budget:
                        sil_f = rem_f
                    else:
                        # Heavy-tailed pause length (mix of 0.5-1.2s brief pauses & 2.0-4.8s listening spans!)
                        w_p = float(pause_weights[pause_slot_idx % len(pause_weights)])
                        pause_slot_idx += 1
                        prop_sil = int(round(quiet_budget * w_p * float(rng.uniform(0.75, 1.45))))
                        sil_f = int(np.clip(prop_sil, min(rem_f, 14), min(rem_f, max(18, min(145, rem_q_b)))))
                    if sil_f <= 0:
                        break
                    cursor_f += sil_f
                    quiet_used += sil_f
                    is_speaking_turn = active_used < active_budget

        other_groups = [g for g in self.speaker_groups if g != tar_grp]
        default_k_probs = list(scene.interferer_count_probs) if scene is not None else [0.10, 0.65, 0.20, 0.05]
        probs_k = list(self.cfg.get("interferer_count_probs", default_k_probs))
        k_choices = [0, 1, 2, 3] if len(probs_k) == 4 else ([1, 2, 3] if len(probs_k) == 3 else list(range(len(probs_k))))
        p_norm = np.asarray(probs_k, dtype=np.float64)
        p_norm = p_norm / max(float(np.sum(p_norm)), 1e-8)
        n_interf = min(int(rng.choice(k_choices, p=p_norm)), len(other_groups))

        rir_cfg = self.cfg.get("rir", {})
        use_rir = bool(rir_cfg.get("enabled", True))
        reverb_policy = str(rir_cfg.get("reverb_target_policy", "preserve_full"))
        c50_guard = float(rir_cfg.get("natural_reverb_c50_guard_db", 15.0))
        allow_dry_rir = bool(rir_cfg.get("allow_dry", scene.allow_dry_rir if scene is not None else True))
        rt_rng = tuple(rir_cfg.get("rt60_range_s", list(scene.rt60_range_s) if scene is not None else [0.15, 0.70]))
        tar_dist_rng = scene.target_dist_range_m if scene is not None else (0.45, 1.35)
        int_dist_rng = scene.interf_dist_range_m if scene is not None else (1.5, 4.5)

        target_is_nat_reverb = bool(turn_c50s and float(np.median(turn_c50s)) < c50_guard)
        target_used_synth_rir = False
        est_rt60 = 0.0
        if use_rir:
            early_ms = float(rir_cfg.get("early_reflection_ms", 50.0))
            if target_is_nat_reverb:
                eq_rt = estimate_rt60_from_c50_db(float(np.median(turn_c50s)))
                est_rt60 = eq_rt
                if self.rir_bank is not None:
                    rir_bundle = self.rir_bank.sample_bundle(
                        rng,
                        n_interferers=max(1, n_interf),
                        rt60_range_s=(max(0.15, eq_rt - 0.10), min(0.90, eq_rt + 0.10)),
                        early_reflection_ms=early_ms,
                        allow_dry=False,
                        target_dist_range_m=tar_dist_rng,
                        interf_dist_range_m=int_dist_rng,
                    )
                else:
                    rir_bundle = sample_shared_room_rirs(
                        rng,
                        n_interferers=max(1, n_interf),
                        rt60_range_s=(max(0.15, eq_rt - 0.08), min(0.85, eq_rt + 0.08)),
                        early_reflection_ms=early_ms,
                        sr=16000,
                        target_dist_range_m=tar_dist_rng,
                        interf_dist_range_m=int_dist_rng,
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
                        target_dist_range_m=tar_dist_rng,
                        interf_dist_range_m=int_dist_rng,
                    )
                else:
                    rir_bundle = sample_shared_room_rirs(
                        rng,
                        n_interferers=max(1, n_interf),
                        rt60_range_s=(float(rt_rng[0]), float(rt_rng[1])),
                        early_reflection_ms=early_ms,
                        sr=16000,
                        target_dist_range_m=tar_dist_rng,
                        interf_dist_range_m=int_dist_rng,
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

        # Crisp 10ms onset + smooth 35ms natural release taper strictly inside active frames (QS/QQ === 0.0!)
        smooth_act_env = _smooth_active_envelope(target_pvad, spf=spf, taper_samples=160, release_taper_samples=560)
        target_gt = (target_gt * smooth_act_env).astype(np.float32)

        # Accurate RT60-matched reverb tail collar (fixes previous min() override bug!)
        collar_sec_cfg = float(rir_cfg.get("reverb_tail_collar_sec", 0.24))
        if reverb_policy == "preserve_full" and (target_used_synth_rir or target_is_nat_reverb):
            dyn_collar_sec = float(np.clip(max(collar_sec_cfg, 0.72 * est_rt60), 0.16, 0.65))
            tail_f = max(4, int(round(dyn_collar_sec * fps)))
            reverb_tail_collar_25hz = _compute_reverb_tail_collar_25hz(target_pvad, tail_frames=tail_f)
        else:
            reverb_tail_collar_25hz = np.zeros(total_frames, dtype=bool)

        tar_act = target_pvad > 0.5
        active_sample_mask = np.repeat(tar_act, spf)
        interf_sum = np.zeros(total_samples, dtype=np.float32)
        interf_active_25hz = np.zeros(total_frames, dtype=bool)
        default_sir = list(scene.sir_db_range) if scene is not None else [-10.0, 15.0]
        sir_lo, sir_hi = [float(x) for x in self.cfg.get("sir_db_range", default_sir)]
        ref_active_wav = target_mix_comp[active_sample_mask]
        if ref_active_wav.size < 640 or _rms(ref_active_wav) < 1e-6:
            # Sample realistic speech RMS reference for A2 (instead of flat hardcoded 0.08!)
            ref_active_wav = np.full(6400, ep_ref_rms, dtype=np.float32)

        def _is_hq_clip(ci: int) -> bool:
            it = self.clean_pool[ci]
            if it.clean_tier == "TIER_GOLD":
                return True
            return it.brouhaha_snr_db is not None and float(it.brouhaha_snr_db) >= 15.0

        interf_repeats = 0
        if n_interf > 0:
            per_track_runs = self._plan_natural_conversational_interferer_runs(
                tar_act, r_ss=r_ss, r_sq=r_sq, r_qs=r_qs, r_qq=r_qq, n_interf=n_interf, rng=rng
            )
            # Prioritize HIGH-QUALITY (TIER_GOLD first, else SNR>=18dB) & multi-utterance speakers for interferers!
            # Eliminates low-DNSMOS TIER_SILVER noisy snippets and single-clip looping in the background!
            gold_other = [
                g for g in other_groups
                if any(self.clean_pool[ci].clean_tier == "TIER_GOLD" for ci in self.by_speaker[g])
            ]
            hq_other = gold_other if len(gold_other) >= n_interf else [
                g for g in other_groups if any(_is_hq_clip(ci) for ci in self.by_speaker[g])
            ]
            cand_i_groups = hq_other if len(hq_other) >= n_interf else other_groups
            # Weight linearly by unique speech duration so rich multi-sentence speakers dominate interferers too!
            iw = np.array(
                [max(25.0, float(sum(self.clean_pool[ci].face_rgb.shape[0] for ci in self.by_speaker[g]))) for g in cand_i_groups],
                dtype=np.float64,
            )
            iw /= float(np.sum(iw))
            chosen_igroups = [cand_i_groups[int(x)] for x in rng.choice(len(cand_i_groups), size=n_interf, replace=False, p=iw)]
            backup_groups = [g for g in cand_i_groups if g not in chosen_igroups]
            rng.shuffle(backup_groups)

            track_wavs: list[np.ndarray] = []
            track_masks: list[np.ndarray] = []
            hf_rng = scene.interf_hf_rolloff_db if scene is not None else (1.8, 4.5)

            for k_i, igrp in enumerate(chosen_igroups):
                i_track = np.zeros(total_samples, dtype=np.float32)
                i_act_f = np.zeros(total_frames, dtype=bool)
                i_c50s: list[float] = []

                cur_grp = igrp
                cur_indices = [ci for ci in self.by_speaker[cur_grp] if _is_hq_clip(ci)] or list(self.by_speaker[cur_grp])
                i_deck = _make_deck(cur_indices)
                i_cursor_map: dict[int, int] = {ci: 0 for ci in cur_indices}

                def _next_interf_slice() -> tuple[int, CleanSpeechClipItem, int]:
                    nonlocal cur_grp, cur_indices, i_deck, i_cursor_map, interf_repeats
                    avail = [ci for ci in i_deck if (int(self.clean_pool[ci].face_rgb.shape[0]) - i_cursor_map[ci]) >= 12]
                    if not avail:
                        # Rotate to another unused off-screen speaker instead of looping the same 1.5s clip 6 times!
                        if backup_groups:
                            cur_grp = backup_groups.pop(0)
                            cur_indices = [ci for ci in self.by_speaker[cur_grp] if _is_hq_clip(ci)] or list(self.by_speaker[cur_grp])
                            i_deck = _make_deck(cur_indices)
                            i_cursor_map = {ci: 0 for ci in cur_indices}
                            avail = list(i_deck)
                        else:
                            interf_repeats += 1
                            i_deck = _make_deck(cur_indices)
                            i_cursor_map = {ci: 0 for ci in cur_indices}
                            avail = list(i_deck)
                    ci = avail[0]
                    return ci, self.clean_pool[ci], i_cursor_map[ci]

                for r0, r1 in sorted(per_track_runs[k_i]):
                    cur = r0
                    while cur < r1 and cur < total_frames - 22:
                        rem = r1 - cur
                        # Strictly block <=0.88s telegraph micro-fragments (eliminates 0ms bounce-back chatter!)
                        if rem < 22:
                            break
                        ci, i_item, ipos = _next_interf_slice()
                        rem_clip = int(i_item.face_rgb.shape[0]) - ipos
                        # Elastic +25% tolerance so natural utterances finish smoothly instead of mid-word chop!
                        max_allow = min(total_frames - cur, int(round(rem * 1.25)) + 10)
                        raw_seg = min(max_allow, rem_clip)
                        sub_iaud = i_item.clean_audio_16k[ipos * spf : (ipos + rem_clip) * spf]
                        seg_f = _snap_turn_end_to_energy_valley(
                            sub_iaud, raw_seg, clip_total_frames=rem_clip, spf=spf, min_frames=20
                        )
                        if seg_f < 18:
                            i_cursor_map[ci] = int(i_item.face_rgb.shape[0])
                            break
                        i_cursor_map[ci] = ipos + seg_f

                        # Match interferer utterance loudness + smooth 35ms fade-in/out (zero abrupt cut!)
                        raw_iw = sub_iaud[: seg_f * spf].astype(np.float32, copy=True)
                        ir = _rms(raw_iw)
                        if ir > 1e-5:
                            raw_iw *= float(ep_ref_rms / ir)
                        iwav = apply_half_hann_fade(raw_iw, fade_ms=35.0, sr=16000)
                        i_track[cur * spf : (cur + seg_f) * spf] += iwav
                        i_act_f[cur : cur + seg_f] = True
                        interf_active_25hz[cur : cur + seg_f] = True
                        if i_item.brouhaha_c50_db is not None and math.isfinite(float(i_item.brouhaha_c50_db)):
                            i_c50s.append(float(i_item.brouhaha_c50_db))
                        # Natural conversational pause (0.50-1.40s = 12-35 frames) — ZERO 0ms/80ms loop hammering!
                        cur += seg_f + int(rng.integers(12, 36))

                if np.any(i_act_f):
                    # Off-axis / distance air-absorption HF shelf + natural slow speaking inflection (+-1.5 dB)
                    roll_db = float(rng.uniform(*hf_rng)) + 1.2 * k_i
                    i_track = apply_air_absorption_shelf(i_track, rolloff_db=roll_db, fc_hz=3100.0, sr=16000)
                    i_track *= generate_ou_gain_envelope(rng, total_samples, sr=16000, std_db=1.5, tau_sec=3.5)
                    interf_is_nat_reverb = bool(i_c50s and float(np.median(i_c50s)) < c50_guard)
                    if rir_bundle is not None and (not interf_is_nat_reverb) and k_i < len(rir_bundle.interferer_rirs):
                        i_track = convolve_rir_same_length(i_track, rir_bundle.interferer_rirs[k_i])
                    # Relative distance attenuation: farther talkers (k_i=1,2) sit 2.5-6 dB behind primary interferer
                    i_act_s = np.repeat(i_act_f, spf)
                    rel_atten = 10.0 ** (-(float(rng.uniform(2.5, 5.5)) * k_i) / 20.0) if k_i > 0 else 1.0
                    i_track = (i_track * (rel_atten / max(_rms(i_track[i_act_s]), 1e-6))).astype(np.float32)
                    track_wavs.append(i_track)
                    track_masks.append(i_act_f)

            if track_wavs:
                # Joint multi-interferer total SIR calibration (prevents 3 talkers piling into unintelligible mud!)
                raw_int_sum = np.sum(track_wavs, axis=0).astype(np.float32)
                union_act_s = np.repeat(np.any(track_masks, axis=0), spf)
                sir_db = float(rng.uniform(sir_lo, sir_hi))
                tot_gain = (_rms(ref_active_wav) / (10.0 ** (sir_db / 20.0))) / max(_rms(raw_int_sum[union_act_s]), 1e-6)
                interf_sum = (raw_int_sum * tot_gain).astype(np.float32)

        default_snr = list(scene.snr_db_range) if scene is not None else [2.0, 20.0]
        snr_lo, snr_hi = [float(x) for x in self.cfg.get("snr_db_range", default_snr)]
        snr_db = float(rng.uniform(snr_lo, snr_hi))
        noise_meta: dict[str, Any] = {"has_real_ambient": False, "ambient_category": "synthetic", "num_bursts": 0, "has_bgm": False}
        if self.noise_bank is not None and hasattr(self.noise_bank, "sample_spatial_noise_bus"):
            scaled_noise, noise_meta = self.noise_bank.sample_spatial_noise_bus(
                rng,
                total_samples,
                target_ref_rms=_rms(ref_active_wav),
                snr_db=snr_db,
                scene=scene,
                rir_bundle=rir_bundle,
                burst_prob_override=self.cfg.get("burst_prob"),
                bgm_prob_override=self.cfg.get("bgm_prob"),
                allow_vocal_bgm=bool(self.cfg.get("allow_vocal_bgm", False)),
            )
        elif self.noise_bank is not None:
            raw_noise, noise_meta = self.noise_bank.sample_episode_noise(
                rng, total_samples, bgm_prob_override=self.cfg.get("bgm_prob"), burst_prob_override=self.cfg.get("burst_prob")
            )
            scaled_noise = _scale_to_target_snr_db(ref_active_wav, raw_noise, snr_db)
        else:
            raw_noise = _sample_pink_or_babble_noise(rng, total_samples, self.noise_pool)
            scaled_noise = _scale_to_target_snr_db(ref_active_wav, raw_noise, snr_db)

        mixture_audio = target_mix_comp + interf_sum + scaled_noise
        peak = float(np.max(np.abs(mixture_audio))) if mixture_audio.size > 0 else 0.0
        if peak > 0.96:
            headroom = 0.94 / peak
            mixture_audio *= headroom
            target_gt *= headroom

        regime_25hz = np.zeros(total_frames, dtype=np.int64)
        regime_25hz[tar_act & (~interf_active_25hz)] = REGIME_SQ
        regime_25hz[tar_act & interf_active_25hz] = REGIME_SS
        regime_25hz[(~tar_act) & interf_active_25hz] = REGIME_QS
        regime_25hz[(~tar_act) & (~interf_active_25hz)] = REGIME_QQ

        # Render ONE continuous closed-mouth listening track across each contiguous `~tar_act` silent span!
        # Eliminates the `QQ <-> QS` visual jump-cut shortcut (face no longer flash-cuts when interferer starts!).
        for s0, s1 in _iter_true_runs(~tar_act):
            target_video[s0:s1] = self._build_silent_visual_span(
                tar_grp, anchor_item, s1 - s0, rng, inject_hard_lip_motion=False
            )
        # Overlay desynced hard-negative lip motion STRICTLY on genuine REGIME_QS sub-runs (0 frames in QQ!)
        for q0, q1 in _iter_true_runs(regime_25hz == REGIME_QS):
            sil_f = q1 - q0
            use_hard_lip = bool(sil_f >= 4 and hard_neg_prob > 0.0 and rng.random() < hard_neg_prob)
            if use_hard_lip:
                target_video[q0:q1] = self._build_silent_visual_span(
                    tar_grp, anchor_item, sil_f, rng, inject_hard_lip_motion=True
                )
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
                    donor_fr = None
                    if other_groups:
                        d_grp = other_groups[int(rng.integers(0, len(other_groups)))]
                        d_item = self.clean_pool[self.by_speaker[d_grp][0]]
                        if d_item.face_rgb.shape[0] > 0 and d_item.face_rgb.shape[1:3] == (H, W):
                            donor_fr = d_item.face_rgb[int(rng.integers(0, d_item.face_rgb.shape[0]))]
                    vid_aug, osev = apply_post_lock_occlusion_event(
                        vid_aug,
                        rng,
                        start_frame=ost,
                        end_frame=oed,
                        occlusion_type=otype,
                        occlusion_source=osrc,
                        donor_texture_frame=donor_fr,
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
            "interf_repeated_clips": torch.tensor(int(interf_repeats), dtype=torch.long),
            "scene_id": scene.scene_id if scene is not None else "custom",
            "ambient_category": str(noise_meta.get("ambient_category", "synthetic")),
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
