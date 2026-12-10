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
import math
from pathlib import Path
from typing import Any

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


def load_curated_asset_pool(
    assets_dir: str | Path,
    *,
    max_clips: int | None = None,
    min_frames: int = 25,
) -> tuple[list[CleanSpeechClipItem], dict[str, list[np.ndarray]]]:
    """Official loader reading curated `.npz` + `.target.wav` + `.neg.npz` assets with full metadata.

    Always closes file descriptors cleanly, enforces `is_clean_target == True` on positive assets,
    and preserves `brouhaha_c50_db`, real occlusion arrays, and contiguous State-B silent faces so
    anti-double-reverb RIR guarding and real occlusion metadata are never silently bypassed!
    """
    root = Path(assets_dir)
    pool: list[CleanSpeechClipItem] = []
    silent_by_spk: dict[str, list[np.ndarray]] = {}
    if not root.is_dir():
        return pool, silent_by_spk

    npz_files = sorted(root.rglob("*.npz"))
    for npz_p in npz_files:
        if max_clips is not None and len(pool) >= int(max_clips):
            break
        if npz_p.name.endswith(".borderline.npz"):
            continue
        with np.load(str(npz_p)) as data:
            grp = (
                str(data["group_id"].item())
                if "group_id" in data
                else (npz_p.stem.split("__")[1] if "__" in npz_p.stem else npz_p.stem)
            )
            # Prefer pure static closed-mouth spans for the silent listening pool (avoid polluting with hard-motion!)
            if "silent_static_face_rgb" in data and len(data["silent_static_face_rgb"]) >= 4:
                silent_by_spk.setdefault(grp, []).append(np.asarray(data["silent_static_face_rgb"], dtype=np.uint8))
            elif "silent_face_rgb" in data and len(data["silent_face_rgb"]) >= 4:
                # Only fall back to silent_face_rgb if it isn't exclusively hard-motion frames
                hm_len = len(data["silent_hard_motion_face_rgb"]) if "silent_hard_motion_face_rgb" in data else 0
                if hm_len == 0 or len(data["silent_face_rgb"]) > hm_len:
                    silent_by_spk.setdefault(grp, []).append(np.asarray(data["silent_face_rgb"], dtype=np.uint8))

            if npz_p.name.endswith(".neg.npz"):
                continue
            if "is_clean_target" in data and not bool(data["is_clean_target"].item()):
                continue
            wav_p = npz_p.with_name(npz_p.stem + ".target.wav")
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

            sil_f = (
                np.asarray(data["silent_face_rgb"], dtype=np.uint8)
                if ("silent_face_rgb" in data and len(data["silent_face_rgb"]) >= 4)
                else None
            )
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
            pool.append(
                CleanSpeechClipItem(
                    clip_id=npz_p.stem,
                    speaker_group_id=grp,
                    face_rgb=face,
                    clean_audio_16k=np.ascontiguousarray(wav[: len(face) * 640], dtype=np.float32),
                    silent_face_rgb=sil_f,
                    brouhaha_c50_db=c50_val,
                    real_occlusion_type_25hz=occ_t,
                    real_occlusion_severity_25hz=occ_s,
                    silent_static_face_rgb=sil_static,
                    silent_hard_motion_face_rgb=sil_motion,
                    face_prototype=f_proto,
                    mar_curve=mar_c[: len(face)] if mar_c is not None else None,
                )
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


def _pick_most_closed_mouth_frame(
    face_rgb: np.ndarray,
    mar_curve: np.ndarray | None = None,
) -> np.ndarray:
    """Pick the truly closed-mouth frame using exact `2d106det` `mar_curve` when available (else mouth contrast)."""
    T, H, W = face_rgb.shape[:3]
    if T <= 1:
        return face_rgb[0]
    if mar_curve is not None and len(mar_curve) >= T:
        m = np.asarray(mar_curve[:T], dtype=np.float32)
        finite = np.isfinite(m) & (m >= 0.0)
        if np.any(finite):
            safe_m = np.where(finite, m, np.inf)
            return face_rgb[int(np.argmin(safe_m))]
    y0, y1 = int(0.66 * H), int(0.86 * H)
    x0, x1 = int(0.36 * W), int(0.64 * W)
    mouth_box = face_rgb[:, y0:y1, x0:x1].astype(np.float32).mean(axis=-1)
    # Open oral cavity creates a dark shadow region -> high (p85 - p15) contrast; closed lips minimize it
    contrast = np.percentile(mouth_box, 85, axis=(1, 2)) - np.percentile(mouth_box, 15, axis=(1, 2))
    best_idx = int(np.argmin(contrast))
    return face_rgb[best_idx]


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

        self.speaker_groups = sorted(self.by_speaker.keys())
        if len(self.speaker_groups) < 2:
            raise ValueError(
                f"LongFormAVTSEDataset requires >= 2 distinct speaker_group_ids to prevent "
                f"same-speaker interferer leakage; got {self.speaker_groups}"
            )

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch salt for `train_dynamic` mode so every epoch samples fresh mixes."""
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self.epoch_length

    def _pick_best_closed_frame_for_speaker(
        self, tar_grp: str, anchor_item: CleanSpeechClipItem
    ) -> np.ndarray:
        """Select the strictly lowest-MAR (most closed-mouth) frame across all clips of `tar_grp`."""
        best_frame: np.ndarray | None = None
        best_mar = float("inf")
        for idx in self.by_speaker.get(tar_grp, ()):
            it = self.clean_pool[idx]
            if it.face_rgb.shape[1:3] != anchor_item.face_rgb.shape[1:3]:
                continue
            if it.mar_curve is not None and len(it.mar_curve) >= len(it.face_rgb):
                m = np.asarray(it.mar_curve[: len(it.face_rgb)], dtype=np.float32)
                finite = np.isfinite(m) & (m >= 0.0)
                if np.any(finite):
                    safe_m = np.where(finite, m, np.inf)
                    bi = int(np.argmin(safe_m))
                    if float(safe_m[bi]) < best_mar:
                        best_mar = float(safe_m[bi])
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

        tar_grp = self.speaker_groups[int(rng.integers(0, len(self.speaker_groups)))]
        tar_indices = self.by_speaker[tar_grp]
        anchor_item = self.clean_pool[tar_indices[0]]
        H, W = anchor_item.face_rgb.shape[1:3]

        target_dry = np.zeros(total_samples, dtype=np.float32)
        target_video = np.zeros((total_frames, H, W, 3), dtype=np.uint8)
        target_pvad = np.zeros(total_frames, dtype=np.float32)
        occ_type_25hz = np.zeros(total_frames, dtype=np.int64)
        occ_src_25hz = np.zeros(total_frames, dtype=np.int64)
        occ_sev_25hz = np.zeros(total_frames, dtype=np.float32)
        hard_neg_lip_25hz = np.zeros(total_frames, dtype=bool)
        quiet_spans: list[tuple[int, int]] = []
        turn_c50s: list[float] = []
        hard_neg_prob = float(self.cfg.get("qs_hard_lip_motion_prob", 0.20))
        fade_ms = float(self.cfg.get("crossfade_ms", 20.0))

        full_ta_prob = float(self.cfg.get("full_ta_episode_prob", 0.0))
        is_full_ta = bool(full_ta_prob > 0.0 and rng.random() < full_ta_prob)

        if is_full_ta:
            # 100% Target-Absent episode: entire video is target silent/listening (GT == 0)
            cursor_f = 0
            while cursor_f < total_frames:
                rem_f = total_frames - cursor_f
                sil_f = min(rem_f, int(rng.integers(50, 175)))
                quiet_spans.append((cursor_f, cursor_f + sil_f))
                cursor_f += sil_f
        else:
            active_budget = max(25, int(round(total_frames * p_tar_duty)))
            quiet_budget = max(20, total_frames - active_budget)
            active_used = 0
            quiet_used = 0
            cursor_f = 0
            is_speaking_turn = bool(rng.random() < p_tar_duty)

            while cursor_f < total_frames:
                rem_f = total_frames - cursor_f
                if is_speaking_turn:
                    item = self.clean_pool[int(rng.choice(tar_indices))]
                    rem_act_b = max(25, active_budget - active_used + 20)
                    seg_f = min(rem_f, item.face_rgb.shape[0], rem_act_b)
                    if seg_f < 8:
                        is_speaking_turn = False
                        continue
                    target_video[cursor_f : cursor_f + seg_f] = item.face_rgb[:seg_f]
                    s_wav = apply_half_hann_fade(
                        item.clean_audio_16k[: seg_f * spf], fade_ms=fade_ms, sr=16000
                    )
                    target_dry[cursor_f * spf : (cursor_f + seg_f) * spf] = s_wav
                    target_pvad[cursor_f : cursor_f + seg_f] = 1.0
                    if item.brouhaha_c50_db is not None and math.isfinite(float(item.brouhaha_c50_db)):
                        turn_c50s.append(float(item.brouhaha_c50_db))
                    if item.real_occlusion_type_25hz is not None and len(item.real_occlusion_type_25hz) >= seg_f:
                        rt = np.asarray(item.real_occlusion_type_25hz[:seg_f], dtype=np.int64)
                        occ_type_25hz[cursor_f : cursor_f + seg_f] = rt
                        occ_src_25hz[cursor_f : cursor_f + seg_f] = np.where(rt > 0, OCCLUSION_SOURCE_REAL, 0)
                        if (
                            item.real_occlusion_severity_25hz is not None
                            and len(item.real_occlusion_severity_25hz) >= seg_f
                        ):
                            occ_sev_25hz[cursor_f : cursor_f + seg_f] = item.real_occlusion_severity_25hz[:seg_f]
                    cursor_f += seg_f
                    active_used += seg_f
                    # Switch to silence if quiet budget still remains
                    is_speaking_turn = (quiet_used >= quiet_budget) and (active_used < active_budget)
                else:
                    rem_q_b = max(25, quiet_budget - quiet_used)
                    hi_sil = min(rem_f, max(35, min(160, rem_q_b)))
                    lo_sil = min(hi_sil, 25)
                    sil_f = min(rem_f, int(rng.integers(lo_sil, hi_sil + 1)))
                    if sil_f <= 0:
                        break
                    quiet_spans.append((cursor_f, cursor_f + sil_f))
                    cursor_f += sil_f
                    quiet_used += sil_f
                    is_speaking_turn = (active_used < active_budget) or (quiet_used >= quiet_budget)

        other_groups = [g for g in self.speaker_groups if g != tar_grp]
        probs_k = list(self.cfg.get("interferer_count_probs", [0.75, 0.20, 0.05]))
        k_choices = [0, 1, 2, 3] if len(probs_k) == 4 else ([1, 2, 3] if len(probs_k) == 3 else list(range(len(probs_k))))
        p_norm = np.asarray(probs_k, dtype=np.float64)
        p_norm = p_norm / max(float(np.sum(p_norm)), 1e-8)
        n_interf = int(rng.choice(k_choices, p=p_norm))
        n_interf = min(n_interf, len(other_groups))
        if is_full_ta and n_interf == 0 and len(other_groups) > 0 and rng.random() < 0.70:
            n_interf = 1

        rir_cfg = self.cfg.get("rir", {})
        use_rir = bool(rir_cfg.get("enabled", True))
        reverb_policy = str(rir_cfg.get("reverb_target_policy", "preserve_full"))
        c50_guard = float(rir_cfg.get("natural_reverb_c50_guard_db", 15.0))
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
                    # Near-field dry branch from HybridRIRBank
                    target_mix_comp = target_dry.copy()
                    target_gt = target_dry.copy()
                else:
                    est_rt60 = rir_bundle.rt60_s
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

        # Mark natural room ring-down collar right after active speech stops (for loss/metrics awareness)
        collar_sec_cfg = float(rir_cfg.get("reverb_tail_collar_sec", 0.24))
        if reverb_policy == "preserve_full" and (target_used_synth_rir or target_is_nat_reverb):
            tail_f = min(int(round(collar_sec_cfg * fps)), max(4, int(round(0.5 * est_rt60 * fps))))
            reverb_tail_collar_25hz = _compute_reverb_tail_collar_25hz(target_pvad, tail_frames=tail_f)
        else:
            reverb_tail_collar_25hz = np.zeros(total_frames, dtype=bool)

        active_sample_mask = np.repeat(target_pvad > 0.5, spf)
        interf_sum = np.zeros(total_samples, dtype=np.float32)
        interf_active_25hz = np.zeros(total_frames, dtype=bool)
        sir_lo, sir_hi = [float(x) for x in self.cfg.get("sir_db_range", [-10.0, 15.0])]
        ref_active_wav = target_mix_comp[active_sample_mask]
        if ref_active_wav.size < 640 or _rms(ref_active_wav) < 1e-6:
            ref_active_wav = np.full(6400, 0.05, dtype=np.float32)

        if n_interf > 0:
            chosen_igroups = list(rng.choice(other_groups, size=n_interf, replace=False))
            for k_i, igrp in enumerate(chosen_igroups):
                i_track = np.zeros(total_samples, dtype=np.float32)
                i_c50s: list[float] = []
                icursor = int(rng.integers(0, 15))
                while icursor < total_frames:
                    i_item = self.clean_pool[int(rng.choice(self.by_speaker[igrp]))]
                    seg_f = min(total_frames - icursor, i_item.face_rgb.shape[0])
                    if seg_f >= 8:
                        tar_frac = float(np.mean(target_pvad[icursor : icursor + seg_f] > 0.5))
                        p_union = tar_frac * p_int_given_s + (1.0 - tar_frac) * p_int_given_q
                        p_union = float(np.clip(p_union, 0.0, 0.98))
                        p_single = 1.0 - ((1.0 - p_union) ** (1.0 / float(max(1, n_interf))))
                        if rng.random() < p_single:
                            iwav = apply_half_hann_fade(
                                i_item.clean_audio_16k[: seg_f * spf], fade_ms=fade_ms, sr=16000
                            )
                            i_track[icursor * spf : (icursor + seg_f) * spf] = iwav
                            interf_active_25hz[icursor : icursor + seg_f] = True
                            if i_item.brouhaha_c50_db is not None and math.isfinite(float(i_item.brouhaha_c50_db)):
                                i_c50s.append(float(i_item.brouhaha_c50_db))
                    icursor += max(8, seg_f) + int(rng.integers(8, 35))

                # Skip synthetic RIR on interferer too if interferer is already naturally reverberant!
                interf_is_nat_reverb = bool(i_c50s and float(np.median(i_c50s)) < c50_guard)
                if rir_bundle is not None and (not interf_is_nat_reverb):
                    i_track = convolve_rir_same_length(i_track, rir_bundle.interferer_rirs[k_i])
                if np.any(np.abs(i_track) > 1e-6):
                    sir_db = float(rng.uniform(sir_lo, sir_hi))
                    active_i = i_track[np.abs(i_track) > 1e-5]
                    gain = (_rms(ref_active_wav) / (10.0 ** (sir_db / 20.0))) / max(_rms(active_i), 1e-6)
                    interf_sum += (i_track * gain).astype(np.float32)

        snr_lo, snr_hi = [float(x) for x in self.cfg.get("snr_db_range", [-5.0, 20.0])]
        snr_db = float(rng.uniform(snr_lo, snr_hi))
        if self.noise_bank is not None:
            raw_noise, _ = self.noise_bank.sample_episode_noise(rng, total_samples)
        else:
            raw_noise = _sample_pink_or_babble_noise(rng, total_samples, self.noise_pool)
        scaled_noise = _scale_to_target_snr_db(ref_active_wav, raw_noise, snr_db)

        mixture_audio = target_mix_comp + interf_sum + scaled_noise
        peak = float(np.max(np.abs(mixture_audio))) if mixture_audio.size > 0 else 0.0
        if peak > 0.98:
            headroom = 0.95 / peak
            mixture_audio *= headroom
            target_gt *= headroom

        tar_act = target_pvad > 0.5
        regime_25hz = np.zeros(total_frames, dtype=np.int64)
        regime_25hz[tar_act & (~interf_active_25hz)] = REGIME_SQ
        regime_25hz[tar_act & interf_active_25hz] = REGIME_SS
        regime_25hz[(~tar_act) & interf_active_25hz] = REGIME_QS
        regime_25hz[(~tar_act) & (~interf_active_25hz)] = REGIME_QQ

        # Populate silent visual spans AFTER interferers are placed so hard-negative lip motion
        # fires STRICTLY on genuine QS turns (interferer actively talking) and NEVER on QQ silence!
        for q0, q1 in quiet_spans:
            sil_f = q1 - q0
            if sil_f <= 0:
                continue
            is_genuine_qs = float(np.mean(interf_active_25hz[q0:q1])) >= 0.50
            use_hard_lip = bool(is_genuine_qs and hard_neg_prob > 0.0 and rng.random() < hard_neg_prob)
            target_video[q0:q1] = self._build_silent_visual_span(
                tar_grp, anchor_item, sil_f, rng, inject_hard_lip_motion=use_hard_lip
            )
            if use_hard_lip:
                hard_neg_lip_25hz[q0:q1] = True

        vid_aug = target_video
        if rng.random() < float(self.cfg.get("av_jitter_prob", 0.50)):
            max_jf = int(self.cfg.get("av_jitter_max_frames", 3))
            jf = int(rng.integers(-max_jf, max_jf + 1))
            vid_aug = apply_global_av_micro_jitter(vid_aug, jf)
            # Synchronize real occlusion & hard-negative metadata with visual micro-jitter shift!
            occ_type_25hz = shift_1d_edge(occ_type_25hz, jf)
            occ_src_25hz = shift_1d_edge(occ_src_25hz, jf)
            occ_sev_25hz = shift_1d_edge(occ_sev_25hz, jf)
            hard_neg_lip_25hz = shift_1d_edge(hard_neg_lip_25hz, jf)

        if rng.random() < 0.20:
            vid_aug, frz_mask = apply_piecewise_freeze_with_mask(vid_aug, rng)
            if np.any(frz_mask):
                frz_idx = np.flatnonzero(frz_mask)
                f0_frz = int(frz_idx[0])
                occ_type_25hz[frz_mask] = occ_type_25hz[f0_frz]
                occ_src_25hz[frz_mask] = occ_src_25hz[f0_frz]
                occ_sev_25hz[frz_mask] = occ_sev_25hz[f0_frz]

        vis_act_idx = np.flatnonzero((target_pvad > 0.5) & (occ_type_25hz == 0))
        if "post_lock_occlusion_prob" in self.cfg:
            p_occ = float(self.cfg["post_lock_occlusion_prob"])
        elif (
            float(self.cfg.get("visual_occlusion_prob", 0.35)) == 0.0
            and float(self.cfg.get("full_visual_dropout_prob", 0.10)) == 0.0
        ):
            p_occ = 0.0
        else:
            p_occ = 0.65

        if len(vis_act_idx) >= 8:
            req_lock = min(int(rng.integers(25, 50)), max(8, len(vis_act_idx) // 3))
            t_lock = int(vis_act_idx[req_lock - 1]) + 1
            if t_lock + 16 < total_frames and rng.random() < p_occ:
                rem_post = total_frames - t_lock
                hb = int(rng.choice([0, 1, 2], p=[0.30, 0.35, 0.35]))
                if hb == 2 and rem_post >= 132:
                    olen = int(rng.integers(130, min(250, rem_post) + 1))
                elif hb >= 1 and rem_post >= 52:
                    olen = int(rng.integers(50, min(126, rem_post) + 1))
                else:
                    olen = int(rng.integers(16, min(50, rem_post) + 1))
                ost = int(rng.integers(t_lock, max(t_lock + 1, total_frames - olen + 1)))
                oed = min(total_frames, ost + olen)
                if rng.random() < 0.30:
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
