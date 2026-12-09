"""PyTorch Long-Form (`15s–60s`) 4-State (`SS / SQ / QS / QQ`) Dynamic On-the-Fly Mixing Dataset.

Implements the complete Golden Recipe for silence-suppressing Long-Form AV-TSE:
  - Model input `mixture_audio`  : Continuous `15s–60s` full-length mixed & noisy reverberant audio.
  - Model input `target_video`   : Continuous `15s–60s` 25fps (`1 frame == 640 samples`) target face
                                   RGB stream covering speaking intervals AND authentic silent/non-vocal
                                   lip-motion negative intervals (`State B` palindrome or hard-negative).
  - Supervision `target_audio`   : Strictly ZERO (`0.0`) on `QS` and `QQ` intervals; strictly target
                                   speaker's **direct + 50ms early-reflection clean voice** on `SQ`/`SS`
                                   intervals (100% free of noise, BGM, late reverb, and other voices!).
  - Supervision `target_pvad`    : Exact 25Hz binary target speech activity label (`1.0` on active
                                   target speech, `0.0` on `QS` & `QQ`) for the parallel `pVAD` head.
  - Strictly enforces `normalize_audio = False` across windows so `-70 dB` silent floors are never
    rescaled into full-scale noise blasts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from avtse_curator.audio.dsp import apply_half_hann_fade
from avtse_curator.dataset.rir_acoustics import convolve_rir_same_length, sample_shared_room_rirs
from avtse_curator.dataset.visual_augment import (
    apply_global_av_micro_jitter,
    apply_natural_lip_occlusion_or_dropout,
    apply_piecewise_freeze_and_catchup,
    palindrome_loop_frames,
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
    speaker_group_id: str          # `youtube_id` or `corpus:speaker_id` for same-speaker stitching
    face_rgb: np.ndarray           # uint8 (T, H, W, 3) @ 25fps
    clean_audio_16k: np.ndarray    # float32 (T * 640,) @ 16kHz
    silent_face_rgb: np.ndarray | None = None  # Optional authentic State-B frames of the same speaker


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

    # Realistic non-stationary shaped ambient noise fallback (`1/f` pink + amplitude modulation)
    white = rng.standard_normal(n_samples).astype(np.float32)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / 16000.0)
    shaping = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    shaped = np.fft.irfft(np.fft.rfft(white) * shaping, n=n_samples).astype(np.float32)
    t_ax = np.arange(n_samples, dtype=np.float32) / 16000.0
    mod = 0.65 + 0.35 * np.sin(2.0 * np.pi * float(rng.uniform(0.2, 1.5)) * t_ax)
    shaped *= mod
    shaped /= max(_rms(shaped), 1e-6)
    return shaped * 0.02


class LongFormAVTSEDataset(Dataset):
    """Dynamic On-the-Fly `15s–60s` 4-State (`SS/SQ/QS/QQ`) Audio-Visual Mixing Dataset."""

    def __init__(
        self,
        clean_pool: Sequence[CleanSpeechClipItem],
        *,
        silent_face_pool: Sequence[np.ndarray] = (),
        noise_pool: Sequence[np.ndarray] = (),
        mix_cfg: Mapping[str, Any] | None = None,
        epoch_length: int = 2000,
        fixed_duration_s: float | None = None,
        seed: int = 2026,
    ) -> None:
        if len(clean_pool) < 2:
            raise ValueError("LongFormAVTSEDataset requires >= 2 items in `clean_pool` (target + interferer)")
        self.clean_pool = list(clean_pool)
        self.silent_face_pool = list(silent_face_pool)
        self.noise_pool = list(noise_pool)
        self.cfg = dict(mix_cfg or {})
        self.epoch_length = int(epoch_length)
        self.fixed_duration_s = fixed_duration_s
        self.base_seed = int(seed)

        self.by_speaker: dict[str, list[int]] = {}
        for idx, item in enumerate(self.clean_pool):
            self.by_speaker.setdefault(item.speaker_group_id, []).append(idx)
        self.speaker_groups = sorted(self.by_speaker.keys())

    def __len__(self) -> int:
        return self.epoch_length

    def _build_silent_visual_span(
        self,
        anchor_item: CleanSpeechClipItem,
        n_frames: int,
        rng: np.random.Generator,
        *,
        inject_hard_lip_motion: bool,
    ) -> np.ndarray:
        """Construct `n_frames` of target-silent visual frames WITHOUT static single-frame freezing."""
        if inject_hard_lip_motion and anchor_item.face_rgb.shape[0] >= 8:
            # Desynchronized silent lip-motion hard negative from a DIFFERENT utterance slice of target
            # (with its original audio completely discarded and GT strictly 0!)
            reversed_or_shifted = anchor_item.face_rgb[::-1]
            return palindrome_loop_frames(reversed_or_shifted, n_frames)

        if anchor_item.silent_face_rgb is not None and anchor_item.silent_face_rgb.shape[0] >= 4:
            return palindrome_loop_frames(anchor_item.silent_face_rgb, n_frames)

        if self.silent_face_pool:
            cand = self.silent_face_pool[int(rng.integers(0, len(self.silent_face_pool)))]
            if cand.shape[1:3] == anchor_item.face_rgb.shape[1:3]:
                return palindrome_loop_frames(cand, n_frames)

        # Fallback: take lowest-motion boundary frame & inject natural head micro-sway + sensor noise
        return synthesize_natural_micro_motion_from_closed_frame(
            anchor_item.face_rgb[0], n_frames, rng=rng
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = np.random.default_rng(self.base_seed + index * 104729)
        spf = 640
        fps = 25

        if self.fixed_duration_s is not None:
            ep_dur_s = float(self.fixed_duration_s)
        else:
            ep_dur_s = float(
                rng.uniform(
                    float(self.cfg.get("episode_min_s", 15.0)),
                    float(self.cfg.get("episode_max_s", 30.0)),
                )
            )
        total_frames = max(75, int(round(ep_dur_s * fps)))
        total_samples = total_frames * spf

        # 1. Pick target speaker group & stitch multi-turn timeline:
        #    Target active ratio ~ (SS 42% + SQ 23% = 65%), Target silent ratio ~ (QS 23% + QQ 12% = 35%)
        tar_grp = self.speaker_groups[int(rng.integers(0, len(self.speaker_groups)))]
        tar_indices = self.by_speaker[tar_grp]
        anchor_item = self.clean_pool[tar_indices[0]]
        H, W = anchor_item.face_rgb.shape[1:3]

        target_dry = np.zeros(total_samples, dtype=np.float32)
        target_video = np.zeros((total_frames, H, W, 3), dtype=np.uint8)
        target_pvad = np.zeros(total_frames, dtype=np.float32)
        hard_neg_prob = float(self.cfg.get("qs_hard_lip_motion_prob", 0.30))
        fade_ms = float(self.cfg.get("crossfade_ms", 20.0))

        # Alternate natural speaking turns and silent listening/pause turns across the 15-60s episode
        cursor_f = 0
        start_with_silence = bool(rng.random() < 0.35)
        is_speaking_turn = not start_with_silence

        while cursor_f < total_frames:
            rem_f = total_frames - cursor_f
            if is_speaking_turn:
                item = self.clean_pool[int(rng.choice(tar_indices))]
                seg_f = min(rem_f, item.face_rgb.shape[0])
                if seg_f < 8:
                    is_speaking_turn = False
                    continue
                target_video[cursor_f : cursor_f + seg_f] = item.face_rgb[:seg_f]
                s_wav = apply_half_hann_fade(
                    item.clean_audio_16k[: seg_f * spf], fade_ms=fade_ms, sr=16000
                )
                target_dry[cursor_f * spf : (cursor_f + seg_f) * spf] = s_wav
                target_pvad[cursor_f : cursor_f + seg_f] = 1.0
                cursor_f += seg_f
                is_speaking_turn = False
            else:
                # Insert 1.0s – 4.5s silent/listening turn (guarantees ~30-38% QS + QQ negative frames!)
                sil_f = min(rem_f, int(rng.integers(25, 112)))
                if sil_f <= 0:
                    break
                use_hard_lip = bool(rng.random() < hard_neg_prob)
                target_video[cursor_f : cursor_f + sil_f] = self._build_silent_visual_span(
                    anchor_item, sil_f, rng, inject_hard_lip_motion=use_hard_lip
                )
                # target_dry & target_pvad remain strictly 0.0!
                cursor_f += sil_f
                is_speaking_turn = True

        # 2. Sample 1–3 distinct interfering speakers & place them onto `SS` (~2/3 of active) and `QS` (~2/3 of silent)
        other_groups = [g for g in self.speaker_groups if g != tar_grp] or self.speaker_groups
        probs_k = self.cfg.get("interferer_count_probs", [0.75, 0.20, 0.05])
        n_interf = int(rng.choice([1, 2, 3], p=np.asarray(probs_k, dtype=np.float64) / np.sum(probs_k)))
        n_interf = min(n_interf, max(1, len(other_groups)))

        rir_cfg = self.cfg.get("rir", {})
        use_rir = bool(rir_cfg.get("enabled", True))
        if use_rir:
            rt_rng = tuple(rir_cfg.get("rt60_range_s", [0.15, 0.70]))
            early_ms = float(rir_cfg.get("early_reflection_ms", 50.0))
            rir_bundle = sample_shared_room_rirs(
                rng,
                n_interferers=n_interf,
                rt60_range_s=(float(rt_rng[0]), float(rt_rng[1])),
                early_reflection_ms=early_ms,
                sr=16000,
            )
            target_mix_comp = convolve_rir_same_length(target_dry, rir_bundle.target_rir_full)
            target_gt = convolve_rir_same_length(target_dry, rir_bundle.target_rir_early)
        else:
            rir_bundle = None
            target_mix_comp = target_dry.copy()
            target_gt = target_dry.copy()

        # Re-zero inactive intervals identically on `target_gt` so RIR early-tail never pollutes `QS`/`QQ`
        active_sample_mask = np.repeat(target_pvad > 0.5, spf)
        target_gt = np.where(active_sample_mask, target_gt, 0.0).astype(np.float32)

        # Build interfering talker tracks covering ~65% of speaking frames (`SS`) and ~65% of silent frames (`QS`)
        interf_sum = np.zeros(total_samples, dtype=np.float32)
        interf_active_25hz = np.zeros(total_frames, dtype=bool)
        sir_lo, sir_hi = [float(x) for x in self.cfg.get("sir_db_range", [-10.0, 15.0])]
        ref_active_wav = target_mix_comp[active_sample_mask]
        if ref_active_wav.size < 640:
            ref_active_wav = np.full(6400, 0.05, dtype=np.float32)

        chosen_igroups = list(rng.choice(other_groups, size=n_interf, replace=len(other_groups) < n_interf))
        for k_i, igrp in enumerate(chosen_igroups):
            i_track = np.zeros(total_samples, dtype=np.float32)
            icursor = int(rng.integers(0, 15))
            while icursor < total_frames:
                i_item = self.clean_pool[int(rng.choice(self.by_speaker[igrp]))]
                seg_f = min(total_frames - icursor, i_item.face_rgb.shape[0])
                if seg_f >= 8 and rng.random() < 0.68:
                    iwav = apply_half_hann_fade(
                        i_item.clean_audio_16k[: seg_f * spf], fade_ms=fade_ms, sr=16000
                    )
                    i_track[icursor * spf : (icursor + seg_f) * spf] = iwav
                    interf_active_25hz[icursor : icursor + seg_f] = True
                icursor += max(8, seg_f) + int(rng.integers(8, 35))

            if rir_bundle is not None:
                i_track = convolve_rir_same_length(i_track, rir_bundle.interferer_rirs[k_i])
            if np.any(np.abs(i_track) > 1e-6):
                sir_db = float(rng.uniform(sir_lo, sir_hi))
                active_i = i_track[np.abs(i_track) > 1e-5]
                gain = (_rms(ref_active_wav) / (10.0 ** (sir_db / 20.0))) / max(_rms(active_i), 1e-6)
                interf_sum += (i_track * gain).astype(np.float32)

        # 3. Add continuous ambient / non-stationary background noise across ALL 4 states (`SS/SQ/QS/QQ`)
        snr_lo, snr_hi = [float(x) for x in self.cfg.get("snr_db_range", [-5.0, 20.0])]
        snr_db = float(rng.uniform(snr_lo, snr_hi))
        raw_noise = _sample_pink_or_babble_noise(rng, total_samples, self.noise_pool)
        scaled_noise = _scale_to_target_snr_db(ref_active_wav, raw_noise, snr_db)

        mixture_audio = target_mix_comp + interf_sum + scaled_noise
        # Anti-clipping safety headroom ONLY when peak > 0.98 (scales mixture & GT by identical scalar!)
        peak = float(np.max(np.abs(mixture_audio))) if mixture_audio.size > 0 else 0.0
        if peak > 0.98:
            headroom = 0.95 / peak
            mixture_audio *= headroom
            target_gt *= headroom

        # 4. Classify exact 25Hz 4-quadrant regime tags (`QQ=0, SQ=1, SS=2, QS=3`)
        tar_act = target_pvad > 0.5
        regime_25hz = np.zeros(total_frames, dtype=np.int64)
        regime_25hz[tar_act & (~interf_active_25hz)] = REGIME_SQ
        regime_25hz[tar_act & interf_active_25hz] = REGIME_SS
        regime_25hz[(~tar_act) & interf_active_25hz] = REGIME_QS
        regime_25hz[(~tar_act) & (~interf_active_25hz)] = REGIME_QQ

        # 5. Visual robustness perturbations (+-1..3f A/V micro-jitter, freeze-catchup, orthogonal occlusion)
        vid_aug = target_video
        if rng.random() < float(self.cfg.get("av_jitter_prob", 0.50)):
            max_jf = int(self.cfg.get("av_jitter_max_frames", 3))
            jf = int(rng.integers(-max_jf, max_jf + 1))
            vid_aug = apply_global_av_micro_jitter(vid_aug, jf)
        if rng.random() < 0.20:
            vid_aug = apply_piecewise_freeze_and_catchup(vid_aug, rng)

        full_drop_p = float(self.cfg.get("full_visual_dropout_prob", 0.10))
        part_occ_p = float(self.cfg.get("visual_occlusion_prob", 0.35))
        if rng.random() < full_drop_p:
            vid_aug, occ_mask = apply_natural_lip_occlusion_or_dropout(vid_aug, rng, full_blackout=True)
        elif rng.random() < part_occ_p:
            vid_aug, occ_mask = apply_natural_lip_occlusion_or_dropout(vid_aug, rng, full_blackout=False)
        else:
            occ_mask = np.zeros(total_frames, dtype=bool)

        # Format visual tensor as float32 `(T, 3, H, W)` in `[0, 1]`
        video_tensor = torch.from_numpy(np.ascontiguousarray(vid_aug)).permute(0, 3, 1, 2).float() / 255.0

        return {
            "mixture_audio": torch.from_numpy(np.ascontiguousarray(mixture_audio, dtype=np.float32)),
            "target_audio": torch.from_numpy(np.ascontiguousarray(target_gt, dtype=np.float32)),
            "target_video": video_tensor,
            "target_pvad": torch.from_numpy(np.ascontiguousarray(target_pvad, dtype=np.float32)),
            "regime_25hz": torch.from_numpy(regime_25hz),
            "visual_occluded_25hz": torch.from_numpy(occ_mask),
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
    occ_b = torch.zeros((B, max_frames), dtype=torch.bool)
    valid_f = torch.zeros(B, dtype=torch.long)

    for i, item in enumerate(batch):
        tf = int(item["target_video"].shape[0])
        ts = tf * 640
        mix_b[i, :ts] = item["mixture_audio"][:ts]
        tar_b[i, :ts] = item["target_audio"][:ts]
        vid_b[i, :tf] = item["target_video"]
        pvad_b[i, :tf] = item["target_pvad"]
        reg_b[i, :tf] = item["regime_25hz"]
        occ_b[i, :tf] = item["visual_occluded_25hz"]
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
        "visual_occluded_25hz": occ_b,
        "valid_frames_25hz": valid_f,
    }
