"""Silence-Aware Decoupled Training Loss & Anchored Speaker Memory Gate for Long-Form AV-TSE.

Hardened for AMP (`bfloat16` / `float16`) training stability and plosive-safe hysteresis clamping.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class SilenceAwareAVTSELoss(nn.Module):
    """Joint active Scale-SDR + Compressed Complex STFT + `-35 dB` Soft-Floor Silence + `pVAD` Loss."""

    def __init__(
        self,
        *,
        samples_per_frame: int = 640,
        stft_n_fft: int = 512,
        stft_hop: int = 160,
        stft_win: int = 400,
        stft_weight: float = 0.50,
        stft_compress_exp: float = 0.30,
        silent_weight: float = 0.05,
        silent_soft_floor: float = 10.0**-3.5,
        pvad_bce_weight: float = 0.20,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.spf = int(samples_per_frame)
        self.n_fft = int(stft_n_fft)
        self.hop = int(stft_hop)
        self.win = int(stft_win)
        self.stft_weight = float(stft_weight)
        self.compress_exp = float(stft_compress_exp)
        self.silent_weight = float(silent_weight)
        self.tau_floor = float(silent_soft_floor)
        self.pvad_bce_weight = float(pvad_bce_weight)
        self.eps = float(eps)
        self.register_buffer("window", torch.hann_window(self.win), persistent=False)

    def _compressed_complex_stft_loss(
        self,
        est: torch.Tensor,
        ref: torch.Tensor,
        active_f_mask: torch.Tensor,
    ) -> torch.Tensor:
        """AMP-safe float32 masked power-law (`|S|^0.3`) compressed complex + magnitude STFT loss.

        Computes STFT on the full un-zeroed waveforms and masks strictly in the STFT time-frequency
        domain (normalized by active STFT bins) — eliminating 10-20x zero-padding dilution and
        avoiding rectangular time-domain chop artifacts!
        """
        with torch.amp.autocast(device_type=est.device.type, enabled=False):
            est_f = est.float()
            ref_f = ref.float()
            win = self.window.to(device=est_f.device, dtype=torch.float32)
            s_est = torch.stft(
                est_f, self.n_fft, hop_length=self.hop, win_length=self.win, window=win, return_complex=True
            )
            s_ref = torch.stft(
                ref_f, self.n_fft, hop_length=self.hop, win_length=self.win, window=win, return_complex=True
            )
            # Map 25Hz active frames (B, T_f) -> STFT frames (B, 1, T_stft)
            T_stft = int(s_est.shape[-1])
            stft_per_25hz = max(1, int(round(self.spf / float(self.hop))))
            m_t = active_f_mask.repeat_interleave(stft_per_25hz, dim=1)
            if m_t.shape[1] >= T_stft:
                m_t = m_t[:, :T_stft]
            else:
                m_t = F.pad(m_t, (0, T_stft - m_t.shape[1]), value=False)
            m_3d = m_t.unsqueeze(1).float()  # (B, 1, T_stft)
            denom = (m_3d.sum() * float(s_est.shape[1])).clamp(min=1.0)

            # Clamp floor >= 1e-5 prevents (-0.7)-exponent gradient explosion on silent bins!
            mag_est = s_est.abs().clamp(min=1e-5)
            mag_ref = s_ref.abs().clamp(min=1e-5)

            inv_pow = 1.0 - self.compress_exp
            c_est = s_est / (mag_est**inv_pow)
            c_ref = s_ref / (mag_ref**inv_pow)

            diff_mag = (mag_est**self.compress_exp - mag_ref**self.compress_exp).pow(2) * m_3d
            loss_mag = diff_mag.sum() / denom

            ri_diff = (torch.view_as_real(c_est) - torch.view_as_real(c_ref)).pow(2) * m_3d.unsqueeze(-1)
            loss_ri = ri_diff.sum() / (denom * 2.0)
            return 0.5 * loss_mag + 0.5 * loss_ri

    def forward(
        self,
        est_audio: torch.Tensor,
        target_audio: torch.Tensor,
        mixture_audio: torch.Tensor,
        target_pvad_25hz: torch.Tensor,
        *,
        pred_pvad_logits_25hz: torch.Tensor | None = None,
        valid_frames_25hz: torch.Tensor | None = None,
        reverb_tail_collar_25hz: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Fully vectorized decoupled active/silent waveform + spectral + `pVAD` losses (zero CUDA syncs)."""
        with torch.amp.autocast(device_type=est_audio.device.type, enabled=False):
            B, T_f = target_pvad_25hz.shape
            T_s = T_f * self.spf
            est = est_audio[:, :T_s].float()
            tar = target_audio[:, :T_s].float()
            mix = mixture_audio[:, :T_s].float()
            pvad_gt = target_pvad_25hz.float()

            if valid_frames_25hz is not None:
                f_idx = torch.arange(T_f, device=est.device).unsqueeze(0)
                valid_f_mask = f_idx < valid_frames_25hz.to(est.device).unsqueeze(1)
            else:
                valid_f_mask = torch.ones((B, T_f), dtype=torch.bool, device=est.device)

            active_f = (pvad_gt > 0.5) & valid_f_mask
            silent_f = (pvad_gt <= 0.5) & valid_f_mask
            if reverb_tail_collar_25hz is not None:
                collar_m = reverb_tail_collar_25hz[:, :T_f].to(device=est.device, dtype=torch.bool)
                silent_f = silent_f & (~collar_m)

            active_s_mask = active_f.repeat_interleave(self.spf, dim=1).float()
            silent_s_mask = silent_f.repeat_interleave(self.spf, dim=1).float()

            # Vectorized active Scale-Sensitive SDR (zero .item() host sync!)
            tar_act = tar * active_s_mask
            est_act = est * active_s_mask
            num = tar_act.pow(2).sum(dim=1)
            den = (est_act - tar_act).pow(2).sum(dim=1) + self.eps
            has_active = (active_f.sum(dim=1) >= 3) & (num > 1e-7)
            sdr_per_b = -10.0 * torch.log10((num / den).clamp(min=self.eps))
            act_cnt = has_active.float().sum()
            loss_sdr = torch.where(
                act_cnt > 0.5,
                (torch.where(has_active, sdr_per_b, torch.zeros_like(sdr_per_b)).sum()) / act_cnt.clamp(min=1.0),
                est.sum() * 0.0,
            )

            # Vectorized non-diluted active STFT loss
            stft_active_f = active_f & has_active.unsqueeze(1)
            loss_stft = torch.where(
                act_cnt > 0.5,
                self._compressed_complex_stft_loss(est, tar, stft_active_f),
                est.sum() * 0.0,
            )

            # Vectorized normalized soft-floor silent energy loss: >= 0 dB, level-invariant across QS/QQ!
            n_sil = silent_f.sum(dim=1).float() * float(self.spf)
            has_sil = n_sil >= float(self.spf)
            n_sil_safe = n_sil.clamp(min=1.0)
            e_est = (est * silent_s_mask).pow(2).sum(dim=1) / n_sil_safe
            e_mix = (mix * silent_s_mask).pow(2).sum(dim=1).detach() / n_sil_safe
            floor_ref = self.tau_floor * e_mix + self.eps
            l_sil_b = 10.0 * torch.log10((e_est + floor_ref) / floor_ref)
            sil_cnt = has_sil.float().sum()
            loss_silent = torch.where(
                sil_cnt > 0.5,
                (torch.where(has_sil, l_sil_b, torch.zeros_like(l_sil_b)).sum()) / sil_cnt.clamp(min=1.0),
                est.sum() * 0.0,
            )

            if pred_pvad_logits_25hz is not None:
                logits = pred_pvad_logits_25hz[:, :T_f].float()
                bce_raw = F.binary_cross_entropy_with_logits(logits, pvad_gt, reduction="none")
                denom = valid_f_mask.float().sum().clamp(min=1.0)
                loss_pvad = (bce_raw * valid_f_mask.float()).sum() / denom
            else:
                loss_pvad = est.sum() * 0.0

            total = (
                loss_sdr
                + self.stft_weight * loss_stft
                + self.silent_weight * loss_silent
                + self.pvad_bce_weight * loss_pvad
            )
            return {
                "loss": total,
                "loss_active_sdr": loss_sdr,
                "loss_active_stft": loss_stft,
                "loss_silent_energy": loss_silent,
                "loss_pvad_bce": loss_pvad,
            }


class InferenceSilenceGateAndMemoryAnchor:
    """Hysteresis silence clamping & Anchored Speaker Memory Freezing for streaming long-form AV-TSE."""

    def __init__(
        self,
        *,
        open_thresh: float = 0.45,
        close_thresh: float = 0.25,
        min_hold_frames: int = 4,
        inactive_attenuation: float = 1e-4,
        memory_update_min_pvad: float = 0.78,
        ema_momentum: float = 0.92,
        anchor_weight: float = 0.50,
        max_update_overlap_prob: float = 0.20,
        max_update_occlusion_severity: float = 0.25,
        samples_per_frame: int = 640,
    ) -> None:
        if float(open_thresh) < float(close_thresh):
            raise ValueError(f"open_thresh ({open_thresh}) must be >= close_thresh ({close_thresh})")
        self.open_thresh = float(open_thresh)
        self.close_thresh = float(close_thresh)
        self.min_hold_frames = max(1, int(min_hold_frames))
        self.inactive_attenuation = float(inactive_attenuation)
        self.memory_update_min_pvad = float(memory_update_min_pvad)
        self.ema_momentum = float(ema_momentum)
        self.anchor_weight = float(anchor_weight)
        self.max_update_overlap_prob = float(max_update_overlap_prob)
        self.max_update_occlusion_severity = float(max_update_occlusion_severity)
        self.spf = int(samples_per_frame)

    def apply_hysteresis_clamp(self, est_audio: torch.Tensor, pvad_probs_25hz: torch.Tensor) -> torch.Tensor:
        """Apply Schmitt-trigger hysteresis + `min_hold_frames` plosive hold + fast-attack / smooth-release ramps."""
        B, T_f = pvad_probs_25hz.shape
        if T_f == 0:
            return est_audio.clone()
        probs_cpu = pvad_probs_25hz.detach().float().cpu().numpy()
        gains_s = torch.full((B, T_f * self.spf), self.inactive_attenuation, dtype=torch.float32)
        atk_n = min(self.spf, 160)  # Fast 10ms attack preserving word-initial voiceless plosives
        rel_n = min(self.spf, 240)  # Smooth 15ms release preventing click chops without extra silent bleed
        atk_ramp = torch.linspace(self.inactive_attenuation, 1.0, atk_n, dtype=torch.float32)
        rel_ramp = torch.linspace(1.0, self.inactive_attenuation, rel_n, dtype=torch.float32)

        for b in range(B):
            is_open = False
            hold_rem = 0
            prev_open = False
            for t in range(T_f):
                p = float(probs_cpu[b, t])
                if p >= self.open_thresh:
                    is_open = True
                    hold_rem = self.min_hold_frames
                elif is_open:
                    if p >= self.close_thresh:
                        hold_rem = max(hold_rem, 1)
                    elif hold_rem > 0:
                        hold_rem -= 1
                    else:
                        is_open = False
                s0, s1 = t * self.spf, (t + 1) * self.spf
                if is_open:
                    gains_s[b, s0:s1] = 1.0
                    if not prev_open:
                        gains_s[b, s0 : s0 + atk_n] = atk_ramp
                else:
                    gains_s[b, s0:s1] = self.inactive_attenuation
                    if prev_open and s0 >= rel_n:
                        gains_s[b, s0 - rel_n : s0] = rel_ramp
                prev_open = is_open

        gains_16k = gains_s.to(device=est_audio.device, dtype=est_audio.dtype)
        T_use = min(est_audio.shape[1], gains_16k.shape[1])
        out = est_audio.clone()
        out[:, :T_use] = est_audio[:, :T_use] * gains_16k[:, :T_use]
        if est_audio.shape[1] > T_use:
            out[:, T_use:] = est_audio[:, T_use:] * gains_16k[:, T_use - 1 : T_use]
        return out

    def update_anchored_speaker_memory(
        self,
        memory_vec: torch.Tensor,
        candidate_vec: torch.Tensor,
        *,
        frame_pvad_prob: float,
        face_visible: bool,
        initial_anchor_vec: torch.Tensor | None = None,
        overlap_prob: float = 0.0,
        occlusion_severity: float = 0.0,
    ) -> torch.Tensor:
        """Update L2-normalized target speaker state ONLY during clean, unoccluded, high-confidence visible speech.

        When `initial_anchor_vec` is supplied, preserves `anchor_weight` (default 50%) immutable
        initial lock-in anchor weight to prevent long-horizon drift on 45-60s episodes.
        """
        if (
            (not face_visible)
            or (float(frame_pvad_prob) < self.memory_update_min_pvad)
            or (float(overlap_prob) > self.max_update_overlap_prob)
            or (float(occlusion_severity) > self.max_update_occlusion_severity)
        ):
            return memory_vec
        ema_updated = F.normalize(
            self.ema_momentum * memory_vec + (1.0 - self.ema_momentum) * candidate_vec,
            p=2,
            dim=-1,
            eps=1e-8,
        )
        if initial_anchor_vec is not None:
            # Exact stationary fixed-point calibration:
            # For m_t = beta * anchor + (1 - beta) * (mu * m_{t-1} + (1 - mu) * c),
            # setting beta = w * (1 - mu) / (1 - w * mu) yields exact steady-state w*anchor + (1-w)*c!
            w = float(self.anchor_weight)
            mu = float(self.ema_momentum)
            beta = (w * (1.0 - mu)) / max(1.0 - w * mu, 1e-6)
            blended = beta * F.normalize(initial_anchor_vec, p=2, dim=-1, eps=1e-8) + (1.0 - beta) * ema_updated
            return F.normalize(blended, p=2, dim=-1, eps=1e-8)
        return ema_updated
