"""Silence-Aware Decoupled Training Loss & Anchored Speaker Memory Gate for Long-Form AV-TSE.

Solves the three mathematical failure modes of standard `SI-SDR` on silent target intervals (`QS`/`QQ`):
  1. Zero-target division singularity (`0/0` & `log10(0) -> -inf`) when the target is silent;
  2. Scale-invariance amplitude runaway (`d(SI-SDR)/d||y_hat|| == 0`), which leaves `-15 dB` crosstalk;
  3. Gradient drowning in heterogeneous `15s–60s` clips where `0 dB` active segments mask `-20 dB`
     intelligible interferer leakage during `QS` silent intervals.

Formulation (`USEV` + `CF-AVSS 2026` + `TS-VAP 2026` synthesis):
  - **Active Target Regions (`SQ + SS`, `pVAD == 1`)**:
    Scale-Sensitive classic `SDR` + Power-Compressed (`0.3`) Complex STFT Loss locking physical amplitude
    and high-frequency sibilant phase.
  - **Silent Target Regions (`QS + QQ`, `pVAD == 0`, `y == 0`)**:
    Soft-Floored Log-Energy Suppression Loss:
      `L_silent = 10 * log10( ||y_hat_silent||^2 + tau_floor * ||x_mix_silent||^2 + eps )`
    with `tau_floor = 10^-3.5` (`-35 dB` suppression soft floor preventing zero-gate collapse on
    weak consonants while crushing crosstalk!).
  - **Parallel 25Hz `pVAD` Head**:
    Frame-level Binary Cross-Entropy (`BCEWithLogitsLoss`) driving inference-time hysteresis silence
    clamping (`<-70 dBFS`) and **Anchored Speaker Memory Freezing** during long (`15–60s`) silences.
"""
from __future__ import annotations

import torch
import torch.nn as nn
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
        silent_soft_floor: float = 10.0**-3.5,  # -35 dB soft floor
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

    def _compressed_complex_stft_loss(self, est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """Power-law (`|S|^0.3`) compressed complex + magnitude STFT loss."""
        win = self.window.to(device=est.device, dtype=est.dtype)
        s_est = torch.stft(
            est, self.n_fft, hop_length=self.hop, win_length=self.win, window=win, return_complex=True
        )
        s_ref = torch.stft(
            ref, self.n_fft, hop_length=self.hop, win_length=self.win, window=win, return_complex=True
        )
        mag_est = s_est.abs().clamp(min=self.eps)
        mag_ref = s_ref.abs().clamp(min=self.eps)

        c_est = (mag_est ** (self.compress_exp - 1.0)) * s_est
        c_ref = (mag_ref ** (self.compress_exp - 1.0)) * s_ref

        loss_mag = F.mse_loss(mag_est**self.compress_exp, mag_ref**self.compress_exp)
        loss_ri = F.mse_loss(torch.view_as_real(c_est), torch.view_as_real(c_ref))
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
    ) -> dict[str, torch.Tensor]:
        """Compute decoupled active/silent waveform + spectral + `pVAD` losses over `(B, T_samples)`."""
        B, T_f = target_pvad_25hz.shape
        T_s = T_f * self.spf
        est = est_audio[:, :T_s]
        tar = target_audio[:, :T_s]
        mix = mixture_audio[:, :T_s]

        if valid_frames_25hz is not None:
            f_idx = torch.arange(T_f, device=est.device).unsqueeze(0)
            valid_f_mask = f_idx < valid_frames_25hz.unsqueeze(1)
        else:
            valid_f_mask = torch.ones((B, T_f), dtype=torch.bool, device=est.device)

        active_f = (target_pvad_25hz > 0.5) & valid_f_mask
        silent_f = (target_pvad_25hz <= 0.5) & valid_f_mask

        active_s_mask = active_f.repeat_interleave(self.spf, dim=1).to(est.dtype)
        silent_s_mask = silent_f.repeat_interleave(self.spf, dim=1).to(est.dtype)

        # 1. Active Target Loss (Scale-Sensitive SDR + Compressed Complex STFT on SQ+SS frames)
        active_losses: list[torch.Tensor] = []
        est_act_all = est * active_s_mask
        tar_act_all = tar * active_s_mask
        for b in range(B):
            if torch.sum(active_f[b]) >= 3:
                yb = tar_act_all[b]
                yh = est_act_all[b]
                num = torch.sum(yb**2)
                den = torch.sum((yh - yb) ** 2) + self.eps
                if num > 1e-7:
                    sdr_b = -10.0 * torch.log10((num / den) + self.eps)
                    active_losses.append(sdr_b)

        if active_losses:
            loss_sdr = torch.stack(active_losses).mean()
            loss_stft = self._compressed_complex_stft_loss(est_act_all, tar_act_all)
        else:
            # Batch happens to be 100% Target-Absent (TA): active loss is cleanly 0 (zero NaN!)
            loss_sdr = est.sum() * 0.0
            loss_stft = est.sum() * 0.0

        # 2. Silent Target Suppression Loss (QS + QQ intervals with -35 dB mixture-relative soft floor)
        silent_losses: list[torch.Tensor] = []
        for b in range(B):
            n_sil = int(torch.sum(silent_f[b]).item()) * self.spf
            if n_sil >= self.spf:
                sm = silent_s_mask[b]
                e_est = torch.sum((est[b] * sm) ** 2) / n_sil
                e_mix = torch.sum((mix[b] * sm) ** 2).detach() / n_sil
                l_sil_b = 10.0 * torch.log10(e_est + self.tau_floor * e_mix + self.eps)
                silent_losses.append(l_sil_b)

        loss_silent = torch.stack(silent_losses).mean() if silent_losses else (est.sum() * 0.0)

        # 3. Parallel 25Hz pVAD Binary Cross-Entropy Loss
        if pred_pvad_logits_25hz is not None:
            logits = pred_pvad_logits_25hz[:, :T_f]
            bce_raw = F.binary_cross_entropy_with_logits(logits, target_pvad_25hz, reduction="none")
            denom = valid_f_mask.to(est.dtype).sum().clamp(min=1.0)
            loss_pvad = (bce_raw * valid_f_mask.to(est.dtype)).sum() / denom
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
    """Hysteresis silence clamping & Anchored Speaker Memory Freezing for streaming long-form AV-TSE.

    Prevents the two classic long-form streaming failures:
      1. Clamps `pVAD < close_thresh` frames cleanly below `-70 dBFS` with smooth 40ms ramps.
      2. Freezes target speaker voiceprint EMA updates unless `pVAD >= memory_update_min_pvad` AND
         `face_visible == True`, preventing 15s–60s silent gaps from drifting onto an interferer!
    """

    def __init__(
        self,
        *,
        open_thresh: float = 0.45,
        close_thresh: float = 0.25,
        inactive_attenuation: float = 1e-4,  # -80 dB physical clamp
        memory_update_min_pvad: float = 0.78,
        ema_momentum: float = 0.92,
        samples_per_frame: int = 640,
    ) -> None:
        self.open_thresh = float(open_thresh)
        self.close_thresh = float(close_thresh)
        self.inactive_attenuation = float(inactive_attenuation)
        self.memory_update_min_pvad = float(memory_update_min_pvad)
        self.ema_momentum = float(ema_momentum)
        self.spf = int(samples_per_frame)

    def apply_hysteresis_clamp(self, est_audio: torch.Tensor, pvad_probs_25hz: torch.Tensor) -> torch.Tensor:
        """Apply Schmitt-trigger hysteresis + linear frame-rate gain interpolation onto `est_audio`."""
        B, T_f = pvad_probs_25hz.shape
        gains_25hz = torch.full((B, T_f), self.inactive_attenuation, device=est_audio.device, dtype=est_audio.dtype)
        for b in range(B):
            is_open = False
            for t in range(T_f):
                p = float(pvad_probs_25hz[b, t].item())
                if not is_open and p >= self.open_thresh:
                    is_open = True
                elif is_open and p < self.close_thresh:
                    is_open = False
                gains_25hz[b, t] = 1.0 if is_open else self.inactive_attenuation

        # Smooth 40ms linear upsampling from 25Hz frames to 16kHz samples (zero click transients!)
        gains_16k = F.interpolate(
            gains_25hz.unsqueeze(1), size=T_f * self.spf, mode="linear", align_corners=False
        ).squeeze(1)
        T_use = min(est_audio.shape[1], gains_16k.shape[1])
        out = est_audio.clone()
        out[:, :T_use] = est_audio[:, :T_use] * gains_16k[:, :T_use]
        return out

    def update_anchored_speaker_memory(
        self,
        memory_vec: torch.Tensor,
        candidate_vec: torch.Tensor,
        *,
        frame_pvad_prob: float,
        face_visible: bool,
    ) -> torch.Tensor:
        """Update L2-normalized target speaker state ONLY during high-confidence visible speech."""
        if (not face_visible) or (float(frame_pvad_prob) < self.memory_update_min_pvad):
            return memory_vec
        updated = self.ema_momentum * memory_vec + (1.0 - self.ema_momentum) * candidate_vec
        return F.normalize(updated, p=2, dim=-1)
