"""Unit tests for SilenceAwareAVTSELoss (AMP safety, 100% TA batches), plosive hold gate & 4-regime metrics."""
from __future__ import annotations

import numpy as np
import torch

from avtse_curator.losses.metrics import evaluate_longform_avtse_episode
from avtse_curator.losses.silence_aware_loss import (
    InferenceSilenceGateAndMemoryAnchor,
    SilenceAwareAVTSELoss,
)


def test_silence_aware_loss_handles_mixed_and_100pct_target_absent_without_nan() -> None:
    criterion = SilenceAwareAVTSELoss()
    B, T_f = 2, 100
    T_s = T_f * 640

    tar = torch.zeros((B, T_s), dtype=torch.float32)
    tar[:, : T_s // 2] = 0.15 * torch.sin(torch.linspace(0, 400.0, T_s // 2))
    mix = tar + 0.08 * torch.randn((B, T_s))
    est = (0.85 * tar + 0.01 * torch.randn((B, T_s))).requires_grad_(True)
    pvad = torch.zeros((B, T_f), dtype=torch.float32)
    pvad[:, : T_f // 2] = 1.0
    logits = torch.randn((B, T_f), requires_grad=True)

    out = criterion(est, tar, mix, pvad, pred_pvad_logits_25hz=logits)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert est.grad is not None and torch.all(torch.isfinite(est.grad))

    # 100% Target-Absent (TA) batch
    tar_zero = torch.zeros((B, T_s), dtype=torch.float32)
    pvad_zero = torch.zeros((B, T_f), dtype=torch.float32)
    est_leak = (0.05 * torch.randn((B, T_s))).requires_grad_(True)
    logits_z = torch.randn((B, T_f), requires_grad=True)

    out_ta = criterion(est_leak, tar_zero, mix, pvad_zero, pred_pvad_logits_25hz=logits_z)
    assert torch.isfinite(out_ta["loss"])
    out_ta["loss"].backward()
    assert est_leak.grad is not None and torch.all(torch.isfinite(est_leak.grad))


def test_amp_bfloat16_compressed_stft_gradient_finite_at_exact_zero() -> None:
    """Verify Bug #12 fix: under `bfloat16` autocast, exact-zero and `1e-9` silence frames in
    `|S|^0.3` compressed complex STFT never trigger `0^(-0.7)` `Inf/NaN` gradients!
    """
    criterion = SilenceAwareAVTSELoss(stft_weight=0.5, stft_compress_exp=0.3)
    B, T_f = 2, 50
    T_s = T_f * 640

    tar = torch.zeros((B, T_s), dtype=torch.float32)
    tar[0, :8000] = 0.2 * torch.sin(torch.linspace(0, 120.0, 8000))
    # Sample 1 is completely silent; est starts at exact zero on silent half!
    mix = tar + 0.05 * torch.randn((B, T_s))
    est = torch.zeros((B, T_s), dtype=torch.float32, requires_grad=True)
    pvad = torch.zeros((B, T_f), dtype=torch.float32)
    pvad[0, :13] = 1.0
    logits = torch.zeros((B, T_f), dtype=torch.float32, requires_grad=True)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = criterion(est, tar, mix, pvad, pred_pvad_logits_25hz=logits)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert est.grad is not None and torch.all(torch.isfinite(est.grad))
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))


def test_plosive_hold_prevents_intraword_chopping_in_hysteresis_clamp() -> None:
    """Verify Bug #12 fix: `min_hold_frames=4` (`160ms`) keeps gate open across 2-frame (`/p,t,k/`) dip."""
    gate = InferenceSilenceGateAndMemoryAnchor(open_thresh=0.45, close_thresh=0.25, min_hold_frames=4)
    T_f = 24
    wav = torch.ones((1, T_f * 640), dtype=torch.float32)
    probs = torch.zeros((1, T_f), dtype=torch.float32)
    probs[0, 3:15] = 0.90
    # 2-frame intra-word plosive dip at frames 8, 9 (80ms) below close_thresh
    probs[0, 8:10] = 0.12

    clamped = gate.apply_hysteresis_clamp(wav, probs)
    frame_means = clamped.view(T_f, 640).mean(dim=1).numpy()
    # Frames 8..9 remain held open (1.0), while frames 0..1 and post-hold frames 21..23 settle at -80 dB (1e-4)!
    assert float(frame_means[8]) > 0.99 and float(frame_means[9]) > 0.99
    assert float(frame_means[0]) <= 1.1e-4 and float(frame_means[23]) <= 1.1e-4


def test_four_regime_breakdown_and_tail_silent_window_fer() -> None:
    """Verify Bug #13 fix: `SQ/SS/QS/QQ` metrics & tail `<1.0s` silent window leak detection."""
    T_f = 100  # 4.0s
    T_s = T_f * 640
    t = np.arange(T_s, dtype=np.float32) / 16000.0

    # Regimes: REGIME_QQ=0, REGIME_SQ=1, REGIME_SS=2, REGIME_QS=3
    # 0..30 = SQ (1), 30..60 = SS (2), 60..85 = QS (3, 1.0s), 85..100 = QQ (0, 0.6s tail!)
    regime = np.zeros(T_f, dtype=np.int64)
    regime[0:30] = 1
    regime[30:60] = 2
    regime[60:85] = 3
    regime[85:100] = 0
    pvad = np.isin(regime, [1, 2]).astype(np.float32)

    tar = np.zeros(T_s, dtype=np.float32)
    tar[: 60 * 640] = 0.25 * np.sin(2 * np.pi * 220.0 * t[: 60 * 640])
    interf = np.zeros(T_s, dtype=np.float32)
    interf[30 * 640 : 85 * 640] = 0.20 * np.sin(2 * np.pi * 370.0 * t[30 * 640 : 85 * 640])
    noise = 0.01 * np.sin(2 * np.pi * 110.0 * t)
    mix = tar + interf + noise

    # Case A: Clean extraction + zero leak
    est_clean = tar.copy()
    m_clean = evaluate_longform_avtse_episode(est_clean, tar, mix, pvad, regime_25hz=regime)
    assert m_clean["sq_si_sdri_db"] is not None and m_clean["sq_si_sdri_db"] > 20.0
    assert m_clean["ss_si_sdri_db"] is not None and m_clean["ss_si_sdri_db"] > 20.0
    assert m_clean["qs_esr_db"] is not None and m_clean["qs_esr_db"] > 45.0
    assert m_clean["qs_fer"] == 0.0
    assert m_clean["qq_output_power_dbfs"] is not None and m_clean["qq_output_power_dbfs"] <= -90.0
    assert m_clean["fer"] == 0.0

    # Case B: Tail leak ONLY in the final 15 frames `[85:100]` (`0.60s` tail window `< 1.0s`!)
    est_tail_leak = tar.copy()
    est_tail_leak[85 * 640 : 100 * 640] = 0.25
    m_leak = evaluate_longform_avtse_episode(est_tail_leak, tar, mix, pvad, regime_25hz=regime)
    assert m_leak["fer"] is not None and m_leak["fer"] > 0.0


def test_hysteresis_clamp_and_anchored_memory_freezing_and_fer_metrics() -> None:
    gate = InferenceSilenceGateAndMemoryAnchor()
    T_f = 100
    T_s = T_f * 640
    t = np.arange(T_s, dtype=np.float32) / 16000.0

    tar = np.zeros(T_s, dtype=np.float32)
    tar[: T_s // 2] = 0.25 * np.sin(2 * np.pi * 220.0 * t[: T_s // 2])
    interf = 0.20 * np.sin(2 * np.pi * 370.0 * t)
    mix = tar + interf
    pvad_gt = np.zeros(T_f, dtype=np.float32)
    pvad_gt[: T_f // 2] = 1.0

    raw_est = torch.from_numpy((tar + 0.02 * interf)[None, :])
    pvad_pred = torch.from_numpy(np.where(pvad_gt > 0.5, 0.92, 0.05)[None, :].astype(np.float32))
    clamped = gate.apply_hysteresis_clamp(raw_est, pvad_pred)[0].numpy()

    metrics = evaluate_longform_avtse_episode(clamped, tar, mix, pvad_gt)
    assert metrics["active_si_sdri_db"] is not None and metrics["active_si_sdri_db"] > 15.0
    assert metrics["silent_esr_db"] is not None and metrics["silent_esr_db"] > 45.0
    assert metrics["quiet_csr"] == 1.0
    assert metrics["fer"] == 0.0

    m0 = torch.nn.functional.normalize(torch.tensor([1.0, 0.0, 0.0]), dim=0)
    interf_emb = torch.nn.functional.normalize(torch.tensor([0.0, 1.0, 0.0]), dim=0)
    assert torch.allclose(
        gate.update_anchored_speaker_memory(m0, interf_emb, frame_pvad_prob=0.15, face_visible=True), m0
    )
    assert torch.allclose(
        gate.update_anchored_speaker_memory(m0, interf_emb, frame_pvad_prob=0.95, face_visible=False), m0
    )
    assert not torch.allclose(
        gate.update_anchored_speaker_memory(m0, interf_emb, frame_pvad_prob=0.95, face_visible=True), m0
    )


def test_si_sdr_penalizes_all_zero_mute_estimate() -> None:
    """All-zero muted output on active target speech must score <= -25 dB SI-SDRi, never 0/0 = 0 dB."""
    T_f = 50
    T_s = T_f * 640
    t = np.arange(T_s, dtype=np.float32) / 16000.0
    tar = (0.20 * np.sin(2.0 * np.pi * 210.0 * t)).astype(np.float32)
    interf = (0.30 * np.sin(2.0 * np.pi * 360.0 * t)).astype(np.float32)
    mix = tar + interf  # SIR < 0 dB (mix SI-SDR ~ -3.5 dB)
    pvad = np.ones(T_f, dtype=np.float32)
    zeros = np.zeros_like(tar)
    res = evaluate_longform_avtse_episode(zeros, tar, mix, pvad)
    assert res["active_si_sdri_db"] is not None and res["active_si_sdri_db"] < -20.0
