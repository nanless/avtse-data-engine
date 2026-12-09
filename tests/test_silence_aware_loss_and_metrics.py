"""Unit tests for SilenceAwareAVTSELoss (including 100% Target-Absent batches!), memory gate & metrics."""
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
    B, T_f = 2, 100  # 4.0s
    T_s = T_f * 640

    # Case 1: Heterogeneous batch (first half active, second half silent)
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

    # Case 2: 100% Target-Absent (TA) batch where standard SI-SDR divides by 0 and explodes!
    tar_zero = torch.zeros((B, T_s), dtype=torch.float32)
    pvad_zero = torch.zeros((B, T_f), dtype=torch.float32)
    est_leak = (0.05 * torch.randn((B, T_s))).requires_grad_(True)
    logits_z = torch.randn((B, T_f), requires_grad=True)

    out_ta = criterion(est_leak, tar_zero, mix, pvad_zero, pred_pvad_logits_25hz=logits_z)
    assert torch.isfinite(out_ta["loss"])
    out_ta["loss"].backward()
    assert est_leak.grad is not None and torch.all(torch.isfinite(est_leak.grad))


def test_hysteresis_clamp_and_anchored_memory_freezing_and_fer_metrics() -> None:
    gate = InferenceSilenceGateAndMemoryAnchor()
    T_f = 100  # 4.0s
    T_s = T_f * 640
    t = np.arange(T_s, dtype=np.float32) / 16000.0

    tar = np.zeros(T_s, dtype=np.float32)
    tar[: T_s // 2] = 0.25 * np.sin(2 * np.pi * 220.0 * t[: T_s // 2])
    interf = 0.20 * np.sin(2 * np.pi * 370.0 * t)
    mix = tar + interf
    pvad_gt = np.zeros(T_f, dtype=np.float32)
    pvad_gt[: T_f // 2] = 1.0

    # Unclamped leak vs clamped clean output
    raw_est = torch.from_numpy((tar + 0.02 * interf)[None, :])
    pvad_pred = torch.from_numpy(np.where(pvad_gt > 0.5, 0.92, 0.05)[None, :].astype(np.float32))
    clamped = gate.apply_hysteresis_clamp(raw_est, pvad_pred)[0].numpy()

    metrics = evaluate_longform_avtse_episode(clamped, tar, mix, pvad_gt)
    assert metrics["active_si_sdri_db"] is not None and metrics["active_si_sdri_db"] > 15.0
    assert metrics["silent_esr_db"] is not None and metrics["silent_esr_db"] > 45.0
    assert metrics["quiet_csr"] == 1.0
    assert metrics["fer"] == 0.0

    # Anchored speaker memory MUST freeze when face is occluded OR pVAD < 0.78
    m0 = torch.nn.functional.normalize(torch.tensor([1.0, 0.0, 0.0]), dim=0)
    interf_emb = torch.nn.functional.normalize(torch.tensor([0.0, 1.0, 0.0]), dim=0)
    m_frozen1 = gate.update_anchored_speaker_memory(m0, interf_emb, frame_pvad_prob=0.15, face_visible=True)
    m_frozen2 = gate.update_anchored_speaker_memory(m0, interf_emb, frame_pvad_prob=0.95, face_visible=False)
    assert torch.allclose(m_frozen1, m0)
    assert torch.allclose(m_frozen2, m0)
    m_updated = gate.update_anchored_speaker_memory(m0, interf_emb, frame_pvad_prob=0.95, face_visible=True)
    assert not torch.allclose(m_updated, m0)
