"""Regression tests for Fix 1: Reverberation-immune 25Hz VAD/Overlap & Dual-Scale Island SV Trajectory."""
from __future__ import annotations

import numpy as np

from avtse_curator.audio.onnx_models import pool_10ms_probs_to_25hz_vad_and_overlap
from avtse_curator.pipeline.state_machine import compute_two_pass_voiceprint_trajectory


class _DeterministicReDimNet2Mock:
    """Deterministic 192-D speaker encoder reproducing pause dilution & phonetic variance."""

    def __init__(self, dim: int = 192, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.standard_normal((dim, 5)).astype(np.float64))
        self.u_a = q[:, 0].astype(np.float32)
        self.u_p1 = q[:, 1].astype(np.float32)
        self.u_p2 = q[:, 2].astype(np.float32)
        self.u_b = (0.14 * q[:, 0] + np.sqrt(1.0 - 0.14**2) * q[:, 3]).astype(np.float32)
        self.u_n = q[:, 4].astype(np.float32)
        n = np.arange(640, dtype=np.float32) / 16000.0
        self.c = np.stack([np.sin(2 * np.pi * f * n) for f in (250.0, 450.0, 650.0, 850.0, 1050.0)], axis=0)
        self.c /= np.linalg.norm(self.c, axis=1, keepdims=True)

    def frame(self, spk_a: float = 0.0, p1: float = 0.0, p2: float = 0.0, spk_b: float = 0.0, noise: float = 0.02) -> np.ndarray:
        w = np.array([spk_a, p1, p2, spk_b, noise], dtype=np.float32)
        return (w @ self.c).astype(np.float32)

    def embed_segments(self, segments: list[np.ndarray]) -> np.ndarray:
        outs = []
        for wav in segments:
            nb = max(1, len(wav) // 640)
            blks = wav[: nb * 640].reshape(nb, 640)
            nblks = blks / np.sqrt(np.mean(blks**2, axis=1, keepdims=True) + 1e-6)
            m = (nblks @ self.c.T).mean(axis=0)
            v = m[0] * self.u_a + m[1] * self.u_p1 + m[2] * self.u_p2 + m[3] * self.u_b + 1.35 * m[4] * self.u_n
            outs.append((v / max(float(np.linalg.norm(v)), 1e-8)).astype(np.float32))
        return np.stack(outs, axis=0)


def test_fix1_reverb_10ms_spikes_ignored_while_true_2speaker_crosstalk_caught() -> None:
    T = 80
    logits = np.full((4 * T, 8), -3.5, dtype=np.float32)
    logits[20:162, 0] = 2.6
    logits[162:300, 1] = 2.6  # Mid-frame slot handover at frame 40
    for idx, sub in enumerate(range(25, 295, 4)):
        logits[sub, 2 + (idx % 6)] = 0.70  # Isolated 10ms late-reverb reflection spikes

    probs = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    p_vad, p_ovl = pool_10ms_probs_to_25hz_vad_and_overlap(probs, T)
    assert float(p_ovl.max()) < 0.25
    assert float(p_vad[40]) > 0.85

    logits_xt = logits.copy()
    logits_xt[100:120, 3] = 1.5  # 200ms (5 frames) genuine 2-speaker overlap
    probs_xt = (1.0 / (1.0 + np.exp(-logits_xt))).astype(np.float32)
    _, p_ovl_xt = pool_10ms_probs_to_25hz_vad_and_overlap(probs_xt, T)
    assert bool(np.all(p_ovl_xt[25:30] >= 0.75))


def test_fix1_multiphrase_single_speaker_with_pauses_enrolled_without_pause_dilution() -> None:
    sv = _DeterministicReDimNet2Mock()
    T = 150
    phrases = [(0, 28, 0.90, 0.25), (46, 72, -0.85, 0.70), (92, 118, 0.30, -1.05), (132, 146, -0.55, -0.80)]
    frames, p_vad = [], np.full(T, 0.04, dtype=np.float32)
    for t in range(T):
        hit = [(p1, p2) for a, b, p1, p2 in phrases if a <= t < b]
        if hit:
            frames.append(sv.frame(spk_a=1.0, p1=hit[0][0], p2=hit[0][1], noise=0.10))
            p_vad[t] = 0.92
        else:
            frames.append(sv.frame(noise=0.03))
    wav = np.concatenate(frames)
    s_sv, proto, plat_ok, active_p10 = compute_two_pass_voiceprint_trajectory(
        wav,
        sv,
        m_vis=np.ones(T, dtype=bool),
        p_vad=p_vad,
        p_ovl=np.full(T, 0.05, dtype=np.float32),
        p_asd=np.where(p_vad > 0.5, 0.85, 0.10).astype(np.float32),
        p_asd_other=np.zeros(T, dtype=np.float32),
        p_sync=np.full(T, 0.78, dtype=np.float32),
        fsm_cfg={},
    )
    assert plat_ok is True
    assert 0.50 <= active_p10 < 0.78
    assert float(np.min(s_sv[p_vad >= 0.45])) >= 0.45
    assert float(np.linalg.norm(proto)) > 0.99


def test_fix1_zero_gap_and_pause_separated_speaker_switches_vetoed() -> None:
    sv = _DeterministicReDimNet2Mock()
    T = 125
    frames, p_vad, vis = [], np.full(T, 0.03, dtype=np.float32), np.ones(T, dtype=bool)
    for t in range(T):
        if 0 <= t < 60:
            frames.append(sv.frame(spk_a=1.0, p1=0.25, noise=0.08))
            p_vad[t] = 0.94
        elif 60 <= t < 75:  # 0.60s zero-gap speaker switch
            frames.append(sv.frame(spk_b=1.0, p2=0.20, noise=0.08))
            p_vad[t], vis[t] = 0.91, False
        elif 90 <= t < 115:  # 1.00s pause-separated speaker switch
            frames.append(sv.frame(spk_b=1.0, p1=-0.20, noise=0.08))
            p_vad[t], vis[t] = 0.90, False
        else:
            frames.append(sv.frame(noise=0.02))
    wav = np.concatenate(frames)
    s_sv, _, plat_ok, _ = compute_two_pass_voiceprint_trajectory(
        wav,
        sv,
        m_vis=vis,
        p_vad=p_vad,
        p_ovl=np.zeros(T, dtype=np.float32),
        p_asd=np.where(vis & (p_vad > 0.5), 0.86, 0.10).astype(np.float32),
        p_asd_other=np.zeros(T, dtype=np.float32),
        p_sync=np.where(vis, 0.75, 0.15).astype(np.float32),
        fsm_cfg={},
    )
    assert plat_ok is False
    assert float(s_sv[60:75].mean()) < 0.36
    assert float(s_sv[90:115].mean()) < 0.30
