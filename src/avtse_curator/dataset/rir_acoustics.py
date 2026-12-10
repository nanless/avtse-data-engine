"""Shared-Room Multi-Source Impulse Response (RIR) Simulator & Early-Reflection Target Splitter.

Fixes two subtle acoustic-visual alignment & loudness bugs in RIR convolution:
  1. Bounds direct-path arrival delay to `<= 32` samples (`2.0 ms`) by trimming excess pre-arrival
     air-propagation dead-time on `target_rir_full` & `target_rir_early`, preventing uncompensated
     20-30ms acoustic lag relative to 25fps lip frames while preserving exact inter-reflection spacing.
  2. Normalizes both `target_rir_full` and `target_rir_early` by `||target_rir_early||_2` so the
     supervised target `y_target = h_early * s_dry` retains consistent physical energy (`0 dB` gain
     reference) across varying room dimensions and `RT60` values.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.signal as sig


@dataclass
class RoomRIRBundle:
    rt60_s: float
    target_rir_full: np.ndarray    # float32 (L_rir,) normalized by ||h_early||_2
    target_rir_early: np.ndarray   # float32 (L_rir,) zeroed after direct_idx + early_ms, ||h_early||_2 == 1
    interferer_rirs: list[np.ndarray]

    @property
    def target_rir_full_unit(self) -> np.ndarray:
        """Unit-energy full target RIR (`||h_full_unit||_2 == 1.0`) for `preserve_full` natural-reverb mode."""
        h = self.target_rir_full.astype(np.float64)
        n = max(float(np.linalg.norm(h)), 1e-8)
        return (h / n).astype(np.float32)


def estimate_rt60_from_c50_db(c50_db: float) -> float:
    """Estimate equivalent room RT60 (seconds) from clarity C50 (dB) via Sabine exponential decay.

    `C50 = 10 * log10((1 - exp(-13.8155 * 0.05 / RT60)) / exp(-13.8155 * 0.05 / RT60))`
    `=> RT60 = 0.69078 / ln(1 + 10^(C50 / 10))`. Clamped to realistic indoor `[0.15, 0.90]` s.
    """
    c50 = float(np.clip(c50_db, -10.0, 40.0))
    rt60 = 0.69078 / float(np.log1p(10.0 ** (c50 / 10.0)))
    return round(float(np.clip(rt60, 0.15, 0.90)), 3)


def _align_and_split_target_rir(
    raw_rir: np.ndarray,
    *,
    early_samps: int,
    max_direct_lead_samps: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Bound pre-direct propagation dead-time to `<= 2ms` and normalize to unit early-reflection L2 norm."""
    h = np.asarray(raw_rir, dtype=np.float64).reshape(-1)
    direct_idx = int(np.argmax(np.abs(h)))
    if direct_idx > max_direct_lead_samps:
        trim = direct_idx - max_direct_lead_samps
        h = h[trim:]
        direct_idx = max_direct_lead_samps

    h_early = np.zeros_like(h)
    end_e = min(len(h), direct_idx + int(early_samps))
    h_early[:end_e] = h[:end_e]

    early_norm = max(float(np.linalg.norm(h_early)), 1e-8)
    return (h / early_norm).astype(np.float32), (h_early / early_norm).astype(np.float32)


def _analytical_room_rir(
    rng: np.random.Generator,
    rt60_s: float,
    n_interferers: int,
    sr: int = 16000,
    early_ms: float = 50.0,
) -> RoomRIRBundle:
    """Fast deterministic Sabine decaying image-tap RIR generator when `pyroomacoustics` is absent."""
    rir_len = max(round(rt60_s * sr), int(0.12 * sr))
    early_samps = round(early_ms * 1e-3 * sr)

    def _make_raw(dist_m: float) -> np.ndarray:
        d_idx = max(16, round((dist_m / 343.0) * sr))
        h = np.zeros(rir_len + d_idx, dtype=np.float64)
        h[d_idx] = 1.0
        n_early = int(rng.integers(8, 16))
        for _ in range(n_early):
            off = int(rng.integers(int(0.003 * sr), max(int(0.004 * sr), early_samps)))
            att = float(rng.uniform(0.12, 0.45)) * (1.0 if rng.random() > 0.5 else -1.0)
            if d_idx + off < len(h):
                h[d_idx + off] += att * np.exp(-6.9078 * (off / sr) / max(rt60_s, 0.08))
        t_tail = np.arange(len(h) - d_idx, dtype=np.float64) / float(sr)
        decay = 0.08 * np.exp(-6.9078 * t_tail / max(rt60_s, 0.08))
        tail_noise = rng.standard_normal(len(t_tail)) * decay
        tail_noise[0] = 0.0
        h[d_idx:] += tail_noise
        return h

    max_lead = max(1, int(round(0.002 * sr)))
    h_tar, h_early = _align_and_split_target_rir(
        _make_raw(float(rng.uniform(0.8, 2.5))), early_samps=early_samps, max_direct_lead_samps=max_lead
    )
    interfs: list[np.ndarray] = []
    for _ in range(n_interferers):
        ri = _make_raw(float(rng.uniform(1.0, 3.8)))
        ri /= max(float(np.linalg.norm(ri)), 1e-8)
        interfs.append(ri.astype(np.float32))

    return RoomRIRBundle(
        rt60_s=round(rt60_s, 3),
        target_rir_full=h_tar,
        target_rir_early=h_early,
        interferer_rirs=interfs,
    )


def sample_shared_room_rirs(
    rng: np.random.Generator,
    *,
    n_interferers: int = 1,
    rt60_range_s: tuple[float, float] = (0.15, 0.70),
    early_reflection_ms: float = 50.0,
    sr: int = 16000,
) -> RoomRIRBundle:
    """Simulate a 3D shoebox room via `pyroomacoustics` ISM and split direct + 50ms early target RIR."""
    rt60 = float(rng.uniform(float(rt60_range_s[0]), float(rt60_range_s[1])))
    early_samps = round(float(early_reflection_ms) * 1e-3 * sr)

    try:
        import pyroomacoustics as pra

        room_dim = [
            float(rng.uniform(4.0, 8.5)),
            float(rng.uniform(3.5, 7.5)),
            float(rng.uniform(2.6, 3.6)),
        ]
        e_absorption, max_order = pra.inverse_sabine(rt60, room_dim)
        max_order = min(int(max_order), 12)
        room = pra.ShoeBox(
            room_dim,
            fs=sr,
            materials=pra.Material(e_absorption),
            max_order=max_order,
        )
        mic_loc = np.array(
            [
                rng.uniform(1.2, room_dim[0] - 1.2),
                rng.uniform(1.2, room_dim[1] - 1.2),
                rng.uniform(1.1, 1.7),
            ]
        )
        room.add_microphone_array(mic_loc[:, None])

        for _ in range(1 + int(n_interferers)):
            src_loc = [
                float(rng.uniform(0.6, room_dim[0] - 0.6)),
                float(rng.uniform(0.6, room_dim[1] - 0.6)),
                float(rng.uniform(1.2, 1.85)),
            ]
            room.add_source(src_loc)

        room.compute_rir()
        rirs = [np.asarray(room.rir[0][k], dtype=np.float32) for k in range(1 + int(n_interferers))]
        max_lead = max(1, int(round(0.002 * sr)))
        h_tar, h_early = _align_and_split_target_rir(
            rirs[0], early_samps=early_samps, max_direct_lead_samps=max_lead
        )
        h_interfs = [
            (r / max(float(np.linalg.norm(r)), 1e-8)).astype(np.float32)
            for r in rirs[1:]
        ]
        return RoomRIRBundle(
            rt60_s=round(rt60, 3),
            target_rir_full=h_tar,
            target_rir_early=h_early,
            interferer_rirs=h_interfs,
        )
    except Exception:
        return _analytical_room_rir(
            rng, rt60_s=rt60, n_interferers=int(n_interferers), sr=sr, early_ms=early_reflection_ms
        )


def convolve_rir_same_length(signal_1d: np.ndarray, rir_1d: np.ndarray) -> np.ndarray:
    """FFT convolution preserving causal onset alignment and exact `len(signal_1d)` length."""
    x = np.asarray(signal_1d, dtype=np.float32).reshape(-1)
    h = np.asarray(rir_1d, dtype=np.float32).reshape(-1)
    if x.size == 0 or h.size == 0:
        return x.copy()
    y = sig.fftconvolve(x, h, mode="full")[: len(x)]
    return np.ascontiguousarray(y, dtype=np.float32)
