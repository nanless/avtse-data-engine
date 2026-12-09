"""Unit tests for physical DSP, phase-preserving purifier, and 5-stage clean admission gates."""
from __future__ import annotations

import numpy as np
import scipy.signal as sig

from avtse_curator.audio.dsp import (
    apply_20hz_highpass,
    apply_half_hann_fade,
    compute_clipping_ratio,
    estimate_bgm_accompaniment_enr_db,
    estimate_effective_bandwidth_hz,
)
from avtse_curator.audio.mask_purifier import purify_phase_preserving_wiener
from avtse_curator.audio.onnx_models import DNSMOSScores, l2_normalize
from avtse_curator.config import load_config
from avtse_curator.pipeline.quality_gates import evaluate_five_stage_clean_gates


def test_20hz_hpf_removes_dc_and_infrasound() -> None:
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    raw = 0.35 + 0.40 * np.sin(2 * np.pi * 5.0 * t) + 0.20 * np.sin(2 * np.pi * 440.0 * t)
    filtered = apply_20hz_highpass(raw, cutoff_hz=20.0, sr=sr)
    assert abs(float(np.mean(filtered))) < 1e-3
    assert float(np.std(filtered)) < 0.16


def test_effective_bandwidth_distinguishes_true_16k_vs_upsampled_8k() -> None:
    rng = np.random.default_rng(7)
    sr = 16000
    fullband = rng.standard_normal(sr * 2).astype(np.float32) * 0.1
    bw_full = estimate_effective_bandwidth_hz(fullband, sr=sr)
    assert bw_full >= 7400.0

    sos_lp = sig.butter(8, 3600.0, btype="lowpass", fs=sr, output="sos")
    narrow = sig.sosfiltfilt(sos_lp, fullband).astype(np.float32)
    bw_narrow = estimate_effective_bandwidth_hz(narrow, sr=sr)
    assert bw_narrow < 4500.0


def test_half_hann_fade_zeros_endpoints() -> None:
    ones = np.ones(16000, dtype=np.float32)
    faded = apply_half_hann_fade(ones, fade_ms=20.0, sr=16000)
    assert abs(float(faded[0])) < 1e-6
    assert abs(float(faded[-1])) < 1e-6
    assert abs(float(faded[8000]) - 1.0) < 1e-6
    assert compute_clipping_ratio(ones * 0.5) == 0.0
    assert compute_clipping_ratio(np.array([], dtype=np.float32)) == 0.0


def test_dsp_empty_short_and_silent_boundaries() -> None:
    tiny = np.zeros(16, dtype=np.float32)
    assert apply_20hz_highpass(tiny).shape == (16,)
    assert estimate_effective_bandwidth_hz(tiny) == 0.0
    assert estimate_effective_bandwidth_hz(np.zeros(4096, dtype=np.float32)) == 0.0
    assert estimate_bgm_accompaniment_enr_db(tiny) == 0.0
    assert purify_phase_preserving_wiener(tiny).shape == (16,)
    assert apply_half_hann_fade(np.ones(2, dtype=np.float32), fade_ms=20.0).shape == (2,)

    # l2_normalize NaN/zero guard
    bad_vec = np.array([np.nan, 1.0, 0.0], dtype=np.float32)
    assert np.all(l2_normalize(bad_vec) == 0.0)
    batch_vecs = np.array([[3.0, 4.0], [0.0, 0.0], [np.inf, 1.0]], dtype=np.float32)
    normed = l2_normalize(batch_vecs)
    assert np.allclose(normed[0], [0.6, 0.8])
    assert np.all(normed[1] == 0.0) and np.all(normed[2] == 0.0)


def test_phase_preserving_wiener_retains_exact_length_and_phase() -> None:
    rng = np.random.default_rng(11)
    t = np.arange(32000, dtype=np.float32) / 16000.0
    speech = np.zeros_like(t)
    speech[8000:24000] = 0.25 * np.sin(2 * np.pi * 300.0 * t[8000:24000])
    noisy = speech + 0.015 * rng.standard_normal(len(t)).astype(np.float32)
    mask_25hz = np.zeros(50, dtype=bool)
    mask_25hz[12:38] = True
    clean = purify_phase_preserving_wiener(noisy, speech_mask_25hz=mask_25hz)
    assert clean.shape == noisy.shape
    corr = float(np.corrcoef(speech[9000:23000], clean[9000:23000])[0, 1])
    assert corr > 0.98


def test_bgm_detector_catches_continuous_music_bed_during_speech() -> None:
    rng = np.random.default_rng(42)
    sr = 16000
    t = np.arange(48000, dtype=np.float32) / sr
    env = 0.5 * (1.0 - np.cos(2 * np.pi * 4.0 * t[6400:41600]))
    clean = np.zeros(48000, dtype=np.float32)
    clean[6400:41600] = (rng.standard_normal(35200).astype(np.float32) * 0.18) * env
    clean += rng.standard_normal(48000).astype(np.float32) * 0.0002
    mask_25hz = np.zeros(75, dtype=bool)
    mask_25hz[10:65] = True

    clean_enr = estimate_bgm_accompaniment_enr_db(clean, speech_mask_25hz=mask_25hz, sr=sr)
    assert clean_enr <= -26.0

    chord = (
        np.sin(2 * np.pi * 261.63 * t)
        + np.sin(2 * np.pi * 329.63 * t)
        + np.sin(2 * np.pi * 392.00 * t)
        + np.sin(2 * np.pi * 523.25 * t)
    ).astype(np.float32)
    with_bgm = clean.copy()
    with_bgm[6400:41600] += 0.035 * chord[6400:41600]
    bgm_enr = estimate_bgm_accompaniment_enr_db(with_bgm, speech_mask_25hz=mask_25hz, sr=sr)
    assert bgm_enr > -20.0


def test_five_stage_gates_tier_gold_silver_sv_veto_and_reject() -> None:
    cfg = load_config()
    gates_cfg = cfg.get("quality_gates")
    rng = np.random.default_rng(99)
    sr = 16000
    t = np.arange(48000, dtype=np.float32) / sr
    wav = np.zeros(48000, dtype=np.float32)
    syllable_env = 0.25 + 0.75 * (0.5 * (1.0 - np.cos(2 * np.pi * 4.0 * t[6400:41600])))
    wav[6400:41600] = (rng.standard_normal(35200).astype(np.float32) * 0.16) * syllable_env
    wav += rng.standard_normal(48000).astype(np.float32) * 0.0002
    mask_25hz = np.zeros(75, dtype=bool)
    mask_25hz[10:65] = True

    # 1. Gold admission
    dec_gold, out_gold = evaluate_five_stage_clean_gates(
        wav,
        speech_mask_25hz=mask_25hz,
        overlap_ratio=0.0,
        min_sliding_sv_cos=0.88,
        brouhaha_snr_db=31.0,
        brouhaha_c50_db=24.0,
        dnsmos=DNSMOSScores(sig=3.62, bak=4.22, ovrl=3.48, p808=3.90),
        gates_cfg=gates_cfg,
    )
    assert dec_gold.tier == "TIER_GOLD"
    assert not dec_gold.used_phase_mask_purifier
    assert len(out_gold) == len(wav)

    # 2. Silver admission
    dec_silv, _ = evaluate_five_stage_clean_gates(
        wav,
        speech_mask_25hz=mask_25hz,
        overlap_ratio=0.01,
        min_sliding_sv_cos=0.79,
        brouhaha_snr_db=20.5,
        brouhaha_c50_db=14.5,
        dnsmos=DNSMOSScores(sig=3.35, bak=3.92, ovrl=3.26, p808=3.55),
        gates_cfg=gates_cfg,
    )
    assert dec_silv.tier == "TIER_SILVER"
    assert dec_silv.used_phase_mask_purifier

    # 3. Silver vetoed when post-purification voiceprint cosine drops below 0.85!
    class _OrthogonalMockSV:
        def embed_segments(self, segs):
            _ = segs
            return np.array([[1.0, 0.0], [0.5, 0.866]], dtype=np.float32)

    dec_veto, _ = evaluate_five_stage_clean_gates(
        wav,
        speech_mask_25hz=mask_25hz,
        overlap_ratio=0.01,
        min_sliding_sv_cos=0.79,
        brouhaha_snr_db=20.5,
        brouhaha_c50_db=14.5,
        dnsmos=DNSMOSScores(sig=3.35, bak=3.92, ovrl=3.26, p808=3.55),
        gates_cfg=gates_cfg,
        sv_embedder=_OrthogonalMockSV(),
    )
    assert dec_veto.tier == "REJECTED"
    assert any("purified_sv" in r for r in dec_veto.reject_reasons)
