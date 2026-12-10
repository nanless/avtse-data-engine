"""Regression tests for Fix 4: Natural-reverb preservation (RT60=0.60s, low C50/BAK) & true-defect rejection."""
from __future__ import annotations

import numpy as np
import scipy.signal as sig

from avtse_curator.audio.dsp import apply_20hz_highpass, estimate_bgm_accompaniment_enr_db
from avtse_curator.audio.onnx_models import DNSMOSScores
from avtse_curator.config import load_config
from avtse_curator.pipeline.quality_gates import VisualSpanGateMetrics, evaluate_five_stage_clean_gates


def _make_reverberant_clean_speech(rt60: float = 0.60, with_held_vowel: bool = True) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2026)
    sr, n_samp = 16000, 48000
    t = np.arange(n_samp, dtype=np.float64) / sr
    env = 0.30 + 0.70 * (0.5 * (1.0 - np.cos(2 * np.pi * 3.8 * t)))
    wav = (rng.standard_normal(n_samp) * 0.14 * env).astype(np.float64)
    if with_held_vowel:
        f0 = 158.0 * (1.0 + 0.012 * np.sin(2 * np.pi * 5.2 * t[16000:36000]))
        ph = 2 * np.pi * np.cumsum(f0) / sr
        vowel = sum((0.16 / k) * np.sin(k * ph) for k in range(1, 14))
        wav[16000:36000] += vowel
    ir_t = np.arange(int(rt60 * sr), dtype=np.float64) / sr
    rir = np.exp(-6.91 * ir_t / rt60) * rng.standard_normal(len(ir_t)) * 0.065
    rir[0] = 1.0
    rev = sig.fftconvolve(wav, rir, mode="full")[:n_samp].astype(np.float32)
    rev /= max(float(np.max(np.abs(rev))), 1e-6) / 0.45
    return rev, np.ones(75, dtype=bool)


def test_fix4_naturally_reverberant_speech_with_held_vowel_admitted_untouched() -> None:
    cfg = load_config().get("quality_gates")
    rev_wav, mask = _make_reverberant_clean_speech(rt60=0.60, with_held_vowel=True)
    bgm_db = estimate_bgm_accompaniment_enr_db(rev_wav, speech_mask_25hz=mask)
    assert bgm_db <= -18.0

    # Even with low C50 (5.5 dB) and reverb-penalized DNSMOS (BAK=3.15, OVRL=2.82), clip MUST be admitted untouched!
    dec, out_wav = evaluate_five_stage_clean_gates(
        rev_wav,
        speech_mask_25hz=mask,
        overlap_ratio=0.0,
        min_sliding_sv_cos=0.62,
        brouhaha_snr_db=21.0,
        brouhaha_c50_db=5.5,
        dnsmos=DNSMOSScores(sig=3.10, bak=3.15, ovrl=2.82, p808=3.05),
        gates_cfg=cfg,
    )
    assert dec.tier == "TIER_GOLD"
    assert dec.used_phase_mask_purifier is False
    assert dec.reject_reasons == []
    assert np.allclose(out_wav, apply_20hz_highpass(rev_wav))
    assert float(np.corrcoef(rev_wav, out_wav)[0, 1]) > 0.99


def test_fix4_true_defects_rejected_with_exact_canonical_tags() -> None:
    cfg = load_config().get("quality_gates")
    rev_wav, mask = _make_reverberant_clean_speech(rt60=0.45, with_held_vowel=False)
    dns = DNSMOSScores(3.3, 3.6, 3.1, 3.4)

    # (a) Silence / clipping / narrowband
    d_sil, _ = evaluate_five_stage_clean_gates(np.zeros_like(rev_wav), speech_mask_25hz=mask, overlap_ratio=0.0, min_sliding_sv_cos=0.70, dnsmos=dns, gates_cfg=cfg)
    assert "silent_or_short_speech" in d_sil.reject_reasons

    clipped = np.clip(rev_wav * 8.0, -1.0, 1.0)
    d_clp, _ = evaluate_five_stage_clean_gates(clipped, speech_mask_25hz=mask, overlap_ratio=0.0, min_sliding_sv_cos=0.70, dnsmos=dns, gates_cfg=cfg)
    assert "audio_clipping" in d_clp.reject_reasons

    sos_lp = sig.butter(8, 3400.0, btype="lowpass", fs=16000.0, output="sos")
    nb_wav = sig.sosfiltfilt(sos_lp, rev_wav).astype(np.float32)
    d_nb, _ = evaluate_five_stage_clean_gates(nb_wav, speech_mask_25hz=mask, overlap_ratio=0.0, min_sliding_sv_cos=0.70, dnsmos=dns, gates_cfg=cfg)
    assert "narrowband_audio" in d_nb.reject_reasons

    # (b) Cut error / A/V desync / Static-lip voiceover / Crosstalk / Loud BGM
    d_cut, _ = evaluate_five_stage_clean_gates(rev_wav, speech_mask_25hz=mask, overlap_ratio=0.0, min_sliding_sv_cos=0.70, dnsmos=dns, gates_cfg=cfg, visual_metrics=VisualSpanGateMetrics(span_has_cut=True))
    assert "cut_error" in d_cut.reject_reasons

    d_des, _ = evaluate_five_stage_clean_gates(rev_wav, speech_mask_25hz=mask, overlap_ratio=0.0, min_sliding_sv_cos=0.70, dnsmos=dns, gates_cfg=cfg, visual_metrics=VisualSpanGateMetrics(av_desync_detected=True, global_av_lag_frames=8))
    assert "av_desync" in d_des.reject_reasons

    d_vo, _ = evaluate_five_stage_clean_gates(rev_wav, speech_mask_25hz=mask, overlap_ratio=0.0, min_sliding_sv_cos=0.70, dnsmos=dns, gates_cfg=cfg, visual_metrics=VisualSpanGateMetrics(static_lip_voiceover=True))
    assert "static_lip_voiceover" in d_vo.reject_reasons

    t = np.arange(len(rev_wav), dtype=np.float32) / 16000.0
    chord = sum(0.08 * np.sin(2 * np.pi * f * t) for f in (261.63, 329.63, 392.0, 523.25, 659.25)).astype(np.float32)
    d_bgm, _ = evaluate_five_stage_clean_gates(rev_wav + chord, speech_mask_25hz=mask, overlap_ratio=0.08, min_sliding_sv_cos=0.70, dnsmos=dns, gates_cfg=cfg)
    assert "crosstalk_overlap" in d_bgm.reject_reasons
    assert "severe_background_interference" in d_bgm.reject_reasons
