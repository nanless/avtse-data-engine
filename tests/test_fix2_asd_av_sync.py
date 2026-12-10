"""Regression tests for Fix 2: Continuous/reverberant A/V sync, global lag desync & static-lip voiceover."""
from __future__ import annotations

import numpy as np
import scipy.signal as sig

from avtse_curator.visual.asd_sync import score_multicontext_asd_and_sync
from avtse_curator.visual.cropper import StabilizedVisualTrack
from avtse_curator.visual.face_tracker import TrackedClipFaces


def _synth_av(T: int = 150, shift_frames: int = 0, static_lips: bool = False, reverb: bool = True, pause: bool = False):
    rng = np.random.default_rng(123)
    t25 = np.arange(T, dtype=np.float64) / 25.0
    phrase_gate = np.clip(0.65 + 0.55 * np.sin(2 * np.pi * 0.65 * t25) + 0.35 * np.cos(2 * np.pi * 1.15 * t25), 0.05, 1.0)
    syll = np.clip(0.50 + 0.50 * np.sin(2 * np.pi * 3.6 * t25 + 0.9 * np.sin(2 * np.pi * 0.8 * t25)), 0.0, 1.0)
    env = (phrase_gate * syll).astype(np.float64)
    if pause:
        env[65:78] = 0.0
    aud_e = np.roll(env, shift_frames)
    if shift_frames > 0:
        aud_e[:shift_frames] = 0.0
    t16 = np.arange(T * 640, dtype=np.float64) / 16000.0
    carrier = 0.22 * (np.sin(2 * np.pi * 420.0 * t16) + 0.6 * np.sin(2 * np.pi * 1150.0 * t16))
    wav = (carrier * np.repeat(aud_e, 640) + 0.002 * rng.standard_normal(T * 640)).astype(np.float32)
    if reverb:
        ir_t = np.arange(int(0.55 * 16000), dtype=np.float64) / 16000.0
        rir = np.exp(-6.9 * ir_t / 0.55) * rng.standard_normal(len(ir_t)) * 0.04
        rir[0] = 1.0
        wav = sig.fftconvolve(wav, rir, mode="full")[: len(wav)].astype(np.float32)
    mar = np.full(T, 0.03, dtype=np.float32) if static_lips else (0.03 + 0.26 * env).astype(np.float32)
    mouth = np.full((T, 88, 88), 145, dtype=np.uint8)
    if not static_lips:
        for i in range(T):
            mouth[i, 30:58, 24:64] = int(145 - 95 * env[i])
    pres = np.ones(T, dtype=bool)
    tr = TrackedClipFaces(T, 120, 160, pres, [None] * T, [[] for _ in range(T)])
    vt = StabilizedVisualTrack(np.full((T, 112, 112, 3), 120, dtype=np.uint8), mouth, pres, mar, np.abs(np.gradient(mar)).astype(np.float32))
    return np.full((T, 120, 160, 3), 120, dtype=np.uint8), wav, tr, vt


def test_fix2_continuous_95pct_duty_reverberant_speech_high_sync_zero_desync() -> None:
    fr, wav, tr, vt = _synth_av(T=150, shift_frames=0, static_lips=False, reverb=True)
    res = score_multicontext_asd_and_sync(fr, wav, tr, vt)
    assert res.av_desync_detected is False
    assert res.static_lip_voiceover is False
    assert abs(res.global_av_lag_frames) <= 2
    assert float(np.mean(res.p_sync[15:135])) >= 0.65
    assert float(np.mean(res.p_asd_target[15:135])) >= 0.60


def test_fix2_shifted_320ms_audio_flagged_as_av_desync() -> None:
    fr, wav, tr, vt = _synth_av(T=150, shift_frames=8, static_lips=False, reverb=True)
    res = score_multicontext_asd_and_sync(fr, wav, tr, vt)
    assert res.av_desync_detected is True
    assert abs(res.global_av_lag_frames - 8) <= 1
    assert float(np.mean(res.p_sync)) < 0.25


def test_fix2_static_lip_voiceover_broll_flagged() -> None:
    fr, wav, tr, vt = _synth_av(T=150, shift_frames=0, static_lips=True, reverb=False)
    res = score_multicontext_asd_and_sync(fr, wav, tr, vt)
    assert res.static_lip_voiceover is True
    assert float(np.mean(res.p_asd_target)) < 0.15


def test_fix2_natural_breathing_pause_does_not_collapse_sync() -> None:
    fr, wav, tr, vt = _synth_av(T=150, shift_frames=0, static_lips=False, reverb=True, pause=True)
    res = score_multicontext_asd_and_sync(fr, wav, tr, vt)
    assert res.av_desync_detected is False
    assert res.static_lip_voiceover is False
    assert float(np.mean(res.p_sync[15:60])) >= 0.60
    assert float(np.mean(res.p_sync[82:135])) >= 0.60
