"""Physical acoustic signal processing: 20Hz HPF, bandwidth verification, BGM ratio & Half-Hann fading."""
from __future__ import annotations

import math

import librosa
import numpy as np
import scipy.ndimage as ndi
import scipy.signal as sig


def apply_20hz_highpass(wav_16k: np.ndarray, cutoff_hz: float = 20.0, sr: int = 16000) -> np.ndarray:
    """Zero-phase 4th-order Butterworth high-pass filter removing infrasonic rumble & DC offset."""
    arr = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    if arr.size < 64 or cutoff_hz <= 0.0:
        return arr.copy()
    sos = sig.butter(4, float(cutoff_hz), btype="highpass", fs=float(sr), output="sos")
    filtered = sig.sosfiltfilt(sos, arr.astype(np.float64))
    return np.ascontiguousarray(filtered, dtype=np.float32)


def compute_clipping_ratio(wav: np.ndarray, clip_thresh: float = 0.995) -> float:
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(np.mean(np.abs(arr) >= float(clip_thresh)))


def estimate_effective_bandwidth_hz(wav_16k: np.ndarray, sr: int = 16000, rolloff_db: float = -38.0) -> float:
    """Scale-invariant Welch PSD effective upper cutoff frequency detector (catches fake-16kHz upsampled 8kHz)."""
    arr = np.asarray(wav_16k, dtype=np.float64).reshape(-1)
    if arr.size < 512:
        return 0.0
    rms = float(np.sqrt(np.mean(arr**2)))
    if rms < 1e-7:
        return 0.0
    normed = arr / rms
    freqs, pxx = sig.welch(normed, fs=float(sr), nperseg=min(1024, arr.size))
    ref_mask = (freqs >= 300.0) & (freqs <= 3200.0)
    if not np.any(ref_mask):
        return 0.0
    ref_db = 10.0 * math.log10(float(np.mean(pxx[ref_mask])) + 1e-14)
    pxx_db = 10.0 * np.log10(pxx + 1e-14)
    active_bins = freqs[pxx_db >= (ref_db + float(rolloff_db))]
    if active_bins.size == 0:
        return 0.0
    return round(float(np.max(active_bins)), 1)


def estimate_bgm_accompaniment_enr_db(
    wav_16k: np.ndarray,
    speech_mask_25hz: np.ndarray | None = None,
    sr: int = 16000,
) -> float:
    """Estimate background music / non-speech accompaniment energy ratio `ENR_inst` (dB).

    Combines:
      1. Interior non-speech pause residual floor (eroded by 1 video frame = 40ms from
         speech onset/offset transitions to avoid consonant tail leakage), and
      2. Tonal horizontal-ridge harmonic accompaniment decomposition (`>510ms` temporal
         persistence standing prominently above the local `~530Hz` vertical spectral floor),
         catching continuous background music chords/drones (`>-22 dB`) even during uninterrupted speech
         without false-triggering on broadband speech formants or unvoiced fricatives.
    """
    arr = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    if arr.size < 1600:
        return 0.0

    stft = librosa.stft(arr, n_fft=512, hop_length=160, win_length=400)
    mag = np.abs(stft)
    n_frames_stft = mag.shape[1]
    t_win = min(51, n_frames_stft if n_frames_stft % 2 == 1 else max(1, n_frames_stft - 1))
    # 1) Temporal median (~510ms) isolates sustained stationary lines vs transient speech syllables (~150-250ms)
    sustained_horiz = sig.medfilt2d(mag, kernel_size=(1, max(3, t_win)))
    # 2) Vertical median (17 bins ≈ 531Hz) estimates broadband spectral envelope;
    #    subtracting 1.4x vertical floor leaves only narrowband tonal harmonic BGM ridges/chords/drones.
    broadband_floor = sig.medfilt2d(sustained_horiz, kernel_size=(17, 1))
    tonal_ridge = np.minimum(mag, np.maximum(sustained_horiz - 1.40 * broadband_floor, 0.0))

    vocal_energy = float(np.sum(np.maximum(mag - tonal_ridge, 0.0) ** 2)) + 1e-10
    inst_energy = float(np.sum(tonal_ridge**2)) + 1e-14
    tonal_enr = float(np.clip(10.0 * math.log10(inst_energy / vocal_energy), -60.0, 0.0))

    if speech_mask_25hz is not None and len(speech_mask_25hz) > 0:
        spf = sr // 25
        n_f = min(len(speech_mask_25hz), len(arr) // spf)
        if n_f >= 4:
            frames = arr[: n_f * spf].reshape(n_f, spf)
            sp_m = speech_mask_25hz[:n_f].astype(bool)
            # Dilate speech mask by 1 frame (40ms) on each boundary when measuring pause floor
            sp_dilated = ndi.binary_dilation(sp_m, iterations=1)
            ns_interior = ~sp_dilated
            ns_m = ns_interior if np.any(ns_interior) else (~sp_m)
            if np.any(sp_m) and np.any(ns_m):
                p_sp = float(np.mean(frames[sp_m].astype(np.float64) ** 2)) + 1e-10
                p_ns = float(np.mean(frames[ns_m].astype(np.float64) ** 2)) + 1e-14
                pause_enr = float(np.clip(10.0 * math.log10(p_ns / p_sp), -60.0, 0.0))
                return round(float(max(pause_enr, tonal_enr)), 2)

    # Pure continuous speech clip with no pauses: combine 10th-percentile frame floor with tonal BGM ridge detector
    hop = 160
    n_h = len(arr) // hop
    fr_e = np.mean(arr[: n_h * hop].reshape(n_h, hop).astype(np.float64) ** 2, axis=1) + 1e-14
    p90 = float(np.percentile(fr_e, 90))
    p10 = float(np.percentile(fr_e, 10))
    floor_db = float(np.clip(10.0 * math.log10(p10 / max(p90, 1e-10)), -60.0, 0.0))
    return round(float(max(floor_db, tonal_enr)), 2)


def apply_half_hann_fade(
    wav: np.ndarray,
    *,
    fade_ms: float = 20.0,
    sr: int = 16000,
    fade_in: bool = True,
    fade_out: bool = True,
) -> np.ndarray:
    """Apply smooth raised-cosine (`Half-Hann`) boundary ramps eliminating click shortcut artifacts."""
    out = np.asarray(wav, dtype=np.float32).reshape(-1).copy()
    n_fade = min(len(out) // 2, max(1, int(round(float(fade_ms) * 1e-3 * sr))))
    if n_fade <= 1:
        return out
    t = np.linspace(0.0, math.pi / 2.0, n_fade, dtype=np.float32)
    ramp_in = np.sin(t) ** 2
    if fade_in:
        out[:n_fade] *= ramp_in
    if fade_out:
        out[-n_fade:] *= ramp_in[::-1]
    return out
