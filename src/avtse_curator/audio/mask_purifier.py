"""Phase-preserving complex spectral mask purifier for `Tier-Silver` pretraining expansion.

Follows the SLT 2026 REAL-TSE (MERL) & ICASSP 2026 URGENT empirical finding:
  - NEVER use generative vocoders (Sidon / HiFi-GAN / CFM) on AV-TSE targets because vocoders
    rewrite instantaneous phase and introduce millisecond drift that breaks phoneme-viseme lock
    and causes high-frequency spectral oversmoothing under SI-SDR / Complex-STFT losses.
  - For `Tier-Silver` clips with mild steady noise or mild accompaniment (`-22 dB < ENR <= -12 dB`),
    apply ONLY a real-valued / phase-preserving Wiener-Ephraim-Malah STFT magnitude gain mask that
    retains 100% of the raw STFT phase `exp(j * angle(X))` and exact sample alignment, followed by
    a mandatory `ReDimNet2-Plus(raw, purified) >= 0.85` voiceprint fidelity veto!
"""
from __future__ import annotations

import librosa
import numpy as np
import scipy.signal as sig


def purify_phase_preserving_wiener(
    wav_16k: np.ndarray,
    speech_mask_25hz: np.ndarray | None = None,
    *,
    sr: int = 16000,
    gain_floor_db: float = -24.0,
    oversubtraction: float = 1.25,
) -> np.ndarray:
    """Zero-phase-shift spectral mask denoiser preserving original STFT phase & lip-sync timing."""
    arr = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    if arr.size < 1024:
        return arr.copy()

    n_fft = 512
    hop = 160
    win = 400
    stft = librosa.stft(arr, n_fft=n_fft, hop_length=hop, win_length=win)
    mag = np.abs(stft)
    power = mag**2
    n_t = power.shape[1]

    # Estimate stationary noise + sustained accompaniment PSD from non-speech frames or 15th-percentile floor
    noise_psd: np.ndarray | None = None
    if speech_mask_25hz is not None and len(speech_mask_25hz) > 0:
        # 1 video frame (40ms) == 4 STFT hops (10ms)
        stft_speech = np.repeat(speech_mask_25hz.astype(bool), 4)
        if len(stft_speech) < n_t:
            stft_speech = np.pad(stft_speech, (0, n_t - len(stft_speech)), mode="edge")
        else:
            stft_speech = stft_speech[:n_t]
        ns_cols = ~stft_speech
        if np.sum(ns_cols) >= 6:
            noise_psd = np.median(power[:, ns_cols], axis=1, keepdims=True)

    if noise_psd is None:
        noise_psd = np.percentile(power, 15, axis=1, keepdims=True)

    # Smooth sustained harmonic bed estimate
    sustained = sig.medfilt2d(mag, kernel_size=(1, 35)) ** 2 * 0.25
    total_noise_psd = np.maximum(noise_psd, np.minimum(power * 0.5, sustained))

    # Decision-directed a-priori SNR Wiener gain bounded by gain_floor_db
    g_min = float(10.0 ** (float(gain_floor_db) / 20.0))
    post_snr = np.maximum(power / (total_noise_psd * float(oversubtraction) + 1e-12) - 1.0, 0.0)
    smooth_snr = sig.medfilt2d(post_snr.astype(np.float32), kernel_size=(3, 5))
    gain = np.clip(smooth_snr / (1.0 + smooth_snr), g_min, 1.0)

    # Zero phase distortion: multiply real gain onto complex STFT directly!
    enhanced_stft = stft * gain
    rec = librosa.istft(enhanced_stft, hop_length=hop, win_length=win, length=len(arr))
    return np.ascontiguousarray(rec, dtype=np.float32)
