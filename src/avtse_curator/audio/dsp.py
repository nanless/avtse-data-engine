"""Physical acoustic signal processing: 20Hz HPF, bandwidth verification, tonal BGM ENR & Half-Hann fading."""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
import scipy.ndimage as ndi
import scipy.signal as sig


def apply_20hz_highpass(wav_16k: np.ndarray, cutoff_hz: float = 20.0, sr: int = 16000) -> np.ndarray:
    arr = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    if arr.size < 64 or cutoff_hz <= 0.0 or cutoff_hz >= 0.5 * float(sr):
        return arr.copy()
    sos = sig.butter(4, float(cutoff_hz), btype="highpass", fs=float(sr), output="sos")
    return np.ascontiguousarray(sig.sosfiltfilt(sos, arr.astype(np.float64)), dtype=np.float32)


def compute_clipping_ratio(wav: np.ndarray, clip_thresh: float = 0.995) -> float:
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    return 0.0 if arr.size == 0 else float(np.mean(np.abs(arr) >= float(clip_thresh)))


def compute_active_rms_dbfs(wav_16k: np.ndarray, speech_mask_25hz: np.ndarray | None = None, sr: int = 16000) -> float:
    arr = np.asarray(wav_16k, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return -120.0
    if speech_mask_25hz is not None and len(speech_mask_25hz) > 0:
        spf = max(1, int(sr) // 25)
        nf = min(len(speech_mask_25hz), arr.size // spf)
        m = np.asarray(speech_mask_25hz[:nf], dtype=bool)
        if nf > 0 and np.any(m):
            act = arr[: nf * spf].reshape(nf, spf)[m].reshape(-1)
            return round(20.0 * math.log10(max(float(np.sqrt(np.mean(act**2))), 1e-6)), 2)
    return round(20.0 * math.log10(max(float(np.sqrt(np.mean(arr**2))), 1e-6)), 2)


def estimate_effective_bandwidth_hz(wav_16k: np.ndarray, sr: int = 16000, rolloff_db: float = -38.0) -> float:
    arr = np.asarray(wav_16k, dtype=np.float64).reshape(-1)
    if arr.size < 512:
        return 0.0
    rms = float(np.sqrt(np.mean(arr**2)))
    if rms < 1e-7:
        return 0.0
    freqs, pxx = sig.welch(arr / rms, fs=float(sr), nperseg=min(1024, arr.size))
    ref_m = (freqs >= 300.0) & (freqs <= 3200.0)
    if not np.any(ref_m):
        return 0.0
    ref_db = 10.0 * math.log10(float(np.mean(pxx[ref_m])) + 1e-14)
    act_b = freqs[10.0 * np.log10(pxx + 1e-14) >= (ref_db + float(rolloff_db))]
    return 0.0 if act_b.size == 0 else round(float(np.max(act_b)), 1)


@lru_cache(maxsize=8)
def _swipe_comb_tables(sr: int, n_fft: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute frequency band mask, candidate vocal f0 grid [85, 380] Hz, and harmonic comb-keep mask.

    Lower bound is strictly >= 85 Hz so polyphonic major chords (whose subharmonic root sits at ~65 Hz)
    are NEVER swallowed as a fake bass fundamental!
    """
    nb = n_fft // 2 + 1
    df = float(sr) / float(n_fft)
    bhz = np.arange(nb, dtype=np.float32) * df
    bm = (bhz >= 80.0) & (bhz <= 5200.0)
    f0g = np.arange(85.0, 381.0, 1.5, dtype=np.float32)
    keep = np.ones((len(f0g), nb), dtype=np.float32)
    for fi, f0t in enumerate(f0g):
        f0_f = float(f0t)
        for kh in range(1, int(5200.0 // f0_f) + 1):
            cb = int(round(kh * f0_f / df))
            hw = min(5, max(2, int(round(0.025 * kh * f0_f / df))))
            keep[fi, max(0, cb - hw) : min(nb, cb + hw + 1)] = 0.0
    return bm, f0g, keep


def estimate_bgm_accompaniment_enr_db(
    wav_16k: np.ndarray, speech_mask_25hz: np.ndarray | None = None, sr: int = 16000,
) -> float:
    """SWIPE-comb vocal-cancelled sustained polyphonic tonal BGM ratio (immune to room reverb & held vowels).

    Uses `speech_mask_25hz` when provided so vocal harmonic comb-cancellation runs ONLY on active
    speech frames — preserving pure instrumental accompaniment during speaker pauses!
    """
    arr = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    if arr.size < 1600:
        return 0.0
    n_fft, win, hop = 2048, min(1536, arr.size), 320
    _, _, z_stft = sig.stft(
        arr, fs=float(sr), window="hann", nperseg=win, noverlap=max(0, win - hop),
        nfft=n_fft, boundary="zeros", padded=True,
    )
    mag = np.abs(z_stft).astype(np.float32)
    nb, nf = mag.shape
    if nf < 5:
        return -60.0
    tw = min(31, nf if nf % 2 == 1 else max(3, nf - 1))
    sh = ndi.median_filter(mag, size=(1, max(3, tw)), mode="nearest")
    bf = ndi.percentile_filter(sh, percentile=25, size=(45, 1), mode="nearest")
    ex = np.maximum(sh - 3.10 * bf, 0.0)
    gn = np.where(sh > 1e-12, np.clip(ex / (0.45 * sh + 1e-12), 0.0, 1.0), 0.0)
    tr = np.minimum(mag, sh * gn)

    bm, f0g, keep_tbl = _swipe_comb_tables(int(sr), n_fft)
    df = float(sr) / float(n_fft)
    rsq = (tr**2) * bm[:, None]
    r3 = ndi.uniform_filter1d(rsq, size=3, axis=0, mode="constant") * 3.0
    scs = np.zeros((len(f0g), nf), dtype=np.float32)
    for ki in range(1, 37):
        phz = f0g * float(ki)
        vf = phz <= 5200.0
        if not np.any(vf):
            break
        pb = np.clip(np.round(phz[vf] / df).astype(np.int32), 0, nb - 1)
        vb = np.clip(np.round((f0g[vf] * (float(ki) - 0.5)) / df).astype(np.int32), 0, nb - 1)
        scs[vf] += (1.0 / math.pow(float(ki), 0.35)) * (r3[pb] - 0.65 * r3[vb])
    bfi = np.argmax(scs, axis=0)
    best_sc = scs[bfi, np.arange(nf)]

    # Restrict vocal comb cancellation to active speech frames if mask is supplied
    if speech_mask_25hz is not None and len(speech_mask_25hz) > 0:
        sp_25 = np.asarray(speech_mask_25hz, dtype=bool).reshape(-1)
        # 25Hz (40ms) -> 50Hz STFT hop (20ms): 2 STFT frames per 25Hz frame
        sp_stft = np.repeat(sp_25, max(1, int(round((float(sr) / 25.0) / float(hop)))))
        if len(sp_stft) >= nf:
            cancel_mask = sp_stft[:nf]
        else:
            cancel_mask = np.pad(sp_stft, (0, nf - len(sp_stft)), mode="edge")
        cancel_frames = (best_sc > 0.0) & cancel_mask
    else:
        cancel_frames = best_sc > 0.0

    acc = tr.copy()
    if np.any(cancel_frames):
        acc[:, cancel_frames] *= keep_tbl[bfi[cancel_frames]].T

    ab, tb = acc * bm[:, None], mag * bm[:, None]
    ve = float(np.sum(np.maximum(tb - ab, 0.0) ** 2)) + 1e-10
    ie = float(np.sum(ab**2)) + 1e-14
    return round(float(np.clip(10.0 * math.log10(ie / ve), -60.0, 0.0)), 2)


def apply_half_hann_fade(wav: np.ndarray, *, fade_ms: float = 20.0, sr: int = 16000, fade_in: bool = True, fade_out: bool = True) -> np.ndarray:
    out = np.asarray(wav, dtype=np.float32).reshape(-1).copy()
    nf = min(len(out) // 2, max(1, int(round(float(fade_ms) * 1e-3 * sr))))
    if nf <= 1:
        return out
    r = np.sin(np.linspace(0.0, math.pi / 2.0, nf, dtype=np.float32)) ** 2
    if fade_in:
        out[:nf] *= r
    if fade_out:
        out[-nf:] *= r[::-1]
    return out
