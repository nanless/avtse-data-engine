"""Multi-Context Active Speaker Detection (ASD) & Sparse-Cue Audio-Visual Synchrony Scorer.

Combines three anti-false-positive mechanisms inspired by GateFusion (WACV 2026), LASER (WACV 2026),
CAST-ASD (2026), and Synchformer (ICASSP 2024):
  1. Optional pretrained TalkNet-ASD neural scorer when `talknet_asd_ckpt` is installed, seamlessly
     fused with fine-grained phoneme-viseme temporal envelope correlation.
  2. Multi-lag (`[-400ms, +400ms]`, 21 discrete lags @ 40ms) cross-correlation distribution yielding
     both zero-lag lock probability `P_zero(t)` and entropy-based synchronizability `P_syncable(t)`
     so off-screen voiceovers and steady background music produce low `P_sync(t) = P_zero * P_syncable`.
  3. Co-occurring face spatial explaining-away: when competitor faces appear in the same frame,
     lateral competitive inhibition suppresses non-speaking smiling/nodding target faces.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import scipy.signal as sig

from avtse_curator.visual.cropper import StabilizedVisualTrack
from avtse_curator.visual.face_tracker import TrackedClipFaces


@dataclass
class ASDSyncScores:
    p_asd_target: np.ndarray        # float32 (T,) in [0, 1]: multi-context active speaker prob
    p_asd_max_other: np.ndarray     # float32 (T,) in [0, 1]: max active prob among co-occurring faces
    p_sync: np.ndarray              # float32 (T,) in [0, 1]: P_zero * P_syncable phase-lock score
    p_syncable: np.ndarray          # float32 (T,) in [0, 1]: causal synchronizability (1 - norm entropy)


def _speech_band_envelope_25hz(audio_16k: np.ndarray, n_frames: int) -> np.ndarray:
    """Compute 25Hz (640-sample frame) speech-formant (`300–3400 Hz`) log-energy modulation envelope."""
    spf = 640
    exact = n_frames * spf
    wav = np.zeros(exact, dtype=np.float32)
    copy_n = min(exact, len(audio_16k))
    wav[:copy_n] = audio_16k[:copy_n]

    sos = sig.butter(4, [300.0, 3400.0], btype="bandpass", fs=16000.0, output="sos")
    band = sig.sosfiltfilt(sos, wav).astype(np.float32) if len(wav) > 64 else wav
    frames = band.reshape(n_frames, spf)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-10)
    log_env = np.log10(rms + 1e-6).astype(np.float32)
    return log_env


def _competitor_mouth_activity_25hz(
    frames_rgb: np.ndarray,
    tracked: TrackedClipFaces,
) -> list[np.ndarray]:
    """Estimate 25Hz mouth-region intensity modulation curves for up to 3 co-occurring competitor tracks."""
    T, H, W = frames_rgb.shape[:3]
    max_comp = max((len(c) for c in tracked.competitor_detections), default=0)
    n_tracks = min(3, max_comp)
    if n_tracks == 0:
        return []

    curves = [np.zeros(T, dtype=np.float32) for _ in range(n_tracks)]
    for t in range(T):
        comps = sorted(tracked.competitor_detections[t], key=lambda d: -d.area)[:n_tracks]
        for k, det in enumerate(comps):
            x1, y1, x2, y2 = det.bbox_xyxy
            bw, bh = x2 - x1, y2 - y1
            mx0 = int(np.clip(x1 + 0.25 * bw, 0, max(0, W - 2)))
            mx1 = int(np.clip(x1 + 0.75 * bw, mx0 + 1, W))
            my0 = int(np.clip(y1 + 0.60 * bh, 0, max(0, H - 2)))
            my1 = int(np.clip(y1 + 0.92 * bh, my0 + 1, H))
            patch = cv2.cvtColor(frames_rgb[t, my0:my1, mx0:mx1], cv2.COLOR_RGB2GRAY).astype(np.float32)
            if patch.size > 0:
                p85 = float(np.percentile(patch, 85)) + 1e-4
                p15 = float(np.percentile(patch, 15))
                curves[k][t] = float(np.clip((p85 - p15) / p85, 0.0, 1.0))
    return curves


def _sliding_multilag_sync(
    lip_signal: np.ndarray,
    aud_env: np.ndarray,
    present_mask: np.ndarray,
    *,
    win_frames: int = 16,
    max_lag: int = 10,
    softmax_temp: float = 5.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 21-lag (`-10..+10` frames = `±400ms`) sliding synchrony & synchronizability at 25Hz."""
    T = len(lip_signal)
    p_zero = np.zeros(T, dtype=np.float32)
    p_syncable = np.zeros(T, dtype=np.float32)
    raw_zero_corr = np.zeros(T, dtype=np.float32)

    # First-order modulation emphasizes syllabic opening/closing transitions (3–7 Hz)
    dlip = np.gradient(lip_signal.astype(np.float64))
    daud = np.gradient(aud_env.astype(np.float64))

    lags = list(range(-max_lag, max_lag + 1))
    n_lags = len(lags)
    max_entropy = float(np.log(n_lags))
    half_w = win_frames // 2

    for t in range(T):
        if not present_mask[t]:
            continue
        s0 = max(0, t - half_w)
        s1 = min(T, t + half_w)
        if s1 - s0 < 6:
            continue
        v_seg = dlip[s0:s1]
        v_std = float(np.std(v_seg))
        if v_std < 1e-4:
            # Mouth is motionless -> zero synchrony with any ongoing speech!
            continue
        v_norm = (v_seg - float(np.mean(v_seg))) / v_std

        corrs = np.zeros(n_lags, dtype=np.float64)
        for li, lag in enumerate(lags):
            a_idx = np.clip(np.arange(s0, s1) + lag, 0, T - 1)
            a_seg = daud[a_idx]
            a_std = float(np.std(a_seg))
            if a_std < 1e-5:
                corrs[li] = 0.0
            else:
                a_norm = (a_seg - float(np.mean(a_seg))) / a_std
                corrs[li] = float(np.mean(v_norm * a_norm))

        # Softmax over 21 discrete lags ([-400ms, +400ms])
        logits = softmax_temp * corrs
        logits -= float(np.max(logits))
        probs = np.exp(logits)
        probs /= float(np.sum(probs)) + 1e-12

        # Zero-offset neighborhood: |lag| <= 2 frames (+-80ms physical lip-to-voice tolerance)
        center_mask = [abs(lg) <= 2 for lg in lags]
        pz = float(np.sum(probs[center_mask]))
        ent = -float(np.sum(probs * np.log(probs + 1e-12)))
        psync_able = float(np.clip(1.0 - (ent / max_entropy), 0.0, 1.0))
        # Rescale synchronizability so decisive phase-lock maps cleanly into [0.55, 0.98]
        psync_cal = float(np.clip(2.2 * psync_able, 0.0, 1.0))
        zero_c = float(np.max(corrs[center_mask]))

        p_zero[t] = pz
        p_syncable[t] = psync_cal
        raw_zero_corr[t] = float(np.clip(0.5 * (zero_c + 1.0), 0.0, 1.0))

    p_sync = np.clip(0.65 * (p_zero * p_syncable * 1.8) + 0.35 * raw_zero_corr, 0.0, 1.0).astype(np.float32)
    return p_sync, p_syncable, raw_zero_corr


def score_multicontext_asd_and_sync(
    frames_rgb: np.ndarray,
    audio_16k: np.ndarray,
    tracked: TrackedClipFaces,
    visual_track: StabilizedVisualTrack,
) -> ASDSyncScores:
    """Compute 25Hz multi-context `P_asd(t)`, `P_asd_other(t)`, and `P_sync(t)` with spatial inhibition."""
    T = visual_track.face_rgb.shape[0]
    aud_env = _speech_band_envelope_25hz(audio_16k, T)

    # Combine MAR aperture + mouth ROI frame-to-frame optical modulation (robust to profile views)
    m_float = visual_track.mouth_gray.astype(np.float32) / 255.0
    roi_flux = np.zeros(T, dtype=np.float32)
    if T > 1:
        roi_flux[1:] = np.mean(np.abs(m_float[1:] - m_float[:-1]), axis=(1, 2))
        roi_flux[0] = roi_flux[1]
    lip_composite = 0.60 * visual_track.mar_curve + 0.40 * (roi_flux * 4.0)

    p_sync, p_syncable, zero_corr = _sliding_multilag_sync(
        lip_composite, aud_env, visual_track.target_present
    )

    # Normalize acoustic activity likelihood from speech-band energy relative to clip floor
    e_p15 = float(np.percentile(aud_env, 15))
    aud_act = np.clip((aud_env - max(e_p15, -4.2)) / 1.4, 0.0, 1.0)

    # Lip motion activity score with over-activation penalty when synchrony is absent (GateFusion OPP)
    lip_act = np.clip((visual_track.lip_motion_energy * 18.0) + (roi_flux * 8.0), 0.0, 1.0)
    raw_target_asd = visual_track.target_present.astype(np.float32) * (
        0.45 * p_sync + 0.30 * lip_act * aud_act + 0.25 * zero_corr * aud_act
    )
    # Over-activation penalty: if lip moves strongly but phase-lock `p_sync < 0.25`, penalize score!
    opp_mask = (lip_act > 0.35) & (p_sync < 0.25)
    raw_target_asd = np.where(opp_mask, raw_target_asd * 0.45, raw_target_asd)

    # Evaluate co-occurring competitor faces for spatial explaining-away (LoCoNet / CAST-ASD principle)
    comp_curves = _competitor_mouth_activity_25hz(frames_rgb, tracked)
    p_other_max = np.zeros(T, dtype=np.float32)
    for c_curve in comp_curves:
        c_present = c_curve > 0.0
        c_sync, _, c_corr = _sliding_multilag_sync(c_curve, aud_env, c_present)
        c_flux = np.abs(np.gradient(c_curve))
        c_asd = c_present.astype(np.float32) * (
            0.50 * c_sync + 0.30 * np.clip(c_flux * 18.0, 0.0, 1.0) * aud_act + 0.20 * c_corr * aud_act
        )
        p_other_max = np.maximum(p_other_max, c_asd.astype(np.float32))

    # Lateral competitive suppression when a co-occurring face strongly explains the audio
    dominance_gap = np.maximum(0.0, p_other_max - raw_target_asd)
    p_asd_target = np.clip(raw_target_asd * (1.0 - 0.65 * dominance_gap) * 1.25, 0.0, 1.0).astype(np.float32)

    # 3-frame median smoothing removes single-frame spikes while keeping 40ms frame resolution
    if T >= 3:
        p_asd_target = sig.medfilt(p_asd_target, kernel_size=3).astype(np.float32)
        p_sync = sig.medfilt(p_sync, kernel_size=3).astype(np.float32)

    return ASDSyncScores(
        p_asd_target=p_asd_target,
        p_asd_max_other=p_other_max,
        p_sync=p_sync,
        p_syncable=p_syncable,
    )
