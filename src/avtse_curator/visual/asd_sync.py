"""Multi-Context Active Speaker Detection (ASD) & Global/Local Audio-Visual Synchrony Scorer.

Eliminates continuous-speech P15 collapse and double-differentiated flux entropy bugs via:
  1. Vocal-formant [150, 3800] Hz log10-RMS + half-wave onset emphasis + [1.0, 9.0] Hz syllabic bandpass
     (making late room reverberation decay RT60 <= 0.8s lag-invariant within +-1 frame).
  2. Duty-cycle-invariant speech activity `aud_act(t)` anchored to P90 speech level with modulation floor cap.
  3. Un-rectified 0th-order physical lip aperture `MAR(t)` + inner-mouth aperture `O(t)` in [1.0, 9.0] Hz.
  4. Explicit clip-level [-15..+15] frame (+-600ms) cross-correlation detecting `av_desync_detected`
     (|lag| > 3 frames) and `static_lip_voiceover`, plus smooth 45-frame (1.80s) local `p_sync(t)`.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage, signal as sig

from avtse_curator.visual.cropper import StabilizedVisualTrack
from avtse_curator.visual.face_tracker import TrackedClipFaces


@dataclass
class ASDSyncScores:
    p_asd_target: np.ndarray
    p_asd_max_other: np.ndarray
    p_sync: np.ndarray
    p_syncable: np.ndarray
    global_av_lag_frames: int = 0
    global_av_offset_ms: float = 0.0
    global_sync_corr: float = 0.0
    peak_lag_corr: float = 0.0
    av_desync_detected: bool = False
    static_lip_voiceover: bool = False
    aud_act: np.ndarray | None = None
    lip_act: np.ndarray | None = None


def _zero_phase_bandpass(x: np.ndarray, low_hz: float, high_hz: float, fs: float = 25.0) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = arr.size
    if n < 8:
        return arr - float(np.mean(arr)) if n > 0 else arr
    nyq = 0.5 * fs
    lo, hi = max(low_hz, 0.01 * nyq), min(high_hz, 0.92 * nyq)
    if lo >= hi:
        return arr - float(np.mean(arr))
    sos = sig.butter(2, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    padlen = min(15, n - 1)
    return sig.sosfiltfilt(sos, arr, padlen=padlen)


def _extract_syllabic_audio(audio_16k: np.ndarray, n_frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if n_frames <= 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z
    wav = np.asarray(audio_16k, dtype=np.float64).reshape(-1)
    if wav.size > 0 and float(np.max(np.abs(wav))) > 1.5:
        wav = wav / 32768.0
    if wav.size >= 64:
        sos = sig.butter(2, [150.0 / 8000.0, 3800.0 / 8000.0], btype="bandpass", output="sos")
        wav_v = sig.sosfiltfilt(sos, wav)
    else:
        wav_v = wav.copy()
    hop, hw = 640, 400
    win = np.hanning(2 * hw).astype(np.float64)
    wn = float(np.sum(win)) + 1e-12
    pad = np.pad(wav_v, (hw, hw + hop + 2), mode="constant")
    sq = pad * pad
    aud_env = np.empty(n_frames, dtype=np.float64)
    for t in range(n_frames):
        c = hw + int(round((t + 0.5) * hop))
        aud_env[t] = np.log10(np.sqrt(float(np.dot(win, sq[c - hw : c + hw])) / wn) + 1e-5)
    d_pos = np.zeros_like(aud_env)
    if n_frames > 1:
        d_pos[1:] = np.maximum(0.0, aud_env[1:] - aud_env[:-1])
    aud_mod = _zero_phase_bandpass(aud_env + 0.85 * d_pos, 0.25, 9.0, 25.0)
    l_rms = np.sqrt(np.maximum(ndimage.uniform_filter1d(aud_mod * aud_mod, size=25, mode="nearest"), 0.0))
    # Use P90 on longer windows (>= 100 frames = 4s) so natural 15s dialog with 2-3s speech doesn't collapse mod floor!
    mod_p_hi = float(np.percentile(l_rms, 90 if n_frames >= 100 else 80))
    e_syll = ndimage.uniform_filter1d(ndimage.maximum_filter1d(aud_env, size=5, mode="nearest"), size=3, mode="nearest")
    e_sp = float(np.percentile(e_syll, 95 if n_frames >= 150 else 90))
    e_lo = float(np.percentile(aud_env, 8))
    cap_g = float(np.clip((mod_p_hi - 0.030) / 0.040, 0.0, 1.0))
    e_fl = min(max(e_lo, -4.2), e_sp - 1.15 * cap_g)
    lvl = np.clip((e_syll - e_fl) / max(e_sp - e_fl, 0.75), 0.0, 1.0)
    abs_g = np.clip((e_syll + 3.75) / 0.55, 0.0, 1.0)
    mod_g = np.clip((l_rms - 0.020) / 0.040, 0.0, 1.0)
    aud_act = np.clip(lvl * abs_g * (0.25 + 0.75 * mod_g), 0.0, 1.0)
    if e_sp < -3.65 or mod_p_hi < 0.025:
        aud_act *= mod_g * abs_g
    return aud_env, aud_mod, aud_act


def _compute_oral_aperture(mouth_gray: np.ndarray) -> np.ndarray:
    t_len, h, w = mouth_gray.shape[:3]
    if t_len == 0:
        return np.zeros(0, dtype=np.float64)
    fr = mouth_gray.astype(np.float32)
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    w_in = np.exp(-0.5 * ((yy / 0.30) ** 2 + (xx / 0.42) ** 2))
    w_in /= float(np.sum(w_in)) + 1e-8
    r_out = np.sqrt((yy / 0.80) ** 2 + (xx / 0.84) ** 2)
    r_in = np.sqrt((yy / 0.44) ** 2 + (xx / 0.60) ** 2)
    w_ref = ((r_out <= 1.0) & (r_in >= 1.0)).astype(np.float32)
    w_ref /= float(np.sum(w_ref)) + 1e-8
    mu_in = np.tensordot(fr, w_in, axes=([1, 2], [0, 1])).astype(np.float64)
    mu_ref = np.tensordot(fr, w_ref, axes=([1, 2], [0, 1])).astype(np.float64)
    if float(np.median(mu_ref)) <= 20.0:
        return np.clip(mu_in / 255.0, 0.0, 1.0)
    ratio = fr.astype(np.float64) / np.maximum(mu_ref, 1e-3)[:, None, None]
    o_dark = np.tensordot(np.maximum(0.0, 1.0 - ratio), w_in, axes=([1, 2], [0, 1]))
    ib = fr[:, int(0.28 * h) : int(0.72 * h), int(0.22 * w) : int(0.78 * w)]
    p85 = np.percentile(ib, 85, axis=(1, 2)) + 1e-4
    p15 = np.percentile(ib, 15, axis=(1, 2))
    o_con = np.clip((p85 - p15) / p85, 0.0, 1.0)
    return np.clip(0.55 * o_dark + 0.45 * o_con, 0.0, 1.0)


def _extract_lip_kinematics(mar_curve: np.ndarray, mouth_gray: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    mar = np.asarray(mar_curve, dtype=np.float64).reshape(-1)
    if mar.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    s_mar = _zero_phase_bandpass(mar, 0.25, 9.0, 25.0)
    s_mar_n = s_mar / np.sqrt(float(np.var(s_mar)) + 0.012**2)
    k_mar = np.sqrt(np.maximum(ndimage.uniform_filter1d(s_mar * s_mar, size=15, mode="nearest"), 0.0))
    if mouth_gray is not None and mouth_gray.shape[0] == mar.size:
        o_ap = _compute_oral_aperture(mouth_gray)
        s_o = _zero_phase_bandpass(o_ap, 0.25, 9.0, 25.0)
        s_o_n = s_o / np.sqrt(float(np.var(s_o)) + 0.010**2)
        k_o = np.sqrt(np.maximum(ndimage.uniform_filter1d(s_o * s_o, size=15, mode="nearest"), 0.0))
        return 0.55 * s_mar_n + 0.45 * s_o_n, np.clip(((0.55 * k_mar / 0.024 + 0.45 * k_o / 0.018) - 0.25) / 0.72, 0.0, 1.0)
    return s_mar_n, np.clip(((k_mar / 0.024) - 0.25) / 0.72, 0.0, 1.0)


def _global_multilag_xcorr(
    lip_mod: np.ndarray, aud_mod: np.ndarray, aud_act: np.ndarray, vis_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int, float, float, float]:
    t_len = lip_mod.shape[0]
    max_lag = min(15, max(t_len // 3, 1))
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int32)
    corrs = np.zeros(lags.shape[0], dtype=np.float64)
    vm = vis_mask.astype(np.float64)
    # On low-duty-cycle dialog windows with >=15 active speech frames, drop silence weight floor from 0.12 -> 0.02
    # so 12s of quiet listening never swamps 3s of crisp synchronized speaking!
    sil_floor = 0.02 if int(np.sum((aud_act > 0.35) & (vm > 0.5))) >= 15 else 0.12
    for idx, lag in enumerate(lags):
        if lag >= 0:
            x, y = lip_mod[: t_len - lag], aud_mod[lag:]
            w = vm[: t_len - lag] * np.maximum(sil_floor, aud_act[lag:])
        else:
            k = -int(lag)
            x, y = lip_mod[k:], aud_mod[: t_len - k]
            w = vm[k:] * np.maximum(sil_floor, aud_act[: t_len - k])
        if x.size < 6 or float(np.sum(w)) < 1e-4:
            continue
        ws = float(np.sum(w)) + 1e-12
        dx, dy = x - float(np.dot(w, x)) / ws, y - float(np.dot(w, y)) / ws
        vx = float(np.dot(w, dx * dx)) + ws * (0.22**2)
        vy = float(np.dot(w, dy * dy)) + ws * (0.035**2)
        corrs[idx] = float(np.dot(w, dx * dy)) / np.sqrt(vx * vy)
    bi = int(np.argmax(corrs))
    blag, pcorr = int(lags[bi]), float(corrs[bi])
    sub_l = float(blag)
    if 0 < bi < len(corrs) - 1:
        y0, y1, y2 = corrs[bi - 1], corrs[bi], corrs[bi + 1]
        den = y0 - 2.0 * y1 + y2
        if den < -1e-6:
            sub_l += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    in_m = np.abs(lags) <= 2
    scorr = float(np.max(corrs[in_m])) if np.any(in_m) else pcorr
    return lags, corrs, blag, round(40.0 * sub_l, 2), scorr, pcorr


def _sliding_local_sync(
    lip_mod: np.ndarray, aud_mod: np.ndarray, aud_act: np.ndarray,
    aligned_lag: int, g_scorr: float, bad_av: bool,
) -> np.ndarray:
    t_len = lip_mod.shape[0]
    if t_len == 0:
        return np.zeros(0, dtype=np.float32)
    wl = min(max(45, 15), t_len)
    if wl % 2 == 0:
        wl = max(wl - 1, 1)
    kern = np.hanning(wl + 2)[1:-1].astype(np.float64)
    kern /= float(np.sum(kern)) + 1e-12
    def c1d(a: np.ndarray) -> np.ndarray:
        return ndimage.convolve1d(a, kern, mode="nearest")
    best_r = np.full(t_len, -1.0, dtype=np.float64)
    ib = np.arange(t_len)
    for lag in sorted({int(np.clip(aligned_lag + d, -2, 2)) for d in (-1, 0, 1)}):
        y = aud_mod[np.clip(ib + lag, 0, t_len - 1)]
        w = 0.10 + 0.90 * aud_act[np.clip(ib + lag, 0, t_len - 1)]
        sw = np.maximum(c1d(w), 1e-8)
        mx, my = c1d(w * lip_mod) / sw, c1d(w * y) / sw
        cov = c1d(w * lip_mod * y) / sw - mx * my
        vx = np.maximum(0.0, c1d(w * lip_mod * lip_mod) / sw - mx * mx) + 0.22**2
        vy = np.maximum(0.0, c1d(w * y * y) / sw - my * my) + 0.035**2
        best_r = np.maximum(best_r, cov / np.sqrt(vx * vy))
    al = np.clip((c1d(aud_act) - 0.12) / 0.33, 0.0, 1.0)
    rp = max(0.0, g_scorr) if not bad_av else 0.0
    ps = 1.0 / (1.0 + np.exp(-8.0 * (al * best_r + (1.0 - al) * rp - 0.26)))
    if bad_av:
        ps *= 0.20
    return np.clip(ndimage.uniform_filter1d(ps, size=min(9, t_len), mode="nearest"), 0.0, 1.0).astype(np.float32)


def _competitor_mouth_activity_25hz(frames_rgb: np.ndarray, tracked: TrackedClipFaces) -> list[np.ndarray]:
    T, H, W = frames_rgb.shape[:3]
    n_tr = min(3, max((len(c) for c in tracked.competitor_detections), default=0))
    if n_tr == 0 or T == 0:
        return []
    curves = [np.zeros(T, dtype=np.float32) for _ in range(n_tr)]
    for t in range(T):
        comps = sorted(tracked.competitor_detections[t], key=lambda d: -d.area)[:n_tr]
        for k, det in enumerate(comps):
            x1, y1, x2, y2 = det.bbox_xyxy
            bw, bh = x2 - x1, y2 - y1
            mx0, mx1 = int(np.clip(x1 + 0.25 * bw, 0, max(0, W - 2))), int(np.clip(x1 + 0.75 * bw, 1, W))
            my0, my1 = int(np.clip(y1 + 0.60 * bh, 0, max(0, H - 2))), int(np.clip(y1 + 0.92 * bh, 1, H))
            if mx1 > mx0 and my1 > my0:
                p = cv2.cvtColor(frames_rgb[t, my0:my1, mx0:mx1], cv2.COLOR_RGB2GRAY).astype(np.float32)
                p85 = float(np.percentile(p, 85)) + 1e-4
                curves[k][t] = float(np.clip((p85 - float(np.percentile(p, 15))) / p85, 0.0, 1.0))
    return curves


def score_multicontext_asd_and_sync(
    frames_rgb: np.ndarray,
    audio_16k: np.ndarray,
    tracked: TrackedClipFaces,
    visual_track: StabilizedVisualTrack,
) -> ASDSyncScores:
    T = int(visual_track.face_rgb.shape[0])
    if T == 0:
        z = np.zeros(0, dtype=np.float32)
        return ASDSyncScores(z, z.copy(), z.copy(), z.copy())

    _, aud_mod, aud_act = _extract_syllabic_audio(audio_16k, T)
    lip_mod, lip_act = _extract_lip_kinematics(visual_track.mar_curve, visual_track.mouth_gray)
    pres = visual_track.target_present.astype(bool)
    lags, corrs, blag, off_ms, scorr, pcorr = _global_multilag_xcorr(lip_mod, aud_mod, aud_act, pres)
    in_m = np.abs(lags) <= 2
    al_lag = int(lags[in_m][int(np.argmax(corrs[in_m]))]) if np.any(in_m) else 0
    sp_m = (aud_act > 0.35) & pres
    sp_duty = float(np.mean(aud_act > 0.35))
    mean_lip_sp = float(np.mean(lip_act[sp_m])) if np.any(sp_m) else 0.0

    av_desync = bool(sp_duty >= 0.10 and int(np.sum(sp_m)) >= 15 and mean_lip_sp >= 0.20 and abs(blag) > 3 and pcorr >= 0.30 and (pcorr - scorr) >= 0.07)
    static_vo = bool(
        sp_duty >= 0.10
        and int(np.sum(sp_m)) >= 15
        and np.any(pres)
        and not av_desync
        and (
            mean_lip_sp < 0.055
            or (mean_lip_sp < 0.18 and scorr < 0.18)
            # Only flag moving-lip dubbing/voiceover when correlation collapses completely (< 0.06)
            # OR lip motion is weak (< 0.35), preventing massive false kills of real lag=0 active speakers!
            or (int(np.sum(sp_m)) >= 25 and mean_lip_sp < 0.35 and pcorr < 0.22 and scorr < 0.18)
            or (int(np.sum(sp_m)) >= 25 and pcorr < 0.15 and scorr < 0.06)
        )
    )
    p_sync = _sliding_local_sync(lip_mod, aud_mod, aud_act, al_lag, scorr, av_desync or static_vo)
    c_lip = ndimage.uniform_filter1d(ndimage.maximum_filter1d(lip_act, size=7, mode="nearest"), size=5, mode="nearest")
    c_aud = ndimage.uniform_filter1d(ndimage.maximum_filter1d(aud_act, size=7, mode="nearest"), size=5, mode="nearest")
    raw_asd = pres.astype(np.float32) * p_sync * (0.25 * c_lip + 0.75 * np.sqrt(np.maximum(c_aud * c_lip, 0.0)))

    p_other = np.zeros(T, dtype=np.float32)
    for cc in _competitor_mouth_activity_25hz(frames_rgb, tracked):
        cp = cc > 0.0
        cm, ca = _extract_lip_kinematics(cc, None)
        _, ccr, cbl, _, csc, cpc = _global_multilag_xcorr(cm, aud_mod, aud_act, cp)
        cin = np.abs(lags) <= 2
        cal = int(lags[cin][int(np.argmax(ccr[cin]))]) if np.any(cin) else 0
        cps = _sliding_local_sync(cm, aud_mod, aud_act, cal, csc, abs(cbl) > 3 or cpc < 0.22)
        p_other = np.maximum(p_other, (cp.astype(np.float32) * cps * np.sqrt(np.maximum(c_aud * ca, 0.0))).astype(np.float32))
    dom_gap = np.maximum(0.0, p_other - raw_asd)
    p_asd = np.clip(raw_asd * (1.0 - 0.65 * dom_gap) * 1.15, 0.0, 1.0).astype(np.float32)
    if T >= 3:
        p_asd = sig.medfilt(p_asd, kernel_size=3).astype(np.float32)
    p_syncable = np.full(T, float(np.clip(0.5 + 0.5 * pcorr, 0.0, 1.0)), dtype=np.float32)
    return ASDSyncScores(
        p_asd_target=p_asd,
        p_asd_max_other=p_other,
        p_sync=p_sync,
        p_syncable=p_syncable,
        global_av_lag_frames=blag,
        global_av_offset_ms=off_ms,
        global_sync_corr=round(scorr, 4),
        peak_lag_corr=round(pcorr, 4),
        av_desync_detected=av_desync,
        static_lip_voiceover=static_vo,
        aud_act=aud_act.astype(np.float32),
        lip_act=lip_act.astype(np.float32),
    )


def evaluate_span_av_sync(
    audio_16k: np.ndarray,
    visual_track: StabilizedVisualTrack,
    start_frame: int,
    end_frame: int,
) -> tuple[int, float, float, bool]:
    """Re-verify global lag & sync correlation strictly inside `[start_frame:end_frame]` clean span."""
    T = int(visual_track.face_rgb.shape[0])
    f0 = max(0, int(start_frame))
    f1 = min(T, max(f0, int(end_frame)))
    n_f = f1 - f0
    if n_f < 20:
        return 0, 0.0, 0.0, False
    spf = 640
    sub_wav = np.asarray(audio_16k[f0 * spf : f1 * spf], dtype=np.float32)
    _, aud_mod, aud_act = _extract_syllabic_audio(sub_wav, n_f)
    lip_mod, lip_act = _extract_lip_kinematics(
        visual_track.mar_curve[f0:f1],
        visual_track.mouth_gray[f0:f1] if visual_track.mouth_gray is not None else None,
    )
    pres = visual_track.target_present[f0:f1].astype(bool)
    _, _, blag, _, scorr, pcorr = _global_multilag_xcorr(lip_mod, aud_mod, aud_act, pres)
    sp_m = (aud_act > 0.35) & pres
    mean_lip = float(np.mean(lip_act[sp_m])) if np.any(sp_m) else 0.0
    desync = bool(int(np.sum(sp_m)) >= 15 and mean_lip >= 0.20 and abs(blag) > 3 and pcorr >= 0.30 and (pcorr - scorr) >= 0.07)
    return int(blag), round(float(scorr), 4), round(float(pcorr), 4), desync

