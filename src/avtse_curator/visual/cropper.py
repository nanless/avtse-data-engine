"""Zero-phase Savitzky-Golay upper-face affine stabilizer & `112x112` full-face RGB cropper.

Crucial engineering rule for AV-TSE:
  - Smooth ONLY rigid upper-face anchor landmarks (eyes + nose tip) via zero-phase Savitzky-Golay
    filtering (`scipy.signal.savgol_filter`) to eliminate bounding-box jitter without introducing
    causal phase lag (unlike `av_hubert`'s 12-frame one-sided deque, which lags 6 frames / 240ms!).
  - NEVER smooth inner-lip landmarks (`landmarks_106`), preserving 1-frame bilabial plosive
    closures (`/p/ /b/ /m/`) and extracting accurate Mouth Aspect Ratio (`MAR`) kinematic energy.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import scipy.signal as sig

from avtse_curator.visual.face_tracker import FaceDetection, TrackedClipFaces

# Canonical 5-point similarity template on a 112x112 full-face RGB canvas
# Leaves generous chin, jaw, cheek, and forehead margin around the mouth center (~y=82)
CANONICAL_112_KPS5 = np.array(
    [
        [38.2946, 46.6963],  # left eye
        [73.5318, 46.5014],  # right eye
        [56.0252, 66.7366],  # nose tip
        [41.5493, 87.3655],  # left mouth corner
        [70.7299, 87.2041],  # right mouth corner
    ],
    dtype=np.float32,
)


@dataclass
class StabilizedVisualTrack:
    face_rgb: np.ndarray         # uint8 (T, crop_size, crop_size, 3) full-face RGB
    mouth_gray: np.ndarray       # uint8 (T, mouth_size, mouth_size) derived mouth ROI
    target_present: np.ndarray   # bool (T,)
    mar_curve: np.ndarray        # float32 (T,) Mouth Aspect Ratio (lip aperture proxy)
    lip_motion_energy: np.ndarray  # float32 (T,) |d(MAR)/dt| kinematic energy


def _interpolate_missing_kps(kps_seq: np.ndarray, present_mask: np.ndarray) -> np.ndarray:
    """Linearly interpolate rigid upper-face keypoints across brief occlusions ONLY for framing."""
    T, K, D = kps_seq.shape
    out = kps_seq.copy()
    valid_idx = np.flatnonzero(present_mask)
    if len(valid_idx) == 0:
        return out
    t_all = np.arange(T, dtype=np.float64)
    t_val = valid_idx.astype(np.float64)
    for k in range(K):
        for d in range(D):
            out[:, k, d] = np.interp(t_all, t_val, kps_seq[valid_idx, k, d])
    return out


def smooth_rigid_upper_face_kps(
    kps_seq: np.ndarray,
    present_mask: np.ndarray,
    *,
    window_frames: int = 9,
    polyorder: int = 2,
) -> np.ndarray:
    """Zero-phase Savitzky-Golay filter on rigid landmarks (eyes + nose; gentle stabilization on corners)."""
    interp = _interpolate_missing_kps(kps_seq, present_mask)
    T = interp.shape[0]
    win = int(window_frames)
    if win % 2 == 0:
        win += 1
    if T < win or win <= polyorder:
        return interp.astype(np.float32)
    smoothed = sig.savgol_filter(interp, window_length=win, polyorder=int(polyorder), axis=0)
    return smoothed.astype(np.float32)


def _compute_mar_from_detection(
    det: FaceDetection | None,
    mouth_gray_patch: np.ndarray,
) -> float:
    """Compute Mouth Aspect Ratio from 106-pt landmarks when present, else inner-lip intensity variance."""
    if det is not None and det.landmarks_106 is not None and det.landmarks_106.shape == (106, 2):
        pts = det.landmarks_106
        # InsightFace 2d106 mouth outer/inner vertical vs horizontal width
        # Left/right mouth corners in 2d106: 52, 61; upper/lower inner lip centers: 62, 66 / 57, 70
        width = float(np.linalg.norm(pts[61] - pts[52])) + 1e-6
        height = float(np.linalg.norm(pts[66] - pts[62]))
        return float(np.clip(height / width, 0.0, 1.5))

    # Fallback optical aperture proxy from central dark oral-cavity ratio on aligned mouth ROI
    h, w = mouth_gray_patch.shape[:2]
    inner = mouth_gray_patch[int(0.28 * h) : int(0.72 * h), int(0.22 * w) : int(0.78 * w)].astype(np.float32)
    if inner.size == 0:
        return 0.0
    p85 = float(np.percentile(inner, 85)) + 1e-4
    p15 = float(np.percentile(inner, 15))
    return float(np.clip((p85 - p15) / p85, 0.0, 1.0))


def extract_stabilized_visual_track(
    frames_rgb: np.ndarray,
    tracked: TrackedClipFaces,
    *,
    crop_size: int = 112,
    mouth_roi_size: int = 88,
    savgol_window_frames: int = 9,
    savgol_polyorder: int = 2,
) -> StabilizedVisualTrack:
    """Warp target face onto a zero-jitter `112x112` full-face RGB canvas; zero-out occluded frames."""
    T = frames_rgb.shape[0]
    scale = float(crop_size) / 112.0
    dst_template = CANONICAL_112_KPS5 * scale

    raw_kps5 = np.zeros((T, 5, 2), dtype=np.float32)
    for t, det in enumerate(tracked.target_detections):
        if det is not None:
            raw_kps5[t] = det.kps5

    face_rgb = np.zeros((T, crop_size, crop_size, 3), dtype=np.uint8)
    mouth_gray = np.zeros((T, mouth_roi_size, mouth_roi_size), dtype=np.uint8)
    mar_curve = np.zeros(T, dtype=np.float32)

    if not np.any(tracked.target_present):
        return StabilizedVisualTrack(
            face_rgb=face_rgb,
            mouth_gray=mouth_gray,
            target_present=tracked.target_present.copy(),
            mar_curve=mar_curve,
            lip_motion_energy=np.zeros(T, dtype=np.float32),
        )

    smooth_kps5 = smooth_rigid_upper_face_kps(
        raw_kps5,
        tracked.target_present,
        window_frames=savgol_window_frames,
        polyorder=savgol_polyorder,
    )

    # Solve similarity transform using ONLY the 3 rigid upper-face points (eyes + nose) plus
    # stabilized mouth-corner midpoint so jaw opening never induces vertical camera bounce!
    dst_rigid4 = np.vstack([dst_template[:3], 0.5 * (dst_template[3] + dst_template[4])])

    mx_c = int(round(56.0 * scale))
    my_c = int(round(85.0 * scale))
    half_m = max(16, int(round(28.0 * scale)))

    for t in range(T):
        if not tracked.target_present[t]:
            # Keep occluded frames explicitly zeroed (black) rather than freezing a stale open mouth!
            continue

        pts = smooth_kps5[t]
        src_rigid4 = np.vstack([pts[:3], 0.5 * (pts[3] + pts[4])])
        M, _ = cv2.estimateAffinePartial2D(src_rigid4, dst_rigid4, method=cv2.LMEDS)
        if M is None:
            M, _ = cv2.estimateAffinePartial2D(pts, dst_template)
        if M is None:
            continue

        warped = cv2.warpAffine(
            frames_rgb[t],
            M,
            (crop_size, crop_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        face_rgb[t] = warped

        y0 = max(0, my_c - half_m)
        y1 = min(crop_size, my_c + half_m)
        x0 = max(0, mx_c - half_m)
        x1 = min(crop_size, mx_c + half_m)
        m_patch = cv2.cvtColor(warped[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        m_resized = cv2.resize(m_patch, (mouth_roi_size, mouth_roi_size), interpolation=cv2.INTER_LINEAR)
        mouth_gray[t] = m_resized
        mar_curve[t] = _compute_mar_from_detection(tracked.target_detections[t], m_resized)

    # First-order temporal kinematic energy |MAR[t] - MAR[t-1]| masked to visible transitions
    lip_energy = np.zeros(T, dtype=np.float32)
    if T > 1:
        both_vis = tracked.target_present[1:] & tracked.target_present[:-1]
        diffs = np.abs(mar_curve[1:] - mar_curve[:-1])
        lip_energy[1:] = np.where(both_vis, diffs, 0.0)
        lip_energy[0] = lip_energy[1]

    return StabilizedVisualTrack(
        face_rgb=face_rgb,
        mouth_gray=mouth_gray,
        target_present=tracked.target_present.copy(),
        mar_curve=mar_curve,
        lip_motion_energy=lip_energy,
    )
