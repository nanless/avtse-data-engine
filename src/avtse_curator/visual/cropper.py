"""Piecewise cut-free Savitzky-Golay upper-face stabilizer, `112x112` cropper & real lip-occlusion detector."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import scipy.signal as sig

from avtse_curator.visual.face_tracker import FaceDetection, TrackedClipFaces

OCCLUSION_NONE = 0
OCCLUSION_HALF = 1
OCCLUSION_FULL = 2
OCCLUSION_TURN_AWAY = 3
OCCLUSION_TYPE_NAMES: dict[int, str] = {
    OCCLUSION_NONE: "none",
    OCCLUSION_HALF: "half_occlusion",
    OCCLUSION_FULL: "full_occlusion",
    OCCLUSION_TURN_AWAY: "turn_away",
}

CANONICAL_112_KPS5 = np.array(
    [[38.2946, 46.6963], [73.5318, 46.5014], [56.0252, 66.7366], [41.5493, 87.3655], [70.7299, 87.2041]],
    dtype=np.float32,
)


@dataclass
class OcclusionEvent:
    occlusion_type: str
    occlusion_source: str
    start_frame: int
    end_frame: int
    severity: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "occlusion_type": self.occlusion_type,
            "occlusion_source": self.occlusion_source,
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "start_sec": round(self.start_frame / 25.0, 3),
            "end_sec": round(self.end_frame / 25.0, 3),
            "duration_sec": round((self.end_frame - self.start_frame) / 25.0, 3),
            "severity": round(float(self.severity), 3),
        }


def occlusion_arrays_to_events(
    occ_type_25hz: np.ndarray,
    occ_sev_25hz: np.ndarray,
    source_name: str = "real_curated",
    min_frames: int = 2,
) -> list[OcclusionEvent]:
    arr = np.asarray(occ_type_25hz, dtype=np.int32).reshape(-1)
    sev = np.asarray(occ_sev_25hz, dtype=np.float32).reshape(-1)
    evts: list[OcclusionEvent] = []
    n, i = arr.size, 0
    while i < n:
        if arr[i] <= 0:
            i += 1
            continue
        j = i + 1
        while j < n and arr[j] == arr[i]:
            j += 1
        if (j - i) >= min_frames:
            evts.append(OcclusionEvent(OCCLUSION_TYPE_NAMES.get(int(arr[i]), "full_occlusion"), source_name, i, j, float(np.mean(sev[i:j]))))
        i = j
    return evts


@dataclass
class StabilizedVisualTrack:
    face_rgb: np.ndarray
    mouth_gray: np.ndarray
    target_present: np.ndarray
    mar_curve: np.ndarray
    lip_motion_energy: np.ndarray
    occlusion_type_25hz: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    occlusion_severity_25hz: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))

    def __post_init__(self) -> None:
        t_len = int(len(self.target_present))
        if len(self.occlusion_type_25hz) != t_len:
            self.occlusion_type_25hz = np.where(self.target_present, 0, OCCLUSION_TURN_AWAY).astype(np.uint8)
        if len(self.occlusion_severity_25hz) != t_len:
            self.occlusion_severity_25hz = np.where(self.target_present, 0.0, 1.0).astype(np.float32)


def iter_cutfree_visible_segments(present_mask: np.ndarray, cut_before_frame: np.ndarray | None = None) -> list[tuple[int, int]]:
    pres = np.asarray(present_mask, dtype=bool).reshape(-1)
    T = int(pres.size)
    cuts = np.asarray(cut_before_frame, dtype=bool).reshape(-1) if (cut_before_frame is not None and len(cut_before_frame) == T) else np.zeros(T, dtype=bool)
    segs: list[tuple[int, int]] = []
    t = 0
    while t < T:
        if not pres[t]:
            t += 1
            continue
        end = t + 1
        while end < T and pres[end] and not cuts[end]:
            end += 1
        segs.append((t, end))
        t = end
    return segs


def smooth_rigid_upper_face_kps(
    kps_seq: np.ndarray, present_mask: np.ndarray, *, cut_before_frame: np.ndarray | None = None,
    window_frames: int = 9, polyorder: int = 2,
) -> np.ndarray:
    T = int(kps_seq.shape[0])
    out = np.zeros_like(kps_seq, dtype=np.float32)
    if T == 0:
        return out
    win = int(window_frames) + (1 if int(window_frames) % 2 == 0 else 0)
    po = int(polyorder)
    for s0, s1 in iter_cutfree_visible_segments(present_mask, cut_before_frame):
        seg = kps_seq[s0:s1].astype(np.float64)
        sl = s1 - s0
        ew = min(win, sl) if (sl % 2 == 1) else min(win, sl - 1)
        out[s0:s1] = sig.savgol_filter(seg, window_length=ew, polyorder=po, axis=0, mode="interp").astype(np.float32) if (ew > po and ew >= 3) else seg.astype(np.float32)
    return out


def _compute_mar_from_detection(det: FaceDetection | None, mouth_gray_patch: np.ndarray) -> float:
    if det is not None and det.landmarks_106 is not None and det.landmarks_106.shape == (106, 2):
        pts = det.landmarks_106
        w = float(np.linalg.norm(pts[61] - pts[52])) + 1e-6
        ih_c = float(np.linalg.norm(pts[60] - pts[62]))
        # Use side inner-lip pairs (54,66) & (57,70) when populated (nonzero), else pure center inner opening;
        # omits the inverted outer-lip height term that falsely penalized relaxed full closed lips!
        has_sides = bool(
            np.any(pts[54] != 0.0)
            and np.any(pts[66] != 0.0)
            and np.any(pts[57] != 0.0)
            and np.any(pts[70] != 0.0)
        )
        if has_sides:
            ih_l = float(np.linalg.norm(pts[54] - pts[66]))
            ih_r = float(np.linalg.norm(pts[57] - pts[70]))
            ih = 0.50 * ih_c + 0.25 * ih_l + 0.25 * ih_r
        else:
            ih = ih_c
        return float(np.clip(ih / w, 0.0, 1.5))
    h, w = mouth_gray_patch.shape[:2]
    inner = mouth_gray_patch[int(0.28 * h) : int(0.72 * h), int(0.22 * w) : int(0.78 * w)].astype(np.float32)
    if inner.size == 0:
        return 0.0
    p85 = float(np.percentile(inner, 85)) + 1e-4
    return float(np.clip((p85 - float(np.percentile(inner, 15))) / p85, 0.0, 1.0))


def _detect_crop_lip_occlusion(warped_rgb: np.ndarray, pts5: np.ndarray) -> tuple[int, float]:
    # Signed horizontal projection of nose tip onto eye-to-eye axis (true 3D yaw proxy; 0=frontal, >=0.72=~50+ deg)
    eye_vec = pts5[1] - pts5[0]
    eye_dist = float(np.linalg.norm(eye_vec))
    if eye_dist > 1e-4:
        eye_mid = 0.5 * (pts5[0] + pts5[1])
        u_eye = eye_vec / eye_dist
        yaw_asym = abs(float(np.dot(pts5[2] - eye_mid, u_eye))) / (0.5 * eye_dist)
        if yaw_asym > 0.72:
            return OCCLUSION_TURN_AWAY, 0.92
    H, W = warped_rgb.shape[:2]
    # Sample pure-skin reference from forehead + outer mid-cheeks (strictly excluding eyes/brows/glasses at 0.34H..0.49H!)
    forehead = warped_rgb[int(0.16 * H) : int(0.29 * H), int(0.30 * W) : int(0.70 * W)].reshape(-1, 3)
    chk_l = warped_rgb[int(0.50 * H) : int(0.60 * H), int(0.10 * W) : int(0.24 * W)].reshape(-1, 3)
    chk_r = warped_rgb[int(0.50 * H) : int(0.60 * H), int(0.76 * W) : int(0.90 * W)].reshape(-1, 3)
    ref_parts = [p for p in (forehead, chk_l, chk_r) if p.size > 0]
    if not ref_parts:
        return OCCLUSION_NONE, 0.0
    skin_mu = np.median(np.concatenate(ref_parts, axis=0).astype(np.float32), axis=0)
    skin_lum = max(float(np.mean(skin_mu)), 15.0)
    skin_chr = skin_mu / max(float(np.sum(skin_mu)), 1e-3)
    # Tighter mouth ROI excluding neck/collar below 0.90H
    my0, my1, mx0, mx1 = int(0.58 * H), int(0.90 * H), int(0.24 * W), int(0.76 * W)
    ym, xm = (my0 + my1) // 2, (mx0 + mx1) // 2
    quads = [
        warped_rgb[my0:ym, mx0:xm],
        warped_rgb[my0:ym, xm:mx1],
        warped_rgb[ym:my1, mx0:xm],
        warped_rgb[ym:my1, xm:mx1],
    ]
    anom = 0
    for q in quads:
        if q.size == 0:
            continue
        qf = q.astype(np.float32)
        q_mu = np.mean(qf, axis=(0, 1))
        q_lum = float(np.mean(q_mu))
        q_std = float(np.std(qf))
        dist = float(np.mean(np.abs(qf - skin_mu[None, None, :])))
        q_chr = q_mu / max(float(np.sum(q_mu)), 1e-3)
        chroma_diff = float(np.sum(np.abs(q_chr - skin_chr)))
        # Reject natural overhead chin shadows, dim backlighting & textured beards:
        # Flag ONLY genuine uniform dark occluders on normally lit faces (black foam mic: skin_lum>=80, lum_ratio<0.30, std<14)
        # OR solid foreign-color occluders (surgical mask/cup/colored bar: high chromaticity shift + low texture)!
        is_dark_solid = (skin_lum >= 80.0) and (q_lum < 0.30 * skin_lum) and (q_std < 14.0)
        is_foreign_solid = (dist >= 48.0) and (chroma_diff >= 0.16) and (q_std < 26.0)
        if is_dark_solid or is_foreign_solid:
            anom += 1
    if anom >= 3:
        return OCCLUSION_FULL, 0.92
    if anom >= 1:
        return OCCLUSION_HALF, 0.52
    return OCCLUSION_NONE, 0.0


def extract_stabilized_visual_track(
    frames_rgb: np.ndarray, tracked: TrackedClipFaces, *, crop_size: int = 112,
    mouth_roi_size: int = 88, savgol_window_frames: int = 9, savgol_polyorder: int = 2,
    lip_occlusion_detector: Any | None = None,
) -> StabilizedVisualTrack:
    T = int(frames_rgb.shape[0])
    sc = float(crop_size) / 112.0
    dst = CANONICAL_112_KPS5 * sc
    frgb = np.zeros((T, crop_size, crop_size, 3), dtype=np.uint8)
    mgray = np.zeros((T, mouth_roi_size, mouth_roi_size), dtype=np.uint8)
    mar_c = np.zeros(T, dtype=np.float32)
    occ_t = np.where(tracked.target_present, OCCLUSION_NONE, OCCLUSION_TURN_AWAY).astype(np.uint8)
    occ_s = np.where(tracked.target_present, 0.0, 1.0).astype(np.float32)
    if T == 0 or not np.any(tracked.target_present):
        return StabilizedVisualTrack(frgb, mgray, tracked.target_present.copy(), mar_c, np.zeros(T, dtype=np.float32), occ_t, occ_s)
    rk5 = np.zeros((T, 5, 2), dtype=np.float32)
    for t, det in enumerate(tracked.target_detections):
        if det is not None:
            rk5[t] = det.kps5
    sk5 = smooth_rigid_upper_face_kps(
        rk5, tracked.target_present, cut_before_frame=tracked.cut_before_frame,
        window_frames=savgol_window_frames, polyorder=savgol_polyorder,
    )
    dst4 = np.vstack([dst[:3], 0.5 * (dst[3] + dst[4])])
    mxc, myc, hm = round(56.0 * sc), round(85.0 * sc), max(16, round(28.0 * sc))
    for t in range(T):
        if not tracked.target_present[t]:
            continue
        pts = sk5[t]
        src4 = np.vstack([pts[:3], 0.5 * (pts[3] + pts[4])])
        m_aff, _ = cv2.estimateAffinePartial2D(src4, dst4, method=cv2.LMEDS)
        if m_aff is None:
            m_aff, _ = cv2.estimateAffinePartial2D(pts, dst)
        if m_aff is None:
            continue
        w_img = cv2.warpAffine(frames_rgb[t], m_aff, (crop_size, crop_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        if lip_occlusion_detector is not None:
            ot, os_val = lip_occlusion_detector.detect_frame(w_img, pts)
        else:
            ot, os_val = _detect_crop_lip_occlusion(w_img, pts)
        frgb[t], occ_t[t], occ_s[t] = w_img, ot, os_val
        mp = cv2.cvtColor(w_img[max(0, myc - hm) : min(crop_size, myc + hm), max(0, mxc - hm) : min(crop_size, mxc + hm)], cv2.COLOR_RGB2GRAY)
        mr = cv2.resize(mp, (mouth_roi_size, mouth_roi_size), interpolation=cv2.INTER_LINEAR)
        mgray[t], mar_c[t] = mr, _compute_mar_from_detection(tracked.target_detections[t], mr)
    le = np.zeros(T, dtype=np.float32)
    if T > 1:
        bv = tracked.target_present[1:] & tracked.target_present[:-1] & (~tracked.cut_before_frame[1:])
        le[1:] = np.where(bv, np.abs(mar_c[1:] - mar_c[:-1]), 0.0)
        le[0] = le[1]
    return StabilizedVisualTrack(frgb, mgray, tracked.target_present.copy(), mar_c, le, occ_t, occ_s)
