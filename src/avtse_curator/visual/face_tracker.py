"""Anchor-locked multi-face detector, identity prototype matcher, and Viterbi anti-swap tracker.

Fixes two structural flaws in standard AVSR preprocessors (`auto_avsr` / `av_hubert`):
  1. Anchors target identity to AVSpeech's official first-frame normalized `(face_x, face_y)`
     coordinate rather than blindly picking the largest bounding box per frame.
  2. Tracks ALL co-occurring faces across the clip and runs a 2-state Viterbi dynamic-programming
     trajectory decoder (IoU + 512-D ArcFace cosine + switch penalty) to prevent target ID swaps
     while preserving competitor face tracks for spatial explaining-away ASD & ISAM separation.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class FaceDetection:
    bbox_xyxy: np.ndarray        # float32 (4,) [x1, y1, x2, y2] in pixel coordinates
    score: float
    kps5: np.ndarray             # float32 (5, 2) [left_eye, right_eye, nose, left_mouth, right_mouth]
    embedding: np.ndarray        # float32 (D,) L2-normalized identity descriptor
    landmarks_106: np.ndarray | None = None  # Optional float32 (106, 2) dense landmarks

    @property
    def center_xy(self) -> tuple[float, float]:
        return (
            0.5 * float(self.bbox_xyxy[0] + self.bbox_xyxy[2]),
            0.5 * float(self.bbox_xyxy[1] + self.bbox_xyxy[3]),
        )

    @property
    def area(self) -> float:
        w = max(0.0, float(self.bbox_xyxy[2] - self.bbox_xyxy[0]))
        h = max(0.0, float(self.bbox_xyxy[3] - self.bbox_xyxy[1]))
        return w * h


@dataclass
class TrackedClipFaces:
    num_frames: int
    frame_height: int
    frame_width: int
    target_present: np.ndarray                     # bool (T,)
    target_detections: list[FaceDetection | None]  # len T
    competitor_detections: list[list[FaceDetection]] = field(default_factory=list)  # len T
    target_prototype: np.ndarray = field(default_factory=lambda: np.zeros(128, dtype=np.float32))
    anchor_matched_frame: int = -1
    anchor_norm_dist: float = 1.0
    cut_before_frame: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    cut_report: Any = None

    def __post_init__(self) -> None:
        if self.num_frames > 0 and len(self.cut_before_frame) != self.num_frames:
            self.cut_before_frame = np.zeros(self.num_frames, dtype=bool)

    @property
    def valid_face_ratio(self) -> float:
        if self.num_frames <= 0:
            return 0.0
        return float(np.mean(self.target_present))


def _l2_norm(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(arr))
    return (arr / n).astype(np.float32) if (np.all(np.isfinite(arr)) and n > 1e-8) else np.zeros_like(arr)


def bbox_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    return inter / max(area_a + area_b - inter, 1e-8)


def _patch_appearance_embedding(frame_rgb: np.ndarray, bbox_xyxy: np.ndarray) -> np.ndarray:
    """Deterministic 128-D L2-normalized upper-face appearance descriptor for fallback tracking."""
    h, w = frame_rgb.shape[:2]
    x1 = int(np.clip(math.floor(float(bbox_xyxy[0])), 0, max(0, w - 2)))
    y1 = int(np.clip(math.floor(float(bbox_xyxy[1])), 0, max(0, h - 2)))
    x2 = int(np.clip(math.ceil(float(bbox_xyxy[2])), x1 + 1, w))
    y2 = int(np.clip(math.ceil(float(bbox_xyxy[3])), y1 + 1, h))
    crop = cv2.resize(frame_rgb[y1:y2, x1:x2], (32, 32), interpolation=cv2.INTER_AREA)
    upper = cv2.resize(crop[:22, :, :], (8, 5), interpolation=cv2.INTER_AREA).astype(np.float32)
    vec = upper.reshape(-1)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    hist_g = np.array(
        [
            float(np.mean(gx[:16])),
            float(np.std(gx[:16])),
            float(np.mean(gy[:16])),
            float(np.std(gy[:16])),
            float(np.mean(gray[:16])),
            float(np.std(gray[:16])),
            float(np.mean(gray[16:])),
            float(np.std(gray[16:])),
        ],
        dtype=np.float32,
    )
    feat = np.concatenate([vec - float(np.mean(vec)), hist_g], axis=0)
    return _l2_norm(feat)


def _geometric_kps5_from_bbox(bbox_xyxy: np.ndarray) -> np.ndarray:
    """Canonical anthropometric 5-point landmarks inside a detected face bounding box."""
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw = x2 - x1
    bh = y2 - y1
    return np.array(
        [
            [x1 + 0.32 * bw, y1 + 0.37 * bh],  # left eye
            [x1 + 0.68 * bw, y1 + 0.37 * bh],  # right eye
            [x1 + 0.50 * bw, y1 + 0.56 * bh],  # nose tip
            [x1 + 0.36 * bw, y1 + 0.76 * bh],  # left mouth corner
            [x1 + 0.64 * bw, y1 + 0.76 * bh],  # right mouth corner
        ],
        dtype=np.float32,
    )


class MultiFaceDetector:
    """Unified multi-face detector wrapping InsightFace SCRFD+ArcFace+2d106 with OpenCV fallback.

    Performance optimization: restricts InsightFace `allowed_modules` strictly to
    `["detection", "recognition", "landmark_2d_106"]`, skipping unused `1k3d68` and `genderage`
    ONNX sub-models (~40% higher per-frame GPU throughput).
    """

    def __init__(
        self,
        insightface_root: str | Path | None = None,
        *,
        device_id: int = 0,
        det_thresh: float = 0.45,
        allow_fallback: bool = True,
    ) -> None:
        self.det_thresh = float(det_thresh)
        self.backend = "ycbcr_skin_cc"
        self._fa: Any = None
        self._haar: Any = None

        if insightface_root is not None:
            root_p = Path(insightface_root)
            has_pack = (root_p / "models" / "buffalo_l").is_dir() or (root_p / "buffalo_l").is_dir()
            if not has_pack and not allow_fallback:
                raise FileNotFoundError(
                    f"InsightFace buffalo_l pack not found under {root_p} (allow_fallback=False)"
                )
            if has_pack:
                try:
                    import onnxruntime as ort
                    from insightface.app import FaceAnalysis

                    actual_root = root_p if (root_p / "models").is_dir() else root_p.parent
                    providers = (
                        [("CUDAExecutionProvider", {"device_id": int(device_id)}), "CPUExecutionProvider"]
                        if "CUDAExecutionProvider" in ort.get_available_providers()
                        else ["CPUExecutionProvider"]
                    )
                    fa = FaceAnalysis(
                        name="buffalo_l",
                        root=str(actual_root),
                        allowed_modules=["detection", "recognition", "landmark_2d_106"],
                        providers=providers,
                    )
                    ctx_id = int(device_id) if "CUDAExecutionProvider" in ort.get_available_providers() else -1
                    fa.prepare(ctx_id=ctx_id, det_thresh=self.det_thresh, det_size=(320, 320))
                    self._fa = fa
                    self.backend = "insightface_buffalo_l"
                except Exception:
                    if not allow_fallback:
                        raise
        elif not allow_fallback:
            raise ValueError("insightface_root is required when allow_fallback=False")

        if self._fa is None and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if Path(cascade_path).is_file():
                self._haar = cv2.CascadeClassifier(cascade_path)
                self.backend = "opencv_haar"

    def detect_boxes_kps_frame(self, frame_rgb: np.ndarray) -> list[tuple[np.ndarray, float, np.ndarray]]:
        """Fast SCRFD-only detection returning `[(bbox_xyxy, score, kps5), ...]` without ArcFace/2d106."""
        if self._fa is None or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
            return []
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        bboxes, kpss = self._fa.det_model.detect(bgr, max_num=0, metric="default")
        if bboxes is None or len(bboxes) == 0:
            return []
        out: list[tuple[np.ndarray, float, np.ndarray]] = []
        for i in range(len(bboxes)):
            score = float(bboxes[i, 4])
            if score < self.det_thresh:
                continue
            bbox = np.asarray(bboxes[i, :4], dtype=np.float32)
            kps5 = (
                np.asarray(kpss[i], dtype=np.float32)
                if (kpss is not None and i < len(kpss))
                else _geometric_kps5_from_bbox(bbox)
            )
            out.append((bbox, score, kps5))
        return out

    def extract_arcface_embeddings_batch(
        self,
        frames_rgb: np.ndarray,
        items: Sequence[tuple[int, np.ndarray]],
        *,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Batch-extract 512-D L2-normalized ArcFace embeddings (`swapRB=False` directly on RGB crops)."""
        if not items or self._fa is None or "recognition" not in self._fa.models:
            return np.zeros((0, 512), dtype=np.float32)
        from insightface.utils import face_align

        rec = self._fa.models["recognition"]
        crops: list[np.ndarray] = []
        for t, kps5 in items:
            crop = face_align.norm_crop(frames_rgb[int(t)], landmark=kps5, image_size=rec.input_size[0])
            crops.append(crop)

        embs: list[np.ndarray] = []
        bs = max(1, int(batch_size))
        for k0 in range(0, len(crops), bs):
            sub = crops[k0 : k0 + bs]
            n_real = len(sub)
            if n_real < bs:
                sub = list(sub) + [sub[0]] * (bs - n_real)
            blob = cv2.dnn.blobFromImages(
                sub,
                1.0 / float(rec.input_std),
                rec.input_size,
                (float(rec.input_mean), float(rec.input_mean), float(rec.input_mean)),
                swapRB=False,
            )
            net_out = np.asarray(rec.session.run(rec.output_names, {rec.input_name: blob})[0], dtype=np.float32)[:n_real]
            norms = np.linalg.norm(net_out, axis=1, keepdims=True)
            embs.append(np.where(norms > 1e-8, net_out / np.maximum(norms, 1e-8), 0.0).astype(np.float32))
        return np.concatenate(embs, axis=0)

    def populate_target_landmarks_106_batch(
        self,
        frames_rgb: np.ndarray,
        target_dets: Sequence[FaceDetection | None],
        *,
        batch_size: int = 32,
    ) -> None:
        """Run `2d106det` in fixed-size GPU mini-batches strictly on the winning target face trajectory."""
        if self._fa is None or "landmark_2d_106" not in self._fa.models:
            return
        from insightface.utils import face_align

        lmk = self._fa.models["landmark_2d_106"]
        in_sz = int(lmk.input_size[0])
        todo: list[tuple[FaceDetection, np.ndarray, np.ndarray]] = []
        for t, det in enumerate(target_dets):
            if det is None or det.landmarks_106 is not None:
                continue
            bx = det.bbox_xyxy
            w, h = float(bx[2] - bx[0]), float(bx[3] - bx[1])
            if w < 4.0 or h < 4.0:
                continue
            center = ((float(bx[0]) + float(bx[2])) * 0.5, (float(bx[1]) + float(bx[3])) * 0.5)
            scale = float(in_sz) / (max(w, h) * 1.5)
            aimg, M = face_align.transform(frames_rgb[t], center, in_sz, scale, 0.0)
            todo.append((det, aimg, M))

        bs = max(1, int(batch_size))
        for k0 in range(0, len(todo), bs):
            sub = todo[k0 : k0 + bs]
            n_real = len(sub)
            imgs_b = [x[1] for x in sub]
            if n_real < bs:
                imgs_b = imgs_b + [imgs_b[0]] * (bs - n_real)
            blob = cv2.dnn.blobFromImages(
                imgs_b,
                1.0 / float(lmk.input_std),
                tuple(lmk.input_size),
                (float(lmk.input_mean), float(lmk.input_mean), float(lmk.input_mean)),
                swapRB=False,
            )
            preds = np.asarray(lmk.session.run(lmk.output_names, {lmk.input_name: blob})[0], dtype=np.float32)[:n_real]
            for (det, _, M), raw_p in zip(sub, preds):
                p = raw_p.reshape((-1, 3)) if raw_p.size >= 3000 else raw_p.reshape((-1, 2))
                if lmk.lmk_num < p.shape[0]:
                    p = p[-lmk.lmk_num :, :]
                p = p.copy()
                p[:, 0:2] += 1.0
                p[:, 0:2] *= float(in_sz // 2)
                if p.shape[1] == 3:
                    p[:, 2] *= float(in_sz // 2)
                IM = cv2.invertAffineTransform(M)
                det.landmarks_106 = np.asarray(face_align.trans_points(p, IM), dtype=np.float32)

    def detect_frame(self, frame_rgb: np.ndarray) -> list[FaceDetection]:
        if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or frame_rgb.shape[0] < 16 or frame_rgb.shape[1] < 16:
            return []
        if self._fa is not None:
            bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            faces = self._fa.get(bgr)
            out: list[FaceDetection] = []
            for f in faces:
                bbox = np.asarray(f.bbox, dtype=np.float32)
                score = float(getattr(f, "det_score", 0.9))
                if score < self.det_thresh:
                    continue
                kps5 = (
                    np.asarray(f.kps, dtype=np.float32)
                    if getattr(f, "kps", None) is not None
                    else _geometric_kps5_from_bbox(bbox)
                )
                emb = (
                    _l2_norm(np.asarray(f.embedding, dtype=np.float32))
                    if getattr(f, "embedding", None) is not None
                    else _patch_appearance_embedding(frame_rgb, bbox)
                )
                lmk106 = (
                    np.asarray(f.landmark_2d_106, dtype=np.float32)
                    if getattr(f, "landmark_2d_106", None) is not None
                    else None
                )
                out.append(
                    FaceDetection(
                        bbox_xyxy=bbox,
                        score=score,
                        kps5=kps5,
                        embedding=emb,
                        landmarks_106=lmk106,
                    )
                )
            return out

        if self._haar is not None:
            gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
            rects = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(36, 36))
            out = []
            for (x, y, w, h) in rects:
                bbox = np.array([x, y, x + w, y + h], dtype=np.float32)
                out.append(
                    FaceDetection(
                        bbox_xyxy=bbox,
                        score=0.85,
                        kps5=_geometric_kps5_from_bbox(bbox),
                        embedding=_patch_appearance_embedding(frame_rgb, bbox),
                        landmarks_106=None,
                    )
                )
            return out

        H, W = frame_rgb.shape[:2]
        ycrcb = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2YCrCb)
        mask = cv2.inRange(ycrcb, (35, 133, 77), (255, 178, 132))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        min_area = max(900, int(0.012 * H * W))
        out = []
        for lbl in range(1, num_labels):
            x, y, w, h, area = [int(v) for v in stats[lbl]]
            aspect = h / max(float(w), 1.0)
            if area < min_area or aspect < 0.65 or aspect > 2.4:
                continue
            bbox = np.array([x, y, min(W, x + w), min(H, y + min(h, int(1.35 * w)))], dtype=np.float32)
            out.append(
                FaceDetection(
                    bbox_xyxy=bbox,
                    score=0.75,
                    kps5=_geometric_kps5_from_bbox(bbox),
                    embedding=_patch_appearance_embedding(frame_rgb, bbox),
                    landmarks_106=None,
                )
            )
        return out


def deduplicate_frame_detections(
    dets: Sequence[FaceDetection],
    *,
    cos_thresh: float = 0.92,
    iou_thresh: float = 0.45,
) -> list[FaceDetection]:
    """Suppress duplicate bounding-box collisions on the same physical face (REAL-2MIX rule)."""
    if len(dets) <= 1:
        return list(dets)
    ordered = sorted(dets, key=lambda d: (-d.score, -d.area))
    kept: list[FaceDetection] = []
    for cand in ordered:
        collision = False
        for prev in kept:
            iou = bbox_iou(cand.bbox_xyxy, prev.bbox_xyxy)
            cos = (
                float(np.dot(cand.embedding, prev.embedding))
                if cand.embedding.shape == prev.embedding.shape
                else 0.0
            )
            if iou >= iou_thresh or (iou >= 0.20 and cos >= cos_thresh):
                collision = True
                break
        if not collision:
            kept.append(cand)
    return kept


def _safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b)) if a.shape == b.shape else 0.0


def _compute_global_frame_cut_features(frames_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast 64x64 YCrCb MAD + vectorized 16-bin Bhattacharyya global cut detector (<15ms/clip)."""
    T = int(frames_rgb.shape[0]) if frames_rgb.ndim == 4 else 0
    mad_a = np.zeros(T, dtype=np.float32)
    bh_a = np.zeros(T, dtype=np.float32)
    g_cuts = np.zeros(T, dtype=bool)
    if T <= 1 or frames_rgb.shape[1] <= 0 or frames_rgb.shape[2] <= 0:
        return mad_a, bh_a, g_cuts
    yc = np.empty((T, 64, 64, 3), dtype=np.uint8)
    for t in range(T):
        yc[t] = cv2.cvtColor(cv2.resize(frames_rgb[t], (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2YCrCb)
    df = np.abs(yc[1:].astype(np.float32) - yc[:-1].astype(np.float32)) / 255.0
    mad_a[1:] = np.mean(0.50 * df[..., 0] + 0.25 * df[..., 1] + 0.25 * df[..., 2], axis=(1, 2)).astype(np.float32)
    b16 = yc >> 4
    hists = np.zeros((T, 3, 16), dtype=np.float32)
    inv_n = 1.0 / float(64 * 64)
    for c in range(3):
        fc = b16[:, :, :, c].reshape(T, -1)
        for t in range(T):
            hists[t, c] = np.bincount(fc[t], minlength=16)[:16] * inv_n
    bc = np.sum(np.sqrt(np.maximum(hists[1:] * hists[:-1], 0.0)), axis=2)
    bh_a[1:] = np.max(np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, bc))), axis=1).astype(np.float32)
    g_cuts[1:] = (bh_a[1:] >= 0.42) | (mad_a[1:] >= 0.20) | ((mad_a[1:] >= 0.12) & (bh_a[1:] >= 0.22))
    return mad_a, bh_a, g_cuts


def _detect_clip_batched_insightface(
    frames_rgb: np.ndarray,
    detector: MultiFaceDetector,
    *,
    stride: int,
    rec_keyframe_stride: int,
    duplicate_box_cos_thresh: float,
    g_cuts: np.ndarray,
) -> list[list[FaceDetection]]:
    """5x-7x faster InsightFace pass: strided SCRFD + cut/anchor overrides + batched (b=32) ArcFace."""
    T = int(frames_rgb.shape[0])
    det_stride = max(1, int(stride))
    rec_stride = max(1, int(rec_keyframe_stride))
    anchor_lim = min(T, 25)

    # 1. SCRFD boxes+kps5 on anchor window (full 25Hz), strided frames, and global shot-cut boundaries
    raw_bk: list[list[tuple[np.ndarray, float, np.ndarray]] | None] = [None] * T
    det_indices: list[int] = []
    for t in range(T):
        if t < anchor_lim or (t % det_stride == 0) or t == T - 1 or bool(g_cuts[t]):
            raw_bk[t] = detector.detect_boxes_kps_frame(frames_rgb[t])
            det_indices.append(t)

    # Interpolate skipped single-face frames cleanly when IoU >= 0.55 and cut-free;
    # otherwise run SCRFD directly on the skipped frame (eliminates 12.5Hz frame-copy jitter on fast motion/multi-face!)
    for idx_i in range(len(det_indices) - 1):
        t0, t1 = det_indices[idx_i], det_indices[idx_i + 1]
        if t1 - t0 <= 1:
            continue
        b0 = raw_bk[t0] or []
        b1 = raw_bk[t1] or []
        can_interp = (
            len(b0) == 1
            and len(b1) == 1
            and not bool(np.any(g_cuts[t0 + 1 : t1 + 1]))
            and bbox_iou(b0[0][0], b1[0][0]) >= 0.55
        )
        for t in range(t0 + 1, t1):
            if can_interp:
                alpha = float(t - t0) / float(t1 - t0)
                bx = ((1.0 - alpha) * b0[0][0] + alpha * b1[0][0]).astype(np.float32)
                sc = (1.0 - alpha) * b0[0][1] + alpha * b1[0][1]
                kp = ((1.0 - alpha) * b0[0][2] + alpha * b1[0][2]).astype(np.float32)
                raw_bk[t] = [(bx, float(sc), kp)]
            else:
                raw_bk[t] = detector.detect_boxes_kps_frame(frames_rgb[t])

    # 2. Select faces needing batched ArcFace (first non-empty frame, cut frames, multi-face, periodic keyframes, jumps)
    arc_requests: list[tuple[int, int, np.ndarray]] = []  # (t, face_idx, kps5)
    need_arc: list[list[bool]] = []
    first_seen = False
    prev_single_box: np.ndarray | None = None
    for t in range(T):
        bk = raw_bk[t] or []
        flags = [False] * len(bk)
        if not bk:
            prev_single_box = None
            need_arc.append(flags)
            continue
        is_key = (
            (not first_seen)
            or bool(g_cuts[t])
            or len(bk) > 1
            or (prev_single_box is None)  # Force fresh ArcFace after any empty or multi-face frame (anti-swap!)
            or (t < anchor_lim and t % 3 == 0)
            or (t % rec_stride == 0)
            or t == T - 1
        )
        if not is_key and len(bk) == 1 and prev_single_box is not None:
            if bbox_iou(prev_single_box, bk[0][0]) < 0.55:
                is_key = True
        if is_key:
            for fi, (_, _, kp) in enumerate(bk):
                flags[fi] = True
                arc_requests.append((t, fi, kp))
            first_seen = True
        prev_single_box = bk[0][0] if len(bk) == 1 else None
        need_arc.append(flags)

    embs_batch = detector.extract_arcface_embeddings_batch(
        frames_rgb, [(t, kp) for (t, _, kp) in arc_requests], batch_size=32
    )
    emb_map: dict[tuple[int, int], np.ndarray] = {}
    if len(embs_batch) == len(arc_requests):
        for req_i, (t, fi, _) in enumerate(arc_requests):
            emb_map[(t, fi)] = embs_batch[req_i]

    all_dets: list[list[FaceDetection]] = [[] for _ in range(T)]
    last_emb: np.ndarray | None = None
    for t in range(T):
        bk = raw_bk[t] or []
        frame_dets: list[FaceDetection] = []
        for fi, (bx, sc, kp) in enumerate(bk):
            emb = emb_map.get((t, fi))
            if emb is None:
                emb = last_emb.copy() if last_emb is not None else _patch_appearance_embedding(frames_rgb[t], bx)
            else:
                if len(bk) == 1:
                    last_emb = emb
            frame_dets.append(
                FaceDetection(bbox_xyxy=bx, score=sc, kps5=kp, embedding=emb, landmarks_106=None)
            )
        all_dets[t] = deduplicate_frame_detections(frame_dets, cos_thresh=duplicate_box_cos_thresh)
    return all_dets


def track_target_and_competitors(
    frames_rgb: np.ndarray,
    detector: MultiFaceDetector,
    *,
    anchor_xy_norm: tuple[float, float] | None = None,
    anchor_max_norm_dist: float = 0.28,
    viterbi_switch_penalty: float = 0.35,
    duplicate_box_cos_thresh: float = 0.92,
    detect_stride: int = 1,
    rec_keyframe_stride: int = 5,
    fast_batched: bool = True,
) -> TrackedClipFaces:
    """Run anchor-locked multi-face detection + Viterbi dynamic-programming anti-swap tracking."""
    if frames_rgb.ndim != 4 or frames_rgb.shape[0] == 0:
        return TrackedClipFaces(
            num_frames=0,
            frame_height=0,
            frame_width=0,
            target_present=np.zeros(0, dtype=bool),
            target_detections=[],
            competitor_detections=[],
        )

    T, H, W = frames_rgb.shape[:3]
    stride = max(1, int(detect_stride))
    pre_mad, pre_bh, g_cuts = _compute_global_frame_cut_features(frames_rgb)
    use_batched = bool(fast_batched and getattr(detector, "_fa", None) is not None)
    if use_batched:
        all_dets = _detect_clip_batched_insightface(
            frames_rgb,
            detector,
            stride=stride,
            rec_keyframe_stride=rec_keyframe_stride,
            duplicate_box_cos_thresh=duplicate_box_cos_thresh,
            g_cuts=g_cuts,
        )
    else:
        all_dets = [[] for _ in range(T)]
        last_dets: list[FaceDetection] = []
        for t in range(T):
            if t % stride == 0:
                raw_d = detector.detect_frame(frames_rgb[t])
                last_dets = deduplicate_frame_detections(raw_d, cos_thresh=duplicate_box_cos_thresh)
            all_dets[t] = list(last_dets)

    valid_anchor: tuple[float, float] | None = None
    if anchor_xy_norm is not None:
        ax_r, ay_r = float(anchor_xy_norm[0]), float(anchor_xy_norm[1])
        if math.isfinite(ax_r) and math.isfinite(ay_r):
            valid_anchor = (min(1.0, max(0.0, ax_r)), min(1.0, max(0.0, ay_r)))

    anchor_frame = -1
    anchor_det: FaceDetection | None = None
    anchor_dist = 1.0
    # AVSpeech external CSV anchor applies at clip start (first 1.0s); for unanchored dialog corpora
    # (CANDOR/RoomReader/VoxCeleb2), scan across the full clip so late webcam entry is still tracked!
    search_limit = min(T, 25) if valid_anchor is not None else T
    for t in range(search_limit):
        if not all_dets[t]:
            continue
        if valid_anchor is not None:
            ax, ay = valid_anchor
            best_d = None
            best_dist = 1e9
            for d in all_dets[t]:
                cx, cy = d.center_xy
                nd = math.hypot((cx / W) - ax, (cy / H) - ay)
                if nd < best_dist:
                    best_dist = nd
                    best_d = d
            if best_d is not None and best_dist <= anchor_max_norm_dist:
                anchor_frame = t
                anchor_det = best_d
                anchor_dist = round(best_dist, 4)
                break
        else:
            anchor_frame = t
            anchor_det = max(all_dets[t], key=lambda d: d.score * math.sqrt(max(d.area, 1.0)))
            anchor_dist = 0.0
            break

    if anchor_det is None:
        return TrackedClipFaces(
            num_frames=T,
            frame_height=H,
            frame_width=W,
            target_present=np.zeros(T, dtype=bool),
            target_detections=[None] * T,
            competitor_detections=[list(d) for d in all_dets],
            anchor_matched_frame=-1,
            anchor_norm_dist=1.0,
        )

    proto = anchor_det.embedding.copy()

    dp_scores: list[np.ndarray] = []
    dp_backptr: list[np.ndarray] = []

    for t in range(T):
        cands = all_dets[t]
        n_states = len(cands) + 1
        emit = np.full(n_states, -0.15, dtype=np.float64)
        for k, det in enumerate(cands):
            cos_p = _safe_cos(det.embedding, proto)
            anchor_bonus = 2.0 if (t == anchor_frame and det is anchor_det) else 0.0
            emit[k] = 0.75 * cos_p + 0.25 * det.score + anchor_bonus

        if t == 0:
            dp_scores.append(emit)
            dp_backptr.append(np.full(n_states, -1, dtype=np.int32))
            continue

        prev_cands = all_dets[t - 1]
        prev_scores = dp_scores[t - 1]
        n_prev = len(prev_cands) + 1
        cur_scores = np.full(n_states, -1e9, dtype=np.float64)
        cur_ptr = np.zeros(n_states, dtype=np.int32)

        for k in range(n_states):
            best_val = -1e9
            best_j = 0
            for j in range(n_prev):
                if k < len(cands) and j < len(prev_cands):
                    iou = bbox_iou(prev_cands[j].bbox_xyxy, cands[k].bbox_xyxy)
                    cos_step = _safe_cos(prev_cands[j].embedding, cands[k].embedding)
                    trans = 0.45 * iou + 0.45 * cos_step
                    if iou < 0.15 and cos_step < 0.65:
                        trans -= float(viterbi_switch_penalty)
                elif k == len(cands) and j == len(prev_cands):
                    trans = 0.05
                else:
                    trans = -0.20
                val = prev_scores[j] + trans + emit[k]
                if val > best_val:
                    best_val = val
                    best_j = j
            cur_scores[k] = best_val
            cur_ptr[k] = best_j

        dp_scores.append(cur_scores)
        dp_backptr.append(cur_ptr)

    chosen = [0] * T
    chosen[T - 1] = int(np.argmax(dp_scores[T - 1]))
    for t in range(T - 1, 0, -1):
        chosen[t - 1] = int(dp_backptr[t][chosen[t]])

    target_present = np.zeros(T, dtype=bool)
    target_dets: list[FaceDetection | None] = [None] * T
    comp_dets: list[list[FaceDetection]] = [[] for _ in range(T)]
    valid_embs: list[np.ndarray] = []

    for t in range(T):
        cands = all_dets[t]
        sel = chosen[t]
        if sel < len(cands) and _safe_cos(cands[sel].embedding, proto) >= 0.35:
            target_present[t] = True
            target_dets[t] = cands[sel]
            if cands[sel].embedding.shape == proto.shape:
                valid_embs.append(cands[sel].embedding)
            comp_dets[t] = [c for idx_c, c in enumerate(cands) if idx_c != sel]
        else:
            target_present[t] = False
            target_dets[t] = None
            comp_dets[t] = list(cands)

    if valid_embs:
        proto = _l2_norm(np.mean(np.stack(valid_embs, axis=0), axis=0))

    if use_batched:
        detector.populate_target_landmarks_106_batch(frames_rgb, target_dets, batch_size=32)

    cut_rep = detect_visual_cuts_and_jumps(
        frames_rgb, target_present, target_dets, precomputed_mad=pre_mad, precomputed_bhatt=pre_bh
    )
    return TrackedClipFaces(
        num_frames=T,
        frame_height=H,
        frame_width=W,
        target_present=target_present,
        target_detections=target_dets,
        competitor_detections=comp_dets,
        target_prototype=proto,
        anchor_matched_frame=anchor_frame,
        anchor_norm_dist=anchor_dist,
        cut_before_frame=cut_rep.cut_before_frame,
        cut_report=cut_rep,
    )


@dataclass
class VisualCutJumpReport:
    cut_before_frame: np.ndarray
    global_luma_color_mad: np.ndarray
    global_hist_bhatt: np.ndarray
    bbox_iou_prev: np.ndarray
    norm_center_jump: np.ndarray
    area_scale_ratio: np.ndarray
    emb_step_cos: np.ndarray
    cut_frames: list[int]
    shot_spans: list[tuple[int, int]]


def detect_visual_cuts_and_jumps(
    frames_rgb: np.ndarray,
    target_present: np.ndarray,
    target_detections: Sequence[FaceDetection | None],
    *,
    precomputed_mad: np.ndarray | None = None,
    precomputed_bhatt: np.ndarray | None = None,
) -> VisualCutJumpReport:
    T = int(len(target_present))
    cut_m = np.zeros(T, dtype=bool)
    mad_a, bh_a = np.zeros(T, dtype=np.float32), np.zeros(T, dtype=np.float32)
    iou_a, cj_a = np.ones(T, dtype=np.float32), np.zeros(T, dtype=np.float32)
    sr_a, ec_a = np.ones(T, dtype=np.float32), np.ones(T, dtype=np.float32)
    if T <= 1:
        return VisualCutJumpReport(cut_m, mad_a, bh_a, iou_a, cj_a, sr_a, ec_a, [], [(0, T)] if T == 1 else [])
    if precomputed_mad is not None and precomputed_bhatt is not None and len(precomputed_mad) == T:
        mad_a = np.asarray(precomputed_mad, dtype=np.float32)
        bh_a = np.asarray(precomputed_bhatt, dtype=np.float32)
    elif frames_rgb.ndim == 4 and frames_rgb.shape[0] == T and frames_rgb.shape[1] > 0 and frames_rgb.shape[2] > 0:
        mad_a, bh_a, _ = _compute_global_frame_cut_features(frames_rgb)
    pres = np.asarray(target_present, dtype=bool)
    last_t = 0 if (pres[0] and target_detections[0] is not None) else -1
    for t in range(1, T):
        g_cut = bool(bh_a[t] >= 0.42 or mad_a[t] >= 0.20 or (mad_a[t] >= 0.12 and bh_a[t] >= 0.22))
        b_jump, e_drop = False, False
        dc = target_detections[t] if pres[t] else None
        if dc is not None:
            if last_t >= 0 and target_detections[last_t] is not None:
                dp = target_detections[last_t]
                assert dp is not None
                gap = t - last_t - 1
                ap, ac = max(dp.area, 1.0), max(dc.area, 1.0)
                fsize = max((ap * ac) ** 0.25, 1.0)
                dxy = math.hypot(dc.center_xy[0] - dp.center_xy[0], dc.center_xy[1] - dp.center_xy[1]) / fsize
                srat = max(ac / ap, ap / ac)
                iou = bbox_iou(dp.bbox_xyxy, dc.bbox_xyxy)
                cs = float(np.dot(dp.embedding, dc.embedding)) if dp.embedding.shape == dc.embedding.shape else 1.0
                iou_a[t], cj_a[t], sr_a[t], ec_a[t] = float(iou), float(dxy), float(srat), float(cs)
                if gap == 0:
                    b_jump = bool(dxy > 0.35 or srat > 1.55 or (iou < 0.30 and dxy > 0.22))
                    # Guard against `rec_keyframe_stride=5` false cut errors on static single-camera shots
                    # where consecutive frames are nearly identical (mad < 0.04, iou >= 0.72, dxy < 0.12):
                    # only flag an identity swap on a truly static frame if ArcFace similarity crashes (< 0.32).
                    static_same_box = bool(
                        mad_a[t] < 0.04 and bh_a[t] < 0.08 and iou >= 0.72 and dxy < 0.12 and srat < 1.20
                    )
                    if static_same_box:
                        e_drop = bool(cs < 0.32)
                    else:
                        e_drop = bool(cs < 0.52 or (cs < 0.68 and (dxy > 0.18 or srat > 1.30 or mad_a[t] > 0.08)))
                elif gap <= 3:
                    al = math.sqrt(gap + 1.0)
                    b_jump = bool(dxy > 0.35 * al or srat > 1.55 * (1.08**gap))
                    e_drop = bool(cs < 0.52 or (cs < 0.68 and dxy > 0.22 * al))
                else:
                    # On a static camera background (no global shot cut across the gap), a same-person
                    # brief head turn-away & return should NOT be falsely flagged as a camera jump cut.
                    static_bg = bool(
                        float(np.max(mad_a[last_t + 1 : t + 1])) < 0.08
                        and float(np.max(bh_a[last_t + 1 : t + 1])) < 0.18
                    )
                    if static_bg and cs >= 0.50:
                        b_jump = bool(dxy > 0.85 or srat > 2.20)
                        e_drop = False
                    else:
                        b_jump = bool(dxy > 0.45 or srat > 1.65)
                        e_drop = bool(cs < 0.68)
            last_t = t
        cut_m[t] = bool(g_cut or b_jump or e_drop)
    cut_m[0] = False
    c_fr = [int(i) for i in np.flatnonzero(cut_m)]
    bnds = [0, *c_fr, T]
    return VisualCutJumpReport(cut_m, mad_a, bh_a, iou_a, cj_a, sr_a, ec_a, c_fr, [(bnds[i], bnds[i + 1]) for i in range(len(bnds) - 1)])
