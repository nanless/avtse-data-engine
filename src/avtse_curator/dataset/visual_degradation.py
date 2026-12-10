"""Realistic Video Degradation Pipeline & 6-Step Physical RGBA Alpha-Matting Occluder Bank.

Closes the synthetic-vs-real visual domain gap via:
  1. Realistic online video degradations: in-memory PyAV H.264 temporal P-frame compression,
     far-field low-resolution blur, low-light exposure & sensor noise, directional motion blur,
     and OU random-walk bbox micro-jitter with inner zoom crop (zero `BORDER_REFLECT` double-cheeks!).
  2. `AlphaMattingOccluderBank`: object-group-split transparent RGBA cutouts (hands, mics, cups,
     masks) rendered with 6-step physical compositing: aspect-preserving scale + rotation,
     3-channel color-temperature alignment, target-matched optical defocus (MTF), genuine directional
     contact shadow, smooth cubic slide-in/out (bottom or angled), and post-composite camera grain.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import cv2
import numpy as np


def _h264_roundtrip_memory(frames_rgb: np.ndarray, *, crf: int = 32, gop: int = 25) -> np.ndarray | None:
    """In-memory PyAV H.264 encode/decode reproducing genuine temporal P-frame codec degradation."""
    try:
        import av

        T, H, W, _ = frames_rgb.shape
        if T < 4 or H % 2 != 0 or W % 2 != 0:
            return None
        buf = io.BytesIO()
        out_c = av.open(buf, mode="w", format="mp4")
        vs = out_c.add_stream("libx264", rate=25)
        vs.width, vs.height, vs.pix_fmt = W, H, "yuv420p"
        vs.options = {"crf": str(int(crf)), "preset": "ultrafast", "g": str(int(gop)), "bf": "0"}
        for t in range(T):
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frames_rgb[t]), format="rgb24")
            for pkt in vs.encode(vf):
                out_c.mux(pkt)
        for pkt in vs.encode():
            out_c.mux(pkt)
        out_c.close()

        buf.seek(0)
        in_c = av.open(buf, mode="r", format="mp4")
        dec = [fr.to_ndarray(format="rgb24") for fr in in_c.decode(video=0)]
        in_c.close()
        if len(dec) >= T:
            return np.stack(dec[:T], axis=0).astype(np.uint8)
    except Exception:
        return None
    return None


def apply_compound_video_degradation(
    video_frames: np.ndarray,
    rng: np.random.Generator,
    *,
    jpeg_prob: float = 0.65,
    lowres_prob: float = 0.50,
    lighting_prob: float = 0.60,
    blur_prob: float = 0.40,
    jitter_crop_prob: float = 0.50,
) -> np.ndarray:
    """Apply sequence-consistent realistic camera/codec degradations to `uint8 (T, H, W, 3)` RGB clips."""
    if video_frames.ndim != 4 or len(video_frames) == 0:
        return video_frames.copy()
    T, H, W, _ = video_frames.shape
    out = video_frames.astype(np.float32, copy=True)

    # 1. Sequence-consistent exposure / gamma / low-light + sensor read noise
    if rng.random() < lighting_prob:
        gamma = float(rng.uniform(0.78, 1.40))
        gain = float(rng.uniform(0.70, 1.20))
        bias = float(rng.uniform(-10.0, 10.0))
        out = np.clip(((np.clip(out, 0, 255) / 255.0) ** gamma) * 255.0 * gain + bias, 0, 255)
        if gain < 0.88:
            sigma = float(rng.uniform(1.8, 5.5))
            out = np.clip(out + rng.normal(0.0, sigma, size=out.shape).astype(np.float32), 0, 255)

    out_u8 = out.astype(np.uint8)

    # 2. Far-field low-resolution down/up-sampling
    if rng.random() < lowres_prob:
        down_s = int(rng.integers(max(28, H // 3), max(32, int(0.74 * H))))
        for t in range(T):
            sm = cv2.resize(out_u8[t], (down_s, down_s), interpolation=cv2.INTER_AREA)
            out_u8[t] = cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR)

    # 3. Directional motion blur or defocus Gaussian blur
    if rng.random() < blur_prob:
        k = int(rng.choice([3, 5]))
        if rng.random() < 0.5:
            ker = np.zeros((k, k), dtype=np.float32)
            ker[k // 2, :] = 1.0 / float(k)
            for t in range(T):
                out_u8[t] = cv2.filter2D(out_u8[t], -1, ker)
        else:
            for t in range(T):
                out_u8[t] = cv2.GaussianBlur(out_u8[t], (k, k), 0.9)

    # 4. Non-periodic OU random-walk bbox jitter + inner zoom crop (eliminates BORDER_REFLECT double-cheek edges!)
    if rng.random() < jitter_crop_prob:
        phi = 0.92
        tx = np.zeros(T, dtype=np.float64)
        ty = np.zeros(T, dtype=np.float64)
        for t in range(1, T):
            tx[t] = phi * tx[t - 1] + float(rng.normal(0.0, 0.55))
            ty[t] = phi * ty[t - 1] + float(rng.normal(0.0, 0.45))
        tx = np.clip(tx, -2.5, 2.5)
        ty = np.clip(ty, -2.0, 2.0)
        sc = float(rng.uniform(1.04, 1.10))
        for t in range(T):
            M = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), 0.0, sc)
            M[0, 2] += float(tx[t])
            M[1, 2] += float(ty[t])
            out_u8[t] = cv2.warpAffine(out_u8[t], M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 5. Authentic temporal H.264 4:2:0 compression (falls back to JPEG if codec unavailable)
    if rng.random() < jpeg_prob:
        h264_out = _h264_roundtrip_memory(out_u8, crf=int(rng.integers(28, 38)), gop=int(rng.integers(15, 35)))
        if h264_out is not None:
            out_u8 = h264_out
        else:
            q = int(rng.integers(30, 65))
            for t in range(T):
                ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out_u8[t], cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
                if ok:
                    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                    if dec is not None:
                        out_u8[t] = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    return out_u8


def _split_for_key(key: str) -> str:
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "train" if h < 80 else ("val" if h < 90 else "test")


class AlphaMattingOccluderBank:
    """Group-split bank of real RGBA PNG occluders with 6-step physical lighting, MTF & contact-shadow compositing."""

    def __init__(self, occluder_dir: str | Path, *, split: str = "train") -> None:
        self.root = Path(occluder_dir)
        self.split = split
        self.files: list[Path] = []
        if self.root.is_dir():
            for fp in sorted(self.root.rglob("*.png")):
                rel = fp.relative_to(self.root)
                # Split by object-group folder when nested (`category/object_id/pose.png`) to prevent pose leakage!
                split_key = str(rel.parent) if len(rel.parts) >= 3 else str(rel)
                if split == "all" or _split_for_key(split_key) == split:
                    self.files.append(fp)

    def __len__(self) -> int:
        return len(self.files)

    def apply_real_rgba_occlusion(
        self,
        video_frames: np.ndarray,
        rng: np.random.Generator,
        *,
        start_frame: int,
        end_frame: int,
        occlusion_type: int = 2,
    ) -> tuple[np.ndarray, float]:
        """Composite a real RGBA foreground cutout with aspect preservation, LAB tint match, MTF & real drop shadow."""
        T, H, W, _ = video_frames.shape
        st, ed = max(0, int(start_frame)), min(T, int(end_frame))
        out = video_frames.copy()
        if ed <= st or not self.files:
            return out, 0.0

        fp = self.files[int(rng.integers(0, len(self.files)))]
        rgba = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
            return out, 0.0
        rgb_fg = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32)
        alpha_fg = rgba[:, :, 3].astype(np.float32) / 255.0
        if rng.random() < 0.5:
            rgb_fg = rgb_fg[:, ::-1].copy()
            alpha_fg = alpha_fg[:, ::-1].copy()

        # 1. Aspect-ratio-preserving scale (never squashes thin mics or hands into deformed rectangles!)
        eye_h = int(0.50 * H)
        max_h = max(14, H - eye_h) if int(occlusion_type) == 2 else max(14, int(0.42 * H))
        max_w = int(0.76 * W) if int(occlusion_type) == 2 else int(0.48 * W)
        src_h, src_w = rgb_fg.shape[:2]
        scale = min(max_w / max(src_w, 1), max_h / max(src_h, 1))
        target_w = max(8, int(round(src_w * scale)))
        target_h = max(8, int(round(src_h * scale)))
        fg_r = cv2.resize(rgb_fg, (target_w, target_h), interpolation=cv2.INTER_AREA)
        al_r = cv2.resize(alpha_fg, (target_w, target_h), interpolation=cv2.INTER_AREA)

        # 2. 3-channel color-temperature & ambient brightness harmonization
        ref_f = out[max(0, st - 1)].astype(np.float32)
        fg_mask_bool = al_r > 0.25
        if np.any(fg_mask_bool):
            ref_rgb = np.mean(ref_f[int(0.25 * H) : int(0.75 * H), int(0.20 * W) : int(0.80 * W)], axis=(0, 1))
            fg_rgb = np.maximum(np.mean(fg_r[fg_mask_bool], axis=0), 18.0)
            ch_gain = np.clip((0.55 * ref_rgb + 0.45 * fg_rgb) / fg_rgb, 0.65, 1.35)
            fg_r = np.clip(fg_r * ch_gain[None, None, :], 0.0, 255.0)

        # 3. Optical sharpness (MTF) match to target face crop
        face_lap = float(cv2.Laplacian(cv2.cvtColor(out[max(0, st - 1)], cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
        if face_lap < 95.0:
            fg_r = cv2.GaussianBlur(fg_r, (3, 3), 0.9)

        # 4. Precompute genuine directional contact shadow mask
        cheek_l = float(np.mean(ref_f[int(0.32 * H) : int(0.48 * H), int(0.16 * W) : int(0.36 * W)]))
        cheek_r = float(np.mean(ref_f[int(0.32 * H) : int(0.48 * H), int(0.64 * W) : int(0.84 * W)]))
        light_dir = float(np.clip((cheek_r - cheek_l) / 45.0, -1.0, 1.0))
        sh_r = cv2.GaussianBlur(np.roll(al_r, int(round(-3.0 * light_dir)), axis=1), (9, 9), 2.8) * 0.32

        x_base = (W - target_w) // 2 if int(occlusion_type) == 2 else int(rng.choice([int(0.12 * W), max(0, W - target_w - int(0.12 * W))]))
        y_rest = max(eye_h, H - target_h)
        ramp = max(3, min(7, (ed - st) // 4))
        cov_vals: list[float] = []

        for idx, t in enumerate(range(st, ed)):
            rem = ed - 1 - t
            p_in = min(1.0, float(idx + 1) / float(ramp))
            p_out = min(1.0, float(rem + 1) / float(ramp)) if (ed - st) >= 2 * ramp else 1.0
            prog = 0.5 * (1.0 - float(np.cos(np.pi * min(p_in, p_out))))
            y_cur = max(eye_h, int(round(H - prog * (H - y_rest))))
            x_cur = max(0, min(W - target_w, x_base + int(round(1.6 * np.sin(0.20 * idx + 0.3)))))
            h_vis = min(target_h, H - y_cur)
            if h_vis <= 0:
                continue
            roi = out[t, y_cur : y_cur + h_vis, x_cur : x_cur + target_w].astype(np.float32)
            a_sl = al_r[:h_vis, :, None]
            s_sl = np.clip(sh_r[:h_vis] - al_r[:h_vis], 0.0, 0.35)[:, :, None]
            f_sl = fg_r[:h_vis]
            # Genuine soft contact shadow + alpha blend + subtle unified grain
            roi_shadowed = roi * (1.0 - s_sl)
            comp = (1.0 - a_sl) * roi_shadowed + a_sl * f_sl
            comp += rng.normal(0.0, 0.9, size=comp.shape).astype(np.float32)
            out[t, y_cur : y_cur + h_vis, x_cur : x_cur + target_w] = np.clip(comp, 0, 255).astype(np.uint8)
            cov_vals.append(float(np.mean(a_sl)))

        sev = float(np.clip(np.mean(cov_vals) if cov_vals else 0.5, 0.35, 0.99))
        return out, round(sev, 3)
