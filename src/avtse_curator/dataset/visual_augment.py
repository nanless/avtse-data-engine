"""Visual sequence synthesis & perturbation engine for Long-Form AV-TSE.

Eliminates the three fatal visual shortcuts in AV-TSE training:
  1. **Zero Static-Frame Freezing Shortcut**: Silent/listening target intervals (`QS` / `QQ`) are
     NEVER filled by repeating a single frozen frame (`dV/dt == 0`), which causes 3D-CNNs to use
     zero optical flow as a trivial mute switch and fail whenever a real listener blinks or nods.
     Instead, authentic `State B` silent-face clips are looped via **symmetric palindrome ping-pong
     playback** (`t_0 -> t_{K-1} -> t_1`) or synthesized with physiological micro-motion + closed lips.
  2. **Non-Vocal Lip-Motion Hard Negatives (`30%` of `QS`)**: Injects asynchronous/non-phonating
     lip-movement frames during `QS` (while an interfering talker speaks loudly and target GT == 0)
     so the model must verify phoneme-viseme phase lock rather than opening the mask on any lip motion.
  3. **A/V Micro-Jitter (`+-1..3` frames = `+-40..120ms`), Piecewise Freeze-and-Catchup, & Natural
     Lip Occlusion**: Hardens cross-modal attention against real-world camera/codec drift and hand/mic
     occlusions.
"""
from __future__ import annotations

import cv2
import numpy as np


def palindrome_loop_frames(frames: np.ndarray, target_len: int) -> np.ndarray:
    """Tile a real silent/micro-motion face clip `(K, H, W, C)` to `target_len` with zero jump cuts.

    Uses palindrome (`0, 1, ..., K-1, K-2, ..., 1`) reflection so consecutive frames ALWAYS remain
    temporally adjacent (`|t_{i+1} - t_i| == 1` frame) and `dV/dt != 0` naturally!
    """
    K = int(frames.shape[0])
    if target_len <= 0:
        return frames[:0].copy()
    if K <= 0:
        raise ValueError("Cannot palindrome-loop an empty frame array")
    if K == 1:
        # Even if a 1-frame fallback is passed, inject physiological rigid micro-drift + sensor noise
        return synthesize_natural_micro_motion_from_closed_frame(
            frames[0], target_len, rng=np.random.default_rng(target_len)
        )
    if K >= target_len:
        return frames[:target_len].copy()

    cycle = np.concatenate([frames, frames[-2:0:-1]], axis=0) if K > 2 else frames
    reps = (target_len + len(cycle) - 1) // len(cycle)
    tiled = np.tile(cycle, (reps, 1, 1, 1))[:target_len]
    return np.ascontiguousarray(tiled, dtype=frames.dtype)


def _ou_series(rng: np.random.Generator, n: int, *, std: float, tau_frames: float = 45.0) -> np.ndarray:
    """Generate a smooth non-periodic Ornstein-Uhlenbeck random walk for organic human micro-motion."""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    phi = float(np.exp(-1.0 / max(tau_frames, 2.0)))
    innov = float(std) * float(np.sqrt(max(1e-6, 1.0 - phi * phi)))
    z = np.zeros(n, dtype=np.float64)
    z[0] = float(rng.normal(0.0, 0.5 * std))
    eps = rng.normal(0.0, innov, size=n)
    for i in range(1, n):
        z[i] = phi * z[i - 1] + eps[i]
    return np.clip(z, -2.2 * std, 2.2 * std)


def synthesize_natural_micro_motion_from_closed_frame(
    base_frame_rgb: np.ndarray,
    target_len: int,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fallback when no separate `State B` clip exists for a speaker: apply organic non-periodic OU
    head drift, canonical-eye eyelid-warp periodic blink, and realistic camera read noise (`dV/dt != 0`).
    """
    if target_len <= 0:
        return np.empty((0, *base_frame_rgb.shape), dtype=np.uint8)
    H, W, C = base_frame_rgb.shape
    out = np.empty((target_len, H, W, C), dtype=np.uint8)
    tx = _ou_series(rng, target_len, std=0.60, tau_frames=40.0)
    ty = _ou_series(rng, target_len, std=0.45, tau_frames=50.0)
    ang = _ou_series(rng, target_len, std=0.40, tau_frames=55.0)

    # Canonical 112x112 eye centers: (38.3, 46.7) & (73.5, 46.5) scaled to (W, H)
    sx, sy = W / 112.0, H / 112.0
    eyes_xy = [(38.3 * sx, 46.7 * sy), (73.5 * sx, 46.5 * sy)]
    eye_rx, eye_ry = max(3.5, 9.5 * sx), max(2.2, 4.4 * sy)
    yy_g, xx_g = np.mgrid[0:H, 0:W].astype(np.float32)
    # Build smooth eyelid downward-displacement field (pulls real upper-eyelid skin gently over pupil!)
    lid_pull_y = np.zeros((H, W), dtype=np.float32)
    for ex, ey in eyes_xy:
        dx_n = (xx_g - ex) / eye_rx
        dy_n = (yy_g - ey) / eye_ry
        w_eye = np.exp(-0.5 * (dx_n**2 + dy_n**2))
        lid_pull_y += (4.2 * sy) * w_eye

    # Schedule natural blinks every 2.8–4.4 seconds (70–110 frames), 4 frames per blink
    blink_profile = np.zeros(target_len, dtype=np.float32)
    b_t = int(rng.integers(20, 65))
    while b_t + 4 < target_len:
        blink_profile[b_t : b_t + 4] = np.array([0.42, 0.95, 0.78, 0.28], dtype=np.float32)
        b_t += int(rng.integers(70, 110))

    base_f = base_frame_rgb.astype(np.float32)
    for i in range(target_len):
        M = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), float(ang[i]), 1.015)
        M[0, 2] += float(tx[i])
        M[1, 2] += float(ty[i])
        warped = cv2.warpAffine(
            base_f, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        bp = float(blink_profile[i])
        if bp > 0.01:
            # Local eyelid skin remap + subtle lash crease darkening (looks natural even behind glasses!)
            map_x = xx_g
            map_y = np.clip(yy_g - bp * lid_pull_y, 0.0, float(H - 1)).astype(np.float32)
            warped = cv2.remap(warped, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            crease = np.clip(bp * (lid_pull_y / max(4.2 * sy, 1e-4)) * 0.14, 0.0, 0.18)[..., None]
            warped = warped * (1.0 - crease)
        # Signal-dependent subtle Gaussian camera read noise
        sigma = np.sqrt(0.015 * np.maximum(warped, 0.0) + 1.4).astype(np.float32)
        noisy = warped + rng.normal(0.0, 1.0, size=warped.shape).astype(np.float32) * sigma
        out[i] = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    return out


def apply_global_av_micro_jitter(
    video_frames: np.ndarray,
    offset_frames: int,
) -> np.ndarray:
    """Shift visual stream by `offset_frames in [-3, +3]` (`+-120ms @ 25fps`) with edge padding.

    Audio waveform & target ground-truth timeline remain 100% untouched so the separator learns
    invariance to real-world camera/Bluetooth/container A/V offsets. Always returns a fresh copy.
    """
    k = int(offset_frames)
    if k == 0 or len(video_frames) == 0:
        return video_frames.copy()
    T = len(video_frames)
    if abs(k) >= T:
        return np.repeat(video_frames[:1] if k > 0 else video_frames[-1:], T, axis=0)
    if k > 0:
        pad = np.repeat(video_frames[:1], k, axis=0)
        return np.concatenate([pad, video_frames[: T - k]], axis=0)
    k_abs = -k
    pad = np.repeat(video_frames[-1:], k_abs, axis=0)
    return np.concatenate([video_frames[k_abs:], pad], axis=0)


def shift_1d_edge(arr: np.ndarray, offset_frames: int) -> np.ndarray:
    """Shift a 1D per-frame label array by `offset_frames` identically to `apply_global_av_micro_jitter`."""
    k = int(offset_frames)
    if k == 0 or len(arr) == 0:
        return arr.copy()
    T = len(arr)
    if abs(k) >= T:
        return np.repeat(arr[:1] if k > 0 else arr[-1:], T, axis=0)
    if k > 0:
        return np.concatenate([np.repeat(arr[:1], k, axis=0), arr[: T - k]], axis=0)
    k_abs = -k
    return np.concatenate([arr[k_abs:], np.repeat(arr[-1:], k_abs, axis=0)], axis=0)


def apply_piecewise_freeze_with_mask(
    video_frames: np.ndarray,
    rng: np.random.Generator,
    *,
    freeze_len_frames: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate streaming packet-stall & catch-up, returning `(video_out, freeze_mask_25hz)`."""
    T = len(video_frames)
    out = video_frames.copy()
    freeze_mask = np.zeros(T, dtype=bool)
    k = min(int(freeze_len_frames), T // 4)
    if k < 2 or T < 12 or (T - k - 1) <= 2:
        return out, freeze_mask
    st = int(rng.integers(2, T - k - 1))
    out[st : st + k] = out[st : st + 1]
    freeze_mask[st : st + k] = True
    return out, freeze_mask


def apply_piecewise_freeze_and_catchup(
    video_frames: np.ndarray,
    rng: np.random.Generator,
    *,
    freeze_len_frames: int = 8,
) -> np.ndarray:
    """Simulate real streaming packet-stall & catch-up (`k` frozen frames -> jump ahead `k` frames)."""
    out, _ = apply_piecewise_freeze_with_mask(video_frames, rng, freeze_len_frames=freeze_len_frames)
    return out


def apply_natural_lip_occlusion_or_dropout(
    video_frames: np.ndarray,
    rng: np.random.Generator,
    *,
    full_blackout: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Occlude mouth region (mic/hand/cup proxy) or drop full frames on a random sub-span.

    Crucially applied ORTHOGONALLY to target speech (`SQ`/`SS` as well as `QS`/`QQ`) so the network
    must fall back on anchored voiceprint momentum when the speaker's mouth is covered!

    Returns:
        `(perturbed_frames, occluded_frame_mask)`
    """
    T, H, W = video_frames.shape[:3]
    out = video_frames.copy()
    occ_mask = np.zeros(T, dtype=bool)
    if T == 0:
        return out, occ_mask

    if full_blackout:
        out[:] = 0
        occ_mask[:] = True
        return out, occ_mask

    max_span = max(1, T // 2)
    min_span = min(max(1, T // 8), max_span)
    span_len = int(rng.integers(min_span, max_span + 1))
    st = int(rng.integers(0, max(1, T - span_len + 1)))
    ed = min(T, st + span_len)
    occ_mask[st:ed] = True

    if rng.random() < 0.35:
        # Complete camera cut-away / frame drop on [st:ed]
        out[st:ed] = 0
    else:
        # Structured lower-face object occlusion (simulating handheld mic, cup, or hand over mouth)
        cx = int(W * rng.uniform(0.38, 0.62))
        cy = int(H * rng.uniform(0.68, 0.82))
        rw = int(W * rng.uniform(0.22, 0.36))
        rh = int(H * rng.uniform(0.16, 0.28))
        color = tuple(int(c) for c in rng.integers(25, 210, size=3))
        x0, x1 = max(0, cx - rw), min(W, cx + rw)
        y0, y1 = max(0, cy - rh), min(H, cy + rh)
        out[st:ed, y0:y1, x0:x1] = np.asarray(color, dtype=np.uint8)

    return out, occ_mask

OCCLUSION_SOURCE_NONE = 0
OCCLUSION_SOURCE_REAL = 1
OCCLUSION_SOURCE_SYNTHETIC = 2
OCCLUSION_SOURCE_DROPOUT = 3

OCCLUSION_BLACKOUT = 4
OCCLUSION_FREEZE = 5


def apply_post_lock_occlusion_event(
    video_frames: np.ndarray,
    rng: np.random.Generator,
    *,
    start_frame: int,
    end_frame: int,
    occlusion_type: int,
    occlusion_source: int = OCCLUSION_SOURCE_SYNTHETIC,
    donor_texture_frame: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Render realistic post-lock `half_occlusion (1)`, `full_occlusion (2)`, `turn_away (3)`, `blackout (4)`, or `freeze (5)`."""
    T, H, W, _ = video_frames.shape
    st, ed = max(0, int(start_frame)), min(T, int(end_frame))
    out = video_frames.copy()
    if ed <= st or T == 0:
        return out, 0.0
    if occlusion_source == OCCLUSION_SOURCE_DROPOUT or int(occlusion_type) in (OCCLUSION_BLACKOUT, OCCLUSION_FREEZE):
        if int(occlusion_type) == OCCLUSION_FREEZE:
            ref_idx = max(0, st - 1)
            out[st:ed] = out[ref_idx : ref_idx + 1]
        elif int(occlusion_type) in (3, OCCLUSION_BLACKOUT) or rng.random() < 0.50:
            out[st:ed] = 0
        else:
            ref_idx = max(0, st - 1)
            out[st:ed] = out[ref_idx : ref_idx + 1]
        return out, 1.0

    if int(occlusion_type) == 3:  # turn_away: 3D perspective yaw rotation + motion blur + defocused room background + smooth return!
        span_len = ed - st
        ramp = max(4, min(10, span_len // 3))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        ref_f = out[max(0, st - 1)]
        # Build natural bokeh room background using BOTH outer borders (inpainted feel, never a single striped edge!)
        edge_w = max(8, W // 6)
        b_l = cv2.resize(ref_f[:, :edge_w], (W // 2, H), interpolation=cv2.INTER_LINEAR)
        b_r = cv2.resize(ref_f[:, W - edge_w :], (W - W // 2, H), interpolation=cv2.INTER_LINEAR)
        bg_img = cv2.GaussianBlur(np.concatenate([b_l, b_r], axis=1), (25, 25), 9.0).astype(np.float32) * 0.78
        src_pts = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
        for idx, t in enumerate(range(st, ed)):
            rem = (ed - 1) - t
            al_in = min(1.0, float(idx + 1) / float(ramp))
            al_out = min(1.0, float(rem + 1) / float(ramp)) if span_len >= 2 * ramp else 1.0
            raw_al = min(al_in, al_out)
            al = 0.5 * (1.0 - float(np.cos(np.pi * raw_al)))
            # True 3D perspective foreshortening (near side slightly taller, far side compressed & shifted)
            sx = max(0.18, float(np.cos(al * 1.28)))
            shift_x = sign * 0.44 * W * al
            x_l = (1.0 - sx) * W * 0.5 + shift_x
            x_r = x_l + sx * W
            persp_y = 0.08 * H * al
            if sign > 0:
                dst_pts = np.array([[x_l, persp_y], [x_r, 0.0], [x_r, H - 1.0], [x_l, H - 1.0 - persp_y]], dtype=np.float32)
            else:
                dst_pts = np.array([[x_l, 0.0], [x_r, persp_y], [x_r, H - 1.0 - persp_y], [x_l, H - 1.0]], dtype=np.float32)
            H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
            wp = cv2.warpPerspective(out[t], H_mat, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            fg_mask = cv2.warpPerspective(
                np.ones((H, W), dtype=np.float32), H_mat, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
            )
            # Mild directional motion blur during active head rotation ramps
            if 0.05 < raw_al < 0.95:
                k_mb = np.zeros((1, 5), dtype=np.float32)
                k_mb[0, :] = 0.2
                wp = cv2.filter2D(wp, -1, k_mb)
            fg_mask = cv2.GaussianBlur(fg_mask, (7, 7), 2.0) * max(0.0, 1.0 - 0.92 * (al**1.8))
            fg_m3 = fg_mask[..., None]
            bg_shift = int(round(1.2 * np.sin(0.18 * idx)))
            bg_live = np.roll(bg_img, bg_shift, axis=1) + rng.normal(0.0, 1.2, size=(H, W, 3)).astype(np.float32)
            out[t] = np.clip(fg_m3 * wp.astype(np.float32) + (1.0 - fg_m3) * bg_live, 0, 255).astype(np.uint8)
        return out, 1.0

    # Render realistic bokeh photographic foreground pass-by / contoured occluder matched to target lighting
    # (directional cheek shading, target MTF defocus matching, real cast shadow, cubic slide-in/out!)
    ref_f = out[max(0, st - 1)]
    cheek_l = ref_f[int(0.32 * H) : int(0.48 * H), int(0.16 * W) : int(0.36 * W)].astype(np.float32)
    cheek_r = ref_f[int(0.32 * H) : int(0.48 * H), int(0.64 * W) : int(0.84 * W)].astype(np.float32)
    lum_l = float(np.mean(cheek_l)) if cheek_l.size > 0 else 128.0
    lum_r = float(np.mean(cheek_r)) if cheek_r.size > 0 else 128.0
    light_dir = float(np.clip((lum_r - lum_l) / 45.0, -1.0, 1.0))  # +1 = light from right, -1 = from left
    cheek = cheek_l if cheek_l.size > 0 else ref_f.astype(np.float32)

    use_bokeh_donor = donor_texture_frame is not None and donor_texture_frame.shape[:2] == (H, W) and rng.random() < 0.55
    style = int(rng.integers(0, 4))
    eye_h = int(0.50 * H)

    obj_mask = np.zeros((H, W), dtype=np.float32)
    yy_g, xx_g = np.mgrid[0:H, 0:W].astype(np.float32)
    side = -1 if rng.random() < 0.5 else 1

    if int(occlusion_type) == 2:
        if style == 0:  # Curved hand/palm covering lower mouth & chin
            cv2.ellipse(obj_mask, (int(0.50 * W), int(0.84 * H)), (int(0.30 * W), int(0.24 * H)), 0, 0, 360, 1.0, -1)
            cv2.ellipse(obj_mask, (int(0.34 * W), int(0.68 * H)), (int(0.11 * W), int(0.14 * H)), -14, 0, 360, 1.0, -1)
            cv2.ellipse(obj_mask, (int(0.50 * W), int(0.66 * H)), (int(0.12 * W), int(0.15 * H)), 0, 0, 360, 1.0, -1)
            cv2.ellipse(obj_mask, (int(0.66 * W), int(0.68 * H)), (int(0.11 * W), int(0.14 * H)), 14, 0, 360, 1.0, -1)
            base_c = np.clip(np.mean(cheek, axis=(0, 1)) * float(rng.uniform(0.76, 0.88)), 35, 225)
        elif style == 1:  # Studio foam microphone windscreen + diagonal boom stem
            cv2.ellipse(obj_mask, (int(0.50 * W), int(0.76 * H)), (int(0.28 * W), int(0.22 * H)), 0, 0, 360, 1.0, -1)
            cv2.line(obj_mask, (int(0.50 * W), int(0.86 * H)), (int(0.12 * W) if side < 0 else int(0.88 * W), H), 1.0, max(5, int(0.08 * W)))
            base_c = np.array([34.0, 36.0, 40.0], dtype=np.float32)
        elif style == 2:  # Curved ceramic coffee cup lifted to mouth
            cv2.ellipse(obj_mask, (int(0.50 * W), int(0.84 * H)), (int(0.31 * W), int(0.28 * H)), 0, 0, 360, 1.0, -1)
            cv2.rectangle(obj_mask, (int(0.22 * W), int(0.66 * H)), (int(0.78 * W), H), 1.0, -1)
            base_c = rng.uniform(75.0, 195.0, size=3).astype(np.float32)
        else:  # Contoured curved face mask
            pts_poly = np.array(
                [
                    [int(0.16 * W), int(0.64 * H)], [int(0.36 * W), int(0.56 * H)], [int(0.50 * W), int(0.53 * H)],
                    [int(0.64 * W), int(0.56 * H)], [int(0.84 * W), int(0.64 * H)], [int(0.80 * W), int(0.96 * H)],
                    [int(0.50 * W), H], [int(0.20 * W), int(0.96 * H)],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(obj_mask, [pts_poly], 1.0)
            base_c = np.array([150.0, 184.0, 212.0], dtype=np.float32) if rng.random() < 0.5 else np.array([48.0, 52.0, 58.0], dtype=np.float32)
        sev = float(rng.uniform(0.90, 0.99))
    else:
        cx = int((0.36 if side < 0 else 0.64) * W)
        if style == 1:
            cv2.ellipse(obj_mask, (cx, int(0.78 * H)), (int(0.17 * W), int(0.15 * H)), -22 * side, 0, 360, 1.0, -1)
            cv2.line(obj_mask, (cx, int(0.82 * H)), (0 if side < 0 else W, H), 1.0, max(4, int(0.06 * W)))
            base_c = np.array([34.0, 36.0, 40.0], dtype=np.float32)
        elif style == 0:
            cv2.ellipse(obj_mask, (cx, int(0.80 * H)), (int(0.17 * W), int(0.19 * H)), -15 * side, 0, 360, 1.0, -1)
            cv2.ellipse(obj_mask, (cx - side * int(0.06 * W), int(0.68 * H)), (int(0.08 * W), int(0.11 * H)), -10 * side, 0, 360, 1.0, -1)
            base_c = np.clip(np.mean(cheek, axis=(0, 1)) * float(rng.uniform(0.76, 0.88)), 35, 225)
        else:
            cv2.ellipse(obj_mask, (cx, int(0.84 * H)), (int(0.19 * W), int(0.21 * H)), -18 * side, 0, 360, 1.0, -1)
            base_c = rng.uniform(65.0, 180.0, size=3).astype(np.float32)
        sev = float(rng.uniform(0.44, 0.58))

    # Build photorealistic bokeh texture (from real donor camera frame OR directionally-lit surface)
    x_norm = (xx_g - 0.5 * W) / max(0.35 * W, 1.0)
    y_norm = (yy_g - 0.72 * H) / max(0.30 * H, 1.0)
    dir_shade = np.clip(1.0 + 0.18 * light_dir * x_norm - 0.14 * (x_norm**2) - 0.12 * np.maximum(0.0, y_norm), 0.62, 1.18)
    if use_bokeh_donor and donor_texture_frame is not None and style != 1:
        # True shallow-DOF bokeh foreground texture from another real video frame (zero cartoon look!)
        d_blur = cv2.GaussianBlur(donor_texture_frame.astype(np.float32), (11, 11), 3.6)
        # Harmonize luminance lightly toward target lighting
        d_lum = max(float(np.mean(d_blur)), 25.0)
        t_lum = 0.5 * (lum_l + lum_r)
        l_scale = float(np.clip((0.55 * t_lum + 0.45 * d_lum) / d_lum, 0.60, 1.35))
        tex_base = np.clip(d_blur * l_scale * dir_shade[..., None], 0.0, 255.0)
    else:
        if style == 1:
            grain = rng.normal(0.0, 6.5, size=(H, W, 1)).astype(np.float32)
        elif style == 3:
            grain = (5.5 * np.sin(2.0 * np.pi * yy_g / max(8.0, 0.08 * H)))[..., None].astype(np.float32)
        else:
            grain = rng.normal(0.0, 2.8, size=(H, W, 1)).astype(np.float32)
        tex_base = np.clip(base_c[None, None, :] * dir_shade[..., None] + grain, 0.0, 255.0)

    # Match occluder sharpness to target face blur (MTF matching so occluder never looks sharper than face!)
    face_lap = float(cv2.Laplacian(cv2.cvtColor(ref_f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
    if face_lap < 90.0:
        tex_base = cv2.GaussianBlur(tex_base, (5, 5), 1.3)

    obj_mask[:eye_h] = 0.0
    alpha_full = cv2.GaussianBlur(obj_mask, (9, 9), 2.2)
    alpha_full[:eye_h] = 0.0
    sh_dx = int(round(-3.0 * light_dir))
    shadow_src = np.roll(np.roll(obj_mask, -2, axis=0), sh_dx, axis=1)
    shadow_full = np.clip(cv2.GaussianBlur(shadow_src, (11, 11), 3.2) - obj_mask, 0.0, 1.0) * 0.34
    shadow_full[:eye_h] = 0.0

    span_len = ed - st
    slide_f = max(2, min(6, span_len // 4)) if span_len >= 8 else 1
    ou_dx = _ou_series(rng, span_len, std=1.1, tau_frames=18.0)
    for idx, t in enumerate(range(st, ed)):
        rem = (ed - 1) - t
        e_in = min(1.0, float(idx + 1) / float(slide_f))
        e_out = min(1.0, float(rem + 1) / float(slide_f)) if span_len >= 2 * slide_f else 1.0
        ease = 0.5 * (1.0 - float(np.cos(np.pi * min(e_in, e_out))))
        dy = int(round((1.0 - ease) * (0.42 * H)))
        dx = int(round(ou_dx[idx]))
        M_s = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
        al_t = cv2.warpAffine(alpha_full, M_s, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        sh_t = cv2.warpAffine(shadow_full, M_s, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        tex_t = cv2.warpAffine(tex_base, M_s, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        al_t[:eye_h] = 0.0
        sh_t[:eye_h] = 0.0
        frame_f = out[t].astype(np.float32) * (1.0 - sh_t[..., None])
        al3 = al_t[..., None]
        comp = (1.0 - al3) * frame_f + al3 * tex_t
        # Subtle unified post-composite camera grain strictly below eye_h (keeps [0:eye_h] bit-exact!)
        comp[eye_h:] += rng.normal(0.0, 1.1, size=comp[eye_h:].shape).astype(np.float32)
        comp[:eye_h] = out[t, :eye_h].astype(np.float32)
        out[t] = np.clip(comp, 0, 255).astype(np.uint8)
    return out, round(sev, 3)


def compute_occlusion_elapsed_sec_25hz(occ_type_25hz: np.ndarray) -> np.ndarray:
    """Compute elapsed seconds since onset of each contiguous occlusion run (`>0` -> `0.04, 0.08, ...`)."""
    arr = np.asarray(occ_type_25hz, dtype=np.int32).reshape(-1)
    el = np.zeros(arr.size, dtype=np.float32)
    run = 0
    for t in range(arr.size):
        if arr[t] > 0:
            run += 1
            el[t] = round(run / 25.0, 3)
        else:
            run = 0
    return el
