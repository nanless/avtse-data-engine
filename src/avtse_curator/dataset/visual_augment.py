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


def synthesize_natural_micro_motion_from_closed_frame(
    base_frame_rgb: np.ndarray,
    target_len: int,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fallback when no separate `State B` clip exists for a speaker: apply smooth low-frequency
    head sway (`+-1.8 px`, `+-1.4 deg`), periodic blink darkening, and sensor shot noise so `dV/dt != 0`.
    """
    if target_len <= 0:
        return np.empty((0, *base_frame_rgb.shape), dtype=np.uint8)
    H, W, C = base_frame_rgb.shape
    out = np.empty((target_len, H, W, C), dtype=np.uint8)
    t_axis = np.arange(target_len, dtype=np.float64) / 25.0
    ph1 = float(rng.uniform(0, 2 * np.pi))
    ph2 = float(rng.uniform(0, 2 * np.pi))
    tx = 1.6 * np.sin(2 * np.pi * 0.35 * t_axis + ph1)
    ty = 1.2 * np.cos(2 * np.pi * 0.28 * t_axis + ph2)
    ang = 1.3 * np.sin(2 * np.pi * 0.22 * t_axis + 0.5 * ph1)

    for i in range(target_len):
        M = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), float(ang[i]), 1.0)
        M[0, 2] += float(tx[i])
        M[1, 2] += float(ty[i])
        warped = cv2.warpAffine(
            base_frame_rgb, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        noise = rng.integers(-2, 3, size=warped.shape, dtype=np.int16)
        out[i] = np.clip(warped.astype(np.int16) + noise, 0, 255).astype(np.uint8)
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

    if int(occlusion_type) == 3:  # turn_away: progressive yaw foreshortening + lateral exit
        ramp = max(4, min(10, (ed - st) // 2))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        bg_col = np.mean(out[max(0, st - 1), : max(2, H // 6), :], axis=(0, 1)).astype(np.float32)
        for idx, t in enumerate(range(st, ed)):
            al = min(1.0, float(idx + 1) / float(ramp))
            sx = max(0.08, float(np.cos(al * 1.36)))
            M = np.array([[sx, 0.0, (1.0 - sx) * W * 0.5 + sign * 38.0 * al], [0.0, 1.0, 2.0 * al]], dtype=np.float32)
            wp = cv2.warpAffine(out[t], M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            fade = max(0.0, 1.0 - al * al)
            out[t] = np.clip(fade * wp.astype(np.float32) + (1.0 - fade) * (0.35 * bg_col), 0, 255).astype(np.uint8)
        return out, 1.0
    # Sample realistic occluder texture: skin-hand, charcoal mic, ceramic cup, or pleated mask
    ref_f = out[max(0, st - 1)]
    cheek = ref_f[int(0.30 * H) : int(0.46 * H), int(0.20 * W) : int(0.40 * W)].astype(np.float32)
    style = int(rng.integers(0, 4))
    if style == 0 and cheek.size > 0:
        base_c = np.clip(np.mean(cheek, axis=(0, 1)) * float(rng.uniform(0.70, 0.83)), 25, 235)
    elif style == 1:
        base_c = np.array([34.0, 36.0, 40.0], dtype=np.float32)
    elif style == 2:
        base_c = rng.uniform(60.0, 210.0, size=3).astype(np.float32)
    else:
        base_c = np.array([155.0, 192.0, 224.0], dtype=np.float32)

    mask = np.zeros((H, W), dtype=np.float32)
    if int(occlusion_type) == 2:  # full_occlusion: lower face [0.50H:H, 0.16W:0.84W], eyes [0:0.50H] intact!
        mask[int(0.50 * H) : H, int(0.16 * W) : int(0.84 * W)] = 1.0
        sev = float(rng.uniform(0.90, 0.99))
    else:  # half_occlusion: 1 of 4 half-mouth planes
        sub = int(rng.integers(0, 3))
        if sub == 0:
            mask[int(0.54 * H) : int(0.95 * H), int(0.18 * W) : int(0.52 * W)] = 1.0
        elif sub == 1:
            mask[int(0.54 * H) : int(0.95 * H), int(0.48 * W) : int(0.82 * W)] = 1.0
        else:
            mask[int(0.73 * H) : H, int(0.20 * W) : int(0.80 * W)] = 1.0
        sev = float(rng.uniform(0.44, 0.58))
    alpha = cv2.GaussianBlur(mask, (5, 5), 1.6)[..., None]
    # Keep upper-face eye region [0 : int(0.50 * H)] 100% unblurred & intact
    alpha[: int(0.50 * H)] = 0.0
    yy = np.linspace(0.88, 1.08, H, dtype=np.float32)[:, None, None]
    tex = np.clip(base_c[None, None, :] * yy, 0, 255)
    for idx, t in enumerate(range(st, ed)):
        dx = int(round(1.5 * np.sin(0.25 * idx)))
        al_t = np.roll(alpha, dx, axis=1)
        out[t] = np.clip((1.0 - al_t) * out[t].astype(np.float32) + al_t * tex, 0, 255).astype(np.uint8)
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
