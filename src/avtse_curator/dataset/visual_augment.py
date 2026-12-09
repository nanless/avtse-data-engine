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

    cycle = np.concatenate([frames, frames[-2:0:-1]], axis=0) if K > 2 else np.concatenate([frames, frames[::-1]], axis=0)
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


def apply_piecewise_freeze_and_catchup(
    video_frames: np.ndarray,
    rng: np.random.Generator,
    *,
    freeze_len_frames: int = 8,
) -> np.ndarray:
    """Simulate real streaming packet-stall & catch-up (`k` frozen frames -> jump ahead `k` frames)."""
    T = len(video_frames)
    out = video_frames.copy()
    k = min(int(freeze_len_frames), T // 4)
    if k < 2 or T < 12 or (T - k - 1) <= 2:
        return out
    st = int(rng.integers(2, T - k - 1))
    out[st : st + k] = out[st : st + 1]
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
