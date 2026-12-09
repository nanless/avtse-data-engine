"""25Hz (40ms) Tri-Modal Joint Arbitration Finite-State Machine (FSM).

Partitions every 25fps frame (`1 frame == 40ms == 640 audio samples`) into mutually exclusive
training states using three orthogonal modalities (Multi-Context ASD + A/V Synchrony + Two-Pass
Self-Enrolled Voiceprint Trajectory & Overlap Detection):

  - `STATE_A_CLEAN`       : Target visible & genuinely speaking solo (candidate for clean target GT).
  - `STATE_A_OVERLAP`     : Target visible & speaking concurrently with an interfering talker.
  - `STATE_B_STATIC`      : Target visible & silent with closed/still mouth (baseline negative).
  - `STATE_B_HARD_STILL`  : Target visible & motionless while an off-screen/other talker speaks loudly.
  - `STATE_B_HARD_MOTION` : CRITICAL HARD NEGATIVE — Target visible & performing non-vocal lip motion
                            (smiling, chewing, nodding, silent laugh) while someone else speaks,
                            caught via **Voiceprint Veto (`S_sv < 0.34`)** or **Sync Veto (`P_sync < 0.32`)**!
  - `STATE_C_OCCLUDED`    : Target temporarily occluded/off-screen while target voiceprint continues.
  - `STATE_D_ABSENT`      : Target off-screen and silent.
  - `QUARANTINE_IGNORE`   : Ambiguous boundary or eroded `+-120ms` (`+-3` frame) Pre-Articulation
                            Guard Collar frames excluded from both positive and negative supervision.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from avtse_curator.audio.onnx_models import l2_normalize

STATE_QUARANTINE = 0
STATE_A_CLEAN = 1
STATE_A_OVERLAP = 2
STATE_B_STATIC = 3
STATE_B_HARD_STILL = 4
STATE_B_HARD_MOTION = 5
STATE_C_OCCLUDED = 6
STATE_D_ABSENT = 7

STATE_NAMES: dict[int, str] = {
    STATE_QUARANTINE: "QUARANTINE_IGNORE",
    STATE_A_CLEAN: "STATE_A_CLEAN",
    STATE_A_OVERLAP: "STATE_A_OVERLAP",
    STATE_B_STATIC: "STATE_B_STATIC",
    STATE_B_HARD_STILL: "STATE_B_HARD_STILL",
    STATE_B_HARD_MOTION: "STATE_B_HARD_MOTION",
    STATE_C_OCCLUDED: "STATE_C_OCCLUDED",
    STATE_D_ABSENT: "STATE_D_ABSENT",
}


@dataclass
class FrameSpan:
    state_id: int
    state_name: str
    start_frame: int
    end_frame: int  # exclusive, 25fps

    @property
    def num_frames(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def start_sec(self) -> float:
        return round(self.start_frame / 25.0, 3)

    @property
    def end_sec(self) -> float:
        return round(self.end_frame / 25.0, 3)

    @property
    def duration_sec(self) -> float:
        return round(self.num_frames / 25.0, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state_name,
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "duration_sec": self.duration_sec,
        }


@dataclass
class TriModalArbitrationResult:
    frame_states: np.ndarray        # int32 (T,)
    s_sv_25hz: np.ndarray           # float32 (T,) cosine similarity to target voiceprint anchor
    min_clean_sliding_sv: float     # min sliding-window cosine across STATE_A_CLEAN frames
    platinum_enrolled: bool         # True if Pass-1 found >= platinum_min_dur_s high-confidence anchor
    target_voiceprint: np.ndarray   # float32 (D,)
    spans: list[FrameSpan]
    state_ratios: dict[str, float]


def _fill_short_boolean_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill `False` gaps of length `<= max_gap` surrounded by `True` (intra-word plosive closures)."""
    out = mask.astype(bool).copy()
    n = len(out)
    i = 0
    while i < n:
        if not out[i]:
            j = i
            while j < n and not out[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _prune_short_boolean_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Remove `True` runs shorter than `min_len` frames (Schmitt trigger debouncing)."""
    out = mask.astype(bool).copy()
    n = len(out)
    i = 0
    while i < n:
        if out[i]:
            j = i
            while j < n and out[j]:
                j += 1
            if (j - i) < min_len:
                out[i:j] = False
            i = j
        else:
            i += 1
    return out


def _dilate_boolean_mask(mask: np.ndarray, collar: int) -> np.ndarray:
    """Expand `True` intervals by `+-collar` frames (`+-120ms` Pre-Articulation Guard Collar)."""
    if collar <= 0 or not np.any(mask):
        return mask.astype(bool).copy()
    k = 2 * int(collar) + 1
    conv = np.convolve(mask.astype(np.int32), np.ones(k, dtype=np.int32), mode="same")
    return conv > 0


def compute_two_pass_voiceprint_trajectory(
    audio_16k: np.ndarray,
    sv_embedder: Any | None,
    *,
    m_vis: np.ndarray,
    p_vad: np.ndarray,
    p_ovl: np.ndarray,
    p_asd: np.ndarray,
    p_asd_other: np.ndarray,
    p_sync: np.ndarray,
    fsm_cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    """Self-enroll target voiceprint anchor from Pass-1 platinum frames and score 25Hz SV trajectory.

    If `sv_embedder` is `None` (e.g., lightweight unit test mode without ONNX weights), returns
    an acoustic-prosodic consistency proxy trajectory in `[0, 1]`.
    """
    T = len(m_vis)
    spf = 640
    plat_min_frames = max(10, int(round(float(fsm_cfg.get("platinum_min_dur_s", 1.2)) * 25)))

    plat_mask = (
        m_vis.astype(bool)
        & (p_asd >= float(fsm_cfg.get("platinum_asd_min", 0.80)))
        & (p_asd_other <= float(fsm_cfg.get("platinum_other_asd_max", 0.15)))
        & (p_vad >= float(fsm_cfg.get("platinum_vad_min", 0.75)))
        & (p_ovl <= float(fsm_cfg.get("platinum_ovl_max", 0.12)))
        & (p_sync >= float(fsm_cfg.get("platinum_sync_min", 0.65)))
    )
    platinum_ok = int(np.sum(plat_mask)) >= plat_min_frames

    # Relaxed fallback anchor selection if strict platinum frames < 1.2s in a short 3s clip
    if not platinum_ok:
        fallback_mask = (
            m_vis.astype(bool)
            & (p_vad >= 0.55)
            & (p_ovl <= 0.25)
            & (p_asd >= 0.45)
            & (p_sync >= 0.40)
        )
        anchor_mask = fallback_mask if int(np.sum(fallback_mask)) >= 10 else (p_vad >= 0.50)
    else:
        anchor_mask = plat_mask

    if sv_embedder is None:
        # Deterministic unit-test fallback when ONNX weights are omitted
        s_sv = np.where(anchor_mask, 0.88, np.where(p_vad >= 0.45, 0.72, 0.0)).astype(np.float32)
        return s_sv, np.zeros(192, dtype=np.float32), platinum_ok, 0.85

    # Gather contiguous anchor audio samples to build trimmed-mean target voiceprint prototype
    anchor_samples: list[np.ndarray] = []
    for f_idx in np.flatnonzero(anchor_mask):
        s0 = f_idx * spf
        s1 = min(len(audio_16k), s0 + spf)
        if s1 > s0:
            anchor_samples.append(audio_16k[s0:s1])

    if not anchor_samples:
        return np.zeros(T, dtype=np.float32), np.zeros(192, dtype=np.float32), False, 0.0

    concat_anchor = np.concatenate(anchor_samples, axis=0)
    if len(concat_anchor) < 6400:
        reps = (6400 + len(concat_anchor) - 1) // len(concat_anchor)
        concat_anchor = np.tile(concat_anchor, reps)[:6400]

    # Split into 1.2s sub-windows for outlier-resistant trimmed centroid
    win_len = 19200  # 1.2s @ 16kHz
    hop_len = 6400   # 0.4s
    anchor_wins = [
        concat_anchor[pos : pos + win_len]
        for pos in range(0, max(1, len(concat_anchor) - win_len + 1), hop_len)
    ]
    if not anchor_wins:
        anchor_wins = [concat_anchor]
    anchor_embs = sv_embedder.embed_segments(anchor_wins)
    raw_centroid = l2_normalize(np.mean(anchor_embs, axis=0))
    if len(anchor_embs) >= 4:
        sims = anchor_embs @ raw_centroid
        keep_n = max(1, math.ceil(0.85 * len(anchor_embs)))
        top_idx = np.argsort(sims)[-keep_n:]
        proto_emb = l2_normalize(np.mean(anchor_embs[top_idx], axis=0))
    else:
        proto_emb = raw_centroid

    # Pass 2: Sliding 1.2s window every 4 frames (160ms) interpolated onto 25Hz (40ms) grid
    slide_win = 19200  # 1.2s
    centers_f = list(range(0, T, 4))
    slide_wavs: list[np.ndarray] = []
    for cf in centers_f:
        center_samp = cf * spf + (spf // 2)
        ws = max(0, center_samp - slide_win // 2)
        we = min(len(audio_16k), ws + slide_win)
        ws = max(0, we - slide_win)
        slide_wavs.append(audio_16k[ws:we])

    slide_embs = sv_embedder.embed_segments(slide_wavs)
    coarse_cos = np.clip(slide_embs @ proto_emb, -1.0, 1.0)
    s_sv_25hz = np.interp(
        np.arange(T, dtype=np.float64),
        np.asarray(centers_f, dtype=np.float64),
        coarse_cos.astype(np.float64),
    ).astype(np.float32)

    active_clean_vals = coarse_cos[np.asarray([p_vad[c] >= 0.55 and p_ovl[c] < 0.25 for c in centers_f])]
    min_sliding_sv = float(np.min(active_clean_vals)) if active_clean_vals.size > 0 else float(np.max(coarse_cos))
    return s_sv_25hz, proto_emb, platinum_ok, round(min_sliding_sv, 4)


def run_trimodal_25hz_fsm(
    *,
    m_vis: np.ndarray,
    p_vad: np.ndarray,
    p_ovl: np.ndarray,
    p_asd: np.ndarray,
    p_sync: np.ndarray,
    s_sv: np.ndarray,
    lip_motion_energy: np.ndarray,
    fsm_cfg: Mapping[str, Any],
    platinum_enrolled: bool = True,
    min_clean_sliding_sv: float = 0.0,
    target_voiceprint: np.ndarray | None = None,
) -> TriModalArbitrationResult:
    """Route every 25Hz frame into the 4-state hierarchy with Voiceprint Veto & Guard Collar."""
    T = len(m_vis)
    vis = m_vis.astype(bool)

    c_ac = fsm_cfg.get("state_a_clean", {})
    c_ao = fsm_cfg.get("state_a_overlap", {})
    c_bs = fsm_cfg.get("state_b_static", {})
    c_bh = fsm_cfg.get("state_b_hard", {})
    c_co = fsm_cfg.get("state_c_occluded", {})

    # 1. Raw State A (Target speaking on-screen: Clean vs Overlap)
    raw_a_clean = (
        vis
        & (p_vad >= float(c_ac.get("vad_min", 0.55)))
        & (p_ovl < float(c_ac.get("ovl_max", 0.28)))
        & (p_asd >= float(c_ac.get("asd_min", 0.60)))
        & (p_sync >= float(c_ac.get("sync_min", 0.50)))
        & (s_sv >= float(c_ac.get("sv_min", 0.52)))
    )
    raw_a_ovl = (
        vis
        & (p_ovl >= float(c_ao.get("ovl_min", 0.28)))
        & (p_asd >= float(c_ao.get("asd_min", 0.68)))
        & (p_sync >= float(c_ao.get("sync_min", 0.48)))
        & (s_sv >= float(c_ao.get("sv_min", 0.48)))
    )

    # Schmitt hysteresis on combined State A: fill <=3-frame plosive gaps, prune <5-frame blips
    gap_f = int(fsm_cfg.get("fill_state_a_gap_frames", 3))
    min_a_f = int(fsm_cfg.get("min_state_a_frames", 5))
    any_a = _prune_short_boolean_runs(_fill_short_boolean_gaps(raw_a_clean | raw_a_ovl, gap_f), min_a_f)
    a_ovl = any_a & (p_ovl >= float(c_ao.get("ovl_min", 0.28)))
    a_clean = any_a & (~a_ovl)

    # 2. State C (Target occluded/cut-away while target voiceprint continues speaking)
    raw_c = (
        (~vis)
        & (p_vad >= float(c_co.get("vad_min", 0.55)))
        & (p_ovl < float(c_co.get("ovl_max", 0.25)))
        & (s_sv >= float(c_co.get("sv_min", 0.58)))
    )
    state_c = _prune_short_boolean_runs(raw_c, min_a_f)

    # 3. Pre-Articulation Guard Collar (+-3 frames = +-120ms around ALL target vocalizations A|C)
    #    Prevents pre-phonation mouth opening (60-120ms before vocal cord onset) from entering State B!
    collar_f = int(fsm_cfg.get("guard_collar_frames", 3))
    protected_speech_zone = _dilate_boolean_mask(any_a | state_c, collar_f)

    # 4. State B (Golden Negative Pool: Target visible & NOT speaking, strictly outside Guard Collar)
    raw_b_static = (
        vis
        & (~protected_speech_zone)
        & (p_vad < float(c_bs.get("vad_max", 0.25)))
        & (p_asd < float(c_bs.get("asd_max", 0.25)))
    )
    # Voiceprint Veto + Synchrony Veto catches "Target smiling/chewing + Off-screen speaker talking"!
    voiceprint_veto = (p_ovl < float(c_bh.get("ovl_single_max", 0.25))) & (
        s_sv < float(c_bh.get("sv_veto_max", 0.34))
    )
    sync_veto = (p_sync < float(c_bh.get("sync_veto_max", 0.32))) & (
        s_sv < float(c_bh.get("sv_ambig_max", 0.44))
    )
    raw_b_hard = (
        vis
        & (~protected_speech_zone)
        & (p_vad >= float(c_bh.get("vad_min", 0.45)))
        & (voiceprint_veto | sync_veto)
    )

    min_b_f = int(fsm_cfg.get("min_state_b_frames", 10))
    valid_b = _prune_short_boolean_runs(raw_b_static | raw_b_hard, min_b_f)
    b_hard = valid_b & (p_vad >= float(c_bh.get("vad_min", 0.45)))
    b_static = valid_b & (~b_hard)

    motion_th = float(c_bh.get("mar_diff_motion_min", 0.015))
    b_hard_motion = b_hard & (lip_motion_energy >= motion_th)
    b_hard_still = b_hard & (~b_hard_motion)

    # 5. State D (Target absent & silent)
    state_d = (~vis) & (~protected_speech_zone) & (
        (p_vad < 0.25) | ((p_ovl < 0.25) & (s_sv < 0.34))
    )

    # 6. Assemble mutually exclusive state vector (unassigned transition frames -> QUARANTINE_IGNORE)
    states = np.full(T, STATE_QUARANTINE, dtype=np.int32)
    states[state_d] = STATE_D_ABSENT
    states[b_static] = STATE_B_STATIC
    states[b_hard_still] = STATE_B_HARD_STILL
    states[b_hard_motion] = STATE_B_HARD_MOTION
    states[state_c] = STATE_C_OCCLUDED
    states[a_ovl] = STATE_A_OVERLAP
    states[a_clean] = STATE_A_CLEAN

    spans = frames_to_spans(states)
    ratios = {
        name: round(float(np.mean(states == sid)), 4) if T > 0 else 0.0
        for sid, name in STATE_NAMES.items()
    }
    vp = target_voiceprint if target_voiceprint is not None else np.zeros(192, dtype=np.float32)

    return TriModalArbitrationResult(
        frame_states=states,
        s_sv_25hz=s_sv,
        min_clean_sliding_sv=min_clean_sliding_sv,
        platinum_enrolled=platinum_enrolled,
        target_voiceprint=vp,
        spans=spans,
        state_ratios=ratios,
    )


def frames_to_spans(frame_states: Sequence[int] | np.ndarray) -> list[FrameSpan]:
    arr = np.asarray(frame_states, dtype=np.int32).reshape(-1)
    if arr.size == 0:
        return []
    spans: list[FrameSpan] = []
    cur_s = int(arr[0])
    st = 0
    for i in range(1, len(arr)):
        v = int(arr[i])
        if v != cur_s:
            spans.append(FrameSpan(cur_s, STATE_NAMES.get(cur_s, "UNKNOWN"), st, i))
            cur_s = v
            st = i
    spans.append(FrameSpan(cur_s, STATE_NAMES.get(cur_s, "UNKNOWN"), st, len(arr)))
    return spans
