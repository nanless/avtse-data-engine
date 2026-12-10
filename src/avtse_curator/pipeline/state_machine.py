"""25Hz (40ms) Tri-Modal Joint Arbitration Finite-State Machine (FSM).

Partitions every 25fps frame (`1 frame == 40ms == 640 audio samples`) into mutually exclusive
training states using three orthogonal modalities (Multi-Context ASD + A/V Synchrony + Two-Pass
Self-Enrolled Voiceprint Trajectory & Overlap Detection).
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
    min_clean_sliding_sv: float     # min sliding-window cosine across interior STATE_A_CLEAN frames
    best_clean_span: tuple[int, int]  # (start_frame, end_frame) of longest STATE_A_CLEAN span
    platinum_enrolled: bool         # True if Pass-1 found >= platinum_min_dur_s high-confidence anchor
    target_voiceprint: np.ndarray   # float32 (D,)
    spans: list[FrameSpan]
    state_ratios: dict[str, float]


def find_longest_state_span(frame_states: np.ndarray, target_state: int = STATE_A_CLEAN) -> tuple[int, int]:
    """Return `(start_frame, end_frame)` of the longest contiguous run of `target_state`."""
    best_s, best_e = 0, 0
    n = int(len(frame_states))
    i = 0
    while i < n:
        if int(frame_states[i]) == int(target_state):
            j = i + 1
            while j < n and int(frame_states[j]) == int(target_state):
                j += 1
            if (j - i) > (best_e - best_s):
                best_s, best_e = i, j
            i = j
        else:
            i += 1
    return best_s, best_e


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


def concat_frames_with_seam_taper(
    audio_16k: np.ndarray,
    frame_indices: np.ndarray,
    frame_len: int = 640,
    taper_len: int = 40,
) -> np.ndarray:
    """Concatenate 25Hz active speech frames with 2.5ms Half-Hann tapers strictly at non-contiguous seams."""
    idx_arr = np.asarray(frame_indices, dtype=np.int64).reshape(-1)
    k = int(idx_arr.size)
    if k == 0:
        return np.zeros(0, dtype=np.float32)
    needed = (int(idx_arr[-1]) + 1) * frame_len
    wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if len(wav) < needed:
        wav = np.pad(wav, (0, needed - len(wav)))

    chunks = np.stack([wav[int(f) * frame_len : (int(f) + 1) * frame_len].copy() for f in idx_arr], axis=0)
    t = np.arange(taper_len, dtype=np.float32)
    fade_in = 0.5 * (1.0 - np.cos(np.pi * (t + 0.5) / float(taper_len)))
    fade_out = fade_in[::-1]
    chunks[0, :taper_len] *= fade_in
    chunks[-1, -taper_len:] *= fade_out
    if k > 1:
        for seam in np.flatnonzero(np.diff(idx_arr) > 1):
            chunks[seam, -taper_len:] *= fade_out
            chunks[seam + 1, :taper_len] *= fade_in
    return chunks.reshape(-1)


def _sliding_starts_with_tail(total_len: int, win_len: int, hop_len: int) -> list[int]:
    if total_len <= win_len:
        return [0]
    starts = list(range(0, total_len - win_len + 1, hop_len))
    if starts[-1] != total_len - win_len:
        starts.append(total_len - win_len)
    return starts


def _embed_batch_any(sv_embedder: Any, segments: Sequence[np.ndarray]) -> np.ndarray:
    if hasattr(sv_embedder, "embed_segments"):
        return np.asarray(sv_embedder.embed_segments(segments), dtype=np.float32)
    return np.stack([l2_normalize(np.asarray(sv_embedder(s), dtype=np.float32)) for s in segments], axis=0)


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
    """Speech-active dual-scale macro-island SV trajectory (zero pause dilution, sharp impostor switch veto)."""
    T = len(m_vis)
    if T == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(192, dtype=np.float32), False, 0.0
    spf = 640
    min_f, long_f, short_f = 10, 30, 15
    tau_vad = float(fsm_cfg.get("sv_active_vad_min", 0.45))
    tau_imp = float(fsm_cfg.get("sv_impostor_cos_max", 0.40))
    plat_min_frames = max(15, round(float(fsm_cfg.get("platinum_min_dur_s", 1.2)) * 25))

    plat_mask = (
        m_vis.astype(bool)
        & (p_asd >= float(fsm_cfg.get("platinum_asd_min", 0.65)))
        & (p_asd_other <= float(fsm_cfg.get("platinum_other_asd_max", 0.20)))
        & (p_vad >= float(fsm_cfg.get("platinum_vad_min", 0.65)))
        & (p_ovl <= float(fsm_cfg.get("platinum_ovl_max", 0.18)))
        & (p_sync >= float(fsm_cfg.get("platinum_sync_min", 0.52)))
    )
    plat_vis_ok = int(np.sum(plat_mask)) >= plat_min_frames

    if not plat_vis_ok:
        fallback_mask = (
            m_vis.astype(bool)
            & (p_vad >= 0.50)
            & (p_ovl <= 0.25)
            & (p_asd >= 0.42)
            & (p_sync >= 0.38)
        )
        anchor_mask = fallback_mask if int(np.sum(fallback_mask)) >= min_f else (m_vis.astype(bool) & (p_vad >= tau_vad))
        if not np.any(anchor_mask):
            anchor_mask = p_vad >= tau_vad
    else:
        anchor_mask = plat_mask

    if sv_embedder is None:
        s_sv = np.where(anchor_mask, 0.88, np.where(p_vad >= tau_vad, 0.72, 0.0)).astype(np.float32)
        return s_sv, np.zeros(192, dtype=np.float32), plat_vis_ok, 0.85

    anchor_idx = np.flatnonzero(anchor_mask)
    active_idx = np.flatnonzero(p_vad >= tau_vad)
    if len(anchor_idx) == 0 or len(active_idx) == 0:
        return np.zeros(T, dtype=np.float32), np.zeros(192, dtype=np.float32), False, 0.0

    concat_anchor = concat_frames_with_seam_taper(audio_16k, anchor_idx, spf)
    if len(concat_anchor) < 6400:
        reps = (6400 + len(concat_anchor) - 1) // len(concat_anchor)
        concat_anchor = np.tile(concat_anchor, reps)[:6400]

    w_anc = min(long_f * spf, len(concat_anchor))
    anchor_wins = [
        concat_anchor[pos : pos + w_anc]
        for pos in _sliding_starts_with_tail(len(concat_anchor), w_anc, min_f * spf)
    ]
    anchor_embs = _embed_batch_any(sv_embedder, anchor_wins)
    aff = anchor_embs @ anchor_embs.T
    keep_n = max(1, math.ceil(0.85 * len(anchor_embs)))
    top_idx = np.argsort(aff.mean(axis=1))[-keep_n:]
    proto_emb = l2_normalize(np.mean(anchor_embs[top_idx], axis=0))
    anchor_sv_p10 = float(np.percentile(anchor_embs @ proto_emb, 10))

    gaps = np.diff(active_idx) - 1
    split_pts = np.flatnonzero(gaps > 5) + 1
    islands = np.split(np.arange(len(active_idx)), split_pts)
    s_act = np.zeros(len(active_idx), dtype=np.float32)

    for isl_pos in islands:
        l_isl = len(isl_pos)
        if l_isl < min_f:
            c_t = 0.5 * float(active_idx[isl_pos[0]] + active_idx[isl_pos[-1]])
            near = np.argsort(np.abs(active_idx - c_t))[: min(min_f, len(active_idx))]
            w_pad = concat_frames_with_seam_taper(audio_16k, active_idx[np.sort(near)], spf)
            if len(w_pad) < 6400:
                w_pad = np.tile(w_pad, (6400 + len(w_pad) - 1) // len(w_pad))[:6400]
            s_act[isl_pos] = float(np.clip(_embed_batch_any(sv_embedder, [w_pad])[0] @ proto_emb, -1.0, 1.0))
            continue

        isl_wav = concat_frames_with_seam_taper(audio_16k, active_idx[isl_pos], spf)
        wl, hl = min(long_f, l_isl), 4
        starts_l = _sliding_starts_with_tail(l_isl, wl, hl)
        wins_l = [isl_wav[s * spf : (s + wl) * spf] for s in starts_l]
        cos_l = np.clip(_embed_batch_any(sv_embedder, wins_l) @ proto_emb, -1.0, 1.0)

        num = np.zeros(l_isl, dtype=np.float32)
        den = np.zeros(l_isl, dtype=np.float32)
        k_grid = np.arange(l_isl, dtype=np.float32)
        for idx_w, (s, c_val) in enumerate(zip(starts_l, cos_l)):
            ctr = s + 0.5 * (wl - 1)
            eff_c = np.full(l_isl, ctr, dtype=np.float32)
            if idx_w == 0:
                eff_c = np.where(k_grid < ctr, k_grid, eff_c)
            if idx_w == len(starts_l) - 1:
                eff_c = np.where(k_grid > ctr, k_grid, eff_c)
            wk = np.where((k_grid >= s) & (k_grid < s + wl), np.exp(-0.125 * ((k_grid - eff_c) ** 2)), 0.0)
            num += wk * float(c_val)
            den += wk
        isl_sc = num / np.maximum(den, 1e-8)

        if l_isl >= 20:
            starts_s = _sliding_starts_with_tail(l_isl, short_f, 5)
            wins_s = [isl_wav[s * spf : (s + short_f) * spf] for s in starts_s]
            cos_s = np.clip(_embed_batch_any(sv_embedder, wins_s) @ proto_emb, -1.0, 1.0)
            for s, cs in zip(starts_s, cos_s):
                if float(cs) < tau_imp:
                    isl_sc[s : s + short_f] = np.minimum(isl_sc[s : s + short_f], float(cs))
        s_act[isl_pos] = isl_sc

    all_t = np.arange(T)
    ir = np.searchsorted(active_idx, all_t, side="left")
    idx_r = np.clip(ir, 0, len(active_idx) - 1)
    idx_l = np.clip(ir - 1, 0, len(active_idx) - 1)
    near_pos = np.where(np.abs(all_t - active_idx[idx_l]) <= np.abs(active_idx[idx_r] - all_t), idx_l, idx_r)
    s_sv_25hz = s_act[near_pos].astype(np.float32)

    active_sv_p10 = float(np.percentile(s_act, 10))
    active_sv_min = float(np.min(s_act))
    imp_ratio = float(np.mean(s_act < tau_imp))
    platinum_ok = bool(
        plat_vis_ok
        and len(active_idx) >= 15
        and anchor_sv_p10 >= 0.48
        and active_sv_p10 >= 0.48
        and active_sv_min >= 0.42
        and imp_ratio == 0.0
    )
    return s_sv_25hz, proto_emb, platinum_ok, round(active_sv_p10, 4)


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
    min_clean_sliding_sv: float | None = None,
    target_voiceprint: np.ndarray | None = None,
) -> TriModalArbitrationResult:
    """Route every 25Hz frame into the 4-state hierarchy with Voiceprint Veto & Guard Collar."""
    T = len(m_vis)
    for arr_name, arr_val in (
        ("p_vad", p_vad),
        ("p_ovl", p_ovl),
        ("p_asd", p_asd),
        ("p_sync", p_sync),
        ("s_sv", s_sv),
        ("lip_motion_energy", lip_motion_energy),
    ):
        if len(arr_val) != T:
            raise ValueError(f"FSM input {arr_name} length {len(arr_val)} != m_vis length {T}")
    vis = m_vis.astype(bool)

    c_ac = fsm_cfg.get("state_a_clean", {})
    c_ao = fsm_cfg.get("state_a_overlap", {})
    c_bs = fsm_cfg.get("state_b_static", {})
    c_bh = fsm_cfg.get("state_b_hard", {})
    c_co = fsm_cfg.get("state_c_occluded", {})

    raw_a_clean = (
        vis
        & (p_vad >= float(c_ac.get("vad_min", 0.55)))
        & (p_ovl < float(c_ac.get("ovl_max", 0.28)))
        & (p_asd >= float(c_ac.get("asd_min", 0.48)))
        & (p_sync >= float(c_ac.get("sync_min", 0.44)))
        & (s_sv >= float(c_ac.get("sv_min", 0.46)))
    )
    raw_a_ovl = (
        vis
        & (p_ovl >= float(c_ao.get("ovl_min", 0.28)))
        & (p_asd >= float(c_ao.get("asd_min", 0.68)))
        & (p_sync >= float(c_ao.get("sync_min", 0.48)))
        & (s_sv >= float(c_ao.get("sv_min", 0.48)))
    )

    gap_f = int(fsm_cfg.get("fill_state_a_gap_frames", 3))
    min_a_f = int(fsm_cfg.get("min_state_a_frames", 5))
    any_a = _prune_short_boolean_runs(_fill_short_boolean_gaps(raw_a_clean | raw_a_ovl, gap_f), min_a_f)
    a_ovl = any_a & (p_ovl >= float(c_ao.get("ovl_min", 0.28)))
    a_clean = any_a & (~a_ovl)

    raw_c = (
        (~vis)
        & (p_vad >= float(c_co.get("vad_min", 0.55)))
        & (p_ovl < float(c_co.get("ovl_max", 0.25)))
        & (s_sv >= float(c_co.get("sv_min", 0.58)))
    )
    state_c = _prune_short_boolean_runs(raw_c, min_a_f)

    collar_f = int(fsm_cfg.get("guard_collar_frames", 3))
    protected_speech_zone = _dilate_boolean_mask(any_a | state_c, collar_f)

    raw_b_static = (
        vis
        & (~protected_speech_zone)
        & (p_vad < float(c_bs.get("vad_max", 0.25)))
        & (p_asd < float(c_bs.get("asd_max", 0.25)))
    )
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

    state_d = (~vis) & (~protected_speech_zone) & (
        (p_vad < 0.25) | ((p_ovl < 0.25) & (s_sv < 0.34))
    )

    states = np.full(T, STATE_QUARANTINE, dtype=np.int32)
    states[state_d] = STATE_D_ABSENT
    states[b_static] = STATE_B_STATIC
    states[b_hard_still] = STATE_B_HARD_STILL
    states[b_hard_motion] = STATE_B_HARD_MOTION
    states[state_c] = STATE_C_OCCLUDED
    states[a_ovl] = STATE_A_OVERLAP
    states[a_clean] = STATE_A_CLEAN

    best_f0, best_f1 = find_longest_state_span(states, STATE_A_CLEAN)
    # Compute min_clean_sliding_sv STRICTLY over interior frames of the best STATE_A_CLEAN span
    # so turn-taking interviewer speech (STATE_B_HARD) or boundary pauses never pollute it!
    if (best_f1 - best_f0) >= 6:
        margin = min(4, (best_f1 - best_f0) // 4)
        interior_sv = s_sv[best_f0 + margin : best_f1 - margin]
        computed_min_sv = round(float(np.min(interior_sv)), 4)
    elif (best_f1 - best_f0) > 0:
        computed_min_sv = round(float(np.min(s_sv[best_f0:best_f1])), 4)
    else:
        computed_min_sv = float(min_clean_sliding_sv) if min_clean_sliding_sv is not None else 0.0

    spans = frames_to_spans(states)
    ratios = {
        name: round(float(np.mean(states == sid)), 4) if T > 0 else 0.0
        for sid, name in STATE_NAMES.items()
    }
    vp = target_voiceprint if target_voiceprint is not None else np.zeros(192, dtype=np.float32)

    return TriModalArbitrationResult(
        frame_states=states,
        s_sv_25hz=s_sv,
        min_clean_sliding_sv=computed_min_sv,
        best_clean_span=(best_f0, best_f1),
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


@dataclass
class CleanSegmentExtractionResult:
    start_frame: int
    end_frame: int
    active_clean_frames: int
    occluded_speech_frames: int
    interior_pause_frames: int
    interior_silence_ratio: float
    num_merged_phrases: int
    min_clean_sliding_sv: float
    trimmed_leading_frames: int
    trimmed_trailing_frames: int
    num_clip_cuts: int
    is_valid: bool
    reject_code: str | None = None
    reject_detail: str | None = None

    @property
    def span_frames(self) -> int:
        return max(0, self.end_frame - self.start_frame)


def _is_clean_gap_bridgeable(
    g0: int, g1: int, states: np.ndarray, vis: np.ndarray, vad: np.ndarray,
    ovl: np.ndarray, s_sv: np.ndarray | None, cuts: np.ndarray, locked: bool,
) -> bool:
    gl = g1 - g0
    # Cap interior silence bridge to <= 12 frames (0.48s) so >0.5s dead silences don't sit inside clean speech turns
    max_g = 12
    if gl <= 0 or gl > max_g:
        return False
    for t in range(g0, g1):
        if cuts[t] or float(ovl[t]) >= 0.25:
            return False
        if not vis[t] and not locked:
            return False
        st, vt = int(states[t]), float(vad[t])
        svt = float(s_sv[t]) if (s_sv is not None and len(s_sv) > t) else 1.0
        if st in (STATE_A_OVERLAP, STATE_B_HARD_STILL, STATE_B_HARD_MOTION):
            return False
        if vt < 0.28 and st in (STATE_B_STATIC, STATE_QUARANTINE, STATE_D_ABSENT):
            continue
        if min(t - g0 + 1, g1 - t) <= 3 and vt < 0.55 and not (vt >= 0.35 and svt < 0.38):
            continue
        return False
    return True


def extract_best_cutfree_clean_segment(
    frame_states: np.ndarray, *, m_vis: np.ndarray, p_vad: np.ndarray, p_ovl: np.ndarray,
    s_sv: np.ndarray | None = None, cut_before_frame: np.ndarray | None = None,
    min_active_clean_frames: int = 30, min_post_cut_span_frames: int = 38,
    max_interior_silence_ratio: float = 0.45, allow_post_lock_occlusion: bool = True,
    fallback_min_sv: float = 0.0, shoulder_pad_frames: int = 0,
) -> CleanSegmentExtractionResult:
    st = np.asarray(frame_states, dtype=np.int32).reshape(-1)
    T = int(st.size)
    if T == 0:
        return CleanSegmentExtractionResult(0, 0, 0, 0, 0, 0.0, 0, round(float(fallback_min_sv), 4), 0, 0, 0, False, "silent_or_short_speech", "empty")
    vis, vad, ovl = np.asarray(m_vis, dtype=bool), np.asarray(p_vad, dtype=np.float32), np.asarray(p_ovl, dtype=np.float32)
    cuts = np.asarray(cut_before_frame, dtype=bool).copy() if (cut_before_frame is not None and len(cut_before_frame) == T) else np.zeros(T, dtype=bool)
    cuts[0] = False
    ncuts = int(np.sum(cuts[1:]))
    sv_ok = np.ones(T, dtype=bool) if (s_sv is None or len(s_sv) != T) else (np.asarray(s_sv) >= 0.45)
    is_vis_clean = (st == STATE_A_CLEAN) & vis & (ovl < 0.28)
    is_occ_clean = allow_post_lock_occlusion & (st == STATE_C_OCCLUDED) & (vad >= 0.50) & (ovl < 0.25) & sv_ok
    is_any_clean = is_vis_clean | is_occ_clean
    tot_act = int(np.sum(is_any_clean))
    req_span = max(int(min_active_clean_frames), int(min_post_cut_span_frames)) if ncuts > 0 else int(min_active_clean_frames)

    bnds = [0, *[int(i) for i in np.flatnonzero(cuts)], T]
    best_sc: tuple[int, float, int] | None = None
    best_phs: list[tuple[int, int]] = []
    best_raw_a, best_raw_p = 0, []
    for si in range(len(bnds) - 1):
        s0, s1 = bnds[si], bnds[si + 1]
        phs: list[tuple[int, int]] = []
        t = s0
        while t < s1:
            if is_any_clean[t]:
                j = t + 1
                while j < s1 and is_any_clean[j]:
                    j += 1
                phs.append((t, j))
                t = j
            else:
                t += 1
        if not phs:
            continue
        for i in range(len(phs)):
            if not np.any(is_vis_clean[phs[i][0] : phs[i][1]]):
                continue
            vis_acc = 0
            act_acc = 0
            chain: list[tuple[int, int]] = []
            for j in range(i, len(phs)):
                p0, p1 = phs[j]
                if j > i:
                    if not _is_clean_gap_bridgeable(phs[j - 1][1], p0, st, vis, vad, ovl, s_sv, cuts, vis_acc >= 20):
                        break
                p_vis = int(np.sum(is_vis_clean[p0:p1]))
                p_occ = int(np.sum(is_occ_clean[p0:p1]))
                if p_occ > 0 and (vis_acc + p_vis) < 20:
                    break
                vis_acc += p_vis
                act_acc += p1 - p0
                chain.append((p0, p1))
                f0, f1 = chain[0][0], chain[-1][1]
                spl = f1 - f0
                sr = (spl - act_acc) / float(max(1, spl))
                if sr <= float(max_interior_silence_ratio) and act_acc > best_raw_a:
                    best_raw_a, best_raw_p = act_acc, list(chain)
                if act_acc >= int(min_active_clean_frames) and spl >= req_span and sr <= float(max_interior_silence_ratio):
                    sc = (act_acc, -round(sr, 6), -f0)
                    if best_sc is None or sc > best_sc:
                        best_sc, best_phs = sc, list(chain)

    def _ph_sv(plist: list[tuple[int, int]]) -> float:
        if s_sv is None or len(s_sv) == 0 or not plist:
            return round(float(fallback_min_sv), 4)
        cks = [s_sv[a + min(3, (b - a) // 4) : b - min(3, (b - a) // 4)] if (b - a) >= 6 else s_sv[a:b] for a, b in plist if b > a]
        return round(float(np.min(np.concatenate(cks))), 4) if cks else round(float(fallback_min_sv), 4)
    if best_phs:
        f0, f1 = best_phs[0][0], best_phs[-1][1]
        # Optional natural onset/decay shoulder padding (prevents mid-syllable hard chops without
        # mutating raw audio or crossing cuts/overlap/off-screen speaker frames!)
        pad_n = max(0, int(shoulder_pad_frames))
        if pad_n > 0:
            bad_bnd = np.isin(st, [STATE_A_OVERLAP, STATE_B_HARD_STILL, STATE_B_HARD_MOTION]) | (ovl >= 0.20)
            for _ in range(pad_n):
                if f0 > 0 and (not cuts[f0]) and vis[f0 - 1] and (not bad_bnd[f0 - 1]):
                    f0 -= 1
                else:
                    break
            for _ in range(pad_n):
                if f1 < T and (not cuts[f1]) and vis[f1] and (not bad_bnd[f1]):
                    f1 += 1
                else:
                    break
        spl = f1 - f0
        af = sum(b - a for a, b in best_phs)
        of = int(np.sum(is_occ_clean[f0:f1]))
        pf = max(0, spl - af)
        return CleanSegmentExtractionResult(f0, f1, af, of, pf, round(pf / float(max(1, spl)), 4), len(best_phs), _ph_sv(best_phs), f0, T - f1, ncuts, True)

    f0 = best_raw_p[0][0] if best_raw_p else 0
    f1 = best_raw_p[-1][1] if best_raw_p else 0
    spl = f1 - f0
    pf = max(0, spl - best_raw_a)
    bad_m = np.isin(st, [STATE_A_OVERLAP, STATE_B_HARD_STILL, STATE_B_HARD_MOTION]) | (ovl >= 0.28)
    bleed = int(np.sum(bad_m[: min(T, 25)])) + int(np.sum(bad_m[max(0, T - 25) :]))
    if ncuts > 0 and (tot_act >= int(min_active_clean_frames) or ncuts >= 2 or (best_raw_a > 0 and spl < req_span)):
        rc, rd = "cut_error", f"cuts={ncuts},best_active={best_raw_a}"
    elif best_raw_a > 0 and bleed >= 8:
        rc, rd = "boundary_error", f"bleed_frames={bleed},best_active={best_raw_a}"
    else:
        rc, rd = "silent_or_short_speech", f"active_frames={best_raw_a}"
    return CleanSegmentExtractionResult(f0, f1, best_raw_a, 0, pf, round(pf / float(max(1, spl)), 4), len(best_raw_p), _ph_sv(best_raw_p), f0, T - f1, ncuts, False, rc, rd)
