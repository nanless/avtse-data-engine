"""Unit tests for the 25Hz Tri-Modal Joint Arbitration FSM (Voiceprint Veto, Turn-Taking & Collar)."""
from __future__ import annotations

import numpy as np
import pytest

from avtse_curator.config import load_config
from avtse_curator.pipeline.state_machine import (
    STATE_A_CLEAN,
    STATE_A_OVERLAP,
    STATE_B_HARD_MOTION,
    STATE_B_HARD_STILL,
    STATE_B_STATIC,
    STATE_C_OCCLUDED,
    STATE_QUARANTINE,
    find_longest_state_span,
    run_trimodal_25hz_fsm,
)


def test_voiceprint_veto_catches_nonvocal_lip_motion_with_offscreen_speaker() -> None:
    cfg = load_config()
    fsm_cfg = cfg.get("arbitration_fsm")
    T = 100

    m_vis = np.ones(T, dtype=bool)
    p_vad = np.zeros(T, dtype=np.float32)
    p_ovl = np.zeros(T, dtype=np.float32)
    p_asd = np.zeros(T, dtype=np.float32)
    p_sync = np.zeros(T, dtype=np.float32)
    s_sv = np.zeros(T, dtype=np.float32)
    lip_e = np.zeros(T, dtype=np.float32)

    p_vad[10:40] = 0.90
    p_asd[10:40] = 0.85
    p_sync[10:40] = 0.80
    s_sv[10:40] = 0.84
    lip_e[10:40] = 0.03

    p_vad[45:60] = 0.05
    p_asd[45:60] = 0.05

    p_vad[65:95] = 0.88
    p_asd[65:95] = 0.72
    p_sync[65:95] = 0.22
    s_sv[65:95] = 0.18
    lip_e[65:95] = 0.04

    res = run_trimodal_25hz_fsm(
        m_vis=m_vis,
        p_vad=p_vad,
        p_ovl=p_ovl,
        p_asd=p_asd,
        p_sync=p_sync,
        s_sv=s_sv,
        lip_motion_energy=lip_e,
        fsm_cfg=fsm_cfg,
    )

    assert np.all(res.frame_states[12:38] == STATE_A_CLEAN)
    assert np.all(res.frame_states[7:10] == STATE_QUARANTINE)
    assert np.all(res.frame_states[40:43] == STATE_QUARANTINE)
    assert np.all(res.frame_states[45:60] == STATE_B_STATIC)
    assert np.all(res.frame_states[65:95] == STATE_B_HARD_MOTION)


def test_turn_taking_clip_isolates_best_clean_span_without_interviewer_sv_pollution() -> None:
    """Verify Bug #5 fix: an off-screen interviewer question `[0..35]` (`STATE_B_HARD_STILL`) followed
    by a clean target answer `[45..135]` (`STATE_A_CLEAN`) properly extracts `(45, 135)` as best clean span
    and keeps `res.min_clean_sliding_sv >= 0.90` (unpolluted by `0.12` interviewer SV!).
    """
    cfg = load_config()
    fsm_cfg = cfg.get("arbitration_fsm")
    T = 140
    m_vis = np.ones(T, dtype=bool)
    p_vad = np.zeros(T, dtype=np.float32)
    p_ovl = np.zeros(T, dtype=np.float32)
    p_asd = np.zeros(T, dtype=np.float32)
    p_sync = np.zeros(T, dtype=np.float32)
    s_sv = np.zeros(T, dtype=np.float32)
    lip_e = np.zeros(T, dtype=np.float32)

    p_vad[0:35] = 0.88
    p_asd[0:35] = 0.10
    p_sync[0:35] = 0.15
    s_sv[0:35] = 0.12
    lip_e[0:35] = 0.002

    p_vad[45:135] = 0.92
    p_asd[45:135] = 0.88
    p_sync[45:135] = 0.82
    s_sv[45:135] = 0.91
    lip_e[45:135] = 0.035
    p_vad[80:82] = 0.20  # 80ms plosive closure -> bridged into single clean span!

    res = run_trimodal_25hz_fsm(
        m_vis=m_vis,
        p_vad=p_vad,
        p_ovl=p_ovl,
        p_asd=p_asd,
        p_sync=p_sync,
        s_sv=s_sv,
        lip_motion_energy=lip_e,
        fsm_cfg=fsm_cfg,
    )
    assert np.all(res.frame_states[0:35] == STATE_B_HARD_STILL)
    assert res.best_clean_span == (45, 135)
    assert res.min_clean_sliding_sv >= 0.90


def test_overlap_occluded_empty_and_shape_mismatch_paths() -> None:
    cfg = load_config()
    fsm_cfg = cfg.get("arbitration_fsm")

    # 1. Empty T=0 sequence
    z_b = np.zeros(0, dtype=bool)
    z_f = np.zeros(0, dtype=np.float32)
    empty_res = run_trimodal_25hz_fsm(
        m_vis=z_b, p_vad=z_f, p_ovl=z_f, p_asd=z_f, p_sync=z_f, s_sv=z_f, lip_motion_energy=z_f, fsm_cfg=fsm_cfg
    )
    assert len(empty_res.frame_states) == 0
    assert find_longest_state_span(empty_res.frame_states, STATE_A_CLEAN) == (0, 0)

    # 2. Overlap & Occluded states
    T = 40
    m_vis = np.ones(T, dtype=bool)
    m_vis[25:40] = False
    p_vad = np.full(T, 0.85, dtype=np.float32)
    p_ovl = np.zeros(T, dtype=np.float32)
    p_ovl[0:15] = 0.65
    p_asd = np.full(T, 0.80, dtype=np.float32)
    p_sync = np.full(T, 0.75, dtype=np.float32)
    s_sv = np.full(T, 0.78, dtype=np.float32)
    lip_e = np.full(T, 0.03, dtype=np.float32)

    res = run_trimodal_25hz_fsm(
        m_vis=m_vis, p_vad=p_vad, p_ovl=p_ovl, p_asd=p_asd, p_sync=p_sync, s_sv=s_sv, lip_motion_energy=lip_e, fsm_cfg=fsm_cfg
    )
    assert np.all(res.frame_states[0:15] == STATE_A_OVERLAP)
    assert np.all(res.frame_states[25:40] == STATE_C_OCCLUDED)

    # 3. Shape mismatch raises ValueError
    with pytest.raises(ValueError):
        run_trimodal_25hz_fsm(
            m_vis=m_vis,
            p_vad=p_vad[:10],
            p_ovl=p_ovl,
            p_asd=p_asd,
            p_sync=p_sync,
            s_sv=s_sv,
            lip_motion_energy=lip_e,
            fsm_cfg=fsm_cfg,
        )
