"""Unit tests for the 25Hz Tri-Modal Joint Arbitration FSM (Voiceprint Veto & Guard Collar)."""
from __future__ import annotations

import numpy as np

from avtse_curator.config import load_config
from avtse_curator.pipeline.state_machine import (
    STATE_A_CLEAN,
    STATE_B_HARD_MOTION,
    STATE_B_STATIC,
    STATE_QUARANTINE,
    run_trimodal_25hz_fsm,
)


def test_voiceprint_veto_catches_nonvocal_lip_motion_with_offscreen_speaker() -> None:
    """Verify that when target moves lips (smiling/chewing) while an off-screen interviewer speaks,
    Voiceprint Veto (`S_sv < 0.34`) routes frames into `STATE_B_HARD_MOTION` instead of `STATE_A`!
    """
    cfg = load_config()
    fsm_cfg = cfg.get("arbitration_fsm")
    T = 100  # 4.0s @ 25fps

    m_vis = np.ones(T, dtype=bool)
    p_vad = np.zeros(T, dtype=np.float32)
    p_ovl = np.zeros(T, dtype=np.float32)
    p_asd = np.zeros(T, dtype=np.float32)
    p_sync = np.zeros(T, dtype=np.float32)
    s_sv = np.zeros(T, dtype=np.float32)
    lip_e = np.zeros(T, dtype=np.float32)

    # Frames 10..40: Genuine target solo speech
    p_vad[10:40] = 0.90
    p_asd[10:40] = 0.85
    p_sync[10:40] = 0.80
    s_sv[10:40] = 0.84
    lip_e[10:40] = 0.03

    # Frames 45..60: Static closed-mouth silence
    p_vad[45:60] = 0.05
    p_asd[45:60] = 0.05

    # Frames 65..95: Off-screen interviewer talking + target chewing/smiling (`p_asd` tricked high,
    # `lip_e` high, BUT `s_sv == 0.18 < 0.34` and `p_sync == 0.22`)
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
    # Pre-articulation guard collar (+-3 frames around [10..40]) must be quarantined, NOT State B!
    assert np.all(res.frame_states[7:10] == STATE_QUARANTINE)
    assert np.all(res.frame_states[40:43] == STATE_QUARANTINE)
    assert np.all(res.frame_states[45:60] == STATE_B_STATIC)
    # Off-screen talker + target lip motion MUST be intercepted as STATE_B_HARD_MOTION!
    assert np.all(res.frame_states[65:95] == STATE_B_HARD_MOTION)
