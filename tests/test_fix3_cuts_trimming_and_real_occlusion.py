"""Regression tests for Fix 3: Hard jump-cut splitting, multi-phrase boundary trimming & post-lock real occlusion."""
from __future__ import annotations

import numpy as np

from avtse_curator.pipeline.state_machine import (
    STATE_A_CLEAN,
    STATE_B_HARD_MOTION,
    STATE_B_STATIC,
    STATE_C_OCCLUDED,
    extract_best_cutfree_clean_segment,
)
from avtse_curator.visual.cropper import (
    OCCLUSION_FULL,
    OCCLUSION_HALF,
    extract_stabilized_visual_track,
    occlusion_arrays_to_events,
    smooth_rigid_upper_face_kps,
)
from avtse_curator.visual.face_tracker import FaceDetection, TrackedClipFaces, detect_visual_cuts_and_jumps


def test_fix3_hard_jump_cut_detected_and_piecewise_savgol_no_smear() -> None:
    T = 40
    frames = np.full((T, 240, 320, 3), 120, dtype=np.uint8)
    emb = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    k_left = np.array([[60, 80], [100, 80], [80, 105], [65, 130], [95, 130]], dtype=np.float32)
    k_right = k_left + np.array([150.0, 20.0], dtype=np.float32)
    dets = [
        FaceDetection(np.array([40, 50, 120, 160], dtype=np.float32), 0.95, k_left, emb) if t < 20
        else FaceDetection(np.array([190, 70, 270, 180], dtype=np.float32), 0.95, k_right, emb)
        for t in range(T)
    ]
    pres = np.ones(T, dtype=bool)
    rep = detect_visual_cuts_and_jumps(frames, pres, dets)
    assert rep.cut_frames == [20]
    kseq = np.stack([d.kps5 for d in dets], axis=0)
    sm = smooth_rigid_upper_face_kps(kseq, pres, cut_before_frame=rep.cut_before_frame, window_frames=9)
    assert np.allclose(sm[19], k_left, atol=1e-3)
    assert np.allclose(sm[20], k_right, atol=1e-3)


def test_fix3_boundary_bleed_trimming_and_multiphrase_pause_bridging() -> None:
    T = 110
    st = np.full(T, STATE_B_STATIC, dtype=np.int32)
    st[0:15] = STATE_B_HARD_MOTION
    st[18:40] = STATE_A_CLEAN   # 22 frames (0.88s)
    st[50:72] = STATE_A_CLEAN   # 22 frames (0.88s) after 10-frame quiet pause
    st[80:102] = STATE_A_CLEAN  # 22 frames (0.88s) after 8-frame quiet pause
    st[103:110] = STATE_B_HARD_MOTION
    vad = np.where(st == STATE_A_CLEAN, 0.90, np.where(st == STATE_B_HARD_MOTION, 0.88, 0.05)).astype(np.float32)
    sv = np.where(st == STATE_A_CLEAN, 0.82, 0.18).astype(np.float32)
    seg = extract_best_cutfree_clean_segment(st, m_vis=np.ones(T, dtype=bool), p_vad=vad, p_ovl=np.zeros(T, dtype=np.float32), s_sv=sv)
    assert seg.is_valid is True
    assert (seg.start_frame, seg.end_frame) == (18, 102)
    assert seg.active_clean_frames == 66
    assert seg.num_merged_phrases == 3
    assert seg.min_clean_sliding_sv >= 0.80


def test_fix3_post_lock_turn_away_and_mouth_occlusion_preserved_and_annotated() -> None:
    T = 80
    st = np.full(T, STATE_A_CLEAN, dtype=np.int32)
    vis = np.ones(T, dtype=bool)
    vis[35:80] = False
    st[35:80] = STATE_C_OCCLUDED  # Speaker turns away after 35 frames (1.4s >= 0.8s) lock-in
    vad = np.full(T, 0.90, dtype=np.float32)
    sv = np.full(T, 0.78, dtype=np.float32)
    seg = extract_best_cutfree_clean_segment(st, m_vis=vis, p_vad=vad, p_ovl=np.zeros(T, dtype=np.float32), s_sv=sv)
    assert seg.is_valid is True
    assert (seg.start_frame, seg.end_frame) == (0, 80)
    assert seg.occluded_speech_frames == 45

    frames = np.full((12, 112, 112, 3), 185, dtype=np.uint8)
    frames[4:8, 60:104, 24:56] = 20   # Half mouth covered by dark mic
    frames[8:12, 58:106, 22:90] = 25  # Full lower mouth covered
    emb = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    k5 = np.array([[38.3, 46.7], [73.5, 46.5], [56.0, 66.7], [41.5, 87.4], [70.7, 87.2]], dtype=np.float32)
    dets = [FaceDetection(np.array([10, 10, 102, 108], dtype=np.float32), 0.98, k5, emb) for _ in range(12)]
    tr = TrackedClipFaces(12, 112, 112, np.ones(12, dtype=bool), dets)
    vt = extract_stabilized_visual_track(frames, tr)
    assert int(vt.occlusion_type_25hz[5]) == OCCLUSION_HALF
    assert int(vt.occlusion_type_25hz[10]) == OCCLUSION_FULL
    evts = occlusion_arrays_to_events(vt.occlusion_type_25hz, vt.occlusion_severity_25hz)
    assert [e.occlusion_type for e in evts] == ["half_occlusion", "full_occlusion"]
