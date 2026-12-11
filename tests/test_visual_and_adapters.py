"""Unit tests for Viterbi anti-swap tracker, 2d106det MAR, 21-lag ASD/sync & multi-corpus adapters."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from avtse_curator.io.avspeech_meta import AVSpeechAnnotation, AVSpeechMetadataIndex
from avtse_curator.io.corpus_adapters import JSONLManifestCorpusAdapter, detect_hard_shot_cuts
from avtse_curator.visual.asd_sync import score_multicontext_asd_and_sync
from avtse_curator.visual.cropper import (
    OCCLUSION_FULL,
    StabilizedVisualTrack,
    _compute_mar_from_detection,
    extract_stabilized_visual_track,
)
from avtse_curator.visual.face_tracker import (
    FaceDetection,
    TrackedClipFaces,
    deduplicate_frame_detections,
    track_target_and_competitors,
)
from avtse_curator.visual.neural_asd import StableSyncNetOnnxScorer


def test_deduplicate_frame_detections_merges_colliding_boxes() -> None:
    emb = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    kps = np.zeros((5, 2), dtype=np.float32)
    d1 = FaceDetection(np.array([10, 10, 110, 110], dtype=np.float32), 0.95, kps, emb)
    d2 = FaceDetection(np.array([14, 12, 112, 108], dtype=np.float32), 0.82, kps, emb)
    kept = deduplicate_frame_detections([d1, d2], cos_thresh=0.92)
    assert len(kept) == 1
    assert kept[0].score == 0.95


def test_2d106det_empirical_mouth_landmark_topology_mar() -> None:
    """Verify Bug #4 fix against empirically verified InsightFace `buffalo_l` `2d106det` mouth indices:
    52 (left outer), 61 (right outer), 62 (upper inner center), 60 (lower inner center),
    71 (upper outer center), 53 (lower outer center).
    """
    emb = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    kps5 = np.array([[605, 360], [700, 360], [658, 410], [602.7, 448.6], [705.7, 451.2]], dtype=np.float32)
    dummy_mouth = np.full((88, 88), 120, dtype=np.uint8)

    pts_closed = np.zeros((106, 2), dtype=np.float32)
    pts_closed[52] = [597.6, 445.0]
    pts_closed[61] = [712.2, 446.5]
    pts_closed[62] = [661.2, 445.2]
    pts_closed[60] = [661.0, 446.0]
    pts_closed[71] = [662.0, 439.0]
    pts_closed[53] = [660.5, 452.0]
    pts_closed[66] = [629.9, 440.5]  # upper-left lip point (horizontal span from 62!)

    det_closed = FaceDetection(
        np.array([560, 300, 750, 510], dtype=np.float32), 0.99, kps5, emb, landmarks_106=pts_closed
    )
    mar_closed = _compute_mar_from_detection(det_closed, dummy_mouth)

    pts_open = pts_closed.copy()
    pts_open[60] = [661.0, 482.0]
    pts_open[53] = [660.5, 494.0]
    det_open = FaceDetection(
        np.array([560, 300, 750, 510], dtype=np.float32), 0.99, kps5, emb, landmarks_106=pts_open
    )
    mar_open = _compute_mar_from_detection(det_open, dummy_mouth)

    assert mar_closed < 0.06
    assert mar_open > 0.25
    assert mar_open > 5.0 * mar_closed


def test_viterbi_tracker_locks_anchored_target_against_larger_competitor() -> None:
    T = 20
    W, H = 640, 360
    frames = np.zeros((T, H, W, 3), dtype=np.uint8)
    emb_a = np.zeros(128, dtype=np.float32)
    emb_a[0] = 1.0
    emb_b = np.zeros(128, dtype=np.float32)
    emb_b[1] = 1.0
    kps_a = np.array([[140, 150], [180, 150], [160, 175], [145, 200], [175, 200]], dtype=np.float32)
    kps_b = np.array([[420, 130], [500, 130], [460, 175], [430, 220], [490, 220]], dtype=np.float32)

    class _MockDetector:
        def detect_frame(self, frame_rgb: np.ndarray) -> list[FaceDetection]:
            _ = frame_rgb
            da = FaceDetection(np.array([110, 110, 210, 235], dtype=np.float32), 0.92, kps_a, emb_a)
            db = FaceDetection(np.array([360, 70, 560, 290], dtype=np.float32), 0.98, kps_b, emb_b)
            return [db, da]

    tracked = track_target_and_competitors(
        frames,
        _MockDetector(),  # type: ignore[arg-type]
        anchor_xy_norm=(0.25, 0.48),
        anchor_max_norm_dist=0.28,
        viterbi_switch_penalty=0.35,
    )
    assert tracked.anchor_matched_frame == 0
    assert tracked.valid_face_ratio == 1.0
    assert max(len(c) for c in tracked.competitor_detections) == 1
    for det in tracked.target_detections:
        assert det is not None
        assert float(np.dot(det.embedding, emb_a)) > 0.99


def test_vectorized_21lag_asd_and_spatial_explaining_away() -> None:
    T = 100
    sr = 16000
    H, W = 120, 240
    t_25 = np.arange(T, dtype=np.float32) / 25.0
    syll_25 = np.maximum(0.0, np.sin(2 * np.pi * 3.5 * t_25)).astype(np.float32)
    mar_tar = 0.03 + 0.28 * syll_25
    lip_e = np.abs(np.gradient(mar_tar)).astype(np.float32)

    t_16k = np.arange(T * 640, dtype=np.float32) / sr
    env_16k = np.repeat(syll_25, 640)
    wav = (0.25 * np.sin(2 * np.pi * 600.0 * t_16k) * (0.1 + 0.9 * env_16k)).astype(np.float32)
    present = np.ones(T, dtype=bool)

    # Synthesize mouth_gray modulated in lockstep with syll_25
    mouth_sync = np.zeros((T, 88, 88), dtype=np.uint8)
    for idx in range(T):
        mouth_sync[idx, 30:58, 25:63] = int(40 + 180 * syll_25[idx])

    frames = np.full((T, H, W, 3), 100, dtype=np.uint8)
    tracked_solo = TrackedClipFaces(
        num_frames=T,
        frame_height=H,
        frame_width=W,
        target_present=present,
        target_detections=[None] * T,
        competitor_detections=[[] for _ in range(T)],
    )
    vis_sync = StabilizedVisualTrack(
        face_rgb=np.full((T, 112, 112, 3), 100, dtype=np.uint8),
        mouth_gray=mouth_sync,
        target_present=present,
        mar_curve=mar_tar,
        lip_motion_energy=lip_e,
    )

    res_sync = score_multicontext_asd_and_sync(frames, wav, tracked_solo, vis_sync)
    assert float(np.mean(res_sync.p_sync[15:85])) > 0.50
    assert float(np.mean(res_sync.p_asd_target[15:85])) > 0.55

    # Static target mouth -> significantly lower target ASD
    vis_still = StabilizedVisualTrack(
        face_rgb=np.full((T, 112, 112, 3), 100, dtype=np.uint8),
        mouth_gray=np.full((T, 88, 88), 80, dtype=np.uint8),
        target_present=present,
        mar_curve=np.full(T, 0.03, dtype=np.float32),
        lip_motion_energy=np.zeros(T, dtype=np.float32),
    )
    res_still = score_multicontext_asd_and_sync(frames, wav, tracked_solo, vis_still)
    assert float(np.mean(res_still.p_asd_target[15:85])) < 0.20


def test_savgol_cropper_stabilizes_crop_and_zeros_occluded_frames() -> None:
    T = 30
    frames = np.full((T, 240, 320, 3), 120, dtype=np.uint8)
    present = np.ones(T, dtype=bool)
    present[20:25] = False
    dets: list[FaceDetection | None] = []
    emb = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    base_kps = np.array(
        [[130, 90], [180, 90], [155, 120], [135, 150], [175, 150]], dtype=np.float32
    )
    for t in range(T):
        if not present[t]:
            dets.append(None)
        else:
            jitter = np.array([[(-1) ** t * 1.5, 0.0]] * 5, dtype=np.float32)
            dets.append(
                FaceDetection(
                    np.array([100, 50, 210, 190], dtype=np.float32),
                    0.9,
                    base_kps + jitter,
                    emb,
                )
            )
    tracked = TrackedClipFaces(
        num_frames=T,
        frame_height=240,
        frame_width=320,
        target_present=present,
        target_detections=dets,
    )
    vis = extract_stabilized_visual_track(frames, tracked, crop_size=112, mouth_roi_size=88)
    assert vis.face_rgb.shape == (T, 112, 112, 3)
    assert vis.mouth_gray.shape == (T, 88, 88)
    assert int(np.max(vis.face_rgb[20:25])) == 0
    assert int(np.max(vis.face_rgb[5])) > 0

    class _FakeLipOcclusion:
        def detect_frame(self, face_rgb: np.ndarray, kps5: np.ndarray) -> tuple[int, float]:
            return OCCLUSION_FULL, 0.93

    vis_onnx = extract_stabilized_visual_track(
        frames, tracked, crop_size=112, mouth_roi_size=88, lip_occlusion_detector=_FakeLipOcclusion()
    )
    assert np.all(vis_onnx.occlusion_type_25hz[present] == OCCLUSION_FULL)
    assert np.allclose(vis_onnx.occlusion_severity_25hz[present], 0.93)


def test_stable_syncnet_onnx_input_contract() -> None:
    frames = np.zeros((20, 112, 112, 3), dtype=np.uint8)
    audio = np.zeros(16000 * 2, dtype=np.float32)
    image, mel = StableSyncNetOnnxScorer.build_inputs(frames, audio, start_frame=2)
    assert image.shape == (1, 48, 128, 256)
    assert mel.shape == (1, 1, 80, 52)
    assert image.dtype == np.float32 and mel.dtype == np.float32


def test_avspeech_metadata_index_and_multiclip_grouping() -> None:
    recs = [
        AVSpeechAnnotation("A0tnKiy-mVM", 22.56, 30.00, 0.45, 0.35, "train"),
        AVSpeechAnnotation("A0tnKiy-mVM", 99.24, 109.72, 0.46, 0.36, "train"),
        AVSpeechAnnotation("u5MPyrRJPmc", 108.24, 111.24, 0.85, 0.31, "test"),
    ]
    idx = AVSpeechMetadataIndex(recs)
    idx.finalize_sort()
    hit = idx.lookup("train/shard_71/A0tnKiy-mVM_22.560000-30.000000")
    assert hit is not None
    assert abs(hit.face_x - 0.45) < 1e-6
    groups = idx.multi_clip_youtube_groups(min_clips=2)
    assert "A0tnKiy-mVM" in groups
    assert len(groups["A0tnKiy-mVM"]) == 2


def test_jsonl_manifest_adapter_and_shot_cut_detector(tmp_path: Path) -> None:
    manifest = tmp_path / "custom_candor.jsonl"
    rows = [
        {
            "item_key": "candor_001_turn01",
            "video_path": str(tmp_path / "candor_001.mp4"),
            "group_id": "candor_session_001",
            "speaker_id": "spk_A",
            "face_x": 0.25,
            "face_y": 0.50,
        }
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    adapter = JSONLManifestCorpusAdapter(manifest, corpus_name="candor", shm_dir=tmp_path)
    items = adapter.list_items()
    assert len(items) == 1
    assert items[0].corpus_name == "candor"
    assert items[0].anchor_xy_norm == (0.25, 0.50)

    scene1 = np.zeros((30, 64, 64, 3), dtype=np.uint8)
    scene1[:, :, :, 0] = 220
    scene2 = np.zeros((30, 64, 64, 3), dtype=np.uint8)
    scene2[:, :, :, 2] = 220
    shots = detect_hard_shot_cuts(np.concatenate([scene1, scene2], axis=0))
    assert len(shots) == 2
    assert shots[0] == (0, 30)
    assert shots[1] == (30, 60)
