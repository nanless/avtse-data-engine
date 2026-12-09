"""Unit tests for multi-face Viterbi anti-swap tracker, Savitzky-Golay cropper & multi-corpus adapters."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from avtse_curator.io.avspeech_meta import AVSpeechAnnotation, AVSpeechMetadataIndex
from avtse_curator.io.corpus_adapters import JSONLManifestCorpusAdapter, detect_hard_shot_cuts
from avtse_curator.visual.cropper import extract_stabilized_visual_track
from avtse_curator.visual.face_tracker import (
    FaceDetection,
    TrackedClipFaces,
    deduplicate_frame_detections,
)


def test_deduplicate_frame_detections_merges_colliding_boxes() -> None:
    emb = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    kps = np.zeros((5, 2), dtype=np.float32)
    d1 = FaceDetection(np.array([10, 10, 110, 110], dtype=np.float32), 0.95, kps, emb)
    d2 = FaceDetection(np.array([14, 12, 112, 108], dtype=np.float32), 0.82, kps, emb)
    kept = deduplicate_frame_detections([d1, d2], cos_thresh=0.92)
    assert len(kept) == 1
    assert kept[0].score == 0.95


def test_savgol_cropper_stabilizes_crop_and_zeros_occluded_frames() -> None:
    T = 30
    frames = np.full((T, 240, 320, 3), 120, dtype=np.uint8)
    present = np.ones(T, dtype=bool)
    present[20:25] = False  # 5 occluded frames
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
    # Occluded frames must be strictly black (0), never frozen from frame 19!
    assert int(np.max(vis.face_rgb[20:25])) == 0
    assert int(np.max(vis.face_rgb[5])) > 0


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
            "video_path": "/tmp/candor_001.mp4",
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

    # Shot cut detection between two distinct color scenes (each 30 frames = 1.2s)
    scene1 = np.zeros((30, 64, 64, 3), dtype=np.uint8)
    scene1[:, :, :, 0] = 220
    scene2 = np.zeros((30, 64, 64, 3), dtype=np.uint8)
    scene2[:, :, :, 2] = 220
    shots = detect_hard_shot_cuts(np.concatenate([scene1, scene2], axis=0))
    assert len(shots) == 2
    assert shots[0] == (0, 30)
    assert shots[1] == (30, 60)
