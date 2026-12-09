"""Visual face tracking, zero-phase Savitzky-Golay stabilization, ASD/Sync, and Face-Lip AV-HuBERT bridge."""

from avtse_curator.visual.asd_sync import ASDSyncScores, score_multicontext_asd_and_sync
from avtse_curator.visual.cropper import StabilizedVisualTrack, extract_stabilized_visual_track
from avtse_curator.visual.face_lip_bridge import (
    AVHUBERT_LIP_MEAN,
    AVHUBERT_LIP_STD,
    DualStreamFaceLipFusionBridge,
    LightweightFullFaceKinematicsEncoder,
    extract_avhubert_lip_from_112,
    split_face_and_avhubert_lip,
)
from avtse_curator.visual.face_tracker import (
    FaceDetection,
    MultiFaceDetector,
    TrackedClipFaces,
    track_target_and_competitors,
)

__all__ = [
    "ASDSyncScores",
    "AVHUBERT_LIP_MEAN",
    "AVHUBERT_LIP_STD",
    "DualStreamFaceLipFusionBridge",
    "FaceDetection",
    "LightweightFullFaceKinematicsEncoder",
    "MultiFaceDetector",
    "StabilizedVisualTrack",
    "TrackedClipFaces",
    "extract_avhubert_lip_from_112",
    "extract_stabilized_visual_track",
    "score_multicontext_asd_and_sync",
    "split_face_and_avhubert_lip",
    "track_target_and_competitors",
]
