"""Visual face tracking, zero-phase Savitzky-Golay stabilization, and multi-context ASD/Sync."""

from avtse_curator.visual.asd_sync import ASDSyncScores, score_multicontext_asd_and_sync
from avtse_curator.visual.cropper import StabilizedVisualTrack, extract_stabilized_visual_track
from avtse_curator.visual.face_tracker import (
    FaceDetection,
    MultiFaceDetector,
    TrackedClipFaces,
    track_target_and_competitors,
)

__all__ = [
    "ASDSyncScores",
    "FaceDetection",
    "MultiFaceDetector",
    "StabilizedVisualTrack",
    "TrackedClipFaces",
    "extract_stabilized_visual_track",
    "score_multicontext_asd_and_sync",
    "track_target_and_competitors",
]
