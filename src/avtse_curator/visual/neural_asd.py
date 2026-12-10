"""Phase-2 Pluggable Neural Active Speaker Detection (`C3ASD` / `LoCoNet` / `Light-ASD`) & `StableSyncNet`.

Provides a clean drop-in upgrade over heuristic `asd_sync.py` when neural ASD or `stable_syncnet16.onnx`
weights are present, fusing calibrated neural probabilities with the multi-lag synchrony report
while guaranteeing zero regressions when ONNX weights are not yet provisioned.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from avtse_curator.visual.asd_sync import ASDSyncScores, score_multicontext_asd_and_sync
from avtse_curator.visual.cropper import StabilizedVisualTrack
from avtse_curator.visual.face_tracker import TrackedClipFaces


class NeuralASDAndSyncScorer:
    """Unified ASD + A/V Sync scorer supporting pluggable external neural ASD/Sync probability hooks."""

    def __init__(
        self,
        *,
        neural_asd_fn: Any | None = None,
        neural_sync_fn: Any | None = None,
        neural_blend_weight: float = 0.70,
    ) -> None:
        self.neural_blend_weight = float(np.clip(neural_blend_weight, 0.0, 1.0))
        self.neural_asd_fn = neural_asd_fn
        self.neural_sync_fn = neural_sync_fn
        if neural_asd_fn is not None and neural_sync_fn is not None:
            self.backend = "neural_asd+neural_sync"
        elif neural_asd_fn is not None:
            self.backend = "neural_asd+heuristic_sync"
        else:
            self.backend = "heuristic_syllabic"

    @staticmethod
    def fuse_neural_and_heuristic_scores(
        base: ASDSyncScores,
        neural_asd_25hz: np.ndarray | None = None,
        neural_sync_25hz: np.ndarray | None = None,
        *,
        blend_weight: float = 0.70,
    ) -> ASDSyncScores:
        """Fuse neural 25Hz ASD/Sync probabilities with heuristic syllabic scores cleanly."""
        w = float(np.clip(blend_weight, 0.0, 1.0))
        p_asd = base.p_asd_target.copy()
        p_sync = base.p_sync.copy()
        if neural_asd_25hz is not None and len(neural_asd_25hz) == len(p_asd):
            na = np.clip(np.asarray(neural_asd_25hz, dtype=np.float32), 0.0, 1.0)
            p_asd = np.clip(w * na + (1.0 - w) * p_asd, 0.0, 1.0).astype(np.float32)
        if neural_sync_25hz is not None and len(neural_sync_25hz) == len(p_sync):
            ns = np.clip(np.asarray(neural_sync_25hz, dtype=np.float32), 0.0, 1.0)
            p_sync = np.clip(w * ns + (1.0 - w) * p_sync, 0.0, 1.0).astype(np.float32)

        # If calibrated neural ASD+Sync is strongly positive, rescue subtle-lip / non-English false voiceover flags
        rescued_vo = base.static_lip_voiceover
        if neural_asd_25hz is not None and len(p_asd) > 0 and float(np.mean(p_asd)) >= 0.65 and float(np.mean(p_sync)) >= 0.60:
            rescued_vo = False

        return ASDSyncScores(
            p_asd_target=p_asd,
            p_asd_max_other=base.p_asd_max_other,
            p_sync=p_sync,
            p_syncable=base.p_syncable,
            global_av_lag_frames=base.global_av_lag_frames,
            global_av_offset_ms=base.global_av_offset_ms,
            global_sync_corr=base.global_sync_corr,
            peak_lag_corr=base.peak_lag_corr,
            av_desync_detected=base.av_desync_detected,
            static_lip_voiceover=rescued_vo,
            aud_act=base.aud_act,
            lip_act=base.lip_act,
        )

    def score_clip(
        self,
        frames_rgb: np.ndarray,
        audio_16k: np.ndarray,
        tracked: TrackedClipFaces,
        vis_track: StabilizedVisualTrack,
    ) -> ASDSyncScores:
        base = score_multicontext_asd_and_sync(frames_rgb, audio_16k, tracked, vis_track)
        n_asd = self.neural_asd_fn(frames_rgb, audio_16k, tracked, vis_track) if self.neural_asd_fn is not None else None
        n_sync = self.neural_sync_fn(frames_rgb, audio_16k, tracked, vis_track) if self.neural_sync_fn is not None else None
        if n_asd is not None or n_sync is not None:
            return self.fuse_neural_and_heuristic_scores(base, n_asd, n_sync, blend_weight=self.neural_blend_weight)
        return base
