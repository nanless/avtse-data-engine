"""Phase-2 Pluggable Neural Active Speaker Detection (`C3ASD` / `LoCoNet` / `Light-ASD`) & `StableSyncNet`.

Provides a clean drop-in upgrade over heuristic `asd_sync.py` when neural ASD or `stable_syncnet16.onnx`
weights are present, fusing calibrated neural probabilities with the multi-lag synchrony report
while guaranteeing zero regressions when ONNX weights are not yet provisioned.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import librosa
import numpy as np
from scipy import signal

from avtse_curator.audio.onnx_models import create_ort_session
from avtse_curator.visual.asd_sync import ASDSyncScores, score_multicontext_asd_and_sync
from avtse_curator.visual.cropper import StabilizedVisualTrack
from avtse_curator.visual.face_tracker import TrackedClipFaces


class StableSyncNetOnnxScorer:
    """Clip-level StableSyncNet sync scorer (16-frame pixel model, ONNX).

    Input contract: 16 lower-half RGB frames (48x128x256) + 80x52 log-mel.
    Output: cosine similarity between the two 2048-d embeddings; [-1, 1].
    """

    def __init__(self, onnx_path: str | Path | None, *, device_id: int = 0) -> None:
        self.onnx_path = Path(onnx_path) if onnx_path else None
        self.sess: Any = None
        self.backend = "disabled"
        if self.onnx_path is not None and self.onnx_path.is_file():
            self.sess = create_ort_session(self.onnx_path, device_id=device_id, gpu_mem_limit_gb=4.0)
            self.backend = "stable_syncnet_onnx"

    @staticmethod
    def build_inputs(
        frames_rgb: np.ndarray,
        audio_16k: np.ndarray,
        *,
        start_frame: int = 0,
        num_frames: int = 16,
        mel_frames: int = 52,
    ) -> tuple[np.ndarray, np.ndarray]:
        frames = np.asarray(frames_rgb, dtype=np.uint8)
        if frames.ndim != 4 or len(frames) == 0:
            raise ValueError(f"frames_rgb must be (T,H,W,3), got {frames.shape}")
        idx = [min(max(0, int(start_frame) + i), len(frames) - 1) for i in range(int(num_frames))]
        lower: list[np.ndarray] = []
        for i in idx:
            img = cv2.resize(frames[i], (256, 256), interpolation=cv2.INTER_LINEAR)
            lower.append(img[128:256, :, :])
        image = np.stack(lower, axis=0)  # (16,128,256,3)
        image = image.transpose(0, 3, 1, 2).reshape(num_frames * 3, 128, 256).astype(np.float32) / 127.5 - 1.0

        wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        wav = signal.lfilter([1.0, -0.97], [1.0], wav) if wav.size else wav
        if wav.size < 800:
            wav = np.pad(wav, (0, 800 - wav.size))
        spec = np.abs(librosa.stft(wav, n_fft=800, hop_length=200, win_length=800))
        mel_basis = librosa.filters.mel(sr=16000, n_fft=800, n_mels=80, fmin=55, fmax=7600)
        mel = np.dot(mel_basis, spec)
        mel = 20.0 * np.log10(np.maximum(np.exp(-100.0 / 20.0 * np.log(10.0)), mel)) - 20.0
        mel = np.clip(2.0 * 4.0 * ((mel + 100.0) / 100.0) - 4.0, -4.0, 4.0)
        start = int(round((float(start_frame) / 25.0) * 16000.0 / 200.0))
        chunk = mel[:, start : start + mel_frames]
        if chunk.shape[1] < mel_frames:
            chunk = np.pad(chunk, ((0, 0), (0, mel_frames - chunk.shape[1])), constant_values=-4.0)
        audio = chunk[None, None, :, :].astype(np.float32)
        return image[None, ...], audio

    def score_clip(self, frames_rgb: np.ndarray, audio_16k: np.ndarray, *, start_frame: int = 0) -> float | None:
        if self.sess is None:
            return None
        image, audio = self.build_inputs(frames_rgb, audio_16k, start_frame=start_frame)
        out = self.sess.run(None, {"image_sequences": image, "audio_sequences": audio})
        v = np.asarray(out[0], dtype=np.float32).reshape(-1)
        a = np.asarray(out[1], dtype=np.float32).reshape(-1)
        denom = float(np.linalg.norm(v) * np.linalg.norm(a)) + 1e-8
        return float(np.clip(np.dot(v, a) / denom, -1.0, 1.0))


class NeuralASDAndSyncScorer:
    """Unified ASD + A/V Sync scorer supporting pluggable external neural ASD/Sync probability hooks."""

    def __init__(
        self,
        *,
        neural_asd_fn: Any | None = None,
        neural_sync_fn: Any | None = None,
        stable_syncnet: StableSyncNetOnnxScorer | None = None,
        neural_blend_weight: float = 0.70,
    ) -> None:
        self.neural_blend_weight = float(np.clip(neural_blend_weight, 0.0, 1.0))
        self.neural_asd_fn = neural_asd_fn
        self.neural_sync_fn = neural_sync_fn
        self.stable_syncnet = stable_syncnet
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
        if self.stable_syncnet is not None:
            try:
                s = self.stable_syncnet.score_clip(frames_rgb, audio_16k)
                if s is not None and len(base.p_sync) > 0:
                    base = self.fuse_neural_and_heuristic_scores(
                        base,
                        neural_sync_25hz=np.full(len(base.p_sync), float(np.clip((s + 1.0) / 2.0, 0.0, 1.0)), dtype=np.float32),
                        blend_weight=self.neural_blend_weight,
                    )
            except Exception:
                pass
        n_asd = self.neural_asd_fn(frames_rgb, audio_16k, tracked, vis_track) if self.neural_asd_fn is not None else None
        n_sync = self.neural_sync_fn(frames_rgb, audio_16k, tracked, vis_track) if self.neural_sync_fn is not None else None
        if n_asd is not None or n_sync is not None:
            return self.fuse_neural_and_heuristic_scores(base, n_asd, n_sync, blend_weight=self.neural_blend_weight)
        return base
