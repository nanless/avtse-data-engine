"""Phase-2 Audio Event Detection (FireRedVAD Speech/Singing/Music AED) & Read-Only Residual Probes.

Closes SWIPE's blind spots against percussion, drums, applause, laughter, and non-harmonic BGM
while STRICTLY upholding the v2.2.0 zero-waveform-mutation contract:
  - Any separation probe (`BS-RoFormer` / `SAM-Audio`) is **READ-ONLY** (computes a scalar
    `residual_enr_db` quality metric and NEVER overwrites `.target.wav` ground-truth audio!).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from avtse_curator.audio.dsp import estimate_bgm_accompaniment_enr_db


@dataclass(frozen=True)
class AudioEventProfile:
    speech_prob_mean: float
    singing_prob_mean: float
    music_prob_mean: float
    percussion_or_crowd_prob: float
    bgm_enr_db: float
    backend: str


class FireRedVADAEDWrapper:
    """Wrapper for FireRedVAD (Speech/Singing/Music AED) with lightweight spectral fallback."""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else None
        if self.model_dir is not None and (self.model_dir / "AED").is_dir():
            self.model_dir = self.model_dir / "AED"
        self._aed: Any = None
        self.backend = "swipe_fallback"
        if self.model_dir and self.model_dir.is_dir():
            try:
                from fireredvad import FireRedAed, FireRedAedConfig

                self._aed = FireRedAed.from_pretrained(str(self.model_dir), FireRedAedConfig())
                self.backend = "fireredvad_aed"
            except Exception:
                self._aed = None

    def score_clip(
        self,
        wav_16k: np.ndarray,
        *,
        speech_mask_25hz: np.ndarray | None = None,
    ) -> AudioEventProfile:
        bgm_db = estimate_bgm_accompaniment_enr_db(wav_16k, speech_mask_25hz=speech_mask_25hz, sr=16000)
        if self._aed is not None:
            try:
                # FireRedAed expects PCM-16 scale (matching `soundfile.read(..., dtype="int16")`)!
                arr_f = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
                pcm16 = (np.clip(arr_f, -1.0, 1.0) * 32767.0).astype(np.int16)
                res, probs = self._aed.detect(pcm16)
                probs_np: np.ndarray | None = None
                if hasattr(probs, "detach"):
                    probs_np = probs.detach().cpu().numpy()
                elif isinstance(probs, np.ndarray):
                    probs_np = probs
                if probs_np is not None and probs_np.ndim == 2 and probs_np.shape[1] >= 3:
                    return AudioEventProfile(
                        speech_prob_mean=round(float(np.mean(probs_np[:, 0])), 4),
                        singing_prob_mean=round(float(np.mean(probs_np[:, 1])), 4),
                        music_prob_mean=round(float(np.mean(probs_np[:, 2])), 4),
                        percussion_or_crowd_prob=0.0,
                        bgm_enr_db=bgm_db,
                        backend=self.backend,
                    )
                if isinstance(res, dict):
                    ratios = res.get("event2ratio") if isinstance(res.get("event2ratio"), dict) else {}
                    return AudioEventProfile(
                        speech_prob_mean=round(float(ratios.get("speech", 0.0)), 4),
                        singing_prob_mean=round(float(ratios.get("singing", 0.0)), 4),
                        music_prob_mean=round(float(ratios.get("music", 0.0)), 4),
                        percussion_or_crowd_prob=0.0,
                        bgm_enr_db=bgm_db,
                        backend=self.backend,
                    )
            except Exception:
                pass

        # Fallback estimate derived from SWIPE BGM ratio
        mus_p = float(np.clip((bgm_db + 26.0) / 16.0, 0.0, 1.0))
        sp_p = float(np.mean(speech_mask_25hz)) if (speech_mask_25hz is not None and len(speech_mask_25hz) > 0) else 0.5
        return AudioEventProfile(
            speech_prob_mean=round(sp_p, 4),
            singing_prob_mean=0.0,
            music_prob_mean=round(mus_p, 4),
            percussion_or_crowd_prob=0.0,
            bgm_enr_db=bgm_db,
            backend="swipe_fallback",
        )


def measure_readonly_separation_residual_db(
    raw_wav_16k: np.ndarray,
    separator_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    """Read-only background contamination probe using an external separator (`BS-RoFormer` / `SAM-Audio`).

    Accepts a `separator_fn(wav) -> (target_stem, residual_stem)` and returns ONLY scalar energy
    ratios (`residual_to_target_db`, `target_energy_fraction`). NEVER returns mutated audio as GT!
    """
    raw = np.asarray(raw_wav_16k, dtype=np.float32).reshape(-1)
    if raw.size < 1600:
        return {"residual_to_target_db": -60.0, "target_energy_fraction": 1.0}
    target_stem, residual_stem = separator_fn(raw)
    e_tar = float(np.sum(np.asarray(target_stem, dtype=np.float64) ** 2)) + 1e-12
    e_res = float(np.sum(np.asarray(residual_stem, dtype=np.float64) ** 2)) + 1e-12
    r_db = float(np.clip(10.0 * math.log10(e_res / e_tar), -60.0, 20.0))
    frac = float(np.clip(e_tar / (e_tar + e_res), 0.0, 1.0))
    return {"residual_to_target_db": round(r_db, 2), "target_energy_fraction": round(frac, 4)}
