"""Omni Borderline Judge & Dual-Blind Golden Test-Set Auditor (`avtse-omni-audit`).

Implements the Layer-2 / Layer-3 cascade from our 2026 architecture:
  1. `OmniBorderlineJudge`: evaluates only `BORDERLINE_REVIEW` clips (5-15% gray zone) using a local
     2xA800 Omni model (`Qwen3-Omni-30B`; `WeMM-Video-9B` optional) or low-cost Omni API, emitting calibrated
     admission verdicts + rich natural-language semantic profiles.
  2. `OmniDualBlindBenchmarkAuditor`: runs TWO heterogeneous Omni models (e.g. local `Qwen3-Omni-30B`
     + cloud `Qwen3.8-Omni-Flash` / `Gemini 3.8 Flash`) blindly on candidate test-set clips; auto-
     commits high-confidence agreements and exports ONLY the ~5% disagreements for human review!
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from avtse_curator.omni.prompts import (
    AVTSE_OMNI_JUDGE_SYSTEM_PROMPT,
    build_avtse_judge_user_prompt,
    parse_omni_judge_json,
)


@dataclass
class OmniVerdict:
    clip_key: str
    judge_model: str
    admit_as_clean_target: bool
    confidence: float
    is_av_synced: bool
    is_dubbing_or_voiceover: bool
    has_crosstalk_or_speaker_switch: bool
    has_loud_bgm_or_percussion: bool
    has_non_vocal_lip_motion: bool
    has_real_lip_occlusion: bool
    occlusion_object: str
    post_lock_occluded_monologue: bool
    natural_reverb_level: str
    language: str
    scene_summary_zh: str
    reject_reason_if_any: str
    raw_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _wav_array_to_bytes(wav_16k: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(wav_16k, dtype=np.float32), int(sr), subtype="PCM_16", format="WAV")
    return buf.getvalue()


class OmniBorderlineJudge:
    """Single-model Omni judge for gray-zone (`BORDERLINE_REVIEW`) curation & semantic profiling."""

    def __init__(self, client: Any, *, model_label: str | None = None) -> None:
        self.client = client
        self.model_label = model_label or getattr(getattr(client, "endpoint", None), "model_id", "omni_judge")

    def judge_clip(
        self,
        *,
        clip_key: str,
        frames_rgb: np.ndarray | None,
        audio_16k: np.ndarray | None,
        duration_s: float,
        preliminary_flags: list[str] | None = None,
        c50_db: float | None = None,
        mp4_path: str | Path | None = None,
    ) -> OmniVerdict:
        user_p = build_avtse_judge_user_prompt(
            clip_key=clip_key,
            duration_s=duration_s,
            preliminary_flags=preliminary_flags,
            c50_db=c50_db,
        )
        wav_b = _wav_array_to_bytes(audio_16k, sr=16000) if (audio_16k is not None and len(audio_16k) > 0) else None
        try:
            raw_txt = self.client.infer_text(
                system_prompt=AVTSE_OMNI_JUDGE_SYSTEM_PROMPT,
                user_prompt=user_p,
                frames_rgb=frames_rgb,
                wav_bytes=wav_b,
                mp4_path=mp4_path,
            )
            parsed = parse_omni_judge_json(raw_txt)
            return OmniVerdict(clip_key=clip_key, judge_model=self.model_label, **parsed)
        except Exception as exc:
            return OmniVerdict(
                clip_key=clip_key,
                judge_model=self.model_label,
                admit_as_clean_target=False,
                confidence=0.0,
                is_av_synced=False,
                is_dubbing_or_voiceover=False,
                has_crosstalk_or_speaker_switch=False,
                has_loud_bgm_or_percussion=False,
                has_non_vocal_lip_motion=False,
                has_real_lip_occlusion=False,
                occlusion_object="none",
                post_lock_occluded_monologue=False,
                natural_reverb_level="unknown",
                language="unknown",
                scene_summary_zh="",
                reject_reason_if_any="omni_error",
                raw_error=repr(exc),
            )


class OmniDualBlindBenchmarkAuditor:
    """Heterogeneous dual-Omni blind voting auditor for golden test sets (routes disagreements to human QA)."""

    def __init__(
        self,
        judge_primary: OmniBorderlineJudge,
        judge_secondary: OmniBorderlineJudge,
        *,
        min_consensus_confidence: float = 0.70,
    ) -> None:
        self.judge_primary = judge_primary
        self.judge_secondary = judge_secondary
        self.min_conf = float(min_consensus_confidence)

    def audit_batch(
        self,
        items: Sequence[dict[str, Any]],
        *,
        out_json: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run both Omni judges independently on every clip and classify into consensus vs human-review."""
        consensus_admit: list[dict[str, Any]] = []
        consensus_reject: list[dict[str, Any]] = []
        human_review_queue: list[dict[str, Any]] = []

        for item in items:
            v1 = self.judge_primary.judge_clip(
                clip_key=str(item["clip_key"]),
                frames_rgb=item.get("frames_rgb"),
                audio_16k=item.get("audio_16k"),
                duration_s=float(item.get("duration_s", 0.0)),
                preliminary_flags=item.get("preliminary_flags"),
                c50_db=item.get("c50_db"),
                mp4_path=item.get("mp4_path"),
            )
            v2 = self.judge_secondary.judge_clip(
                clip_key=str(item["clip_key"]),
                frames_rgb=item.get("frames_rgb"),
                audio_16k=item.get("audio_16k"),
                duration_s=float(item.get("duration_s", 0.0)),
                preliminary_flags=item.get("preliminary_flags"),
                c50_db=item.get("c50_db"),
                mp4_path=item.get("mp4_path"),
            )
            rec = {
                "clip_key": str(item["clip_key"]),
                "primary": v1.to_dict(),
                "secondary": v2.to_dict(),
            }
            both_ok = (v1.raw_error is None) and (v2.raw_error is None)
            same_decision = v1.admit_as_clean_target == v2.admit_as_clean_target
            high_conf = min(v1.confidence, v2.confidence) >= self.min_conf
            if both_ok and same_decision and high_conf:
                if v1.admit_as_clean_target:
                    consensus_admit.append(rec)
                else:
                    consensus_reject.append(rec)
            else:
                human_review_queue.append(rec)

        report = {
            "primary_model": self.judge_primary.model_label,
            "secondary_model": self.judge_secondary.model_label,
            "total_audited": len(items),
            "consensus_admit_count": len(consensus_admit),
            "consensus_reject_count": len(consensus_reject),
            "human_review_count": len(human_review_queue),
            "human_review_rate": round(len(human_review_queue) / max(1, len(items)), 4),
            "consensus_admit": consensus_admit,
            "consensus_reject": consensus_reject,
            "human_review_queue": human_review_queue,
        }
        if out_json is not None:
            p = Path(out_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return report
