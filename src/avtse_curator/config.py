"""Hierarchical YAML & environment-variable configuration loader with invariant validation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _default_yaml_path() -> Path:
    repo_candidate = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
    if repo_candidate.is_file():
        return repo_candidate
    raise FileNotFoundError(f"Default config not found at {repo_candidate}")


@dataclass
class CuratorConfig:
    """Wrapper around the merged hierarchical config dictionary with invariant validation."""

    raw: dict[str, Any] = field(default_factory=dict)

    def get(self, dotted_key: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for part in dotted_key.split("."):
            if not isinstance(cur, Mapping) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def set_dotted(self, dotted_key: str, value: Any) -> None:
        parts = dotted_key.split(".")
        cur = self.raw
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = value

    def model_path(self, key: str, env_var: str | None = None) -> Path:
        if env_var and os.environ.get(env_var):
            return Path(os.environ[env_var])
        val = self.get(f"models.{key}", "")
        return Path(str(val)) if val else Path("")

    @property
    def fps(self) -> int:
        return int(self.get("pipeline.video_fps", 25))

    @property
    def sample_rate(self) -> int:
        return int(self.get("pipeline.audio_sample_rate", 16000))

    @property
    def samples_per_frame(self) -> int:
        return int(self.get("pipeline.samples_per_video_frame", 640))

    def validate(self) -> None:
        """Verify physical A/V clock locking, normalization prohibition, and gate monotonicity."""
        if self.fps <= 0 or self.sample_rate <= 0:
            raise ValueError(f"Invalid fps={self.fps} or sample_rate={self.sample_rate}")
        if self.sample_rate % self.fps != 0:
            raise ValueError(
                f"sample_rate ({self.sample_rate}) must be an integer multiple of video_fps ({self.fps})"
            )
        expected_spf = self.sample_rate // self.fps
        if self.samples_per_frame != expected_spf:
            raise ValueError(
                f"samples_per_video_frame ({self.samples_per_frame}) != sample_rate // fps ({expected_spf})"
            )
        if bool(self.get("pipeline.normalize_audio", False)):
            raise ValueError(
                "pipeline.normalize_audio MUST remain False for silence-suppressing AV-TSE"
            )

        gold_bw = float(self.get("quality_gates.tier_gold.min_eff_bandwidth_hz", 7000.0))
        s1_bw = float(self.get("quality_gates.stage1_signal.min_eff_bandwidth_hz", 6400.0))
        if gold_bw < s1_bw:
            raise ValueError(f"tier_gold.min_eff_bandwidth_hz ({gold_bw}) < stage1 ({s1_bw})")

        r_vals = [
            float(self.get("dynamic_mixing.target_ratio_ss", 0.42)),
            float(self.get("dynamic_mixing.target_ratio_sq", 0.23)),
            float(self.get("dynamic_mixing.target_ratio_qs", 0.23)),
            float(self.get("dynamic_mixing.target_ratio_qq", 0.12)),
        ]
        if any(r < 0.0 for r in r_vals):
            raise ValueError(f"dynamic_mixing 4-state ratios must be >= 0.0, got {r_vals}")
        r_sum = sum(r_vals)
        if abs(r_sum - 1.0) > 1e-2:
            raise ValueError(f"dynamic_mixing 4-state ratios must sum to 1.0, got {r_sum:.4f}")

        reverb_pol = str(self.get("dynamic_mixing.rir.reverb_target_policy", "preserve_full"))
        if reverb_pol not in ("preserve_full", "dereverb_50ms"):
            raise ValueError(
                f"dynamic_mixing.rir.reverb_target_policy must be 'preserve_full' or 'dereverb_50ms', got {reverb_pol!r}"
            )

        sg_win = int(self.get("visual.savgol_window_frames", 9))
        sg_poly = int(self.get("visual.savgol_polyorder", 2))
        if sg_win <= sg_poly:
            raise ValueError(f"visual.savgol_window_frames ({sg_win}) must exceed savgol_polyorder ({sg_poly})")


def load_config(
    override_path: str | Path | None = None,
    *,
    overrides: Sequence[str] | None = None,
    validate: bool = True,
) -> CuratorConfig:
    """Load `configs/default.yaml` and merge an optional override YAML + env/CLI overrides."""
    base_path = _default_yaml_path()
    with base_path.open("r", encoding="utf-8") as f:
        merged: dict[str, Any] = yaml.safe_load(f) or {}

    if override_path is not None:
        ov_p = Path(override_path)
        if not ov_p.is_file():
            raise FileNotFoundError(f"Override config not found: {ov_p}")
        with ov_p.open("r", encoding="utf-8") as f:
            ov_data = yaml.safe_load(f) or {}
        merged = _deep_merge(merged, ov_data)

    env_map = {
        "AVTSE_TOS_CONFORMED_ROOT": ("paths", "tos_conformed_root"),
        "AVTSE_ANNOTATIONS_DIR": ("paths", "avspeech_annotations_dir"),
        "AVTSE_SHM_DIR": ("paths", "shm_staging_dir"),
        "AVTSE_OUTPUT_ROOT": ("paths", "output_root"),
    }
    for env_k, (sec, subk) in env_map.items():
        if os.environ.get(env_k):
            merged.setdefault(sec, {})[subk] = os.environ[env_k]

    cfg = CuratorConfig(raw=merged)
    for item in overrides or ():
        if "=" not in item:
            raise ValueError(f"Expected override 'section.key=value', got {item!r}")
        k, v_str = item.split("=", 1)
        cfg.set_dotted(k.strip(), yaml.safe_load(v_str))

    if validate:
        cfg.validate()
    return cfg
