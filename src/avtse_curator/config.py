"""Hierarchical YAML & environment-variable configuration loader for avtse_curator."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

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
    """Wrapper around the merged hierarchical config dictionary with helper accessors."""

    raw: dict[str, Any] = field(default_factory=dict)

    def get(self, dotted_key: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for part in dotted_key.split("."):
            if not isinstance(cur, Mapping) or part not in cur:
                return default
            cur = cur[part]
        return cur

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


def load_config(override_path: str | Path | None = None) -> CuratorConfig:
    """Load `configs/default.yaml` and merge an optional override YAML + env overrides."""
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

    return CuratorConfig(raw=merged)
