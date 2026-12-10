"""Dual-Track Standardized Long-Form AV-TSE Benchmark Builder & Evaluator (Track A Frozen + Track B Real-World)."""

from avtse_curator.benchmark.evaluator import evaluate_benchmark_directory
from avtse_curator.benchmark.frozen_builder import (
    BENCHMARK_BUCKETS,
    build_frozen_longform_benchmark,
)
from avtse_curator.benchmark.real_world import (
    RealWorldTestItem,
    discover_realssa_real_items,
    evaluate_bidirectional_visual_bypass,
    evaluate_reference_free_real_episode,
)

__all__ = [
    "BENCHMARK_BUCKETS",
    "RealWorldTestItem",
    "build_frozen_longform_benchmark",
    "discover_realssa_real_items",
    "evaluate_benchmark_directory",
    "evaluate_bidirectional_visual_bypass",
    "evaluate_reference_free_real_episode",
]
