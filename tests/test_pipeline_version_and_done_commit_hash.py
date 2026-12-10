"""Regression tests for pipeline_version 2.1.0 bump, engine_commit_hash in .done.json & subtle-lip sync."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from avtse_curator.config import load_config
from avtse_curator.io.corpus_adapters import BaseCorpusAdapter, CorpusItemSpec
from avtse_curator.pipeline.curator_worker import get_engine_git_commit_info, run_adapter_curation
from avtse_curator.pipeline.quality_gates import VisualSpanGateMetrics, evaluate_five_stage_clean_gates


class _EmptyAdapter(BaseCorpusAdapter):
    corpus_name = "unit_stub"

    def list_items(self, max_items: int | None = None) -> list[CorpusItemSpec]:
        return []


def test_pipeline_version_bumped_to_2_2_0_and_git_hash_recorded(tmp_path: Path, monkeypatch) -> None:
    cfg = load_config()
    assert cfg.get("pipeline.version") == "2.2.0"

    sha, _ = get_engine_git_commit_info()
    repo_root = Path(__file__).resolve().parents[1]
    expected_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    assert re.fullmatch(r"[0-9a-f]{40}", sha)
    assert sha == expected_sha

    # Stub heavy ONNX loading in MultiCorpusAVTSECurator.__init__
    monkeypatch.setattr("avtse_curator.pipeline.curator_worker.MultiCorpusAVTSECurator.__init__", lambda self, c, device_id=0: None)
    summary = run_adapter_curation(
        cfg,
        _EmptyAdapter(),
        shard_label="unit_v2p2",
        out_dir=tmp_path,
        device_id=0,
        skip_if_done=False,
    )
    done_file = tmp_path / "unit_v2p2.done.json"
    assert done_file.is_file()
    persisted = json.loads(done_file.read_text(encoding="utf-8"))
    assert persisted["pipeline_version"] == "2.2.0"
    assert persisted["engine_commit_hash"] == expected_sha
    assert isinstance(persisted["engine_git_dirty"], bool)
    assert summary["engine_commit_hash"] == expected_sha

    # Verify stale v2.1.0 done.json is NOT reused when skip_if_done=True (invalidates pre-fix shards!)
    pq_file = tmp_path / "stale_shard.curated.parquet"
    pq.write_table(pa.Table.from_pylist([{"clip_key": "x"}]), str(pq_file))
    import hashlib
    pq_sha = hashlib.sha256(pq_file.read_bytes()).hexdigest()
    stale_done = tmp_path / "stale_shard.done.json"
    stale_done.write_text(json.dumps({"pipeline_version": "2.1.0", "parquet_sha256": pq_sha}), encoding="utf-8")
    refreshed = run_adapter_curation(
        cfg, _EmptyAdapter(), shard_label="stale_shard", out_dir=tmp_path, skip_if_done=True
    )
    assert refreshed["pipeline_version"] == "2.2.0"
    assert refreshed["engine_commit_hash"] == expected_sha


def test_stage1_raw_vad_mask_prevents_masking_stage3_av_desync() -> None:
    t = np.arange(4 * 16000, dtype=np.float32) / 16000.0
    wav = (0.12 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    # FSM quarantined frames (speech_mask_25hz all False), but raw audio VAD has 3.2s active speech
    fsm_clean_mask = np.zeros(100, dtype=bool)
    raw_vad_mask = np.ones(100, dtype=bool)
    vm = VisualSpanGateMetrics(av_desync_detected=True, global_av_lag_frames=9, av_sync_mean=0.18)
    dec, _ = evaluate_five_stage_clean_gates(
        wav,
        speech_mask_25hz=fsm_clean_mask,
        raw_vad_mask_25hz=raw_vad_mask,
        overlap_ratio=0.0,
        min_sliding_sv_cos=0.75,
        visual_metrics=vm,
    )
    assert dec.tier == "REJECTED"
    assert dec.failed_stage == "stage3_av_sync"
    assert "av_desync" in dec.reject_reasons
    assert "silent_or_short_speech" not in dec.reject_reasons
