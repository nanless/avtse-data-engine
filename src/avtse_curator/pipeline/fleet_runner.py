"""Multi-GPU Spawn-Isolated Fleet Curation Orchestrator (`avtse-curate-fleet`).

Pinning each worker process to a single GPU (`CUDA_VISIBLE_DEVICES`) and setting BLAS/OMP thread
caps BEFORE importing numpy/torch/onnxruntime prevents CPU thread oversubscription and cross-GPU
CUDA context pollution.
"""
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any


def _worker_run_gpu_batch(batch_spec: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Run a sequence of shard tasks pinned to a single GPU inside an isolated spawned process."""
    threads = str(int(batch_spec["cpu_threads"]))
    os.environ["OMP_NUM_THREADS"] = threads
    os.environ["MKL_NUM_THREADS"] = threads
    os.environ["OPENBLAS_NUM_THREADS"] = threads
    os.environ["CUDA_VISIBLE_DEVICES"] = str(int(batch_spec["gpu_id"]))

    import cv2

    cv2.setNumThreads(min(2, int(batch_spec["cpu_threads"])))
    from avtse_curator.config import load_config
    from avtse_curator.pipeline.curator_worker import build_corpus_adapter, run_adapter_curation

    cfg = load_config(batch_spec["config_path"])
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for task in batch_spec["tasks"]:
        try:
            adapter = build_corpus_adapter(
                cfg,
                corpus_type=task["corpus_type"],
                corpus_name=task["corpus_name"],
                source_path=task["source_path"],
                volume_label=task["volume_label"],
            )
            # Inside CUDA_VISIBLE_DEVICES=<gpu_id>, the pinned GPU is always logical device 0!
            res = run_adapter_curation(
                cfg,
                adapter,
                shard_label=task["shard_label"],
                max_clips=task["max_clips"],
                out_dir=task["out_dir"],
                device_id=0,
                save_curated_assets=bool(task["save_assets"]),
                skip_if_done=bool(task["resume"]),
            )
            results.append(res)
        except Exception as exc:
            failures.append({"shard_label": task["shard_label"], "error": repr(exc)})
    return results, failures


def run_fleet_avspeech_volumes(
    *,
    config_path: str | None,
    volumes: Sequence[str],
    out_dir: str | Path,
    gpu_ids: Sequence[int] = (0, 1),
    workers_per_gpu: int = 2,
    max_clips_per_volume: int | None = None,
    save_assets: bool = True,
    resume: bool = True,
    cpu_threads_per_worker: int = 4,
) -> dict[str, Any]:
    """Run multiple AVSpeech conformed volumes across `gpu_ids` with strict per-GPU worker pinning."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    gpus = [int(g) for g in gpu_ids] or [0]
    w_per_gpu = max(1, int(workers_per_gpu))
    n_slots = len(gpus) * w_per_gpu

    slot_tasks: list[list[dict[str, Any]]] = [[] for _ in range(n_slots)]
    for idx, vol in enumerate(volumes):
        suffix = f"_n{max_clips_per_volume}" if max_clips_per_volume else ""
        slot_tasks[idx % n_slots].append(
            {
                "corpus_type": "avspeech_conformed",
                "corpus_name": "avspeech",
                "source_path": None,
                "volume_label": vol,
                "shard_label": f"avspeech_{vol}{suffix}",
                "max_clips": max_clips_per_volume,
                "out_dir": str(out_p),
                "save_assets": save_assets,
                "resume": resume,
            }
        )

    batches = [
        {
            "config_path": config_path,
            "gpu_id": gpus[s_i % len(gpus)],
            "cpu_threads": int(cpu_threads_per_worker),
            "tasks": tasks,
        }
        for s_i, tasks in enumerate(slot_tasks)
        if tasks
    ]

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    ctx = mp.get_context("spawn")
    if batches:
        with ProcessPoolExecutor(max_workers=len(batches), mp_context=ctx) as ex:
            futs = [ex.submit(_worker_run_gpu_batch, b) for b in batches]
            for fut in as_completed(futs):
                r_list, f_list = fut.result()
                results.extend(r_list)
                failures.extend(f_list)

    tot_ok = sum(int(r.get("processed_ok", 0)) for r in results)
    tot_gold = sum(int(r.get("tier_counts", {}).get("TIER_GOLD", 0)) for r in results)
    tot_silver = sum(int(r.get("tier_counts", {}).get("TIER_SILVER", 0)) for r in results)
    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "volumes_requested": len(volumes),
        "shards_completed": len(results),
        "shards_failed": len(failures),
        "gpu_ids": gpus,
        "workers_per_gpu": w_per_gpu,
        "total_processed_ok": tot_ok,
        "total_tier_gold": tot_gold,
        "total_tier_silver": tot_silver,
        "overall_retention_rate": round((tot_gold + tot_silver) / max(1, tot_ok), 4),
        "elapsed_sec": elapsed,
        "effective_clips_per_hour": round(tot_ok / max(elapsed / 3600.0, 1e-6), 1),
        "failures": failures,
    }
    fleet_done = out_p / "fleet_summary.json"
    fleet_done.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def resolve_volume_list(config_path: str | None, *, split: str | None = None, explicit: Sequence[str] = ()) -> list[str]:
    if explicit:
        return list(explicit)
    from avtse_curator.config import load_config
    from avtse_curator.io.tos_conformed import ConformedColdSnapshot

    cfg = load_config(config_path)
    snap = ConformedColdSnapshot(cfg.get("paths.tos_conformed_root"))
    return snap.list_volumes(split=split)
