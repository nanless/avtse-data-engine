#!/usr/bin/env python3
"""Multi-GPU fleet runner wrapper for `avtse-curate-fleet`."""
from __future__ import annotations

import argparse
import json

from avtse_curator.pipeline.fleet_runner import resolve_volume_list, run_fleet_avspeech_volumes


def main() -> None:
    ap = argparse.ArgumentParser(description="Run multi-GPU spawn-isolated AVSpeech volume curation fleet")
    ap.add_argument("--config", default=None, help="YAML config override (e.g. configs/dev_a800_2gpus.yaml)")
    ap.add_argument("--split", default=None, choices=["train", "test"], help="Filter conformed split")
    ap.add_argument("--volumes", nargs="*", default=[], help="Explicit volume labels (e.g. train-00-01 test-00-07)")
    ap.add_argument("--max-volumes", type=int, default=None, help="Cap number of volumes to process")
    ap.add_argument("--max-clips-per-volume", type=int, default=None)
    ap.add_argument("--gpu-ids", default="0,1", help="Comma-separated GPU IDs, e.g. 0,1")
    ap.add_argument("--workers-per-gpu", type=int, default=2)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--save-assets", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    vols = resolve_volume_list(args.config, split=args.split, explicit=args.volumes)
    if args.max_volumes is not None:
        vols = vols[: args.max_volumes]
    gpus = [int(x.strip()) for x in args.gpu_ids.split(",") if x.strip()]
    summary = run_fleet_avspeech_volumes(
        config_path=args.config,
        volumes=vols,
        out_dir=args.out_dir,
        gpu_ids=gpus,
        workers_per_gpu=args.workers_per_gpu,
        max_clips_per_volume=args.max_clips_per_volume,
        save_assets=args.save_assets,
        resume=args.resume,
        cpu_threads_per_worker=args.cpu_threads,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
