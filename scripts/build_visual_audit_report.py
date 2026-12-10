#!/usr/bin/env python3
"""CLI wrapper generating interactive offline HTML visual & audio inspection reports (`avtse-inspect-html`)."""
from __future__ import annotations

import argparse

from avtse_curator.config import load_config
from avtse_curator.viz.html_inspector import build_curation_inspection_html, build_mixing_inspection_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate interactive offline HTML data inspection & A/B listening report")
    ap.add_argument("--mode", choices=["curation", "mixing"], required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--parquet", default=None, help="Curated parquet file (required for --mode curation)")
    ap.add_argument("--assets-dir", default=None, help="Curated assets directory containing .npz / .target.wav")
    ap.add_argument("--out-html", required=True, help="Output .html file path")
    ap.add_argument("--samples", type=int, default=12, help="Number of samples (curation) or episodes (mixing)")
    ap.add_argument("--episode-sec", type=float, default=18.0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.mode == "curation":
        if not args.parquet:
            raise SystemExit("--parquet is required for --mode curation")
        out_p = build_curation_inspection_html(
            parquet_path=args.parquet,
            assets_dir=args.assets_dir,
            out_html=args.out_html,
            max_samples=args.samples,
        )
    else:
        out_p = build_mixing_inspection_html(
            assets_dir=args.assets_dir,
            mix_cfg=cfg.get("dynamic_mixing", {}),
            out_html=args.out_html,
            num_episodes=args.samples,
            episode_sec=args.episode_sec,
            seed=args.seed,
        )
    print(f"Generated interactive HTML inspection report -> {out_p}")


if __name__ == "__main__":
    main()
