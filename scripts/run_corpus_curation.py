#!/usr/bin/env python3
"""CLI wrapper: Production multi-GPU shard worker across AVSpeech, VoxCeleb2, LRS3, CANDOR, or JSONL."""
from avtse_curator.cli import main_curate_shard

if __name__ == "__main__":
    main_curate_shard()
