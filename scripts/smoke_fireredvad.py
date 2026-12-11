#!/usr/bin/env python3
"""Smoke test for the optional FireRedVAD AED backend."""
from __future__ import annotations

import argparse
import json

import soundfile as sf

from avtse_curator.audio.event_models import FireRedVADAEDWrapper

DEFAULT_MODEL = "/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/FireRedVAD"
DEFAULT_WAV = "/root/code/github_repos/avtse-data-engine/outputs/demo_production_v2p3/demo_benchmark/episodes/A1_standard_4state/A1_standard_4state__0000/mixture.wav"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=DEFAULT_MODEL)
    ap.add_argument("--wav", default=DEFAULT_WAV)
    args = ap.parse_args()
    wav, sr = sf.read(args.wav, dtype="float32")
    if sr != 16000:
        raise SystemExit(f"expected 16k audio, got {sr}")
    wrapper = FireRedVADAEDWrapper(args.model_dir)
    profile = wrapper.score_clip(wav)
    print(json.dumps(profile.__dict__, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
