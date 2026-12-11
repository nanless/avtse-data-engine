#!/usr/bin/env python3
"""Verify that the model weights claimed in docs/reference/model_asset_manifest.md exist.

Checks exact file sizes for the assets downloaded on 2026-12-11 and prints a JSON
report. Run after a model migration or before publishing a release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path("/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights")
ONNX_ROOT = Path("/root/group-shared/voiceprint/annotation_v2_20261125/models_v80/nemotron-3-diarization-onnx/onnx")

# (name, relative path, expected bytes or None, optional sha256)
ASSETS: list[tuple[str, Path, int | None, str | None]] = [
    ("WeMM-Video-9B shard 1", ROOT / "WeMM-Video-9B" / "model-00001-of-00005.safetensors", 4323854152, None),
    ("WeMM-Video-9B shard 2", ROOT / "WeMM-Video-9B" / "model-00002-of-00005.safetensors", 4349682880, None),
    ("WeMM-Video-9B shard 3", ROOT / "WeMM-Video-9B" / "model-00003-of-00005.safetensors", 4299807576, None),
    ("WeMM-Video-9B shard 4", ROOT / "WeMM-Video-9B" / "model-00004-of-00005.safetensors", 4299052536, None),
    ("WeMM-Video-9B shard 5", ROOT / "WeMM-Video-9B" / "model-00005-of-00005.safetensors", 3704976920, None),
    ("SAM-Audio large", ROOT / "sam-audio-large" / "checkpoint.pt", 14861356211, None),
    ("SAM-Audio judge", ROOT / "sam-audio-judge" / "model.safetensors", 6135257784, None),
    ("FireRedVAD VAD", ROOT / "FireRedVAD" / "VAD" / "model.pth.tar", 2368049, None),
    ("FireRedVAD Stream-VAD", ROOT / "FireRedVAD" / "Stream-VAD" / "model.pth.tar", 2283513, None),
    ("FireRedVAD AED", ROOT / "FireRedVAD" / "AED" / "model.pth.tar", 2370097, None),
    (
        "BiSeNet 79999_iter",
        ROOT / "face-parse-bisent" / "79999_iter.pth",
        53289463,
        "468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567",
    ),
    ("BiSeNet resnet18", ROOT / "face-parse-bisent" / "resnet18-5c106cde.pth", 46827520, None),
    ("BiSeNet ONNX", ROOT / "face-parse-bisent" / "bisenet_face_parsing.onnx", None, None),
    (
        "StableSyncNet",
        ROOT / "stable_syncnet" / "stable_syncnet.pt",
        1605328746,
        "77678d13861a02d6e83d0b169962175b6266be773f1f6f85fda2b0182e225118",
    ),
    ("StableSyncNet ONNX", ROOT / "stable_syncnet" / "stable_syncnet16.onnx", None, None),
    ("Nemotron-3 Diarization ONNX", ONNX_ROOT / "model.onnx", None, None),
    ("Nemotron-3 Diarization ONNX data", ONNX_ROOT / "model.onnx_data", None, None),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    rows: list[dict[str, Any]] = []
    ok = True
    for name, path, expected, expected_sha in ASSETS:
        row: dict[str, Any] = {"name": name, "path": str(path), "exists": path.is_file()}
        if path.is_file():
            size = path.stat().st_size
            row["bytes"] = size
            row["size_ok"] = expected is None or size == expected
            if expected is not None and size != expected:
                row["error"] = f"size {size} != expected {expected}"
        else:
            row["size_ok"] = False
            row["error"] = "missing"
        if row.get("exists") and expected_sha is not None:
            actual = sha256_file(path)
            row["sha256"] = actual
            row["sha256_ok"] = actual == expected_sha
            if not row["sha256_ok"]:
                row["error"] = "sha256 mismatch"
        elif expected_sha is not None:
            row["sha256_ok"] = False
        if not row.get("size_ok") or row.get("sha256_ok") is False:
            ok = False
        rows.append(row)

    report = {"ok": ok, "assets": rows}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out_json:
        Path(args.out_json).write_text(text + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
