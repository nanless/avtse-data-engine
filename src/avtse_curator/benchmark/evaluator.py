"""Unified Frozen Benchmark Evaluator producing bucketed & overall JSON/Markdown scorecards."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from avtse_curator.losses.metrics import evaluate_longform_avtse_episode


def _agg_metric(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    return round(float(np.mean(clean)), 3) if clean else None


def evaluate_benchmark_directory(
    benchmark_dir: str | Path,
    *,
    predictions_dir: str | Path | None = None,
    infer_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a model (via `predictions_dir/<episode_id>.wav` or live `infer_fn(mix, face_rgb)`) on Track A.

    If both `predictions_dir` and `infer_fn` are `None`, evaluates the raw `mixture.wav` passthrough
    as an explicit lower-bound baseline (proving exact 0.0 dB SI-SDRi & baseline FER).
    """
    bdir = Path(benchmark_dir)
    manifest_p = bdir / "manifest.jsonl"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Benchmark manifest not found: {manifest_p}")
    pred_root = Path(predictions_dir) if predictions_dir else None

    per_ep: list[dict[str, Any]] = []
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for line in manifest_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        ep_id = str(row["episode_id"])
        bucket = str(row["bucket"])
        ep_dir = bdir / row["rel_dir"]

        mix, _ = sf.read(str(ep_dir / "mixture.wav"), dtype="float32")
        tar, _ = sf.read(str(ep_dir / "target_gt.wav"), dtype="float32")
        with np.load(str(ep_dir / "labels_25hz.npz")) as lbl:
            pvad = lbl["target_pvad"]
            reg = lbl["regime_25hz"]
            collar = lbl["reverb_tail_collar_25hz"]
            hard_neg = lbl["hard_neg_lip_motion_25hz"] if "hard_neg_lip_motion_25hz" in lbl else None
            occ_t = lbl["occlusion_type_25hz"]
            occ_el = lbl["occlusion_elapsed_sec_25hz"]

        if pred_root is not None:
            pred_wav_p = pred_root / f"{ep_id}.wav"
            if not pred_wav_p.is_file():
                pred_wav_p = pred_root / bucket / f"{ep_id}.wav"
            est_raw, sr_pred = sf.read(str(pred_wav_p), dtype="float32", always_2d=True)
            if int(sr_pred) != 16000:
                raise ValueError(f"Expected 16kHz prediction WAV for {ep_id}, got {sr_pred}Hz")
            est = est_raw.mean(axis=1, dtype=np.float32)
        elif infer_fn is not None:
            with np.load(str(ep_dir / "target_visual.npz")) as vis:
                face_rgb = vis["face_rgb"]
            est = np.asarray(infer_fn(mix, face_rgb), dtype=np.float32).reshape(-1)
        else:
            est = mix.copy()
        if len(est) < len(tar):
            est = np.pad(est, (0, len(tar) - len(est)), mode="constant")
        else:
            est = est[: len(tar)]

        m = evaluate_longform_avtse_episode(
            est,
            tar,
            mix,
            pvad,
            regime_25hz=reg,
            reverb_tail_collar_25hz=collar,
            hard_neg_lip_motion_25hz=hard_neg,
            occlusion_type_25hz=occ_t,
            occlusion_elapsed_sec_25hz=occ_el,
        )
        rec = {"episode_id": ep_id, "bucket": bucket, **m}
        per_ep.append(rec)
        by_bucket[bucket].append(m)

    metric_keys = [
        "active_si_sdr_db",
        "active_si_sdri_db",
        "active_sdr_db",
        "sq_si_sdri_db",
        "ss_si_sdri_db",
        "silent_output_power_dbfs",
        "silent_esr_db",
        "quiet_csr",
        "fer",
        "qs_esr_db",
        "qs_fer",
        "hard_neg_qs_esr_db",
        "hard_neg_qs_fer",
        "closed_qs_fer",
        "qq_output_power_dbfs",
        "vis_active_si_sdri_db",
        "occ_all_si_sdri_db",
        "occ_0_2s_si_sdri_db",
        "occ_2_5s_si_sdri_db",
        "occ_5s_plus_si_sdri_db",
    ]
    overall = {k: _agg_metric([r.get(k) for r in per_ep]) for k in metric_keys}
    overall_valid_counts = {
        k: sum(1 for r in per_ep if r.get(k) is not None and np.isfinite(float(r[k]))) for k in metric_keys
    }
    bucket_scores = {
        b: {
            "num_episodes": len(rows),
            **{k: _agg_metric([r.get(k) for r in rows]) for k in metric_keys},
            "valid_counts": {
                k: sum(1 for r in rows if r.get(k) is not None and np.isfinite(float(r[k]))) for k in metric_keys
            },
        }
        for b, rows in sorted(by_bucket.items())
    }
    report = {
        "benchmark_dir": str(bdir),
        "total_episodes": len(per_ep),
        "overall": overall,
        "overall_valid_counts": overall_valid_counts,
        "by_bucket": bucket_scores,
        "episodes": per_ep,
    }
    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
