#!/usr/bin/env python3
"""Controlled known-good / known-bad probe + real A800 cold-storage retention audit (v2.2.0).

Fixes two historical script hazards:
  1. Never hardcodes bad clip `items[0]` as the positive probe base — automatically selects the
     first genuinely admitted clean clip so all positive & negative probes test real transitions.
  2. Never unconditionally deletes output directories unless `--clean` is explicitly passed, and
     persists the audit JSON directly into `outputs/audits/` (with optional `--out-json`).
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from avtse_curator.config import load_config
from avtse_curator.dataset.rir_acoustics import convolve_rir_same_length, sample_shared_room_rirs
from avtse_curator.io.tos_conformed import DecodedAVClip
from avtse_curator.pipeline.curator_worker import (
    MultiCorpusAVTSECurator,
    build_corpus_adapter,
    run_adapter_curation,
)


def _run_known_good_bad_probes(config_path: str, device_id: int = 0) -> dict[str, Any]:
    cfg = load_config(config_path)
    ad = build_corpus_adapter(cfg, corpus_type="avspeech_conformed", corpus_name="avspeech", volume_label="train-00-01")
    items = ad.list_items(max_items=30)
    eng = MultiCorpusAVTSECurator(cfg, device_id=device_id)

    base_it = None
    base_dec: DecodedAVClip | None = None
    base_rec: dict[str, Any] | None = None
    alt_dec: DecodedAVClip | None = None

    with ad.open_session() as sess:
        for it in items:
            dec = sess.decode_item(it)
            rec = eng.process_decoded_clip(dec, group_id=it.group_id, anchor_xy_norm=it.anchor_xy_norm)
            if base_dec is None and rec["clean_tier"] in ("TIER_GOLD", "TIER_SILVER"):
                base_it, base_dec, base_rec = it, dec, rec
            elif base_dec is not None and it.group_id != base_it.group_id and alt_dec is None:
                if float(np.sqrt(np.mean(dec.audio_16k.astype(np.float64) ** 2))) > 0.01:
                    alt_dec = dec
                    break

    if base_dec is None or base_it is None or base_rec is None:
        return {"error": "No clean admitted base clip found in first 30 train-00-01 items"}

    def _clone(fr: np.ndarray, au: np.ndarray, tag: str) -> DecodedAVClip:
        return DecodedAVClip(
            f"{base_dec.clip_key}__{tag}",
            base_dec.youtube_id,
            base_dec.start_sec,
            base_dec.end_sec,
            fr,
            au,
            16000,
            25.0,
            "probe",
            "probe",
        )

    def _slim(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "tier": r["clean_tier"],
            "failed_stage": r["failed_stage"],
            "reasons": json.loads(r["reject_reasons_json"]),
            "clean_span_sec": r["clean_span_sec"],
            "occluded_speech_sec": r["occluded_speech_sec"],
            "num_clip_cuts": r["num_clip_cuts"],
            "global_av_lag_frames": r["global_av_lag_frames"],
            "overlap_ratio": r["overlap_ratio"],
            "min_sliding_sv_cos": r["min_sliding_sv_cos"],
            "brouhaha_c50_db": r["brouhaha_c50_db"],
            "dnsmos_bak": r["dnsmos_bak"],
            "elapsed_ms": r["elapsed_ms"],
        }

    out: dict[str, Any] = {"base_clip_key": base_it.item_key, "good_raw_clean": _slim(base_rec)}

    # Good 2: Same clip convolved with RT60=0.60s natural room reverb -> MUST STILL BE ADMITTED!
    rb = sample_shared_room_rirs(np.random.default_rng(7), n_interferers=0, rt60_range_s=(0.58, 0.62))
    rev_au = convolve_rir_same_length(base_dec.audio_16k, rb.target_rir_full_unit)
    out["good_rt60_0p60s_reverb"] = _slim(
        eng.process_decoded_clip(
            _clone(base_dec.frames_rgb.copy(), rev_au, "reverb"),
            group_id=base_it.group_id,
            anchor_xy_norm=base_it.anchor_xy_norm,
        )
    )

    # Bad 1: +360ms (9 frames) A/V desync
    des_au = np.concatenate([np.zeros(9 * 640, dtype=np.float32), base_dec.audio_16k[: -9 * 640]])
    out["bad_av_desync_360ms"] = _slim(
        eng.process_decoded_clip(
            _clone(base_dec.frames_rgb.copy(), des_au, "desync"),
            group_id=base_it.group_id,
            anchor_xy_norm=base_it.anchor_xy_norm,
        )
    )

    # Bad 2: Static-lip voiceover
    st_fr = np.repeat(base_dec.frames_rgb[10:11], len(base_dec.frames_rgb), axis=0)
    out["bad_static_lip_voiceover"] = _slim(
        eng.process_decoded_clip(
            _clone(st_fr, base_dec.audio_16k.copy(), "static"),
            group_id=base_it.group_id,
            anchor_xy_norm=base_it.anchor_xy_norm,
        )
    )

    # Bad 3: Fractured jump cuts every ~1.1s
    cut_fr = base_dec.frames_rgb.copy()
    for st in range(28, len(cut_fr), 28):
        cut_fr[st : min(len(cut_fr), st + 14)] = cut_fr[st : min(len(cut_fr), st + 14), :, ::-1, :]
    out["bad_fractured_jump_cuts"] = _slim(
        eng.process_decoded_clip(
            _clone(cut_fr, base_dec.audio_16k.copy(), "cuts"),
            group_id=base_it.group_id,
            anchor_xy_norm=base_it.anchor_xy_norm,
        )
    )

    # Bad 4: Pure silence
    out["bad_pure_silence"] = _slim(
        eng.process_decoded_clip(
            _clone(base_dec.frames_rgb.copy(), np.zeros_like(base_dec.audio_16k), "silence"),
            group_id=base_it.group_id,
            anchor_xy_norm=base_it.anchor_xy_norm,
        )
    )

    # Bad 5: True 0 dB RMS-matched 2-speaker crosstalk from a distinct real speaker
    if alt_dec is not None:
        m_len = len(base_dec.audio_16k)
        alt_a = np.tile(alt_dec.audio_16k, (m_len + len(alt_dec.audio_16k) - 1) // len(alt_dec.audio_16k))[:m_len]
        r_base = float(np.sqrt(np.mean(base_dec.audio_16k.astype(np.float64) ** 2))) + 1e-8
        r_alt = float(np.sqrt(np.mean(alt_a.astype(np.float64) ** 2))) + 1e-8
        mix_au = np.clip(0.5 * base_dec.audio_16k + 0.5 * (alt_a * (r_base / r_alt)), -0.98, 0.98).astype(np.float32)
        out["bad_2speaker_0db_crosstalk"] = _slim(
            eng.process_decoded_clip(
                _clone(base_dec.frames_rgb.copy(), mix_au, "xtalk"),
                group_id=base_it.group_id,
                anchor_xy_norm=base_it.anchor_xy_norm,
            )
        )
    return out


def _curate_split_worker(
    config_path: str, volume_label: str, max_clips: int, out_dir: str, device_id: int
) -> dict[str, Any]:
    cfg = load_config(config_path)
    ad = build_corpus_adapter(cfg, corpus_type="avspeech_conformed", corpus_name="avspeech", volume_label=volume_label)
    summ = run_adapter_curation(
        cfg,
        ad,
        shard_label=f"avspeech_{volume_label}_n{max_clips}",
        max_clips=max_clips,
        out_dir=out_dir,
        device_id=device_id,
        save_curated_assets=True,
        skip_if_done=False,
    )
    tbl = pq.read_table(summ["parquet_path"]).to_pylist()
    st_cnt = Counter(r["failed_stage"] or "ADMITTED" for r in tbl)
    rsn_cnt: Counter[str] = Counter()
    for r in tbl:
        for t in json.loads(r["reject_reasons_json"]):
            rsn_cnt[t] += 1
    admitted = [r for r in tbl if r["clean_tier"] in ("TIER_GOLD", "TIER_SILVER")]
    c50s = [float(r["brouhaha_c50_db"]) for r in admitted if r["brouhaha_c50_db"] is not None]
    baks = [float(r["dnsmos_bak"]) for r in admitted if r["dnsmos_bak"] is not None]
    occ_types = Counter()
    for r in admitted:
        for ev in json.loads(r["occlusion_events_json"]):
            occ_types[ev["occlusion_type"]] += 1
    return {
        "summary": summ,
        "retention_rate": round(len(admitted) / max(1, len(tbl)), 4),
        "stage_funnel": dict(st_cnt),
        "reject_reason_counts": dict(rsn_cnt.most_common()),
        "admitted_natural_reverb_stats": {
            "count": len(admitted),
            "c50_lt_18db": sum(1 for x in c50s if x < 18.0),
            "c50_lt_12db": sum(1 for x in c50s if x < 12.0),
            "c50_quantiles_min_p25_p50": [round(float(x), 2) for x in np.percentile(c50s, [0, 25, 50])] if c50s else [],
            "dnsmos_bak_lt_3p80_preserved": sum(1 for x in baks if x < 3.80),
            "real_occlusion_events_in_admitted": dict(occ_types),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run v2.2.0 controlled good/bad probes + dual-GPU cold-storage audit")
    ap.add_argument("--config", default="configs/dev_a800_2gpus.yaml")
    ap.add_argument("--max-train", type=int, default=40)
    ap.add_argument("--max-test", type=int, default=20)
    ap.add_argument("--out-dir", default="outputs/v2p2_audit_run")
    ap.add_argument("--out-json", default="outputs/audits/v2p2_retention_audit_report.json")
    ap.add_argument("--clean", action="store_true", help="Explicitly clean --out-dir before running")
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    probes = _run_known_good_bad_probes(args.config, device_id=0)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
        f_tr = ex.submit(_curate_split_worker, args.config, "train-00-01", args.max_train, str(out_root / "train"), 0)
        f_te = ex.submit(_curate_split_worker, args.config, "test-00-07", args.max_test, str(out_root / "test"), 1)
        tr_res, te_res = f_tr.result(), f_te.result()

    report = {
        "pipeline_version": load_config(args.config).get("pipeline.version"),
        "elapsed_total_sec": round(time.perf_counter() - t0, 2),
        "known_good_bad_probes": probes,
        "train_audit": tr_res,
        "test_audit": te_res,
    }
    rep_p = Path(args.out_json)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
