"""End-to-end empirical validation of avtse-data-engine v2 on known good/bad clips & 300 real AVSpeech clips."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow.parquet as pq
import scipy.signal as sig

from avtse_curator.config import load_config
from avtse_curator.pipeline.curator_worker import MultiCorpusAVTSECurator, build_corpus_adapter, run_adapter_curation


def _run_known_good_bad_probes(device_id: int = 0) -> dict:
    cfg = load_config()
    adp = build_corpus_adapter(cfg, corpus_type="avspeech_conformed", corpus_name="avspeech", volume_label="train-00-01")
    items = adp.list_items(max_items=6)
    cur = MultiCorpusAVTSECurator(cfg, device_id=device_id)
    base_it = items[0]
    with adp.open_session() as sess:
        dec0 = sess.decode_item(base_it)
        other_dec = sess.decode_item(items[2])
    probes = {}

    # 1. Known GOOD: Raw Sample 0 (--Hll5rhd0c)
    r_good0 = cur.process_decoded_clip(dec0, anchor_xy_norm=base_it.anchor_xy_norm)
    probes["good_raw_sample0"] = {k: r_good0[k] for k in ("clip_key", "clean_tier", "clean_span_sec", "active_speech_sec", "min_sliding_sv_cos", "bgm_enr_db", "brouhaha_c50_db", "dnsmos_bak", "dnsmos_ovrl", "global_av_lag_frames", "reject_reasons_json")}

    # 2. Known GOOD with heavy natural room reverberation (RT60=0.60s convolved onto real Sample 0!)
    rng = np.random.default_rng(2026)
    ir_t = np.arange(int(0.60 * 16000), dtype=np.float64) / 16000.0
    rir = np.exp(-6.91 * ir_t / 0.60) * rng.standard_normal(len(ir_t)) * 0.055
    rir[0] = 1.0
    rev_wav = sig.fftconvolve(dec0.audio_16k, rir, mode="full")[: len(dec0.audio_16k)].astype(np.float32)
    rev_wav *= float(np.sqrt(np.mean(dec0.audio_16k**2)) / max(np.sqrt(np.mean(rev_wav**2)), 1e-6))
    r_rev = cur.process_decoded_clip(replace(dec0, audio_16k=rev_wav), anchor_xy_norm=base_it.anchor_xy_norm)
    probes["good_rt60_0p60s_reverb"] = {k: r_rev[k] for k in ("clean_tier", "clean_span_sec", "brouhaha_c50_db", "dnsmos_bak", "dnsmos_ovrl", "reject_reasons_json")}

    # 3. Known GOOD Post-Lock Speaker Turn-Away (first 2.4s visible -> remaining frames speaker turned out of view while still speaking!)
    fr_occ = dec0.frames_rgb.copy()
    fr_occ[60:] = 0
    r_occ = cur.process_decoded_clip(replace(dec0, frames_rgb=fr_occ), anchor_xy_norm=base_it.anchor_xy_norm)
    probes["good_post_lock_turn_away"] = {k: r_occ[k] for k in ("clean_tier", "clean_span_sec", "occluded_speech_sec", "occlusion_events_json", "reject_reasons_json")}

    # 4. Known BAD probes: A/V desync (+9 frames = +360ms), Static-lip voiceover, Mid-clip multi-cut fracture, Pure silence, 2-speaker 0dB crosstalk
    sh_wav = np.roll(dec0.audio_16k, 9 * 640)
    sh_wav[: 9 * 640] = 0.0
    r_des = cur.process_decoded_clip(replace(dec0, audio_16k=sh_wav), anchor_xy_norm=base_it.anchor_xy_norm)
    probes["bad_av_desync_360ms"] = {k: r_des[k] for k in ("clean_tier", "global_av_lag_frames", "failed_stage", "reject_reasons_json")}

    fr_stat = np.repeat(dec0.frames_rgb[10:11], dec0.num_frames, axis=0)
    r_vo = cur.process_decoded_clip(replace(dec0, frames_rgb=fr_stat), anchor_xy_norm=base_it.anchor_xy_norm)
    probes["bad_static_lip_voiceover"] = {k: r_vo[k] for k in ("clean_tier", "failed_stage", "reject_reasons_json")}

    fr_cut = dec0.frames_rgb.copy()
    for c0 in range(25, dec0.num_frames - 25, 28):
        fr_cut[c0 : c0 + 14] = fr_cut[c0 : c0 + 14, :, ::-1, :]  # Horizontal jump-cut every 1.1s (<1.2s per shot)
    r_cut = cur.process_decoded_clip(replace(dec0, frames_rgb=fr_cut), anchor_xy_norm=base_it.anchor_xy_norm)
    probes["bad_fractured_jump_cuts"] = {k: r_cut[k] for k in ("clean_tier", "num_clip_cuts", "failed_stage", "reject_reasons_json")}

    r_sil = cur.process_decoded_clip(replace(dec0, audio_16k=np.zeros_like(dec0.audio_16k)), anchor_xy_norm=base_it.anchor_xy_norm)
    probes["bad_pure_silence"] = {k: r_sil[k] for k in ("clean_tier", "failed_stage", "reject_reasons_json")}

    n_mix = min(len(dec0.audio_16k), len(other_dec.audio_16k))
    xt_wav = dec0.audio_16k.copy()
    xt_wav[:n_mix] += other_dec.audio_16k[:n_mix]
    r_xt = cur.process_decoded_clip(replace(dec0, audio_16k=xt_wav), anchor_xy_norm=base_it.anchor_xy_norm)
    probes["bad_2speaker_0db_crosstalk"] = {k: r_xt[k] for k in ("clean_tier", "overlap_ratio", "min_sliding_sv_cos", "failed_stage", "reject_reasons_json")}
    return probes


def _curate_split_worker(args: tuple[str, str, int, int, str]) -> dict:
    split, vol_label, max_clips, dev_id, out_root = args
    cfg = load_config()
    adp = build_corpus_adapter(cfg, corpus_type="avspeech_conformed", corpus_name="avspeech", volume_label=vol_label)
    label = f"avspeech_{vol_label}_n{max_clips}"
    out_dir = Path(out_root) / split
    run_adapter_curation(cfg, adp, shard_label=label, max_clips=max_clips, out_dir=out_dir, device_id=dev_id, save_curated_assets=True, skip_if_done=False)
    tbl = pq.read_table(out_dir / f"{label}.curated.parquet").to_pylist()
    tiers = Counter(r["clean_tier"] for r in tbl)
    stages = Counter(r["failed_stage"] or "ADMITTED" for r in tbl)
    reasons = Counter()
    occ_types = Counter()
    admitted_c50, admitted_bak = [], []
    for r in tbl:
        for tag in json.loads(r["reject_reasons_json"]):
            reasons[tag] += 1
        if r["clean_tier"] in ("TIER_GOLD", "TIER_SILVER"):
            if r["brouhaha_c50_db"] is not None:
                admitted_c50.append(float(r["brouhaha_c50_db"]))
            admitted_bak.append(float(r["dnsmos_bak"]))
            for ev in json.loads(r.get("occlusion_events_json") or "[]"):
                occ_types[ev["occlusion_type"]] += 1
    n_tot = len(tbl)
    n_adm = tiers["TIER_GOLD"] + tiers["TIER_SILVER"]
    return {
        "label": label,
        "attempted": n_tot,
        "tier_gold": tiers["TIER_GOLD"],
        "tier_silver": tiers["TIER_SILVER"],
        "admitted_clean": n_adm,
        "admitted_retention_pct": round(100.0 * n_adm / max(1, n_tot), 2),
        "rejected": tiers["REJECTED"],
        "negative_state_b_clips": sum(1 for r in tbl if r["has_usable_negative_span"]),
        "stage_funnel": dict(stages),
        "reject_reason_counts": dict(reasons.most_common()),
        "admitted_low_c50_lt18_count": sum(1 for x in admitted_c50 if x < 18.0),
        "admitted_low_c50_lt12_count": sum(1 for x in admitted_c50 if x < 12.0),
        "admitted_low_bak_lt3p8_count": sum(1 for x in admitted_bak if x < 3.80),
        "admitted_c50_min_p25_med": [round(float(np.min(admitted_c50)), 2), round(float(np.percentile(admitted_c50, 25)), 2), round(float(np.median(admitted_c50)), 2)] if admitted_c50 else [],
        "real_mined_occlusion_events_in_admitted": dict(occ_types),
    }


def main() -> None:
    import multiprocessing as mp
    out_root = "/root/group-shared/voiceprint/data/multimodal/multimodal/audio-visual/derived/avtse_curated_v2_audit"
    if Path(out_root).exists():
        shutil.rmtree(out_root)
    probes = _run_known_good_bad_probes(device_id=0)
    ctx = mp.get_context("spawn")
    tasks = [
        ("train", "train-00-01", 200, 0, out_root),
        ("test", "test-00-07", 100, 1, out_root),
    ]
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
        shard_reports = list(ex.map(_curate_split_worker, tasks))
    report = {"known_good_bad_probes": probes, "real_shard_audits": shard_reports}
    out_json = Path("/root/group-shared/voiceprint/exp/avtse_data_engine/audits/v2_retention_audit_report.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
