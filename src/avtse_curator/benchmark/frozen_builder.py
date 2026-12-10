"""Track A: Deterministic Bit-Reproducible Frozen Long-Form AV-TSE Benchmark Builder.

Generates a frozen, disk-persisted, SHA-256-verified 6-bucket stress benchmark decoupled from
online training mixing:
  - `A1_standard_4state`      : Balanced SS/SQ/QS/QQ conversational long-form episodes
  - `A2_zero_target_silence`  : 0% target speech (100% TA) anti-leakage / zero-FA stress test
  - `A3_post_lock_occlusion`  : Stratified 0.6-2s / 2-5s / 5-10s+ post-lock occlusion horizons
  - `A4_strong_natural_reverb`: High RT60 (0.40-0.85s) & natural wet-room preservation benchmark
  - `A5_hard_neg_lip_motion`  : High-ratio QS with non-vocal / desynced lip motion at low SIR
  - `A6_wild_compound_stress` : 2-3 interferers + BGM + video compression/blur/darkness + A/V jitter
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from avtse_curator.dataset.longform_mixer import CleanSpeechClipItem, LongFormAVTSEDataset
from avtse_curator.dataset.visual_degradation import apply_compound_video_degradation
from avtse_curator.pipeline.curator_worker import get_engine_git_commit_info

BENCHMARK_BUCKETS: dict[str, dict[str, Any]] = {
    "A1_standard_4state": {
        "description": "Clean baseline 4-state (SS/SQ/QS/QQ) long-form conversation with natural reverb preservation",
        "default_count": 150,
        "duration_s": 24.0,
        "mix_cfg": {
            "allowed_scenes": ["quiet_study", "home_living", "open_office", "nearfield_dry"],
            "target_ratio_ss": 0.42,
            "target_ratio_sq": 0.23,
            "target_ratio_qs": 0.23,
            "target_ratio_qq": 0.12,
            "full_ta_episode_prob": 0.0,
            "interferer_count_probs": [0.0, 0.70, 0.25, 0.05],
            "sir_db_range": [-3.0, 8.0],
            "snr_db_range": [8.0, 20.0],
            "qs_hard_lip_motion_prob": 0.0,
            "av_jitter_prob": 0.0,
            "piecewise_freeze_prob": 0.0,
            "post_lock_occlusion_prob": 0.0,
            "require_unoccluded_target": True,
            "rir": {"enabled": True, "reverb_target_policy": "preserve_full", "rt60_range_s": [0.18, 0.48], "allow_dry": True},
        },
        "video_degrade": False,
    },
    "A2_zero_target_silence": {
        "description": "0% target speaking (100% Target-Absent) stress test for strict silence suppression",
        "default_count": 80,
        "duration_s": 18.0,
        "mix_cfg": {
            "allowed_scenes": ["home_living", "open_office", "cafe_bistro", "street_transit"],
            "target_ratio_ss": 0.0,
            "target_ratio_sq": 0.0,
            "target_ratio_qs": 0.75,
            "target_ratio_qq": 0.25,
            "full_ta_episode_prob": 1.0,
            "interferer_count_probs": [0.0, 0.65, 0.30, 0.05],
            "sir_db_range": [-8.0, 4.0],
            "snr_db_range": [0.0, 15.0],
            "qs_hard_lip_motion_prob": 0.0,
            "av_jitter_prob": 0.0,
            "piecewise_freeze_prob": 0.0,
            "post_lock_occlusion_prob": 0.0,
            "rir": {"enabled": True, "reverb_target_policy": "preserve_full", "rt60_range_s": [0.18, 0.55], "allow_dry": True},
        },
        "video_degrade": False,
    },
    "A3_post_lock_occlusion": {
        "description": "Stratified post-lock occlusion horizons (0.6-2s, 2-5s, >5s) overlapping active target speech",
        "default_count": 150,
        "duration_s": 28.0,
        "mix_cfg": {
            "target_ratio_ss": 0.45,
            "target_ratio_sq": 0.25,
            "target_ratio_qs": 0.20,
            "target_ratio_qq": 0.10,
            "full_ta_episode_prob": 0.0,
            "interferer_count_probs": [0.0, 0.70, 0.25, 0.05],
            "sir_db_range": [-5.0, 6.0],
            "snr_db_range": [2.0, 18.0],
            "qs_hard_lip_motion_prob": 0.0,
            "av_jitter_prob": 0.0,
            "piecewise_freeze_prob": 0.0,
            "post_lock_occlusion_prob": 1.0,
            "stratify_occlusion_horizons": True,
            "rir": {"enabled": True, "reverb_target_policy": "preserve_full", "rt60_range_s": [0.18, 0.48], "allow_dry": True},
        },
        "video_degrade": False,
    },
    "A4_strong_natural_reverb": {
        "description": "Guaranteed strong natural room reverb (RT60 0.45-0.85s, allow_dry=False) verifying wet-speech fidelity",
        "default_count": 80,
        "duration_s": 22.0,
        "mix_cfg": {
            "allowed_scenes": ["reverb_hall", "cafe_bistro"],
            "target_ratio_ss": 0.45,
            "target_ratio_sq": 0.25,
            "target_ratio_qs": 0.20,
            "target_ratio_qq": 0.10,
            "full_ta_episode_prob": 0.0,
            "interferer_count_probs": [0.0, 0.75, 0.25, 0.0],
            "sir_db_range": [-4.0, 5.0],
            "snr_db_range": [2.0, 18.0],
            "qs_hard_lip_motion_prob": 0.0,
            "av_jitter_prob": 0.0,
            "piecewise_freeze_prob": 0.0,
            "post_lock_occlusion_prob": 0.0,
            "require_unoccluded_target": True,
            "rir": {
                "enabled": True,
                "reverb_target_policy": "preserve_full",
                "rt60_range_s": [0.45, 0.85],
                "allow_dry": False,
                "natural_reverb_c50_guard_db": 6.0,
                "reverb_tail_collar_sec": 0.48,
            },
        },
        "video_degrade": False,
    },
    "A5_hard_neg_lip_motion": {
        "description": "High-ratio QS with desynced non-vocal lip motion strictly on QS frames (0 frames in QQ!)",
        "default_count": 80,
        "duration_s": 22.0,
        "mix_cfg": {
            "target_ratio_ss": 0.30,
            "target_ratio_sq": 0.15,
            "target_ratio_qs": 0.45,
            "target_ratio_qq": 0.10,
            "full_ta_episode_prob": 0.0,
            "interferer_count_probs": [0.0, 0.70, 0.25, 0.05],
            "sir_db_range": [-10.0, 0.0],
            "snr_db_range": [0.0, 15.0],
            "qs_hard_lip_motion_prob": 0.90,
            "av_jitter_prob": 0.0,
            "piecewise_freeze_prob": 0.0,
            "post_lock_occlusion_prob": 0.0,
            "require_unoccluded_target": True,
            "rir": {"enabled": True, "reverb_target_policy": "preserve_full", "rt60_range_s": [0.18, 0.48], "allow_dry": True},
        },
        "video_degrade": False,
    },
    "A6_wild_compound_stress": {
        "description": "Compound wild stress: 2-3 interferers + real noise/BGM + H.264/blur/low-light + occlusion + A/V jitter",
        "default_count": 60,
        "duration_s": 24.0,
        "mix_cfg": {
            "allowed_scenes": ["cafe_bistro", "street_transit", "open_office"],
            "allow_vocal_bgm": True,
            "target_ratio_ss": 0.45,
            "target_ratio_sq": 0.15,
            "target_ratio_qs": 0.30,
            "target_ratio_qq": 0.10,
            "full_ta_episode_prob": 0.0,
            "interferer_count_probs": [0.0, 0.0, 0.65, 0.35],
            "sir_db_range": [-8.0, 4.0],
            "snr_db_range": [0.0, 10.0],
            "bgm_prob": 0.75,
            "burst_prob": 0.55,
            "qs_hard_lip_motion_prob": 0.0,
            "av_jitter_prob": 0.75,
            "av_jitter_max_frames": 2,
            "piecewise_freeze_prob": 0.15,
            "post_lock_occlusion_prob": 0.85,
            "rir": {"enabled": True, "reverb_target_policy": "preserve_full", "rt60_range_s": [0.25, 0.70], "allow_dry": False},
        },
        "video_degrade": True,
    },
}


def _sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def build_frozen_longform_benchmark(
    clean_pool: Sequence[CleanSpeechClipItem],
    *,
    out_dir: str | Path,
    silent_face_by_speaker: Mapping[str, Sequence[np.ndarray]] | None = None,
    silent_hard_motion_by_speaker: Mapping[str, Sequence[np.ndarray]] | None = None,
    rir_bank: Any | None = None,
    noise_bank: Any | None = None,
    occluder_bank: Any | None = None,
    bucket_counts: Mapping[str, int] | None = None,
    duration_override_s: float | None = None,
    seed: int = 202601,
    benchmark_name: str = "avtse_bench_v1",
) -> dict[str, Any]:
    """Deterministically materialize Track A frozen long-form benchmark shards to disk."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    ep_root = out_p / "episodes"
    ep_root.mkdir(parents=True, exist_ok=True)

    counts = (
        {k: int(v) for k, v in bucket_counts.items() if int(v) > 0}
        if bucket_counts is not None
        else {k: int(v["default_count"]) for k, v in BENCHMARK_BUCKETS.items()}
    )

    manifest_rows: list[dict[str, Any]] = []
    bucket_summary: dict[str, int] = {}

    for bucket, n_eps in counts.items():
        if bucket not in BENCHMARK_BUCKETS:
            raise ValueError(f"Unknown benchmark bucket: {bucket!r}; valid: {sorted(BENCHMARK_BUCKETS)}")
        spec = BENCHMARK_BUCKETS[bucket]
        dur_s = float(duration_override_s) if duration_override_s is not None else float(spec["duration_s"])
        bucket_salt = int(hashlib.sha256(bucket.encode("utf-8")).hexdigest()[:8], 16) % 100000
        b_seed = int(seed) + bucket_salt
        ds = LongFormAVTSEDataset(
            clean_pool,
            silent_face_by_speaker=silent_face_by_speaker,
            silent_hard_motion_by_speaker=silent_hard_motion_by_speaker,
            rir_bank=rir_bank,
            noise_bank=noise_bank,
            occluder_bank=occluder_bank,
            mix_cfg=spec["mix_cfg"],
            epoch_length=n_eps,
            fixed_duration_s=dur_s,
            seed=b_seed,
            mode="eval_deterministic",
        )
        b_dir = ep_root / bucket
        b_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_eps):
            ep_id = f"{bucket}__{i:04d}"
            ep_dir = b_dir / ep_id
            ep_dir.mkdir(parents=True, exist_ok=True)
            ep = ds[i]

            mix = ep["mixture_audio"].numpy().astype(np.float32)
            tar = ep["target_audio"].numpy().astype(np.float32)
            vid_u8 = (ep["target_video"].permute(0, 2, 3, 1).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            if spec.get("video_degrade"):
                deg_rng = np.random.default_rng(b_seed + i * 313)
                vid_u8 = apply_compound_video_degradation(vid_u8, deg_rng)

            mix_p = ep_dir / "mixture.wav"
            tar_p = ep_dir / "target_gt.wav"
            vis_p = ep_dir / "target_visual.npz"
            lbl_p = ep_dir / "labels_25hz.npz"
            meta_p = ep_dir / "episode_meta.json"

            # PCM_24 gives -144 dB noise floor AND deterministic headers (libsndfile FLOAT adds a wall-clock PEAK timestamp!)
            sf.write(str(mix_p), mix, 16000, subtype="PCM_24")
            sf.write(str(tar_p), tar, 16000, subtype="PCM_24")
            np.savez_compressed(str(vis_p), face_rgb=vid_u8)
            np.savez_compressed(
                str(lbl_p),
                target_pvad=ep["target_pvad"].numpy().astype(np.float32),
                regime_25hz=ep["regime_25hz"].numpy().astype(np.int64),
                reverb_tail_collar_25hz=ep["reverb_tail_collar_25hz"].numpy().astype(bool),
                hard_neg_lip_motion_25hz=ep["hard_neg_lip_motion_25hz"].numpy().astype(bool),
                occlusion_type_25hz=ep["occlusion_type_25hz"].numpy().astype(np.int64),
                occlusion_source_25hz=ep["occlusion_source_25hz"].numpy().astype(np.int64),
                occlusion_severity_25hz=ep["occlusion_severity_25hz"].numpy().astype(np.float32),
                occlusion_elapsed_sec_25hz=ep["occlusion_elapsed_sec_25hz"].numpy().astype(np.float32),
            )

            reg = ep["regime_25hz"].numpy()
            occ_el = ep["occlusion_elapsed_sec_25hz"].numpy()
            occ_t = ep["occlusion_type_25hz"].numpy()
            pvad_np = ep["target_pvad"].numpy()
            hn_np = ep["hard_neg_lip_motion_25hz"].numpy()
            ep_meta = {
                "episode_id": ep_id,
                "bucket": bucket,
                "num_frames_25hz": int(len(vid_u8)),
                "duration_s": round(len(vid_u8) / 25.0, 3),
                "target_used_synthetic_rir": bool(ep["target_used_synthetic_rir"].item()),
                "est_rt60_s": round(float(ep["est_rt60_s"].item()), 3) if "est_rt60_s" in ep else 0.0,
                "has_bgm": bool(ep["has_bgm"].item()) if "has_bgm" in ep else False,
                "n_interferers": int(ep["n_interferers"].item()) if "n_interferers" in ep else 0,
                "reverb_target_policy": str(spec["mix_cfg"].get("rir", {}).get("reverb_target_policy", "preserve_full")),
                "regime_ratios": {
                    "QQ": round(float(np.mean(reg == 0)), 4),
                    "SQ": round(float(np.mean(reg == 1)), 4),
                    "SS": round(float(np.mean(reg == 2)), 4),
                    "QS": round(float(np.mean(reg == 3)), 4),
                },
                "hard_neg_frames": int(np.sum(hn_np)),
                "target_unique_clips_used": int(ep["target_unique_clips_used"].item()) if "target_unique_clips_used" in ep else 0,
                "target_repeated_clips": int(ep["target_repeated_clips"].item()) if "target_repeated_clips" in ep else 0,
                "interf_repeated_clips": int(ep["interf_repeated_clips"].item()) if "interf_repeated_clips" in ep else 0,
                "scene_id": str(ep.get("scene_id", "custom")),
                "ambient_category": str(ep.get("ambient_category", "synthetic")),
                "occ_total_frames": int(np.sum(occ_t > 0)),
                "occ_active_speech_frames": int(np.sum((occ_t > 0) & (pvad_np > 0.5))),
                "max_occlusion_sec": round(float(occ_el.max()), 3) if occ_el.size > 0 else 0.0,
                "video_degraded": bool(spec.get("video_degrade", False)),
                "seed": b_seed,
                "index": i,
            }
            meta_p.write_text(json.dumps(ep_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            manifest_rows.append(
                {
                    "episode_id": ep_id,
                    "bucket": bucket,
                    "rel_dir": str(ep_dir.relative_to(out_p)),
                    "mixture_sha256": _sha256_bytes(mix_p),
                    "target_gt_sha256": _sha256_bytes(tar_p),
                    "duration_s": ep_meta["duration_s"],
                    "regime_ratios": ep_meta["regime_ratios"],
                    "max_occlusion_sec": ep_meta["max_occlusion_sec"],
                    "target_used_synthetic_rir": ep_meta["target_used_synthetic_rir"],
                }
            )
        bucket_summary[bucket] = n_eps

    manifest_p = out_p / "manifest.jsonl"
    manifest_p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows) + ("\n" if manifest_rows else ""),
        encoding="utf-8",
    )
    sha, dirty = get_engine_git_commit_info()
    card = {
        "benchmark_name": benchmark_name,
        "track": "Track_A_Frozen_LongForm",
        "engine_commit_hash": sha,
        "engine_git_dirty": dirty,
        "seed": int(seed),
        "total_episodes": len(manifest_rows),
        "total_hours": round(sum(r["duration_s"] for r in manifest_rows) / 3600.0, 3),
        "bucket_counts": bucket_summary,
        "manifest_sha256": _sha256_bytes(manifest_p),
        "source_speakers": len({c.speaker_group_id for c in clean_pool}),
    }
    card_p = out_p / "benchmark_card.json"
    card_p.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return card
