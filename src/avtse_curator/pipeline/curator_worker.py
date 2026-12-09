"""Multi-Corpus GPU Curation Engine (`AVSpeech`, `VoxCeleb2`, `LRS3`, `CANDOR`, `RoomReader`, `JSONL`).

Executes the unified 25Hz Tri-Modal Joint Arbitration FSM + 5-Stage Clean Target Admission Funnel
across ANY dataset implementing `BaseCorpusAdapter`, committing Zstd-compressed Parquet manifests +
optional curated asset packs (`112x112` RGB face video + dry vocal WAV + authentic State-B silent
face negative spans) + SHA-256 `.done.json` receipts.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from avtse_curator.audio.onnx_models import (
    BrouhahaAcousticsONNX,
    DNSMOSP835Scorer,
    Nemotron3Diarizer25Hz,
    ReDimNet2PlusSV,
)
from avtse_curator.config import CuratorConfig
from avtse_curator.io.corpus_adapters import (
    AVSpeechConformedAdapter,
    BaseCorpusAdapter,
    DirectoryVideoCorpusAdapter,
    JSONLManifestCorpusAdapter,
)
from avtse_curator.io.tos_conformed import DecodedAVClip
from avtse_curator.pipeline.quality_gates import evaluate_five_stage_clean_gates
from avtse_curator.pipeline.state_machine import (
    STATE_A_CLEAN,
    STATE_A_OVERLAP,
    STATE_B_HARD_MOTION,
    STATE_B_HARD_STILL,
    STATE_B_STATIC,
    compute_two_pass_voiceprint_trajectory,
    run_trimodal_25hz_fsm,
)
from avtse_curator.visual.asd_sync import score_multicontext_asd_and_sync
from avtse_curator.visual.cropper import extract_stabilized_visual_track
from avtse_curator.visual.face_tracker import MultiFaceDetector, track_target_and_competitors


class MultiCorpusAVTSECurator:
    """Dataset-agnostic GPU curation engine holding ONNX sessions & visual trackers."""

    def __init__(self, cfg: CuratorConfig, *, device_id: int = 0) -> None:
        self.cfg = cfg
        self.device_id = int(device_id)

        self.face_detector = MultiFaceDetector(
            cfg.model_path("insightface_root"),
            device_id=self.device_id,
            allow_fallback=True,
        )
        self.diarizer = Nemotron3Diarizer25Hz(
            cfg.model_path("nemotron3_diar_onnx"), device_id=self.device_id
        )
        self.sv_model = ReDimNet2PlusSV(
            cfg.model_path("redimnet2_plus_onnx"), device_id=self.device_id
        )
        self.brouhaha = BrouhahaAcousticsONNX(
            cfg.model_path("brouhaha_onnx"), device_id=self.device_id
        )
        self.dnsmos = DNSMOSP835Scorer(
            cfg.model_path("dnsmos_primary_onnx"),
            cfg.model_path("dnsmos_p808_onnx"),
            device_id=self.device_id,
        )

    def process_decoded_clip(
        self,
        clip: DecodedAVClip,
        *,
        corpus_name: str = "avspeech",
        group_id: str | None = None,
        anchor_xy_norm: tuple[float, float] | None = None,
        save_assets_dir: Path | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        T = clip.num_frames

        # 1. Anchor-locked multi-face tracking + Viterbi anti-swap trajectory decoding
        tracked = track_target_and_competitors(
            clip.frames_rgb,
            self.face_detector,
            anchor_xy_norm=anchor_xy_norm,
            anchor_max_norm_dist=float(self.cfg.get("visual.anchor_max_norm_dist", 0.28)),
            viterbi_switch_penalty=float(self.cfg.get("visual.viterbi_switch_penalty", 0.35)),
            duplicate_box_cos_thresh=float(self.cfg.get("visual.duplicate_box_cos_thresh", 0.92)),
        )

        # 2. Zero-phase Savitzky-Golay upper-face stabilization -> 112x112 full-face RGB + MAR
        vis_track = extract_stabilized_visual_track(
            clip.frames_rgb,
            tracked,
            crop_size=int(self.cfg.get("visual.crop_size", 112)),
            mouth_roi_size=int(self.cfg.get("visual.mouth_roi_size", 88)),
            savgol_window_frames=int(self.cfg.get("visual.savgol_window_frames", 9)),
            savgol_polyorder=int(self.cfg.get("visual.savgol_polyorder", 2)),
        )

        # 3. Multi-context ASD + 21-lag A/V synchronizability scoring
        asd_sync = score_multicontext_asd_and_sync(
            clip.frames_rgb, clip.audio_16k, tracked, vis_track
        )

        # 4. 10ms 8-speaker Nemotron-3 ONNX diarizer pooled to 25Hz (40ms) VAD & overlap
        p_vad_25hz, p_ovl_25hz = self.diarizer.predict_25hz_vad_and_overlap(clip.audio_16k, T)

        # 5. Two-pass platinum voiceprint self-enrollment + 25Hz sliding trajectory
        fsm_cfg = self.cfg.get("arbitration_fsm", {})
        s_sv_25hz, target_vp, plat_ok, min_clean_sv = compute_two_pass_voiceprint_trajectory(
            clip.audio_16k,
            self.sv_model,
            m_vis=vis_track.target_present,
            p_vad=p_vad_25hz,
            p_ovl=p_ovl_25hz,
            p_asd=asd_sync.p_asd_target,
            p_asd_other=asd_sync.p_asd_max_other,
            p_sync=asd_sync.p_sync,
            fsm_cfg=fsm_cfg,
        )

        # 6. 25Hz Tri-Modal Joint Arbitration FSM (with Voiceprint Veto & +-120ms Guard Collar)
        fsm_res = run_trimodal_25hz_fsm(
            m_vis=vis_track.target_present,
            p_vad=p_vad_25hz,
            p_ovl=p_ovl_25hz,
            p_asd=asd_sync.p_asd_target,
            p_sync=asd_sync.p_sync,
            s_sv=s_sv_25hz,
            lip_motion_energy=vis_track.lip_motion_energy,
            fsm_cfg=fsm_cfg,
            platinum_enrolled=plat_ok,
            min_clean_sliding_sv=min_clean_sv,
            target_voiceprint=target_vp,
        )

        # 7. 5-Stage Acoustic Quality & Single-Speaker Dry Vocal Admission Funnel
        br_snr, br_c50, br_ok = self.brouhaha.score_clip(clip.audio_16k)
        dns_scores = self.dnsmos.score_clip(clip.audio_16k)
        ovl_ratio = float(np.mean(p_ovl_25hz >= 0.25))

        speech_mask = (fsm_res.frame_states == STATE_A_CLEAN) | (fsm_res.frame_states == STATE_A_OVERLAP)
        min_face_r = float(self.cfg.get("visual.min_valid_face_ratio", 0.85))

        decision, curated_audio = evaluate_five_stage_clean_gates(
            clip.audio_16k,
            speech_mask_25hz=speech_mask,
            overlap_ratio=ovl_ratio,
            min_sliding_sv_cos=min_clean_sv,
            brouhaha_snr_db=br_snr if br_ok else None,
            brouhaha_c50_db=br_c50 if br_ok else None,
            dnsmos=dns_scores,
            gates_cfg=self.cfg.get("quality_gates", {}),
            sv_embedder=self.sv_model,
        )

        clean_a_frames = int(np.sum(fsm_res.frame_states == STATE_A_CLEAN))
        if decision.tier in ("TIER_GOLD", "TIER_SILVER"):
            if tracked.valid_face_ratio < min_face_r:
                decision.tier = "REJECTED"
                decision.reject_reasons.append(f"face_ratio<{min_face_r}({tracked.valid_face_ratio:.3f})")
            elif clean_a_frames < 30:
                decision.tier = "REJECTED"
                decision.reject_reasons.append(f"state_a_clean_frames<30({clean_a_frames})")

        neg_b_frames = int(
            np.sum(
                np.isin(
                    fsm_res.frame_states,
                    [STATE_B_STATIC, STATE_B_HARD_STILL, STATE_B_HARD_MOTION],
                )
            )
        )
        has_hard_motion_neg = bool(np.sum(fsm_res.frame_states == STATE_B_HARD_MOTION) >= 5)
        has_usable_neg_span = bool(neg_b_frames >= 10)

        asset_rel_path: str | None = None
        if save_assets_dir is not None and (decision.tier in ("TIER_GOLD", "TIER_SILVER") or has_usable_neg_span):
            safe_name = f"{corpus_name}__{clip.clip_key.replace('/', '__')}"
            save_assets_dir.mkdir(parents=True, exist_ok=True)
            npz_p = save_assets_dir / f"{safe_name}.npz"
            wav_p = save_assets_dir / f"{safe_name}.target.wav"
            sf.write(str(wav_p), curated_audio, 16000, subtype="PCM_16")
            np.savez_compressed(
                str(npz_p),
                face_rgb=vis_track.face_rgb,
                frame_states=fsm_res.frame_states,
                target_present=vis_track.target_present,
                mar_curve=vis_track.mar_curve,
                voiceprint=target_vp,
            )
            asset_rel_path = str(npz_p.name)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "corpus": corpus_name,
            "clip_key": clip.clip_key,
            "group_id": group_id or clip.youtube_id,
            "start_sec": clip.start_sec,
            "end_sec": clip.end_sec,
            "duration_s": round(clip.duration_s, 3),
            "num_frames_25hz": T,
            "anchor_found": anchor_xy_norm is not None,
            "anchor_norm_dist": tracked.anchor_norm_dist,
            "face_detector_backend": self.face_detector.backend,
            "valid_face_ratio": round(tracked.valid_face_ratio, 4),
            "max_competitor_faces": max((len(c) for c in tracked.competitor_detections), default=0),
            "platinum_enrolled": plat_ok,
            "clean_tier": decision.tier,
            "used_phase_mask_purifier": decision.used_phase_mask_purifier,
            "reject_reasons_json": json.dumps(decision.reject_reasons, ensure_ascii=False),
            "has_usable_negative_span": has_usable_neg_span,
            "has_hard_lip_motion_negative": has_hard_motion_neg,
            "state_a_clean_sec": round(clean_a_frames / 25.0, 3),
            "state_b_negative_sec": round(neg_b_frames / 25.0, 3),
            "state_ratios_json": json.dumps(fsm_res.state_ratios, ensure_ascii=False),
            "spans_json": json.dumps([s.to_dict() for s in fsm_res.spans], ensure_ascii=False),
            "eff_bandwidth_hz": decision.eff_bandwidth_hz,
            "clipping_ratio": decision.clipping_ratio,
            "bgm_enr_db": decision.bgm_enr_db,
            "overlap_ratio": decision.overlap_ratio,
            "min_sliding_sv_cos": decision.min_sliding_sv_cos,
            "purified_raw_sv_cos": decision.purified_raw_sv_cos,
            "brouhaha_snr_db": decision.brouhaha_snr_db,
            "brouhaha_c50_db": decision.brouhaha_c50_db,
            "dnsmos_sig": decision.dnsmos_sig,
            "dnsmos_bak": decision.dnsmos_bak,
            "dnsmos_ovrl": decision.dnsmos_ovrl,
            "dnsmos_p808": decision.dnsmos_p808,
            "mp4_sha256": clip.mp4_sha256,
            "wav_sha256": clip.wav_sha256,
            "asset_pack": asset_rel_path,
            "elapsed_ms": elapsed_ms,
        }


# Backward-compatible alias
AVSpeechCuratorEngine = MultiCorpusAVTSECurator


def run_adapter_curation(
    cfg: CuratorConfig,
    adapter: BaseCorpusAdapter,
    *,
    shard_label: str,
    max_clips: int | None = None,
    out_dir: str | Path,
    device_id: int = 0,
    save_curated_assets: bool = False,
) -> dict[str, Any]:
    """Run full GPU curation over ANY `BaseCorpusAdapter` and emit Zstd Parquet + `.done.json`."""
    t_start = time.perf_counter()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    items = adapter.list_items(max_items=max_clips)
    engine = MultiCorpusAVTSECurator(cfg, device_id=device_id)
    assets_dir = (out_p / "assets" / shard_label) if save_curated_assets else None

    rows: list[dict[str, Any]] = []
    tier_counts: Counter[str] = Counter()
    errors: list[dict[str, str]] = []

    with adapter.open_session() as sess:
        for spec in items:
            try:
                decoded = sess.decode_item(spec)
                rec = engine.process_decoded_clip(
                    decoded,
                    corpus_name=spec.corpus_name,
                    group_id=spec.group_id,
                    anchor_xy_norm=spec.anchor_xy_norm,
                    save_assets_dir=assets_dir,
                )
                rows.append(rec)
                tier_counts[rec["clean_tier"]] += 1
            except Exception as exc:
                errors.append({"item_key": spec.item_key, "error": repr(exc)})

    parquet_path = out_p / f"{shard_label}.curated.parquet"
    if rows:
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, str(parquet_path), compression="zstd")
        pq_sha256 = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    else:
        pq_sha256 = ""

    n_ok = len(rows)
    neg_count = sum(1 for r in rows if r["has_usable_negative_span"])
    hard_neg_count = sum(1 for r in rows if r["has_hard_lip_motion_negative"])
    grp_counts = Counter(r["group_id"] for r in rows)
    multi_clip_groups = sum(1 for _, c in grp_counts.items() if c >= 2)

    summary = {
        "pipeline_version": cfg.get("pipeline.version", "1.0.0"),
        "corpus": adapter.corpus_name,
        "shard_label": shard_label,
        "attempted_clips": len(items),
        "processed_ok": n_ok,
        "error_count": len(errors),
        "tier_counts": dict(tier_counts),
        "tier_gold_rate": round(tier_counts["TIER_GOLD"] / max(1, n_ok), 4),
        "tier_silver_rate": round(tier_counts["TIER_SILVER"] / max(1, n_ok), 4),
        "usable_negative_span_clips": neg_count,
        "hard_lip_motion_negative_clips": hard_neg_count,
        "same_session_multiclip_groups": multi_clip_groups,
        "parquet_path": str(parquet_path) if rows else None,
        "parquet_sha256": pq_sha256,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "errors_sample": errors[:10],
    }
    done_path = out_p / f"{shard_label}.done.json"
    done_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def run_volume_curation(
    cfg: CuratorConfig,
    *,
    volume_label: str,
    max_clips: int | None = None,
    out_dir: str | Path,
    device_id: int = 0,
    save_curated_assets: bool = False,
) -> dict[str, Any]:
    """Convenience runner for AVSpeech `conformed` cold-storage tar volumes."""
    adapter = AVSpeechConformedAdapter(
        cfg.get("paths.tos_conformed_root"),
        cfg.get("paths.avspeech_annotations_dir"),
        volume_label=volume_label,
        shm_dir=cfg.get("paths.shm_staging_dir", "/dev/shm/avtse_engine_work"),
        min_shm_free_mb=int(cfg.get("paths.min_shm_free_mb", 2048)),
    )
    return run_adapter_curation(
        cfg,
        adapter,
        shard_label=f"avspeech_{volume_label}",
        max_clips=max_clips,
        out_dir=out_dir,
        device_id=device_id,
        save_curated_assets=save_curated_assets,
    )


def build_corpus_adapter(
    cfg: CuratorConfig,
    *,
    corpus_type: str,
    corpus_name: str,
    source_path: str | None = None,
    volume_label: str = "test-00-07",
) -> BaseCorpusAdapter:
    """Factory creating the right `BaseCorpusAdapter` for AVSpeech, VoxCeleb2, LRS3, CANDOR, or JSONL."""
    shm_d = cfg.get("paths.shm_staging_dir", "/dev/shm/avtse_engine_work")
    if corpus_type == "avspeech_conformed":
        return AVSpeechConformedAdapter(
            source_path or cfg.get("paths.tos_conformed_root"),
            cfg.get("paths.avspeech_annotations_dir"),
            volume_label=volume_label,
            shm_dir=shm_d,
            min_shm_free_mb=int(cfg.get("paths.min_shm_free_mb", 2048)),
        )
    if corpus_type == "directory_tree":
        if not source_path:
            raise ValueError("--source-path is required for --corpus-type directory_tree")
        return DirectoryVideoCorpusAdapter(source_path, corpus_name=corpus_name, shm_dir=shm_d)
    if corpus_type == "jsonl_manifest":
        if not source_path:
            raise ValueError("--source-path is required for --corpus-type jsonl_manifest")
        return JSONLManifestCorpusAdapter(source_path, corpus_name=corpus_name, shm_dir=shm_d)
    raise ValueError(f"Unsupported corpus_type: {corpus_type!r}")
