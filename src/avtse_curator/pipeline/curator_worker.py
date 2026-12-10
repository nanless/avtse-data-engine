"""Multi-Corpus GPU Curation Engine (`AVSpeech`, `VoxCeleb2`, `LRS3`, `CANDOR`, `RoomReader`, `JSONL`).

Executes the unified 25Hz Tri-Modal Joint Arbitration FSM + 5-Stage Clean Target Admission Funnel,
isolating pure contiguous `STATE_A_CLEAN` spans for target voice assets while segregating `State B`
negative face pools into dedicated `.neg.npz` files (preventing rejected noisy audio from ever
contaminating `CleanSpeechClipItem` training pools).
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import subprocess
from pathlib import Path
import time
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
    LongFormDialogCorpusAdapter,
)
from avtse_curator.io.tos_conformed import DecodedAVClip
from avtse_curator.pipeline.quality_gates import compute_visual_span_gate_metrics, evaluate_five_stage_clean_gates
from avtse_curator.pipeline.state_machine import (
    STATE_A_CLEAN,
    STATE_B_HARD_MOTION,
    STATE_B_HARD_STILL,
    STATE_B_STATIC,
    STATE_C_OCCLUDED,
    compute_two_pass_voiceprint_trajectory,
    extract_best_cutfree_clean_segment,
    run_trimodal_25hz_fsm,
)
from avtse_curator.visual.asd_sync import score_multicontext_asd_and_sync
from avtse_curator.visual.cropper import extract_stabilized_visual_track, occlusion_arrays_to_events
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
        spf = 640
        resolved_gid = group_id or clip.youtube_id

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
        s_sv_25hz, target_vp, plat_ok, prelim_min_sv = compute_two_pass_voiceprint_trajectory(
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
            min_clean_sliding_sv=prelim_min_sv,
            target_voiceprint=target_vp,
        )

        # 7. Cut-free multi-phrase + post-lock STATE_C_OCCLUDED boundary extraction & True-Defect Gates
        seg = extract_best_cutfree_clean_segment(
            fsm_res.frame_states,
            m_vis=vis_track.target_present,
            p_vad=p_vad_25hz,
            p_ovl=p_ovl_25hz,
            s_sv=s_sv_25hz,
            cut_before_frame=tracked.cut_before_frame,
            fallback_min_sv=fsm_res.min_clean_sliding_sv,
        )
        clean_f0, clean_f1 = seg.start_frame, seg.end_frame
        best_span_frames = seg.span_frames
        total_clean_a_frames = int(np.sum(np.isin(fsm_res.frame_states, [STATE_A_CLEAN, STATE_C_OCCLUDED])))
        if seg.is_valid and best_span_frames >= 30:
            eval_audio = clip.audio_16k[clean_f0 * spf : clean_f1 * spf]
            eval_mask = np.isin(fsm_res.frame_states[clean_f0:clean_f1], [STATE_A_CLEAN, STATE_C_OCCLUDED])
            act_v = p_vad_25hz[clean_f0:clean_f1] >= 0.45
            ovl_ratio = float(np.sum(act_v & (p_ovl_25hz[clean_f0:clean_f1] >= 0.38)) / max(1, int(np.sum(act_v))))
            ef0, ef1 = clean_f0, clean_f1
        else:
            eval_audio = clip.audio_16k
            eval_mask = np.isin(fsm_res.frame_states, [STATE_A_CLEAN, STATE_C_OCCLUDED])
            act_v = p_vad_25hz >= 0.45
            ovl_ratio = float(np.sum(act_v & (p_ovl_25hz >= 0.38)) / max(1, int(np.sum(act_v))))
            ef0, ef1 = 0, T

        br_snr, br_c50, br_ok = self.brouhaha.score_clip(eval_audio)
        dns_scores = self.dnsmos.score_clip(eval_audio)
        v_metrics = compute_visual_span_gate_metrics(
            tracked=tracked, asd_sync=asd_sync, p_ovl_25hz=p_ovl_25hz,
            start_frame=ef0, end_frame=ef1, anchor_provided=(anchor_xy_norm is not None), seg_result=seg,
        )
        decision, curated_span_audio = evaluate_five_stage_clean_gates(
            eval_audio, speech_mask_25hz=eval_mask, overlap_ratio=ovl_ratio,
            min_sliding_sv_cos=seg.min_clean_sliding_sv,
            brouhaha_snr_db=br_snr if br_ok else None, brouhaha_c50_db=br_c50 if br_ok else None,
            dnsmos=dns_scores, gates_cfg=self.cfg.get("quality_gates", {}),
            sv_embedder=self.sv_model, visual_metrics=v_metrics,
            raw_vad_mask_25hz=act_v,
        )
        neg_mask = np.isin(
            fsm_res.frame_states,
            [STATE_B_STATIC, STATE_B_HARD_STILL, STATE_B_HARD_MOTION],
        )
        neg_b_frames = int(np.sum(neg_mask))
        has_hard_motion_neg = bool(np.sum(fsm_res.frame_states == STATE_B_HARD_MOTION) >= 5)
        has_usable_neg_span = bool(neg_b_frames >= 10)

        asset_rel_path: str | None = None
        if save_assets_dir is not None:
            safe_name = f"{corpus_name}__{clip.clip_key.replace('/', '__')}"
            if decision.tier in ("TIER_GOLD", "TIER_SILVER"):
                # Save ONLY the 100% pure STATE_A_CLEAN span into .npz + .target.wav!
                save_assets_dir.mkdir(parents=True, exist_ok=True)
                npz_p = save_assets_dir / f"{safe_name}.npz"
                wav_p = save_assets_dir / f"{safe_name}.target.wav"
                sf.write(str(wav_p), curated_span_audio, 16000, subtype="PCM_16")
                np.savez_compressed(
                    str(npz_p),
                    is_clean_target=np.array(True),
                    group_id=np.array(resolved_gid),
                    face_rgb=vis_track.face_rgb[clean_f0:clean_f1],
                    silent_face_rgb=vis_track.face_rgb[neg_mask] if has_usable_neg_span else np.zeros((0, 112, 112, 3), dtype=np.uint8),
                    frame_states=fsm_res.frame_states[clean_f0:clean_f1],
                    full_frame_states=fsm_res.frame_states,
                    target_present=vis_track.target_present[clean_f0:clean_f1],
                    mar_curve=vis_track.mar_curve[clean_f0:clean_f1],
                    occlusion_type_25hz=vis_track.occlusion_type_25hz[clean_f0:clean_f1],
                    occlusion_severity_25hz=vis_track.occlusion_severity_25hz[clean_f0:clean_f1],
                    brouhaha_c50_db=np.array(np.nan if decision.brouhaha_c50_db is None else decision.brouhaha_c50_db, dtype=np.float32),
                    brouhaha_snr_db=np.array(np.nan if decision.brouhaha_snr_db is None else decision.brouhaha_snr_db, dtype=np.float32),
                    clean_tier=np.array(decision.tier),
                    voiceprint=target_vp,
                )
                asset_rel_path = str(npz_p.name)
            elif has_usable_neg_span:
                # Save negative-only State-B face clip WITHOUT .target.wav so rejected audio never leaks!
                save_assets_dir.mkdir(parents=True, exist_ok=True)
                neg_p = save_assets_dir / f"{safe_name}.neg.npz"
                np.savez_compressed(
                    str(neg_p),
                    is_clean_target=np.array(False),
                    group_id=np.array(resolved_gid),
                    silent_face_rgb=vis_track.face_rgb[neg_mask],
                    frame_states=fsm_res.frame_states[neg_mask],
                    voiceprint=target_vp,
                )
                asset_rel_path = str(neg_p.name)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "corpus": corpus_name,
            "clip_key": clip.clip_key,
            "group_id": resolved_gid,
            "start_sec": clip.start_sec,
            "end_sec": clip.end_sec,
            "duration_s": round(clip.duration_s, 3),
            "num_frames_25hz": T,
            "clean_span_start_frame": int(clean_f0),
            "clean_span_end_frame": int(clean_f1),
            "clean_span_sec": round(best_span_frames / 25.0, 3),
            "active_speech_sec": decision.active_speech_sec,
            "occluded_speech_sec": round(seg.occluded_speech_frames / 25.0, 3),
            "num_merged_phrases": seg.num_merged_phrases,
            "num_clip_cuts": seg.num_clip_cuts,
            "global_av_lag_frames": decision.global_av_lag_frames,
            "failed_stage": decision.failed_stage,
            "occlusion_events_json": json.dumps([e.to_dict() for e in occlusion_arrays_to_events(vis_track.occlusion_type_25hz[clean_f0:clean_f1], vis_track.occlusion_severity_25hz[clean_f0:clean_f1])], ensure_ascii=False),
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
            "state_a_clean_sec": round(total_clean_a_frames / 25.0, 3),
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


AVSpeechCuratorEngine = MultiCorpusAVTSECurator


def get_engine_git_commit_info(repo_root: Path | None = None) -> tuple[str, bool]:
    """Return `(engine_commit_hash, engine_git_dirty)` for `avtse-data-engine` reproducibility."""
    root = repo_root or Path(__file__).resolve().parents[3]
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            capture_output=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                text=True,
                capture_output=True,
                check=True,
                timeout=5,
            ).stdout.strip()
        )
        return (sha if sha else "unknown", dirty)
    except (subprocess.SubprocessError, OSError):
        return ("unknown", False)


def run_adapter_curation(
    cfg: CuratorConfig,
    adapter: BaseCorpusAdapter,
    *,
    shard_label: str,
    max_clips: int | None = None,
    out_dir: str | Path,
    device_id: int = 0,
    save_curated_assets: bool = False,
    skip_if_done: bool = False,
) -> dict[str, Any]:
    """Run full GPU curation over ANY `BaseCorpusAdapter` with atomic Parquet commit & resume support."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    done_path = out_p / f"{shard_label}.done.json"
    parquet_path = out_p / f"{shard_label}.curated.parquet"

    cur_version = str(cfg.get("pipeline.version", "2.1.0"))
    if skip_if_done and done_path.is_file() and parquet_path.is_file():
        prev = json.loads(done_path.read_text(encoding="utf-8"))
        if (
            prev.get("pipeline_version") == cur_version
            and prev.get("parquet_sha256") == hashlib.sha256(parquet_path.read_bytes()).hexdigest()
        ):
            return prev

    t_start = time.perf_counter()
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

    if rows:
        tmp_pq = out_p / f".{shard_label}.curated.parquet.tmp"
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, str(tmp_pq), compression="zstd")
        tmp_pq.replace(parquet_path)
        pq_sha256 = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    else:
        pq_sha256 = ""

    n_ok = len(rows)
    neg_count = sum(1 for r in rows if r["has_usable_negative_span"])
    hard_neg_count = sum(1 for r in rows if r["has_hard_lip_motion_negative"])
    grp_counts = Counter(r["group_id"] for r in rows)
    multi_clip_groups = sum(1 for _, c in grp_counts.items() if c >= 2)

    engine_sha, engine_dirty = get_engine_git_commit_info()
    summary = {
        "pipeline_version": cur_version,
        "engine_commit_hash": engine_sha,
        "engine_git_dirty": engine_dirty,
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
    tmp_done = out_p / f".{shard_label}.done.json.tmp"
    tmp_done.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_done.replace(done_path)
    return summary


def run_volume_curation(
    cfg: CuratorConfig,
    *,
    volume_label: str,
    max_clips: int | None = None,
    out_dir: str | Path,
    device_id: int = 0,
    save_curated_assets: bool = False,
    skip_if_done: bool = False,
) -> dict[str, Any]:
    """Convenience runner for AVSpeech `conformed` cold-storage tar volumes."""
    adapter = AVSpeechConformedAdapter(
        cfg.get("paths.tos_conformed_root"),
        cfg.get("paths.avspeech_annotations_dir"),
        volume_label=volume_label,
        shm_dir=cfg.get("paths.shm_staging_dir", "/root/group-shared/voiceprint/work/avtse_engine_staging"),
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
        skip_if_done=skip_if_done,
    )


def build_corpus_adapter(
    cfg: CuratorConfig,
    *,
    corpus_type: str,
    corpus_name: str,
    source_path: str | None = None,
    volume_label: str = "test-00-07",
) -> BaseCorpusAdapter:
    """Factory creating the right `BaseCorpusAdapter` for AVSpeech, VoxCeleb2, CANDOR, or JSONL."""
    shm_d = cfg.get("paths.shm_staging_dir", "/root/group-shared/voiceprint/work/avtse_engine_staging")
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
    if corpus_type == "longform_dialog":
        if not source_path:
            raise ValueError("--source-path is required for --corpus-type longform_dialog")
        return LongFormDialogCorpusAdapter(source_path, corpus_name=corpus_name, shm_dir=shm_d)
    if corpus_type == "jsonl_manifest":
        if not source_path:
            raise ValueError("--source-path is required for --corpus-type jsonl_manifest")
        return JSONLManifestCorpusAdapter(source_path, corpus_name=corpus_name, shm_dir=shm_d)
    raise ValueError(f"Unsupported corpus_type: {corpus_type!r}")
