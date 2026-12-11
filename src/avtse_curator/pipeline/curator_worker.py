"""Multi-Corpus GPU Curation Engine (`AVSpeech`, `VoxCeleb2`, `LRS3`, `CANDOR`, `RoomReader`, `JSONL`).

Executes the unified 25Hz Tri-Modal Joint Arbitration FSM + 5-Stage Clean Target Admission Funnel,
isolating pure contiguous `STATE_A_CLEAN` spans for target voice assets while segregating `State B`
negative face pools into dedicated `.neg.npz` files (preventing rejected noisy audio from ever
contaminating `CleanSpeechClipItem` training pools).
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from avtse_curator.audio.dsp import (
    apply_20hz_highpass,
    compute_active_rms_dbfs,
    compute_clipping_ratio,
    estimate_effective_bandwidth_hz,
)
from avtse_curator.audio.onnx_models import (
    BrouhahaAcousticsONNX,
    DNSMOSScores,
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
from avtse_curator.io.dialog_corpora import CANDORZipDialogAdapter, RoomReaderDialogAdapter
from avtse_curator.io.tos_conformed import DecodedAVClip
from avtse_curator.pipeline.quality_gates import compute_visual_span_gate_metrics, evaluate_five_stage_clean_gates
from avtse_curator.pipeline.state_machine import (
    STATE_A_CLEAN,
    STATE_B_HARD_MOTION,
    STATE_B_STATIC,
    STATE_C_OCCLUDED,
    compute_two_pass_voiceprint_trajectory,
    extract_best_cutfree_clean_segment,
    run_trimodal_25hz_fsm,
)
from avtse_curator.visual.asd_sync import evaluate_span_av_sync
from avtse_curator.visual.cropper import extract_stabilized_visual_track, occlusion_arrays_to_events
from avtse_curator.visual.face_tracker import MultiFaceDetector, track_target_and_competitors
from avtse_curator.visual.neural_asd import NeuralASDAndSyncScorer, StableSyncNetOnnxScorer
from avtse_curator.visual.occlusion_models import BiSeNetLipOcclusionDetector


CURATED_PARQUET_SCHEMA = pa.schema(
    [
        ("corpus", pa.string()),
        ("clip_key", pa.string()),
        ("group_id", pa.string()),
        ("start_sec", pa.float64()),
        ("end_sec", pa.float64()),
        ("duration_s", pa.float64()),
        ("num_frames_25hz", pa.int64()),
        ("clean_span_start_frame", pa.int64()),
        ("clean_span_end_frame", pa.int64()),
        ("clean_span_sec", pa.float64()),
        ("active_speech_sec", pa.float64()),
        ("occluded_speech_sec", pa.float64()),
        ("num_merged_phrases", pa.int64()),
        ("num_clip_cuts", pa.int64()),
        ("global_av_lag_frames", pa.int64()),
        ("failed_stage", pa.string()),
        ("occlusion_events_json", pa.string()),
        ("anchor_found", pa.bool_()),
        ("anchor_norm_dist", pa.float64()),
        ("face_detector_backend", pa.string()),
        ("valid_face_ratio", pa.float64()),
        ("max_competitor_faces", pa.int64()),
        ("platinum_enrolled", pa.bool_()),
        ("clean_tier", pa.string()),
        ("used_phase_mask_purifier", pa.bool_()),
        ("reject_reasons_json", pa.string()),
        ("has_usable_negative_span", pa.bool_()),
        ("has_hard_lip_motion_negative", pa.bool_()),
        ("state_a_clean_sec", pa.float64()),
        ("state_b_negative_sec", pa.float64()),
        ("state_ratios_json", pa.string()),
        ("spans_json", pa.string()),
        ("eff_bandwidth_hz", pa.float64()),
        ("clipping_ratio", pa.float64()),
        ("bgm_enr_db", pa.float64()),
        ("overlap_ratio", pa.float64()),
        ("min_sliding_sv_cos", pa.float64()),
        ("purified_raw_sv_cos", pa.float64()),
        ("brouhaha_snr_db", pa.float64()),
        ("brouhaha_c50_db", pa.float64()),
        ("dnsmos_sig", pa.float64()),
        ("dnsmos_bak", pa.float64()),
        ("dnsmos_ovrl", pa.float64()),
        ("dnsmos_p808", pa.float64()),
        ("mp4_sha256", pa.string()),
        ("wav_sha256", pa.string()),
        ("asset_pack", pa.string()),
        ("elapsed_ms", pa.float64()),
    ]
)


def _sha256_file_streaming(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(chunk_bytes)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _atomic_write_wav(dst: Path, audio: np.ndarray, sr: int = 16000, subtype: str = "PCM_16") -> None:
    tmp = dst.with_name(f".{dst.name}.tmp")
    sf.write(str(tmp), audio, int(sr), subtype=subtype, format="WAV")
    tmp.replace(dst)


def _atomic_write_npz(dst: Path, **arrays: Any) -> None:
    tmp = dst.with_name(f".{dst.name}.tmp")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp, **arrays)
    tmp.replace(dst)


def _extract_contiguous_state_b_spans(
    frame_states: np.ndarray,
    face_rgb: np.ndarray,
    *,
    mar_curve: np.ndarray | None = None,
    allow_hard_motion: bool = True,
    min_frames: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(best_static_rgb, best_hard_motion_rgb, best_any_rgb, best_any_states)` strictly contiguous & purified.

    Never mixes `STATE_B_HARD_MOTION` / `STATE_B_HARD_STILL` or wide-open-mouth frames into `best_static_rgb`,
    and never concatenates non-contiguous jump-cut frames!
    """
    H, W = face_rgb.shape[1:3] if face_rgb.ndim == 4 else (112, 112)
    empty = np.zeros((0, H, W, 3), dtype=np.uint8)
    empty_st = np.zeros(0, dtype=np.int32)
    st = np.asarray(frame_states, dtype=np.int32).reshape(-1)
    T = min(len(st), len(face_rgb))

    def _longest_run(mask: np.ndarray) -> tuple[int, int]:
        bs, be, i = 0, 0, 0
        while i < T:
            if mask[i]:
                j = i + 1
                while j < T and mask[j]:
                    j += 1
                if (j - i) > (be - bs):
                    bs, be = i, j
                i = j
            else:
                i += 1
        return bs, be

    # Strict pure quiet closed-mouth mask (exclude STATE_B_HARD_* and open-mouth frames!)
    m_static = st[:T] == STATE_B_STATIC
    if mar_curve is not None and len(mar_curve) >= T:
        mar_arr = np.asarray(mar_curve[:T], dtype=np.float32)
        m_static = m_static & np.isfinite(mar_arr) & (mar_arr <= 0.075)
    m_motion = (st[:T] == STATE_B_HARD_MOTION) if allow_hard_motion else np.zeros(T, dtype=bool)
    m_any = m_static | m_motion

    s0, s1 = _longest_run(m_static)
    m0, m1 = _longest_run(m_motion)
    a0, a1 = _longest_run(m_any)

    static_rgb = face_rgb[s0:s1] if (s1 - s0) >= min_frames else empty
    motion_rgb = face_rgb[m0:m1] if (m1 - m0) >= min_frames else empty
    if (s1 - s0) >= min_frames:
        best_any, best_any_st = face_rgb[s0:s1], st[s0:s1]
    elif (m1 - m0) >= min_frames:
        best_any, best_any_st = face_rgb[m0:m1], st[m0:m1]
    elif (a1 - a0) >= min_frames:
        best_any, best_any_st = face_rgb[a0:a1], st[a0:a1]
    else:
        best_any, best_any_st = empty, empty_st
    return static_rgb, motion_rgb, best_any, best_any_st


def _estimate_span_visual_quality(
    face_rgb: np.ndarray,
    tracked: Any,
    start_frame: int,
    end_frame: int,
) -> tuple[float, float, float]:
    """Compute `(median_laplacian_var, mean_yaw_asym, dup_frame_frac)` on `[start_frame:end_frame]`."""
    T = int(len(face_rgb))
    f0 = max(0, int(start_frame))
    f1 = min(T, max(f0, int(end_frame)))
    if f1 <= f0:
        return 0.0, 0.0, 0.0
    pres = np.asarray(tracked.target_present[f0:f1], dtype=bool)
    lap_vals: list[float] = []
    yaw_vals: list[float] = []
    step = max(1, (f1 - f0) // 16)
    for fi in range(f0, f1, step):
        if not bool(tracked.target_present[fi]):
            continue
        gray = cv2.cvtColor(face_rgb[fi], cv2.COLOR_RGB2GRAY)
        lap_vals.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        det = tracked.target_detections[fi]
        if det is not None and det.kps5 is not None and len(det.kps5) >= 3:
            pts5 = det.kps5
            ev = pts5[1] - pts5[0]
            ed = float(np.linalg.norm(ev))
            if ed > 1e-4:
                yaw_vals.append(abs(float(np.dot(pts5[2] - 0.5 * (pts5[0] + pts5[1]), ev / ed))) / (0.5 * ed))
    dup_frac = 0.0
    sub = face_rgb[f0:f1]
    if len(sub) >= 4:
        diffs = np.mean(np.abs(sub[1:].astype(np.float32) - sub[:-1].astype(np.float32)), axis=(1, 2, 3))
        valid_pairs = pres[1:] & pres[:-1]
        if np.any(valid_pairs):
            dup_frac = float(np.mean(diffs[valid_pairs] < 0.35))
    lap_med = round(float(np.median(lap_vals)), 2) if lap_vals else 0.0
    yaw_mean = round(float(np.mean(yaw_vals)), 4) if yaw_vals else 0.0
    return lap_med, yaw_mean, round(dup_frac, 4)


class MultiCorpusAVTSECurator:
    """Dataset-agnostic GPU curation engine holding ONNX sessions & visual trackers."""

    def __init__(self, cfg: CuratorConfig, *, device_id: int = 0) -> None:
        self.cfg = cfg
        self.device_id = int(device_id)
        ort_mem_gb = float(cfg.get("hardware.ort_gpu_mem_limit_gb", 4.0))
        allow_det_fallback = bool(cfg.get("visual.allow_detector_fallback", False))

        self.face_detector = MultiFaceDetector(
            cfg.model_path("insightface_root"),
            device_id=self.device_id,
            allow_fallback=allow_det_fallback,
        )
        self.diarizer = Nemotron3Diarizer25Hz(
            cfg.model_path("nemotron3_diar_onnx"),
            device_id=self.device_id,
            gpu_mem_limit_gb=min(ort_mem_gb, 4.0),
        )
        self.sv_model = ReDimNet2PlusSV(
            cfg.model_path("redimnet2_plus_onnx"),
            device_id=self.device_id,
            gpu_mem_limit_gb=min(ort_mem_gb, 4.0),
        )
        self.brouhaha = BrouhahaAcousticsONNX(
            cfg.model_path("brouhaha_onnx"),
            device_id=self.device_id,
            gpu_mem_limit_gb=min(ort_mem_gb, 2.0),
        )
        self.dnsmos = DNSMOSP835Scorer(
            cfg.model_path("dnsmos_primary_onnx"),
            cfg.model_path("dnsmos_p808_onnx"),
            device_id=self.device_id,
            gpu_mem_limit_gb=min(ort_mem_gb, 1.5),
        )
        self.lip_occlusion_detector = None
        lip_onnx = str(cfg.get("visual.lip_occlusion_onnx", "") or "")
        if lip_onnx and Path(lip_onnx).is_file():
            self.lip_occlusion_detector = BiSeNetLipOcclusionDetector(lip_onnx, device_id=self.device_id)

        self.asd_scorer = NeuralASDAndSyncScorer()
        sync_onnx = str(cfg.get("visual.stable_syncnet_onnx", "") or "")
        if sync_onnx and Path(sync_onnx).is_file():
            self.asd_scorer = NeuralASDAndSyncScorer(
                stable_syncnet=StableSyncNetOnnxScorer(sync_onnx, device_id=self.device_id),
                neural_blend_weight=float(cfg.get("quality_gates.stable_syncnet_blend_weight", 0.50)),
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

        # 0. Stage-0 audio fast-gate (Nemotron-3 + HPF/RMS/Clip/BW) BEFORE expensive visual tracking!
        p_vad_25hz, p_ovl_25hz = self.diarizer.predict_25hz_vad_and_overlap(clip.audio_16k, T)
        gates_cfg = self.cfg.get("quality_gates", {})
        s1_cfg = gates_cfg.get("stage1_signal", {})
        if bool(self.cfg.get("pipeline.enable_early_exit", True)):
            wav_hpf_pre = apply_20hz_highpass(
                clip.audio_16k, cutoff_hz=float(gates_cfg.get("hpf_cutoff_hz", 20.0)), sr=16000
            )
            raw_vad_pre = p_vad_25hz >= 0.45
            raw_sec_pre = round(int(np.sum(raw_vad_pre)) / 25.0, 3)
            act_rms_pre = compute_active_rms_dbfs(wav_hpf_pre, speech_mask_25hz=raw_vad_pre, sr=16000)
            clip_r_pre = round(compute_clipping_ratio(wav_hpf_pre), 6)
            eff_bw_pre = estimate_effective_bandwidth_hz(wav_hpf_pre, sr=16000)
            min_sp_s = float(s1_cfg.get("min_active_speech_sec", 1.20))
            min_rms_db = float(s1_cfg.get("min_active_rms_dbfs", -48.0))
            max_clip = float(s1_cfg.get("max_clipping_ratio", 0.0020))
            min_bw = float(s1_cfg.get("min_eff_bandwidth_hz", 6400.0))
            pre_reasons: list[str] = []
            if raw_sec_pre < min_sp_s or act_rms_pre < min_rms_db:
                pre_reasons.append("silent_or_short_speech")
            if clip_r_pre > max_clip:
                pre_reasons.append("audio_clipping")
            if act_rms_pre >= min_rms_db and eff_bw_pre < min_bw:
                pre_reasons.append("narrowband_audio")
            # Preserve genuine silent listening spans (`State-B`) when saving assets on dialogue corpora!
            # Only short-circuit `silent_or_short_speech` if not harvesting listening faces OR audio is dead-zero.
            is_dialog_neg_harvest = (
                save_assets_dir is not None
                and pre_reasons == ["silent_or_short_speech"]
                and (corpus_name in ("candor", "roomreader") or (raw_sec_pre > 0.0 or act_rms_pre > -55.0))
            )
            if pre_reasons and not is_dialog_neg_harvest:
                ovl_pre = float(
                    np.sum(raw_vad_pre & (p_ovl_25hz >= 0.38)) / max(1, int(np.sum(raw_vad_pre)))
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "corpus": corpus_name,
                    "clip_key": clip.clip_key,
                    "group_id": resolved_gid,
                    "start_sec": clip.start_sec,
                    "end_sec": clip.end_sec,
                    "duration_s": round(clip.duration_s, 3),
                    "num_frames_25hz": T,
                    "clean_span_start_frame": 0,
                    "clean_span_end_frame": 0,
                    "clean_span_sec": 0.0,
                    "active_speech_sec": raw_sec_pre,
                    "occluded_speech_sec": 0.0,
                    "num_merged_phrases": 0,
                    "num_clip_cuts": 0,
                    "global_av_lag_frames": 0,
                    "failed_stage": "stage1_signal",
                    "occlusion_events_json": "[]",
                    "anchor_found": anchor_xy_norm is not None,
                    "anchor_norm_dist": 1.0,
                    "face_detector_backend": f"{self.face_detector.backend}:early_exit",
                    "valid_face_ratio": 0.0,
                    "max_competitor_faces": 0,
                    "platinum_enrolled": False,
                    "clean_tier": "REJECTED",
                    "used_phase_mask_purifier": False,
                    "reject_reasons_json": json.dumps(pre_reasons, ensure_ascii=False),
                    "has_usable_negative_span": False,
                    "has_hard_lip_motion_negative": False,
                    "state_a_clean_sec": 0.0,
                    "state_b_negative_sec": 0.0,
                    "state_ratios_json": "{}",
                    "spans_json": "[]",
                    "eff_bandwidth_hz": eff_bw_pre,
                    "clipping_ratio": clip_r_pre,
                    "bgm_enr_db": -60.0,
                    "overlap_ratio": round(ovl_pre, 4),
                    "min_sliding_sv_cos": 0.0,
                    "purified_raw_sv_cos": None,
                    "brouhaha_snr_db": None,
                    "brouhaha_c50_db": None,
                    "dnsmos_sig": 0.0,
                    "dnsmos_bak": 0.0,
                    "dnsmos_ovrl": 0.0,
                    "dnsmos_p808": 0.0,
                    "mp4_sha256": clip.mp4_sha256,
                    "wav_sha256": clip.wav_sha256,
                    "asset_pack": None,
                    "elapsed_ms": elapsed_ms,
                }

        # 1. Anchor-locked multi-face tracking + Viterbi anti-swap trajectory decoding (batched InsightFace!)
        tracked = track_target_and_competitors(
            clip.frames_rgb,
            self.face_detector,
            anchor_xy_norm=anchor_xy_norm,
            anchor_max_norm_dist=float(self.cfg.get("visual.anchor_max_norm_dist", 0.28)),
            viterbi_switch_penalty=float(self.cfg.get("visual.viterbi_switch_penalty", 0.35)),
            duplicate_box_cos_thresh=float(self.cfg.get("visual.duplicate_box_cos_thresh", 0.92)),
            detect_stride=int(self.cfg.get("visual.detect_stride", 2)),
            rec_keyframe_stride=int(self.cfg.get("visual.rec_keyframe_stride", 5)),
        )

        # 2. Zero-phase Savitzky-Golay upper-face stabilization -> 112x112 full-face RGB + MAR
        vis_track = extract_stabilized_visual_track(
            clip.frames_rgb,
            tracked,
            crop_size=int(self.cfg.get("visual.crop_size", 112)),
            mouth_roi_size=int(self.cfg.get("visual.mouth_roi_size", 88)),
            savgol_window_frames=int(self.cfg.get("visual.savgol_window_frames", 9)),
            savgol_polyorder=int(self.cfg.get("visual.savgol_polyorder", 2)),
            lip_occlusion_detector=self.lip_occlusion_detector,
        )

        # 3. Multi-context ASD + global +-15-lag A/V synchronizability scoring
        asd_sync = self.asd_scorer.score_clip(clip.frames_rgb, clip.audio_16k, tracked, vis_track)

        # 4. Two-pass platinum voiceprint self-enrollment + 25Hz sliding trajectory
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

        # 5. 25Hz Tri-Modal Joint Arbitration FSM (with Voiceprint Veto & +-120ms Guard Collar)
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

        # 6. Cut-free multi-phrase + post-lock STATE_C_OCCLUDED boundary extraction & True-Defect Gates
        seg = extract_best_cutfree_clean_segment(
            fsm_res.frame_states,
            m_vis=vis_track.target_present,
            p_vad=p_vad_25hz,
            p_ovl=p_ovl_25hz,
            s_sv=s_sv_25hz,
            cut_before_frame=tracked.cut_before_frame,
            fallback_min_sv=fsm_res.min_clean_sliding_sv,
            shoulder_pad_frames=2,
        )
        clean_f0, clean_f1 = seg.start_frame, seg.end_frame
        best_span_frames = seg.span_frames
        total_clean_a_frames = int(np.sum(np.isin(fsm_res.frame_states, [STATE_A_CLEAN, STATE_C_OCCLUDED])))
        if seg.is_valid and best_span_frames >= 30:
            eval_audio = clip.audio_16k[clean_f0 * spf : clean_f1 * spf]
            eval_mask = np.isin(fsm_res.frame_states[clean_f0:clean_f1], [STATE_A_CLEAN, STATE_C_OCCLUDED])
            act_v = p_vad_25hz[clean_f0:clean_f1] >= 0.45
            ovl_ratio = float(np.sum(act_v & (p_ovl_25hz[clean_f0:clean_f1] >= 0.28)) / max(1, int(np.sum(act_v))))
            ef0, ef1 = clean_f0, clean_f1
        else:
            eval_audio = clip.audio_16k
            eval_mask = np.isin(fsm_res.frame_states, [STATE_A_CLEAN, STATE_C_OCCLUDED])
            act_v = p_vad_25hz >= 0.45
            ovl_ratio = float(np.sum(act_v & (p_ovl_25hz >= 0.28)) / max(1, int(np.sum(act_v))))
            ef0, ef1 = 0, T

        br_snr, br_c50, br_ok = self.brouhaha.score_clip(eval_audio)
        v_metrics = compute_visual_span_gate_metrics(
            tracked=tracked, asd_sync=asd_sync, p_ovl_25hz=p_ovl_25hz,
            start_frame=ef0, end_frame=ef1, anchor_provided=(anchor_xy_norm is not None), seg_result=seg,
        )
        lap_med, yaw_mean, dup_frac = _estimate_span_visual_quality(vis_track.face_rgb, tracked, ef0, ef1)
        v_metrics.face_sharpness_lap_var = lap_med
        v_metrics.mean_yaw_asym = yaw_mean
        v_metrics.dup_frame_frac = dup_frac
        # Re-verify A/V lag strictly inside extracted clean span so long quiet context cannot poison lag!
        if seg.is_valid and (ef1 - ef0) >= 30 and (ef1 - ef0) < int(0.85 * T):
            span_lag, span_scorr, _, span_desync = evaluate_span_av_sync(clip.audio_16k, vis_track, ef0, ef1)
            v_metrics.global_av_lag_frames = span_lag
            if not span_desync and abs(span_lag) <= 3 and span_scorr >= 0.20:
                v_metrics.av_desync_detected = False
        dnsmos_admitted_only = bool(self.cfg.get("pipeline.dnsmos_admitted_only", True))
        dns_scores = (
            DNSMOSScores(0.0, 0.0, 0.0, 0.0) if dnsmos_admitted_only else self.dnsmos.score_clip(eval_audio)
        )
        decision, curated_span_audio = evaluate_five_stage_clean_gates(
            eval_audio, speech_mask_25hz=eval_mask, overlap_ratio=ovl_ratio,
            min_sliding_sv_cos=seg.min_clean_sliding_sv,
            brouhaha_snr_db=br_snr if br_ok else None, brouhaha_c50_db=br_c50 if br_ok else None,
            dnsmos=dns_scores, gates_cfg=gates_cfg,
            sv_embedder=self.sv_model, visual_metrics=v_metrics,
            raw_vad_mask_25hz=act_v,
        )
        if dnsmos_admitted_only and decision.tier != "REJECTED":
            dns_scores = self.dnsmos.score_clip(eval_audio)
            decision.dnsmos_sig = dns_scores.sig
            decision.dnsmos_bak = dns_scores.bak
            decision.dnsmos_ovrl = dns_scores.ovrl
            decision.dnsmos_p808 = dns_scores.p808
            min_gold_ovrl = float(gates_cfg.get("tier_gold", {}).get("min_dnsmos_ovrl", 2.20))
            if decision.tier == "TIER_GOLD" and dns_scores.ovrl > 0.0 and dns_scores.ovrl < min_gold_ovrl:
                decision.tier = "TIER_SILVER"
        allow_hm_extract = bool(plat_ok and (not asd_sync.static_lip_voiceover) and (not asd_sync.av_desync_detected))
        sil_static_rgb, sil_motion_rgb, sil_best_rgb, sil_best_st = _extract_contiguous_state_b_spans(
            fsm_res.frame_states,
            vis_track.face_rgb,
            mar_curve=vis_track.mar_curve,
            allow_hard_motion=allow_hm_extract,
            min_frames=8,
        )
        neg_b_frames = int(len(sil_static_rgb) + len(sil_motion_rgb))
        has_hard_motion_neg = bool(len(sil_motion_rgb) >= 8)
        has_usable_neg_span = bool(len(sil_static_rgb) >= 8 or len(sil_motion_rgb) >= 8)

        asset_rel_path: str | None = None
        if save_assets_dir is not None:
            safe_name = f"{corpus_name}__{clip.clip_key.replace('/', '__')}"
            H_f, W_f = max(1, int(tracked.frame_height)), max(1, int(tracked.frame_width))
            bboxes_norm = np.zeros((T, 4), dtype=np.float32)
            kps5_norm = np.zeros((T, 5, 2), dtype=np.float32)
            det_scores = np.zeros(T, dtype=np.float32)
            for ti, det in enumerate(tracked.target_detections):
                if det is not None:
                    bboxes_norm[ti] = np.array(
                        [
                            det.bbox_xyxy[0] / W_f,
                            det.bbox_xyxy[1] / H_f,
                            det.bbox_xyxy[2] / W_f,
                            det.bbox_xyxy[3] / H_f,
                        ],
                        dtype=np.float32,
                    )
                    kps5_norm[ti, :, 0] = det.kps5[:, 0] / W_f
                    kps5_norm[ti, :, 1] = det.kps5[:, 1] / H_f
                    det_scores[ti] = float(det.score)
            if decision.tier in ("TIER_GOLD", "TIER_SILVER"):
                # Hard A/V alignment guard: positive assets MUST come from a verified cut-free span!
                expected_n = max(0, int(clean_f1 - clean_f0))
                if not (seg.is_valid and ef0 == clean_f0 and ef1 == clean_f1 and len(curated_span_audio) == expected_n * spf):
                    raise RuntimeError(
                        f"Refusing to save misaligned positive asset {safe_name}: "
                        f"seg.is_valid={seg.is_valid}, ef=({ef0},{ef1}), clean=({clean_f0},{clean_f1}), "
                        f"audio_len={len(curated_span_audio)} vs expected {expected_n * spf}"
                    )
                save_assets_dir.mkdir(parents=True, exist_ok=True)
                npz_p = save_assets_dir / f"{safe_name}.npz"
                wav_p = save_assets_dir / f"{safe_name}.target.wav"
                _atomic_write_wav(wav_p, curated_span_audio, sr=16000, subtype="PCM_16")
                _atomic_write_npz(
                    npz_p,
                    is_clean_target=np.array(True),
                    group_id=np.array(resolved_gid),
                    face_rgb=vis_track.face_rgb[clean_f0:clean_f1],
                    silent_face_rgb=sil_best_rgb,
                    silent_static_face_rgb=sil_static_rgb,
                    silent_hard_motion_face_rgb=sil_motion_rgb,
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
                    face_prototype=np.asarray(tracked.target_prototype, dtype=np.float32),
                    target_bbox_xyxy_norm=bboxes_norm[clean_f0:clean_f1],
                    target_kps5_norm=kps5_norm[clean_f0:clean_f1],
                    target_det_score=det_scores[clean_f0:clean_f1],
                )
                asset_rel_path = str(npz_p.name)
            elif decision.tier == "BORDERLINE_REVIEW":
                # Save isolated `.borderline.npz` + `.borderline.wav` strictly for `avtse-omni-audit`
                # (`is_clean_target=False` prevents `load_curated_asset_pool` from loading unverified audio!)
                save_assets_dir.mkdir(parents=True, exist_ok=True)
                bl_npz = save_assets_dir / f"{safe_name}.borderline.npz"
                bl_wav = save_assets_dir / f"{safe_name}.borderline.wav"
                _atomic_write_wav(bl_wav, curated_span_audio, sr=16000, subtype="PCM_16")
                _atomic_write_npz(
                    bl_npz,
                    is_clean_target=np.array(False),
                    group_id=np.array(resolved_gid),
                    face_rgb=vis_track.face_rgb[ef0:ef1],
                    silent_face_rgb=sil_best_rgb,
                    silent_static_face_rgb=sil_static_rgb,
                    silent_hard_motion_face_rgb=sil_motion_rgb,
                    frame_states=fsm_res.frame_states[ef0:ef1],
                    occlusion_type_25hz=vis_track.occlusion_type_25hz[ef0:ef1],
                    occlusion_severity_25hz=vis_track.occlusion_severity_25hz[ef0:ef1],
                    brouhaha_c50_db=np.array(np.nan if decision.brouhaha_c50_db is None else decision.brouhaha_c50_db, dtype=np.float32),
                    clean_tier=np.array(decision.tier),
                    voiceprint=target_vp,
                    face_prototype=np.asarray(tracked.target_prototype, dtype=np.float32),
                )
                asset_rel_path = str(bl_npz.name)
            elif has_usable_neg_span and len(sil_best_rgb) >= 8:
                # Save purified contiguous negative-only State-B face clip WITHOUT .target.wav!
                save_assets_dir.mkdir(parents=True, exist_ok=True)
                neg_p = save_assets_dir / f"{safe_name}.neg.npz"
                _atomic_write_npz(
                    neg_p,
                    is_clean_target=np.array(False),
                    group_id=np.array(resolved_gid),
                    silent_face_rgb=sil_best_rgb,
                    silent_static_face_rgb=sil_static_rgb,
                    silent_hard_motion_face_rgb=sil_motion_rgb,
                    frame_states=sil_best_st,
                    voiceprint=target_vp,
                    face_prototype=np.asarray(tracked.target_prototype, dtype=np.float32),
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
            "occluded_speech_sec": round(
                max(
                    int(seg.occluded_speech_frames),
                    int(np.sum((vis_track.occlusion_type_25hz[clean_f0:clean_f1] > 0) & (p_vad_25hz[clean_f0:clean_f1] >= 0.45)))
                    if clean_f1 > clean_f0
                    else 0,
                )
                / 25.0,
                3,
            ),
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

    cur_version = str(cfg.get("pipeline.version", "2.2.0"))
    cfg_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "enable_early_exit": cfg.get("pipeline.enable_early_exit", True),
                "dnsmos_admitted_only": cfg.get("pipeline.dnsmos_admitted_only", True),
                "quality_gates": cfg.get("quality_gates", {}),
                "arbitration_fsm": cfg.get("arbitration_fsm", {}),
                "visual": cfg.get("visual", {}),
            },
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:16]
    if skip_if_done and done_path.is_file() and parquet_path.is_file():
        try:
            prev = json.loads(done_path.read_text(encoding="utf-8"))
            assets_ok = (not save_curated_assets) or bool(prev.get("save_curated_assets", True))
            clips_ok = (max_clips is None and prev.get("max_clips") is None) or (
                prev.get("max_clips") == max_clips
            ) or ("max_clips" not in prev)
            cfg_ok = ("config_sha256" not in prev) or (prev.get("config_sha256") == cfg_fingerprint)
            if (
                prev.get("pipeline_version") == cur_version
                and assets_ok
                and clips_ok
                and cfg_ok
                and prev.get("parquet_sha256") == _sha256_file_streaming(parquet_path)
            ):
                return prev
        except (json.JSONDecodeError, OSError, KeyError, TypeError):
            pass

    t_start = time.perf_counter()
    items = adapter.list_items(max_items=max_clips)
    engine = MultiCorpusAVTSECurator(cfg, device_id=device_id)
    assets_dir = (out_p / "assets" / shard_label) if save_curated_assets else None

    rows: list[dict[str, Any]] = []
    tier_counts: Counter[str] = Counter()
    errors: list[dict[str, str]] = []

    prefetch_workers = max(1, int(cfg.get("hardware.io_prefetch_workers", 1)))
    with adapter.open_session() as sess:
        if prefetch_workers > 1 and len(items) > 1:
            max_inflight = min(len(items), prefetch_workers * 2)
            with ThreadPoolExecutor(max_workers=prefetch_workers) as pool_ex:
                inflight: list[tuple[Any, Any]] = []
                next_idx = 0
                while next_idx < max_inflight:
                    sp = items[next_idx]
                    inflight.append((sp, pool_ex.submit(sess.decode_item, sp)))
                    next_idx += 1
                while inflight:
                    spec, fut = inflight.pop(0)
                    if next_idx < len(items):
                        sp_n = items[next_idx]
                        inflight.append((sp_n, pool_ex.submit(sess.decode_item, sp_n)))
                        next_idx += 1
                    try:
                        decoded = fut.result()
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
        else:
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
        table = pa.Table.from_pylist(rows, schema=CURATED_PARQUET_SCHEMA)
        pq.write_table(table, str(tmp_pq), compression="zstd")
        tmp_pq.replace(parquet_path)
        pq_sha256 = _sha256_file_streaming(parquet_path)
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
        "config_sha256": cfg_fingerprint,
        "save_curated_assets": bool(save_curated_assets),
        "max_clips": max_clips,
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
        min_shm_free_mb=int(cfg.get("paths.min_shm_free_mb", 4096)),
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
            min_shm_free_mb=int(cfg.get("paths.min_shm_free_mb", 4096)),
        )
    if corpus_type == "directory_tree":
        if not source_path:
            raise ValueError("--source-path is required for --corpus-type directory_tree")
        return DirectoryVideoCorpusAdapter(source_path, corpus_name=corpus_name, shm_dir=shm_d)
    if corpus_type == "longform_dialog":
        if not source_path:
            raise ValueError("--source-path is required for --corpus-type longform_dialog")
        return LongFormDialogCorpusAdapter(source_path, corpus_name=corpus_name, shm_dir=shm_d)
    if corpus_type == "candor_zip":
        if not source_path:
            raise ValueError("--source-path is required for --corpus-type candor_zip")
        return CANDORZipDialogAdapter(source_path, shm_dir=shm_d)
    if corpus_type == "roomreader":
        if not source_path:
            raise ValueError("--source-path is required for --corpus-type roomreader")
        return RoomReaderDialogAdapter(source_path, shm_dir=shm_d)
    if corpus_type == "jsonl_manifest":
        if not source_path:
            raise ValueError("--source-path is required for --corpus-type jsonl_manifest")
        return JSONLManifestCorpusAdapter(source_path, corpus_name=corpus_name, shm_dir=shm_d)
    raise ValueError(f"Unsupported corpus_type: {corpus_type!r}")
