"""Natural-Reverb-Preserving 5-Stage True-Defect Quality Gates & Non-Destructive Tiering.

Domain Specification:
  - Natural room reverberation and room reflections are 100% acceptable and closer to real evaluation
    conditions. NEVER reject on `brouhaha_c50_db` or reverb-penalized `DNSMOS` (`SIG/BAK/OVRL`), and
    NEVER mutate waveforms via Wiener/spectral purifiers (`used_phase_mask_purifier` is always False).
  - Quality gates strictly target genuine defects:
    1. Editing / scene-cut / missing-or-wrong target face (`cut_error`, `low_face_presence`);
    2. Silence / insufficient active speech / clipping / <8kHz narrowband (`silent_or_short_speech`, `audio_clipping`, `narrowband_audio`);
    3. A/V desynchronization / static-lip voiceover / dubbing (`av_desync`, `static_lip_voiceover`);
    4. Boundary bleed / multi-speaker crosstalk / speaker switch (`boundary_error`, `crosstalk_overlap`, `speaker_switch`, `severe_background_interference`).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from avtse_curator.audio.dsp import (
    apply_20hz_highpass,
    compute_active_rms_dbfs,
    compute_clipping_ratio,
    estimate_bgm_accompaniment_enr_db,
    estimate_effective_bandwidth_hz,
)
from avtse_curator.audio.onnx_models import DNSMOSScores


@dataclass
class VisualSpanGateMetrics:
    face_presence_ratio: float = 1.0
    anchor_matched: bool = True
    anchor_norm_dist: float = 0.0
    span_has_cut: bool = False
    segment_reject_code: str | None = None
    av_desync_detected: bool = False
    static_lip_voiceover: bool = False
    global_av_lag_frames: int = 0
    av_sync_mean: float = 0.72
    asd_target_mean: float = 0.75
    competitor_asd_mean: float = 0.0
    boundary_overlap_max: float = 0.0
    occluded_speech_frames: int = 0
    face_sharpness_lap_var: float = 200.0
    mean_yaw_asym: float = 0.0
    dup_frame_frac: float = 0.0


@dataclass
class CleanTargetAdmissionDecision:
    tier: str
    used_phase_mask_purifier: bool
    reject_reasons: list[str]
    eff_bandwidth_hz: float
    clipping_ratio: float
    bgm_enr_db: float
    overlap_ratio: float
    min_sliding_sv_cos: float
    purified_raw_sv_cos: float | None
    brouhaha_snr_db: float | None
    brouhaha_c50_db: float | None
    dnsmos_sig: float
    dnsmos_bak: float
    dnsmos_ovrl: float
    dnsmos_p808: float
    active_speech_sec: float = 0.0
    active_rms_dbfs: float = -120.0
    global_av_lag_frames: int = 0
    failed_stage: str | None = None
    reject_diagnostics: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_visual_span_gate_metrics(
    *, tracked: Any | None = None, asd_sync: Any | None = None, p_ovl_25hz: np.ndarray | None = None,
    start_frame: int = 0, end_frame: int | None = None, anchor_provided: bool = False,
    seg_result: Any | None = None,
) -> VisualSpanGateMetrics:
    m = VisualSpanGateMetrics()
    if seg_result is not None:
        m.occluded_speech_frames = int(getattr(seg_result, "occluded_speech_frames", 0))
        if not bool(getattr(seg_result, "is_valid", True)):
            m.segment_reject_code = getattr(seg_result, "reject_code", None)
    if tracked is not None:
        T = int(tracked.num_frames)
        f0 = max(0, int(start_frame))
        f1 = T if end_frame is None else min(T, max(f0, int(end_frame)))
        pres = np.asarray(tracked.target_present[f0:f1], dtype=bool)
        denom = max(1, pres.size - m.occluded_speech_frames)
        m.face_presence_ratio = min(1.0, float(np.sum(pres)) / float(denom)) if pres.size > 0 else 0.0
        if anchor_provided:
            m.anchor_norm_dist = float(getattr(tracked, "anchor_norm_dist", 0.0))
            m.anchor_matched = int(getattr(tracked, "anchor_matched_frame", 0)) >= 0
        cuts = getattr(tracked, "cut_before_frame", None)
        if cuts is not None and f1 > f0 + 1:
            m.span_has_cut = bool(np.any(cuts[f0 + 1 : f1]))
    if asd_sync is not None:
        m.av_desync_detected = bool(getattr(asd_sync, "av_desync_detected", False))
        m.static_lip_voiceover = bool(getattr(asd_sync, "static_lip_voiceover", False))
        m.global_av_lag_frames = int(getattr(asd_sync, "global_av_lag_frames", 0))
        ta = len(asd_sync.p_sync)
        f0 = max(0, int(start_frame))
        f1 = ta if end_frame is None else min(ta, max(f0, int(end_frame)))
        if f1 > f0:
            vm = np.asarray(tracked.target_present[f0:f1], dtype=bool) if tracked is not None else np.ones(f1 - f0, dtype=bool)
            ps = asd_sync.p_sync[f0:f1][vm] if np.any(vm) else asd_sync.p_sync[f0:f1]
            pa = asd_sync.p_asd_target[f0:f1][vm] if np.any(vm) else asd_sync.p_asd_target[f0:f1]
            m.av_sync_mean = round(float(np.mean(ps)), 4)
            m.asd_target_mean = round(float(np.mean(pa)), 4)
            m.competitor_asd_mean = round(float(np.mean(asd_sync.p_asd_max_other[f0:f1])), 4)
    if p_ovl_25hz is not None:
        to = len(p_ovl_25hz)
        f0, f1 = max(0, int(start_frame)), (to if end_frame is None else min(to, max(0, int(end_frame))))
        so = np.asarray(p_ovl_25hz[f0:f1], dtype=np.float32)
        if so.size > 0:
            bk = min(3, max(1, so.size // 4))
            m.boundary_overlap_max = round(float(np.max(np.concatenate([so[:bk], so[-bk:]]))), 4)
    return m


def evaluate_five_stage_clean_gates(
    raw_audio_16k: np.ndarray, *, speech_mask_25hz: np.ndarray, overlap_ratio: float,
    min_sliding_sv_cos: float, brouhaha_snr_db: float | None = None, brouhaha_c50_db: float | None = None,
    dnsmos: DNSMOSScores | None = None, gates_cfg: Mapping[str, Any] | None = None,
    sv_embedder: Any | None = None, visual_metrics: VisualSpanGateMetrics | None = None,
    raw_vad_mask_25hz: np.ndarray | None = None,
) -> tuple[CleanTargetAdmissionDecision, np.ndarray]:
    _ = sv_embedder
    cfg = dict(gates_cfg or {})
    dns = dnsmos if dnsmos is not None else DNSMOSScores(0.0, 0.0, 0.0, 0.0)
    vm = visual_metrics if visual_metrics is not None else VisualSpanGateMetrics()
    wav_hpf = apply_20hz_highpass(raw_audio_16k, cutoff_hz=float(cfg.get("hpf_cutoff_hz", 20.0)), sr=16000)

    sp_m = np.asarray(speech_mask_25hz, dtype=bool).reshape(-1)
    act_sec = round(int(np.sum(sp_m)) / 25.0, 3) if sp_m.size > 0 else round(len(wav_hpf) / 16000.0, 3)
    vad_m = np.asarray(raw_vad_mask_25hz, dtype=bool).reshape(-1) if raw_vad_mask_25hz is not None else sp_m
    raw_sec = round(int(np.sum(vad_m)) / 25.0, 3) if vad_m.size > 0 else act_sec
    act_rms = compute_active_rms_dbfs(wav_hpf, speech_mask_25hz=(sp_m if np.any(sp_m) else vad_m), sr=16000)
    eff_bw = estimate_effective_bandwidth_hz(wav_hpf, sr=16000)
    clip_r = round(compute_clipping_ratio(wav_hpf), 6)
    bgm_enr = estimate_bgm_accompaniment_enr_db(wav_hpf, speech_mask_25hz=sp_m, sr=16000)
    s1 = cfg.get("stage1_signal", {})
    s2 = cfg.get("stage2_visual", {})
    s3 = cfg.get("stage3_av_sync", {})
    s4 = cfg.get("stage4_purity", {})
    gc = cfg.get("tier_gold", {})

    reasons: list[str] = []
    diag: dict[str, str] = {}
    f_stage: str | None = None

    def _fail(stg: str, tag: str, detail: str) -> None:
        nonlocal f_stage
        if f_stage is None:
            f_stage = stg
        if tag not in reasons:
            reasons.append(tag)
        diag[tag] = detail

    if vm.segment_reject_code == "cut_error" or vm.span_has_cut:
        _fail("stage2_visual", "cut_error", f"span_cut={vm.span_has_cut}")
    elif vm.segment_reject_code == "boundary_error":
        _fail("stage4_purity", "boundary_error", "untrimmed_bleed")
    min_sp_s = float(s1.get("min_active_speech_sec", 1.20))
    min_rms_db = float(s1.get("min_active_rms_dbfs", -48.0))
    if raw_sec < min_sp_s or act_rms < min_rms_db:
        _fail("stage1_signal", "silent_or_short_speech", f"raw_sec={raw_sec},rms={act_rms}")
    if clip_r > float(s1.get("max_clipping_ratio", 0.0020)):
        _fail("stage1_signal", "audio_clipping", f"clip={clip_r}")
    if act_rms >= min_rms_db and eff_bw < float(s1.get("min_eff_bandwidth_hz", 6400.0)):
        _fail("stage1_signal", "narrowband_audio", f"bw={eff_bw}")

    if vm.face_presence_ratio < float(s2.get("min_face_presence_ratio", 0.85)) or not vm.anchor_matched or vm.anchor_norm_dist > float(s2.get("anchor_max_norm_dist", 0.28)):
        _fail("stage2_visual", "low_face_presence", f"face={vm.face_presence_ratio:.3f},dist={vm.anchor_norm_dist:.3f}")
    if vm.face_sharpness_lap_var < float(s2.get("min_face_sharpness_lap_var", 25.0)):
        _fail("stage2_visual", "low_visual_quality", f"lap_var={vm.face_sharpness_lap_var:.1f}")
    if vm.dup_frame_frac > float(s2.get("max_dup_frame_frac", 0.55)):
        _fail("stage2_visual", "low_effective_fps", f"dup_frac={vm.dup_frame_frac:.3f}")

    if vm.static_lip_voiceover:
        _fail("stage3_av_sync", "static_lip_voiceover", "static_or_broll_lips")
    if vm.av_desync_detected or vm.av_sync_mean < float(s3.get("min_av_sync_mean", 0.42)) or vm.asd_target_mean < float(s3.get("min_asd_target_mean", 0.42)):
        _fail("stage3_av_sync", "av_desync", f"lag={vm.global_av_lag_frames},sync={vm.av_sync_mean:.3f}")
    if overlap_ratio > float(s4.get("max_overlap_ratio", 0.05)) or vm.boundary_overlap_max > float(s4.get("max_boundary_overlap", 0.38)) or vm.competitor_asd_mean > float(s4.get("max_competitor_asd_mean", 0.35)):
        _fail("stage4_purity", "crosstalk_overlap", f"ovl={overlap_ratio:.3f},bnd={vm.boundary_overlap_max:.3f}")
    if min_sliding_sv_cos < float(s4.get("min_sliding_sv_cos", 0.42)):
        _fail("stage4_purity", "speaker_switch", f"sv={min_sliding_sv_cos:.3f}")
    if bgm_enr > float(s4.get("max_bgm_enr_db", -14.0)) or (brouhaha_snr_db is not None and brouhaha_snr_db < float(s4.get("min_hard_snr_db", 5.0))):
        _fail("stage4_purity", "severe_background_interference", f"bgm={bgm_enr},snr={brouhaha_snr_db}")
    # Prevent unextractable fragmented spans (`seg.is_valid == False`) from ever slipping through as admitted!
    if vm.segment_reject_code is not None and vm.segment_reject_code not in ("cut_error", "boundary_error"):
        _fail("stage4_purity", "insufficient_clean_span", f"seg_reject={vm.segment_reject_code}")
    if not reasons and act_sec < min_sp_s:
        _fail("stage4_purity", "insufficient_clean_span", f"clean_sec={act_sec}<{min_sp_s}")

    if reasons:
        # Optional Phase-2/3 4-tier routing: route clips with ONLY soft borderline uncertainty
        # (no hard signal/cut/voiceover/overlap/extreme-desync defects) to `BORDERLINE_REVIEW` for Omni LLM judge!
        hard_defects = {
            "silent_or_short_speech",
            "audio_clipping",
            "narrowband_audio",
            "cut_error",
            "low_face_presence",
            "low_visual_quality",
            "low_effective_fps",
            "static_lip_voiceover",
            "boundary_error",
            "crosstalk_overlap",
        }
        enable_borderline = bool(cfg.get("enable_borderline_tier", False))
        if (
            enable_borderline
            and not any(r in hard_defects for r in reasons)
            and abs(int(vm.global_av_lag_frames)) <= 4
            and min_sliding_sv_cos >= 0.36
            and bgm_enr <= -10.0
        ):
            tier = "BORDERLINE_REVIEW"
        else:
            tier = "REJECTED"
    else:
        # Meaningful GOLD vs SILVER stratification (never rejecting on natural reverb,
        # while routing blurry/extreme-profile/high-lag/low-DNSMOS/moderate-SNR clips to TIER_SILVER!)
        dns_ok_for_gold = (dns.ovrl <= 0.0) or (dns.ovrl >= float(gc.get("min_dnsmos_ovrl", 2.20)))
        is_gold = (
            eff_bw >= float(gc.get("min_eff_bandwidth_hz", 7000.0))
            and clip_r <= float(gc.get("max_clipping_ratio", 0.0005))
            and bgm_enr <= float(gc.get("max_bgm_enr_db", -18.0))
            and overlap_ratio <= float(gc.get("max_overlap_ratio", 0.0))
            and min_sliding_sv_cos >= float(gc.get("min_sliding_sv_cos", 0.52))
            and vm.face_presence_ratio >= float(gc.get("min_face_presence_ratio", 0.95))
            and vm.av_sync_mean >= float(gc.get("min_av_sync_mean", 0.55))
            and abs(int(vm.global_av_lag_frames)) <= int(gc.get("max_abs_av_lag_frames", 3))
            and vm.face_sharpness_lap_var >= float(gc.get("min_face_sharpness_lap_var", 80.0))
            and vm.mean_yaw_asym <= float(gc.get("max_mean_yaw_asym", 0.48))
            and dns_ok_for_gold
            and (brouhaha_snr_db is not None and brouhaha_snr_db >= float(gc.get("min_brouhaha_snr_db", 16.0)))
        )
        tier = "TIER_GOLD" if is_gold else "TIER_SILVER"

    return (
        CleanTargetAdmissionDecision(
            tier=tier,
            used_phase_mask_purifier=False,
            reject_reasons=reasons,
            eff_bandwidth_hz=eff_bw,
            clipping_ratio=clip_r,
            bgm_enr_db=bgm_enr,
            overlap_ratio=round(float(overlap_ratio), 4),
            min_sliding_sv_cos=round(float(min_sliding_sv_cos), 4),
            purified_raw_sv_cos=1.0 if tier != "REJECTED" else None,
            brouhaha_snr_db=brouhaha_snr_db,
            brouhaha_c50_db=brouhaha_c50_db,
            dnsmos_sig=dns.sig,
            dnsmos_bak=dns.bak,
            dnsmos_ovrl=dns.ovrl,
            dnsmos_p808=dns.p808,
            active_speech_sec=act_sec,
            active_rms_dbfs=act_rms,
            global_av_lag_frames=vm.global_av_lag_frames,
            failed_stage=f_stage,
            reject_diagnostics=diag,
        ),
        wav_hpf,
    )
