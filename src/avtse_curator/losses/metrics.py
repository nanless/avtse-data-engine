"""Long-Form AV-TSE Evaluation Metrics: Active SI-SDRi/SDR & Silent Suppression + 4-Regime Breakdown."""
from __future__ import annotations

import math

import numpy as np


def compute_si_sdr_db(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    """Scale-Invariant SDR (dB) strictly evaluated on active target speech intervals (`||ref|| > 0`)."""
    s = np.asarray(ref, dtype=np.float64).reshape(-1)
    sh = np.asarray(est, dtype=np.float64).reshape(-1)
    if s.shape != sh.shape:
        raise ValueError(f"Shape mismatch in compute_si_sdr_db: {sh.shape} vs {s.shape}")
    s = s - np.mean(s)
    sh = sh - np.mean(sh)
    s_energy = float(np.sum(s**2))
    if s_energy < eps:
        raise ValueError("SI-SDR is mathematically undefined on silent zero-energy target references")
    sh_energy = float(np.sum(sh**2))
    if sh_energy <= max(1e-12, 1e-10 * s_energy):
        return -30.0
    alpha = float(np.dot(sh, s)) / s_energy
    s_tar = alpha * s
    e_noise = sh - s_tar
    num = float(np.sum(s_tar**2))
    den = float(np.sum(e_noise**2))
    if num <= 1e-12 * sh_energy:
        return -30.0
    return float(max(-30.0, 10.0 * math.log10(num / max(den, 1e-12 * num))))


def compute_scale_sensitive_sdr_db(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    s = np.asarray(ref, dtype=np.float64).reshape(-1)
    sh = np.asarray(est, dtype=np.float64).reshape(-1)
    if s.shape != sh.shape:
        raise ValueError(f"Shape mismatch in compute_scale_sensitive_sdr_db: {sh.shape} vs {s.shape}")
    num = float(np.sum(s**2))
    den = float(np.sum((sh - s) ** 2)) + eps
    return float(10.0 * math.log10((num + eps) / den))


def _windowed_csr_and_fer_runs(
    est: np.ndarray,
    mix: np.ndarray,
    mask_25hz: np.ndarray,
    *,
    spf: int = 640,
    win_samples: int = 16000,
    min_tail_samples: int = 4000,
    pass_suppression_db: float = 25.0,
) -> tuple[float, float]:
    """Compute windowed CSR/FER per contiguous silent run (never splicing across active speech gaps)."""
    m = np.asarray(mask_25hz, dtype=bool).reshape(-1)
    T_f = len(m)
    slices: list[tuple[int, int]] = []
    i = 0
    while i < T_f:
        if not m[i]:
            i += 1
            continue
        j = i + 1
        while j < T_f and m[j]:
            j += 1
        r0, r1 = i * spf, j * spf
        pos = r0
        run_added = False
        while pos + win_samples <= r1:
            slices.append((pos, pos + win_samples))
            pos += win_samples
            run_added = True
        if (r1 - pos) >= min_tail_samples or (not run_added and (r1 - r0) >= spf):
            slices.append((pos, r1))
        i = j

    if not slices:
        return 1.0, 0.0

    passed = 0
    for s0, s1 in slices:
        ew = est[s0:s1]
        mw = mix[s0:s1]
        pe = float(np.mean(ew**2)) + 1e-12
        pm = float(np.mean(mw**2)) + 1e-12
        att_db = 10.0 * math.log10(pm / pe)
        if att_db >= float(pass_suppression_db) or (10.0 * math.log10(pe) <= -55.0):
            passed += 1
    csr = round(passed / float(len(slices)), 4)
    return csr, round(1.0 - csr, 4)


def evaluate_longform_avtse_episode(
    est_audio: np.ndarray,
    target_audio: np.ndarray,
    mixture_audio: np.ndarray,
    target_pvad_25hz: np.ndarray,
    *,
    regime_25hz: np.ndarray | None = None,
    valid_frames_25hz: int | None = None,
    reverb_tail_collar_25hz: np.ndarray | None = None,
    hard_neg_lip_motion_25hz: np.ndarray | None = None,
    occlusion_type_25hz: np.ndarray | None = None,
    occlusion_elapsed_sec_25hz: np.ndarray | None = None,
    samples_per_frame: int = 640,
    silence_pass_suppression_db: float = 25.0,
) -> dict[str, float | None]:
    """Evaluate active extraction fidelity (`SQ+SS`), silent suppression (`QS+QQ`), 4-regime & occlusion buckets."""
    spf = int(samples_per_frame)
    T_f = len(target_pvad_25hz)
    if valid_frames_25hz is not None:
        T_f = min(T_f, max(0, int(valid_frames_25hz)))
    T_s = T_f * spf
    est = np.asarray(est_audio[:T_s], dtype=np.float64)
    tar = np.asarray(target_audio[:T_s], dtype=np.float64)
    mix = np.asarray(mixture_audio[:T_s], dtype=np.float64)
    pvad = np.asarray(target_pvad_25hz[:T_f], dtype=np.float32)

    act_f = pvad > 0.5
    sil_f = ~act_f
    if reverb_tail_collar_25hz is not None and len(reverb_tail_collar_25hz) >= T_f:
        sil_f = sil_f & (~np.asarray(reverb_tail_collar_25hz[:T_f], dtype=bool))

    act_s = np.repeat(act_f, spf)
    sil_s = np.repeat(sil_f, spf)

    active_si_sdr: float | None = None
    active_si_sdri: float | None = None
    active_sdr: float | None = None
    if np.sum(act_s) >= spf and float(np.sum(tar[act_s] ** 2)) > 1e-7:
        sdr_est = compute_si_sdr_db(est[act_s], tar[act_s])
        sdr_mix = compute_si_sdr_db(mix[act_s], tar[act_s])
        active_si_sdr = round(sdr_est, 3)
        active_si_sdri = round(sdr_est - sdr_mix, 3)
        active_sdr = round(compute_scale_sensitive_sdr_db(est[act_s], tar[act_s]), 3)

    silent_dbfs: float | None = None
    silent_esr_db: float | None = None
    quiet_csr: float | None = None
    fer: float | None = None

    if np.sum(sil_s) >= spf:
        est_sil = est[sil_s]
        mix_sil = mix[sil_s]
        p_est = float(np.mean(est_sil**2)) + 1e-12
        p_mix = float(np.mean(mix_sil**2)) + 1e-12
        silent_dbfs = round(10.0 * math.log10(p_est), 2)
        silent_esr_db = round(10.0 * math.log10(p_mix / p_est), 2)
        quiet_csr, fer = _windowed_csr_and_fer_runs(
            est, mix, sil_f, spf=spf, pass_suppression_db=silence_pass_suppression_db
        )

    out: dict[str, float | None] = {
        "active_si_sdr_db": active_si_sdr,
        "active_si_sdri_db": active_si_sdri,
        "active_sdr_db": active_sdr,
        "silent_output_power_dbfs": silent_dbfs,
        "silent_esr_db": silent_esr_db,
        "quiet_csr": quiet_csr,
        "fer": fer,
    }

    if regime_25hz is not None and len(regime_25hz) >= T_f:
        reg = np.asarray(regime_25hz[:T_f], dtype=np.int64)
        for reg_code, prefix in ((1, "sq"), (2, "ss")):
            m_s = np.repeat(reg == reg_code, spf)
            if np.sum(m_s) >= spf and float(np.sum(tar[m_s] ** 2)) > 1e-7:
                out[f"{prefix}_si_sdri_db"] = round(
                    compute_si_sdr_db(est[m_s], tar[m_s]) - compute_si_sdr_db(mix[m_s], tar[m_s]), 3
                )
            else:
                out[f"{prefix}_si_sdri_db"] = None

        qs_f = (reg == 3) & sil_f
        qs_s = np.repeat(qs_f, spf)
        if np.sum(qs_s) >= spf:
            pe_qs = float(np.mean(est[qs_s] ** 2)) + 1e-12
            pm_qs = float(np.mean(mix[qs_s] ** 2)) + 1e-12
            out["qs_esr_db"] = round(10.0 * math.log10(pm_qs / pe_qs), 2)
            _, qs_fer = _windowed_csr_and_fer_runs(
                est, mix, qs_f, spf=spf, pass_suppression_db=silence_pass_suppression_db
            )
            out["qs_fer"] = qs_fer
        else:
            out["qs_esr_db"] = None
            out["qs_fer"] = None

        qq_f = (reg == 0) & sil_f
        qq_s = np.repeat(qq_f, spf)
        if np.sum(qq_s) >= spf:
            out["qq_output_power_dbfs"] = round(10.0 * math.log10(float(np.mean(est[qq_s] ** 2)) + 1e-12), 2)
        else:
            out["qq_output_power_dbfs"] = None

        if hard_neg_lip_motion_25hz is not None and len(hard_neg_lip_motion_25hz) >= T_f:
            hn_m = np.asarray(hard_neg_lip_motion_25hz[:T_f], dtype=bool)
            hn_qs_f = qs_f & hn_m
            hn_qs_s = np.repeat(hn_qs_f, spf)
            if np.sum(hn_qs_s) >= spf:
                pe_hn = float(np.mean(est[hn_qs_s] ** 2)) + 1e-12
                pm_hn = float(np.mean(mix[hn_qs_s] ** 2)) + 1e-12
                out["hard_neg_qs_esr_db"] = round(10.0 * math.log10(pm_hn / pe_hn), 2)
                _, hn_fer = _windowed_csr_and_fer_runs(
                    est, mix, hn_qs_f, spf=spf, pass_suppression_db=silence_pass_suppression_db
                )
                out["hard_neg_qs_fer"] = hn_fer
            else:
                out["hard_neg_qs_esr_db"] = None
                out["hard_neg_qs_fer"] = None
            cl_qs_f = qs_f & (~hn_m)
            if int(np.sum(cl_qs_f)) >= 1:
                _, cl_fer = _windowed_csr_and_fer_runs(
                    est, mix, cl_qs_f, spf=spf, pass_suppression_db=silence_pass_suppression_db
                )
                out["closed_qs_fer"] = cl_fer
            else:
                out["closed_qs_fer"] = None

    if occlusion_type_25hz is not None and len(occlusion_type_25hz) >= T_f:
        occ_t = np.asarray(occlusion_type_25hz[:T_f], dtype=np.int64)
        occ_el = (
            np.asarray(occlusion_elapsed_sec_25hz[:T_f], dtype=np.float32)
            if (occlusion_elapsed_sec_25hz is not None and len(occlusion_elapsed_sec_25hz) >= T_f)
            else None
        )

        def _bucket_sdri(frame_mask: np.ndarray) -> float | None:
            ms = np.repeat(frame_mask, spf)
            if np.sum(ms) >= spf and float(np.sum(tar[ms] ** 2)) > 1e-7:
                return round(compute_si_sdr_db(est[ms], tar[ms]) - compute_si_sdr_db(mix[ms], tar[ms]), 3)
            return None

        out["vis_active_si_sdri_db"] = _bucket_sdri(act_f & (occ_t == 0))
        out["occ_all_si_sdri_db"] = _bucket_sdri(act_f & (occ_t > 0))
        if occ_el is not None:
            out["occ_0_2s_si_sdri_db"] = _bucket_sdri(act_f & (occ_t > 0) & (occ_el > 0.0) & (occ_el <= 2.0))
            out["occ_2_5s_si_sdri_db"] = _bucket_sdri(act_f & (occ_t > 0) & (occ_el > 2.0) & (occ_el <= 5.0))
            out["occ_5s_plus_si_sdri_db"] = _bucket_sdri(act_f & (occ_t > 0) & (occ_el > 5.0))

    return out
