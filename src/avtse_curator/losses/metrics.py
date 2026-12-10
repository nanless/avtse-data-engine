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
    num = float(np.sum(s**2))
    den = float(np.sum((sh - s) ** 2)) + eps
    return float(10.0 * math.log10((num + eps) / den))


def _windowed_csr_and_fer(
    est_sil: np.ndarray,
    mix_sil: np.ndarray,
    *,
    win_samples: int = 16000,
    min_tail_samples: int = 4000,
    pass_suppression_db: float = 25.0,
) -> tuple[float, float]:
    n_total = len(est_sil)
    if n_total == 0:
        return 1.0, 0.0
    slices: list[tuple[int, int]] = []
    pos = 0
    while pos + win_samples <= n_total:
        slices.append((pos, pos + win_samples))
        pos += win_samples
    if (n_total - pos) >= min_tail_samples or not slices:
        slices.append((pos, n_total))

    passed = 0
    for s0, s1 in slices:
        ew = est_sil[s0:s1]
        mw = mix_sil[s0:s1]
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
    samples_per_frame: int = 640,
    silence_pass_suppression_db: float = 25.0,
) -> dict[str, float | None]:
    """Evaluate active extraction fidelity (`SQ+SS`), silent suppression (`QS+QQ`), and 4-regime breakdown."""
    spf = int(samples_per_frame)
    T_f = len(target_pvad_25hz)
    T_s = T_f * spf
    est = np.asarray(est_audio[:T_s], dtype=np.float64)
    tar = np.asarray(target_audio[:T_s], dtype=np.float64)
    mix = np.asarray(mixture_audio[:T_s], dtype=np.float64)

    act_f = target_pvad_25hz > 0.5
    sil_f = ~act_f
    act_s = np.repeat(act_f, spf)
    sil_s = np.repeat(sil_f, spf)

    active_si_sdri: float | None = None
    active_sdr: float | None = None
    if np.sum(act_s) >= spf and float(np.sum(tar[act_s] ** 2)) > 1e-7:
        sdr_est = compute_si_sdr_db(est[act_s], tar[act_s])
        sdr_mix = compute_si_sdr_db(mix[act_s], tar[act_s])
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
        quiet_csr, fer = _windowed_csr_and_fer(
            est_sil, mix_sil, pass_suppression_db=silence_pass_suppression_db
        )

    out: dict[str, float | None] = {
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

        qs_s = np.repeat(reg == 3, spf)
        if np.sum(qs_s) >= spf:
            pe_qs = float(np.mean(est[qs_s] ** 2)) + 1e-12
            pm_qs = float(np.mean(mix[qs_s] ** 2)) + 1e-12
            out["qs_esr_db"] = round(10.0 * math.log10(pm_qs / pe_qs), 2)
            _, qs_fer = _windowed_csr_and_fer(
                est[qs_s], mix[qs_s], pass_suppression_db=silence_pass_suppression_db
            )
            out["qs_fer"] = qs_fer
        else:
            out["qs_esr_db"] = None
            out["qs_fer"] = None

        qq_s = np.repeat(reg == 0, spf)
        if np.sum(qq_s) >= spf:
            out["qq_output_power_dbfs"] = round(10.0 * math.log10(float(np.mean(est[qq_s] ** 2)) + 1e-12), 2)
        else:
            out["qq_output_power_dbfs"] = None

    return out
