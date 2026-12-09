"""Long-Form AV-TSE Evaluation Metrics: Active SI-SDRi/SDR & Silent Suppression (`FER`, `CSR`, `ESR_dB`)."""
from __future__ import annotations

import math

import numpy as np


def compute_si_sdr_db(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    """Scale-Invariant SDR (dB) strictly evaluated on active target speech intervals (`||ref|| > 0`)."""
    s = np.asarray(ref, dtype=np.float64).reshape(-1)
    sh = np.asarray(est, dtype=np.float64).reshape(-1)
    s = s - np.mean(s)
    sh = sh - np.mean(sh)
    s_energy = float(np.sum(s**2))
    if s_energy < eps:
        raise ValueError("SI-SDR is mathematically undefined on silent zero-energy target references")
    alpha = float(np.dot(sh, s)) / (s_energy + eps)
    s_tar = alpha * s
    e_noise = sh - s_tar
    return float(10.0 * math.log10((float(np.sum(s_tar**2)) + eps) / (float(np.sum(e_noise**2)) + eps)))


def compute_scale_sensitive_sdr_db(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    s = np.asarray(ref, dtype=np.float64).reshape(-1)
    sh = np.asarray(est, dtype=np.float64).reshape(-1)
    num = float(np.sum(s**2))
    den = float(np.sum((sh - s) ** 2)) + eps
    return float(10.0 * math.log10((num + eps) / den))


def evaluate_longform_avtse_episode(
    est_audio: np.ndarray,
    target_audio: np.ndarray,
    mixture_audio: np.ndarray,
    target_pvad_25hz: np.ndarray,
    *,
    samples_per_frame: int = 640,
    silence_pass_suppression_db: float = 25.0,
) -> dict[str, float | None]:
    """Evaluate both active extraction fidelity (`SQ+SS`) and silent crosstalk suppression (`QS+QQ`).

    Metrics returned:
      - `active_si_sdri_db`         : SI-SDR improvement over raw mixture on active frames.
      - `active_sdr_db`             : Scale-sensitive SDR on active frames.
      - `silent_output_power_dbfs`  : Mean output energy `10*log10(mean(y_hat^2))` on `QS+QQ` frames.
      - `silent_esr_db`             : Energy Suppression Ratio `10*log10(||x_mix||^2 / ||y_hat||^2)`
                                      measuring how many dB interfering speech/noise was attenuated!
      - `quiet_csr`                 : Correct Suppression Rate — fraction of 1-second silent windows
                                      attenuated by `>= silence_pass_suppression_db` (default 25 dB).
      - `fer`                       : False Extraction Rate (`1.0 - quiet_csr`).
    """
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

        # Windowed 1.0s (16000-sample) False Extraction Rate (FER) & Correct Suppression Rate (CSR)
        win = 16000
        n_w = max(1, len(est_sil) // win)
        passed = 0
        for w_i in range(n_w):
            ew = est_sil[w_i * win : (w_i + 1) * win]
            mw = mix_sil[w_i * win : (w_i + 1) * win]
            if ew.size == 0:
                continue
            pe = float(np.mean(ew**2)) + 1e-12
            pm = float(np.mean(mw**2)) + 1e-12
            att_db = 10.0 * math.log10(pm / pe)
            if att_db >= float(silence_pass_suppression_db) or (10.0 * math.log10(pe) <= -55.0):
                passed += 1
        quiet_csr = round(passed / float(n_w), 4)
        fer = round(1.0 - quiet_csr, 4)

    return {
        "active_si_sdri_db": active_si_sdri,
        "active_sdr_db": active_sdr,
        "silent_output_power_dbfs": silent_dbfs,
        "silent_esr_db": silent_esr_db,
        "quiet_csr": quiet_csr,
        "fer": fer,
    }
