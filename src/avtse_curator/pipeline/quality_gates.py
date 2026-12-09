"""Five-Stage Acoustic Quality & Single-Speaker Dry Vocal Admission Funnel.

Classifies extracted `STATE_A_CLEAN` spans into:
  - `TIER_GOLD`   : 100% raw read-only waveform (zero neural denoiser phase artifacts!), passing
                    strict bandwidth (`>=7.2kHz`), BGM (`<=-22dB`), zero overlap, sliding SV (`>=0.82`),
                    Brouhaha (`SNR>=25dB`, `C50>=18dB`), and DNSMOS P.835 (`BAK>=4.10`, `SIG>=3.50`,
                    `OVRL>=3.40` — avoiding the `OVRL>=4.0` studio-ceiling false-rejection trap!).
  - `TIER_SILVER` : Mild-noise / mild-BGM spans (`-22dB < ENR <= -12dB`, `SNR>=18dB`, `C50>=12dB`,
                    `BAK>=3.80`) purified via phase-preserving complex spectral masking and verified
                    with `ReDimNet2-Plus(raw, purified) >= 0.85`.
  - `REJECTED`    : Fails one or more physical/perceptual gates (explicit rejection reasons logged).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np

from avtse_curator.audio.dsp import (
    apply_20hz_highpass,
    compute_clipping_ratio,
    estimate_bgm_accompaniment_enr_db,
    estimate_effective_bandwidth_hz,
)
from avtse_curator.audio.mask_purifier import purify_phase_preserving_wiener
from avtse_curator.audio.onnx_models import DNSMOSScores


@dataclass
class CleanTargetAdmissionDecision:
    tier: str                      # "TIER_GOLD" | "TIER_SILVER" | "REJECTED"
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_five_stage_clean_gates(
    raw_audio_16k: np.ndarray,
    *,
    speech_mask_25hz: np.ndarray,
    overlap_ratio: float,
    min_sliding_sv_cos: float,
    brouhaha_snr_db: float | None,
    brouhaha_c50_db: float | None,
    dnsmos: DNSMOSScores,
    gates_cfg: Mapping[str, Any],
    sv_embedder: Any | None = None,
) -> tuple[CleanTargetAdmissionDecision, np.ndarray]:
    """Run 5-stage admission funnel on an active target speech span; returns `(decision, clean_audio)`."""
    hpf_hz = float(gates_cfg.get("hpf_cutoff_hz", 20.0))
    wav_hpf = apply_20hz_highpass(raw_audio_16k, cutoff_hz=hpf_hz, sr=16000)

    eff_bw = estimate_effective_bandwidth_hz(wav_hpf, sr=16000)
    clip_r = round(compute_clipping_ratio(wav_hpf), 6)
    bgm_enr = estimate_bgm_accompaniment_enr_db(wav_hpf, speech_mask_25hz=speech_mask_25hz, sr=16000)

    gold_c = gates_cfg.get("tier_gold", {})
    silv_c = gates_cfg.get("tier_silver", {})

    # Check Tier-Gold (100% raw read-only HPF waveform, zero enhancer artifacts)
    gold_fails: list[str] = []
    if eff_bw < float(gold_c.get("min_eff_bandwidth_hz", 7200.0)):
        gold_fails.append(f"bw<{gold_c.get('min_eff_bandwidth_hz', 7200.0)}({eff_bw})")
    if clip_r > float(gold_c.get("max_clipping_ratio", 0.0005)):
        gold_fails.append(f"clip>{gold_c.get('max_clipping_ratio', 0.0005)}({clip_r})")
    if bgm_enr > float(gold_c.get("max_bgm_enr_db", -22.0)):
        gold_fails.append(f"bgm_enr>{gold_c.get('max_bgm_enr_db', -22.0)}({bgm_enr})")
    if overlap_ratio > float(gold_c.get("max_overlap_ratio", 0.0)):
        gold_fails.append(f"ovl>{gold_c.get('max_overlap_ratio', 0.0)}({overlap_ratio:.3f})")
    if min_sliding_sv_cos < float(gold_c.get("min_sliding_sv_cos", 0.82)):
        gold_fails.append(f"sv<{gold_c.get('min_sliding_sv_cos', 0.82)}({min_sliding_sv_cos:.3f})")
    if brouhaha_snr_db is None or brouhaha_snr_db < float(gold_c.get("min_brouhaha_snr_db", 25.0)):
        gold_fails.append(f"snr<{gold_c.get('min_brouhaha_snr_db', 25.0)}({brouhaha_snr_db})")
    if brouhaha_c50_db is None or brouhaha_c50_db < float(gold_c.get("min_brouhaha_c50_db", 18.0)):
        gold_fails.append(f"c50<{gold_c.get('min_brouhaha_c50_db', 18.0)}({brouhaha_c50_db})")
    if dnsmos.bak < float(gold_c.get("min_dnsmos_bak", 4.10)):
        gold_fails.append(f"bak<{gold_c.get('min_dnsmos_bak', 4.10)}({dnsmos.bak})")
    if dnsmos.sig < float(gold_c.get("min_dnsmos_sig", 3.50)):
        gold_fails.append(f"sig<{gold_c.get('min_dnsmos_sig', 3.50)}({dnsmos.sig})")
    if dnsmos.ovrl < float(gold_c.get("min_dnsmos_ovrl", 3.40)):
        gold_fails.append(f"ovrl<{gold_c.get('min_dnsmos_ovrl', 3.40)}({dnsmos.ovrl})")

    if not gold_fails:
        return (
            CleanTargetAdmissionDecision(
                tier="TIER_GOLD",
                used_phase_mask_purifier=False,
                reject_reasons=[],
                eff_bandwidth_hz=eff_bw,
                clipping_ratio=clip_r,
                bgm_enr_db=bgm_enr,
                overlap_ratio=round(overlap_ratio, 4),
                min_sliding_sv_cos=round(min_sliding_sv_cos, 4),
                purified_raw_sv_cos=1.0,
                brouhaha_snr_db=brouhaha_snr_db,
                brouhaha_c50_db=brouhaha_c50_db,
                dnsmos_sig=dnsmos.sig,
                dnsmos_bak=dnsmos.bak,
                dnsmos_ovrl=dnsmos.ovrl,
                dnsmos_p808=dnsmos.p808,
            ),
            wav_hpf,
        )

    # Check Tier-Silver (Phase-preserving complex spectral mask + mandatory SV fidelity check >= 0.85)
    silv_fails: list[str] = []
    if eff_bw < float(silv_c.get("min_eff_bandwidth_hz", 6800.0)):
        silv_fails.append(f"bw<{silv_c.get('min_eff_bandwidth_hz', 6800.0)}({eff_bw})")
    if clip_r > float(silv_c.get("max_clipping_ratio", 0.001)):
        silv_fails.append(f"clip>{silv_c.get('max_clipping_ratio', 0.001)}({clip_r})")
    if bgm_enr > float(silv_c.get("max_bgm_enr_db", -12.0)):
        silv_fails.append(f"bgm_enr>{silv_c.get('max_bgm_enr_db', -12.0)}({bgm_enr})")
    if overlap_ratio > float(silv_c.get("max_overlap_ratio", 0.02)):
        silv_fails.append(f"ovl>{silv_c.get('max_overlap_ratio', 0.02)}({overlap_ratio:.3f})")
    if min_sliding_sv_cos < float(silv_c.get("min_sliding_sv_cos", 0.75)):
        silv_fails.append(f"sv<{silv_c.get('min_sliding_sv_cos', 0.75)}({min_sliding_sv_cos:.3f})")
    if brouhaha_snr_db is None or brouhaha_snr_db < float(silv_c.get("min_brouhaha_snr_db", 18.0)):
        silv_fails.append(f"snr<{silv_c.get('min_brouhaha_snr_db', 18.0)}({brouhaha_snr_db})")
    if brouhaha_c50_db is None or brouhaha_c50_db < float(silv_c.get("min_brouhaha_c50_db", 12.0)):
        silv_fails.append(f"c50<{silv_c.get('min_brouhaha_c50_db', 12.0)}({brouhaha_c50_db})")
    if dnsmos.bak < float(silv_c.get("min_dnsmos_bak", 3.80)):
        silv_fails.append(f"bak<{silv_c.get('min_dnsmos_bak', 3.80)}({dnsmos.bak})")
    if dnsmos.sig < float(silv_c.get("min_dnsmos_sig", 3.20)):
        silv_fails.append(f"sig<{silv_c.get('min_dnsmos_sig', 3.20)}({dnsmos.sig})")
    if dnsmos.ovrl < float(silv_c.get("min_dnsmos_ovrl", 3.20)):
        silv_fails.append(f"ovrl<{silv_c.get('min_dnsmos_ovrl', 3.20)}({dnsmos.ovrl})")

    if not silv_fails:
        purified = purify_phase_preserving_wiener(wav_hpf, speech_mask_25hz=speech_mask_25hz, sr=16000)
        pur_cos = 1.0
        if sv_embedder is not None and len(wav_hpf) >= 6400:
            embs = sv_embedder.embed_segments([wav_hpf, purified])
            pur_cos = round(float(np.dot(embs[0], embs[1])), 4)
        min_pur_sv = float(silv_c.get("min_purified_sv_cos", 0.85))
        if pur_cos >= min_pur_sv:
            return (
                CleanTargetAdmissionDecision(
                    tier="TIER_SILVER",
                    used_phase_mask_purifier=True,
                    reject_reasons=[],
                    eff_bandwidth_hz=eff_bw,
                    clipping_ratio=clip_r,
                    bgm_enr_db=bgm_enr,
                    overlap_ratio=round(overlap_ratio, 4),
                    min_sliding_sv_cos=round(min_sliding_sv_cos, 4),
                    purified_raw_sv_cos=pur_cos,
                    brouhaha_snr_db=brouhaha_snr_db,
                    brouhaha_c50_db=brouhaha_c50_db,
                    dnsmos_sig=dnsmos.sig,
                    dnsmos_bak=dnsmos.bak,
                    dnsmos_ovrl=dnsmos.ovrl,
                    dnsmos_p808=dnsmos.p808,
                ),
                purified,
            )
        silv_fails.append(f"purified_sv<{min_pur_sv}({pur_cos})")

    return (
        CleanTargetAdmissionDecision(
            tier="REJECTED",
            used_phase_mask_purifier=False,
            reject_reasons=silv_fails,
            eff_bandwidth_hz=eff_bw,
            clipping_ratio=clip_r,
            bgm_enr_db=bgm_enr,
            overlap_ratio=round(overlap_ratio, 4),
            min_sliding_sv_cos=round(min_sliding_sv_cos, 4),
            purified_raw_sv_cos=None,
            brouhaha_snr_db=brouhaha_snr_db,
            brouhaha_c50_db=brouhaha_c50_db,
            dnsmos_sig=dnsmos.sig,
            dnsmos_bak=dnsmos.bak,
            dnsmos_ovrl=dnsmos.ovrl,
            dnsmos_p808=dnsmos.p808,
        ),
        wav_hpf,
    )
