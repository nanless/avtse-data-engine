"""Track B: Authentic Real-World Multi-Speaker Benchmark Discovery & Reference-Free Evaluation.

Supports:
  1. Direct discovery of local `RealSSA-Real` (`/aispeech-cfs/voiceprint/data/multimodal/RealSSA`),
     which already bundles `faces/`, `mouth/`, `landmarks/`, `references/`, `transcripts/`, `metadata.jsonl`.
  2. Bidirectional Visual-Bypass Detection (Real-2mix 2026 protocol): feeds the same 2-speaker mixture
     with Speaker A's video vs Speaker B's video and checks BOTH outputs against Speaker A/B voiceprints
     so a model that ignores video and always outputs the loudest voice is exposed immediately!
  3. Reference-Free 5-Dimension Evaluation for in-the-wild videos without clean GT:
     - Silent suppression (`silent_output_power_dbfs`, `silent_esr_db`, `qs_fer`, VAD false-alarm rate);
     - Target speaker fidelity (`sv_cos_target`, `sv_cos_interf_leak`, `speaker_margin`);
     - Optional ASR WER/CER (`Qwen3-ASR` / `FireRedASR2`), `DNSMOS-P808`, & `SAM-Audio Judge` hooks.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from avtse_curator.audio.onnx_models import l2_normalize
from avtse_curator.losses.metrics import _windowed_csr_and_fer_runs


@dataclass
class RealWorldTestItem:
    item_id: str
    corpus: str
    mixture_audio_path: str
    target_video_path: str | None = None
    target_transcript_gt: str | None = None
    target_pvad_gt_25hz: np.ndarray | None = None
    target_ref_audio_path: str | None = None
    interferer_ref_audio_paths: tuple[str, ...] = ()
    metadata: dict[str, Any] | None = None


def discover_realssa_real_items(
    realssa_root: str | Path,
    *,
    max_items: int | None = None,
) -> list[RealWorldTestItem]:
    """Discover real-world evaluation items from `realssa_real` / `RealSSA` `metadata.jsonl`."""
    root = Path(realssa_root)
    if not root.is_dir():
        return []
    # Prefer top-level metadata.jsonl over duplicate derived `views/` subdirectories
    all_meta = sorted(root.rglob("metadata.jsonl"))
    meta_files = [p for p in all_meta if "views" not in p.relative_to(root).parts] or all_meta
    items: list[RealWorldTestItem] = []

    def _resolve_rel(base: Path, raw_val: Any) -> str | None:
        if not raw_val:
            return None
        p = Path(str(raw_val))
        return str(p if p.is_absolute() else (base / p))

    for mf in meta_files:
        base = mf.parent
        with mf.open("r", encoding="utf-8", errors="ignore") as fp:
            for idx, line in enumerate(fp):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                mix_s = _resolve_rel(
                    base,
                    row.get("mixture_path") or row.get("audio_path") or row.get("mix_wav") or row.get("file_name"),
                )
                vid_s = _resolve_rel(
                    base,
                    row.get("video_path") or row.get("face_video") or row.get("face_path"),
                )
                ref_s = _resolve_rel(
                    base,
                    row.get("reference_file_name") or row.get("target_ref_audio_path"),
                )
                item_id = str(
                    row.get("inference_id")
                    or row.get("recording_key")
                    or row.get("id")
                    or row.get("utt_id")
                    or f"{base.name}_{idx:05d}"
                )
                transcript = (
                    row.get("recording_reference_text")
                    or row.get("transcript")
                    or row.get("text")
                )
                items.append(
                    RealWorldTestItem(
                        item_id=item_id,
                        corpus="realssa",
                        mixture_audio_path=mix_s or "",
                        target_video_path=vid_s,
                        target_transcript_gt=transcript,
                        target_ref_audio_path=ref_s,
                        metadata=row,
                    )
                )
                if max_items is not None and len(items) >= int(max_items):
                    return items
    return items


def compute_word_error_rate(hyp: str, ref: str) -> float:
    """Standard Levenshtein Word Error Rate (falls back to char-level for CJK strings without spaces)."""
    r_str, h_str = ref.strip(), hyp.strip()
    if not r_str:
        return 0.0 if not h_str else 1.0
    if " " not in r_str and any("\u4e00" <= ch <= "\u9fff" for ch in r_str):
        r_tok = [c for c in r_str if not c.isspace()]
        h_tok = [c for c in h_str if not c.isspace()]
    else:
        r_tok = r_str.lower().split()
        h_tok = h_str.lower().split()
    n, m = len(r_tok), len(h_tok)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if r_tok[i - 1] == h_tok[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return round(float(dp[n, m]) / float(max(1, n)), 4)


def evaluate_bidirectional_visual_bypass(
    est_for_a: np.ndarray,
    est_for_b: np.ndarray,
    ref_vp_a: np.ndarray,
    ref_vp_b: np.ndarray,
    sv_embedder: Callable[[np.ndarray], np.ndarray],
    *,
    min_target_cos: float = 0.45,
    min_margin: float = 0.15,
) -> dict[str, Any]:
    """Detect Visual Bypass (Real-2mix 2026 protocol) on a real 2-speaker mixture.

    A model passes `both_strict_pass` ONLY if feeding Video A extracts Speaker A (with positive margin
    over Speaker B) AND feeding Video B extracts Speaker B (with positive margin over Speaker A)!
    """
    vp_a = l2_normalize(np.asarray(ref_vp_a, dtype=np.float32))
    vp_b = l2_normalize(np.asarray(ref_vp_b, dtype=np.float32))
    e_a = l2_normalize(np.asarray(sv_embedder(est_for_a), dtype=np.float32))
    e_b = l2_normalize(np.asarray(sv_embedder(est_for_b), dtype=np.float32))

    cos_aa, cos_ab = float(np.dot(e_a, vp_a)), float(np.dot(e_a, vp_b))
    cos_bb, cos_ba = float(np.dot(e_b, vp_b)), float(np.dot(e_b, vp_a))
    margin_a = cos_aa - cos_ab
    margin_b = cos_bb - cos_ba
    pass_a = bool(cos_aa >= min_target_cos and margin_a >= min_margin)
    pass_b = bool(cos_bb >= min_target_cos and margin_b >= min_margin)
    # Visual bypass signature: both outputs collapse onto the same speaker!
    out_self_cos = float(np.dot(e_a, e_b))
    visual_bypass_suspected = bool((pass_a != pass_b) or (out_self_cos > 0.85 and float(np.dot(vp_a, vp_b)) < 0.65))
    return {
        "cos_estA_refA": round(cos_aa, 4),
        "cos_estA_refB": round(cos_ab, 4),
        "margin_A": round(margin_a, 4),
        "cos_estB_refB": round(cos_bb, 4),
        "cos_estB_refA": round(cos_ba, 4),
        "margin_B": round(margin_b, 4),
        "pass_A": pass_a,
        "pass_B": pass_b,
        "both_strict_pass": bool(pass_a and pass_b),
        "visual_bypass_suspected": visual_bypass_suspected,
    }


def evaluate_reference_free_real_episode(
    est_audio: np.ndarray,
    mixture_audio: np.ndarray,
    *,
    target_pvad_gt_25hz: np.ndarray | None = None,
    target_ref_vp: np.ndarray | None = None,
    interferer_ref_vps: list[np.ndarray] | None = None,
    sv_embedder: Callable[[np.ndarray], np.ndarray] | None = None,
    asr_transcriber: Callable[[np.ndarray], str] | None = None,
    target_transcript_gt: str | None = None,
    dnsmos_scorer: Any | None = None,
    samples_per_frame: int = 640,
) -> dict[str, Any]:
    """Reference-free 5-dimension evaluation for in-the-wild Track B recordings without clean GT."""
    est = np.asarray(est_audio, dtype=np.float64).reshape(-1)
    mix = np.asarray(mixture_audio, dtype=np.float64).reshape(-1)
    L = min(len(est), len(mix))
    est, mix = est[:L], mix[:L]
    spf = int(samples_per_frame)

    res: dict[str, Any] = {
        "silent_output_power_dbfs": None,
        "silent_esr_db": None,
        "quiet_csr": None,
        "fer": None,
        "sv_cos_target": None,
        "sv_cos_interf_leak_max": None,
        "speaker_margin": None,
        "asr_wer": None,
        "dnsmos_p808": None,
    }

    act_wav = est
    if target_pvad_gt_25hz is not None and len(target_pvad_gt_25hz) > 0:
        T_f = min(len(target_pvad_gt_25hz), L // spf)
        act_f = np.asarray(target_pvad_gt_25hz[:T_f], dtype=np.float32) > 0.5
        sil_f = ~act_f
        sil_s = np.repeat(sil_f, spf)
        act_s = np.repeat(act_f, spf)
        if np.any(act_s):
            act_wav = est[: T_f * spf][act_s]
        else:
            # 100% Target-Absent episode: do NOT run SV/ASR/DNSMOS on pure silence!
            act_wav = np.zeros(0, dtype=np.float64)
        if np.sum(sil_s) >= spf:
            est_sil = est[: T_f * spf][sil_s]
            mix_sil = mix[: T_f * spf][sil_s]
            pe = float(np.mean(est_sil**2)) + 1e-12
            pm = float(np.mean(mix_sil**2)) + 1e-12
            res["silent_output_power_dbfs"] = round(10.0 * math.log10(pe), 2)
            res["silent_esr_db"] = round(10.0 * math.log10(pm / pe), 2)
            csr, fer = _windowed_csr_and_fer_runs(est[: T_f * spf], mix[: T_f * spf], sil_f, spf=spf)
            res["quiet_csr"] = csr
            res["fer"] = fer

    if sv_embedder is not None and target_ref_vp is not None and len(act_wav) >= 1600:
        e_vec = l2_normalize(np.asarray(sv_embedder(act_wav.astype(np.float32)), dtype=np.float32))
        t_vec = l2_normalize(np.asarray(target_ref_vp, dtype=np.float32))
        c_tar = float(np.dot(e_vec, t_vec))
        res["sv_cos_target"] = round(c_tar, 4)
        if interferer_ref_vps:
            c_ints = [float(np.dot(e_vec, l2_normalize(np.asarray(iv, dtype=np.float32)))) for iv in interferer_ref_vps]
            max_i = max(c_ints)
            res["sv_cos_interf_leak_max"] = round(max_i, 4)
            res["speaker_margin"] = round(c_tar - max_i, 4)

    if asr_transcriber is not None and target_transcript_gt is not None and len(act_wav) >= 1600:
        hyp = asr_transcriber(act_wav.astype(np.float32))
        res["asr_wer"] = compute_word_error_rate(hyp, target_transcript_gt)

    if dnsmos_scorer is not None and len(act_wav) >= 800:
        # Per SLT 2026 REAL-TSE finding: report P.808 (LCC +0.489), NEVER use OVRL (LCC +0.003) as primary ranker!
        scores = dnsmos_scorer.score_clip(act_wav.astype(np.float32))
        res["dnsmos_p808"] = float(scores.p808)

    return res
