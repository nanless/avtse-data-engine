"""Unit tests for Phase 2 (Dual-Track Benchmark, Visual Degradation/Matting, Neural/AED hooks, 4-Tier Borderline)
and Phase 3 (2026 Omni Borderline Judge & Dual-Blind Golden Test-Set Auditor).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from avtse_curator.audio.event_models import (
    FireRedVADAEDWrapper,
    measure_readonly_separation_residual_db,
)
from avtse_curator.audio.onnx_models import DNSMOSScores
from avtse_curator.benchmark import (
    build_frozen_longform_benchmark,
    evaluate_benchmark_directory,
    evaluate_bidirectional_visual_bypass,
    evaluate_reference_free_real_episode,
)
from avtse_curator.config import load_config
from avtse_curator.dataset import CleanSpeechClipItem
from avtse_curator.dataset.visual_degradation import (
    AlphaMattingOccluderBank,
    apply_compound_video_degradation,
)
from avtse_curator.omni import (
    OmniBorderlineJudge,
    OmniDualBlindBenchmarkAuditor,
    OmniModelEndpoint,
    OpenAICompatibleOmniClient,
    parse_omni_judge_json,
)
from avtse_curator.omni.prompts import AVTSE_OMNI_JUDGE_SYSTEM_PROMPT
from avtse_curator.pipeline.quality_gates import VisualSpanGateMetrics, evaluate_five_stage_clean_gates
from avtse_curator.visual.asd_sync import ASDSyncScores
from avtse_curator.visual.neural_asd import NeuralASDAndSyncScorer
from avtse_curator.visual.occlusion_models import BiSeNetLipOcclusionDetector, HeadPoseYawEstimator


def test_phase2_frozen_benchmark_bit_reproducible_and_evaluator_buckets(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    pool = []
    for i in range(3):
        t = np.arange(100 * 640, dtype=np.float32) / 16000.0
        wav = (0.18 * np.sin(2 * np.pi * (150 + 45 * i) * t)).astype(np.float32)
        face = rng.integers(50, 210, size=(100, 112, 112, 3), dtype=np.uint8)
        sil = np.stack([np.full((112, 112, 3), 60 + 5 * k, dtype=np.uint8) for k in range(12)], axis=0)
        pool.append(CleanSpeechClipItem(f"c{i}", f"spk{i}", face, wav, silent_face_rgb=sil, brouhaha_c50_db=28.0))

    bcounts = {
        "A1_standard_4state": 1,
        "A2_zero_target_silence": 1,
        "A3_post_lock_occlusion": 1,
        "A6_wild_compound_stress": 1,
    }
    c1 = build_frozen_longform_benchmark(
        pool, out_dir=tmp_path / "b1", bucket_counts=bcounts, duration_override_s=10.0, seed=777
    )
    c2 = build_frozen_longform_benchmark(
        pool, out_dir=tmp_path / "b2", bucket_counts=bcounts, duration_override_s=10.0, seed=777
    )
    assert c1["total_episodes"] == 4
    # Deterministic bit-identical manifest SHA-256 across independent builds!
    assert c1["manifest_sha256"] == c2["manifest_sha256"]

    # Evaluate raw mixture passthrough baseline (SI-SDRi == 0.0 on active buckets!)
    rep = evaluate_benchmark_directory(tmp_path / "b1", out_json=tmp_path / "eval_base.json")
    assert rep["total_episodes"] == 4
    assert rep["by_bucket"]["A1_standard_4state"]["active_si_sdri_db"] == 0.0
    assert rep["by_bucket"]["A2_zero_target_silence"]["active_si_sdri_db"] is None
    assert rep["by_bucket"]["A2_zero_target_silence"]["fer"] is not None


def test_phase2_bidirectional_visual_bypass_and_reference_free_metrics() -> None:
    rng = np.random.default_rng(5)
    q, _ = np.linalg.qr(rng.standard_normal((192, 3)))
    vp_a, vp_b = q[:, 0].astype(np.float32), q[:, 1].astype(np.float32)

    # Mock embedder returning vp_a if mean > 0 else vp_b
    def _mock_sv(w: np.ndarray) -> np.ndarray:
        return vp_a if float(np.mean(w)) >= 0.0 else vp_b

    # Case 1: True separator extracts A for Video A and B for Video B
    good = evaluate_bidirectional_visual_bypass(
        np.ones(16000, dtype=np.float32), -np.ones(16000, dtype=np.float32), vp_a, vp_b, _mock_sv
    )
    assert good["both_strict_pass"] is True and good["visual_bypass_suspected"] is False

    # Case 2: Visual-bypass model ignores video and outputs A for BOTH videos!
    bypass = evaluate_bidirectional_visual_bypass(
        np.ones(16000, dtype=np.float32), np.ones(16000, dtype=np.float32), vp_a, vp_b, _mock_sv
    )
    assert bypass["both_strict_pass"] is False and bypass["visual_bypass_suspected"] is True

    # Reference-free evaluation with ASR WER + speaker margin + silent suppression
    pvad = np.zeros(50, dtype=np.float32)
    pvad[:25] = 1.0
    est = np.zeros(50 * 640, dtype=np.float32)
    est[: 25 * 640] = 0.2
    mix = np.full(50 * 640, 0.2, dtype=np.float32)
    rf = evaluate_reference_free_real_episode(
        est,
        mix,
        target_pvad_gt_25hz=pvad,
        target_ref_vp=vp_a,
        interferer_ref_vps=[vp_b],
        sv_embedder=_mock_sv,
        asr_transcriber=lambda _: "hello world",
        target_transcript_gt="hello world",
    )
    assert rf["asr_wer"] == 0.0
    assert rf["speaker_margin"] == 1.0
    assert rf["fer"] == 0.0


def test_phase2_video_degradation_rgba_matting_occlusion_aed_and_borderline_tier(tmp_path: Path) -> None:
    rng = np.random.default_rng(33)
    vid = rng.integers(50, 200, size=(30, 112, 112, 3), dtype=np.uint8)
    deg = apply_compound_video_degradation(vid, rng)
    assert deg.shape == vid.shape and deg.dtype == np.uint8

    # Create a real RGBA PNG cutout and verify eye region [0 : 56] stays 100% untouched!
    occ_dir = tmp_path / "occluders"
    occ_dir.mkdir()
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    cv2.circle(rgba, (32, 32), 26, (40, 90, 180, 255), -1)
    cv2.imwrite(str(occ_dir / "cup_01.png"), rgba)
    bank = AlphaMattingOccluderBank(occ_dir, split="all")
    assert len(bank) == 1
    out_v, sev = bank.apply_real_rgba_occlusion(vid, rng, start_frame=6, end_frame=24, occlusion_type=2)
    assert sev >= 0.35
    assert np.array_equal(out_v[6:24, :56], vid[6:24, :56])  # Upper-face eye band 100% intact!

    # BiSeNet fallback + HeadPoseYawEstimator + FireRedVAD fallback + Read-Only residual probe + NeuralASD fusion
    det = BiSeNetLipOcclusionDetector(None)
    assert det._classify_lip_pixel_ratio(0.01)[0] == 2
    assert det._classify_lip_pixel_ratio(0.25)[0] == 0
    kps_side = np.array([[38.3, 46.7], [73.5, 46.5], [70.0, 66.7], [52.0, 87.4], [72.0, 87.2]], dtype=np.float32)
    assert abs(HeadPoseYawEstimator.estimate_yaw_deg_from_kps5(kps_side)) >= 50.0

    wav = (rng.standard_normal(32000) * 0.1).astype(np.float32)
    aed = FireRedVADAEDWrapper(None).score_clip(wav)
    assert aed.backend == "swipe_fallback"
    res_probe = measure_readonly_separation_residual_db(wav, lambda w: (w * 0.9, w * 0.1))
    assert res_probe["residual_to_target_db"] < -15.0

    base_asd = ASDSyncScores(
        np.full(20, 0.25, np.float32),
        np.zeros(20, np.float32),
        np.full(20, 0.30, np.float32),
        np.full(20, 0.50, np.float32),
        static_lip_voiceover=True,
    )
    fused = NeuralASDAndSyncScorer.fuse_neural_and_heuristic_scores(
        base_asd, neural_asd_25hz=np.full(20, 0.90, np.float32), neural_sync_25hz=np.full(20, 0.88, np.float32)
    )
    assert fused.static_lip_voiceover is False and float(fused.p_asd_target.mean()) > 0.70

    # 4-tier BORDERLINE_REVIEW routing on soft-only uncertainty
    cfg = dict(load_config().get("quality_gates"))
    cfg["enable_borderline_tier"] = True
    dec_bl, _ = evaluate_five_stage_clean_gates(
        (rng.standard_normal(48000) * 0.14).astype(np.float32),
        speech_mask_25hz=np.ones(75, dtype=bool),
        overlap_ratio=0.0,
        min_sliding_sv_cos=0.39,  # Soft borderline SV (between 0.36 and 0.42)
        brouhaha_snr_db=18.0,
        brouhaha_c50_db=12.0,
        dnsmos=DNSMOSScores(3.2, 3.0, 2.9, 3.1),
        gates_cfg=cfg,
        visual_metrics=VisualSpanGateMetrics(),
    )
    assert dec_bl.tier == "BORDERLINE_REVIEW"


def test_phase3_omni_prompt_parsing_payload_and_dual_blind_auditor(tmp_path: Path) -> None:
    # Handles <think>...</think> reasoning wrapper emitted by WeMM-Video / Qwen Thinking!
    raw_resp = (
        "<think>Target speaks naturally with mild room reverb, lips match audio, hand briefly covers mouth.</think>\n"
        '```json\n{"admit_as_clean_target": true, "confidence": 0.92, "is_av_synced": true, '
        '"is_dubbing_or_voiceover": false, "has_crosstalk_or_speaker_switch": false, '
        '"has_loud_bgm_or_percussion": false, "has_non_vocal_lip_motion": false, '
        '"has_real_lip_occlusion": true, "occlusion_object": "hand", '
        '"post_lock_occluded_monologue": true, "natural_reverb_level": "moderate", '
        '"language": "zh", "scene_summary_zh": "室内会议室单人中文发言，中途短暂抬手挡嘴但持续说话", '
        '"reject_reason_if_any": "none"}\n```'
    )
    parsed = parse_omni_judge_json(raw_resp)
    assert parsed["admit_as_clean_target"] is True
    assert parsed["occlusion_object"] == "hand"
    assert parsed["post_lock_occluded_monologue"] is True
    assert "目标身份一致性" in AVTSE_OMNI_JUDGE_SYSTEM_PROMPT
    assert "没有目标人物开口" in AVTSE_OMNI_JUDGE_SYSTEM_PROMPT

    # Payload builder encodes frames + audio cleanly without requiring live network
    client = OpenAICompatibleOmniClient(OmniModelEndpoint("wemm", "http://127.0.0.1:8000/v1", "tencent/WeMM-Video-9B"))
    payload = client.build_chat_payload(
        system_prompt="sys",
        user_prompt="usr",
        frames_rgb=np.zeros((25, 112, 112, 3), dtype=np.uint8),
        wav_bytes=b"RIFFdemo",
    )
    types = [p["type"] for p in payload["messages"][1]["content"]]
    assert "image_url" in types and "input_audio" in types and types[-1] == "text"

    # Dual-blind auditor: clip_agree -> consensus_admit; clip_disagree -> human_review_queue!
    class _StubClient:
        def __init__(self, answers: dict[str, bool]) -> None:
            self.answers = answers
            self.endpoint = OmniModelEndpoint("stub", "http://stub", "stub-omni")

        def infer_text(self, *, user_prompt: str, **_: object) -> str:
            admit = any((k in user_prompt and v) for k, v in self.answers.items())
            return json.dumps({"admit_as_clean_target": admit, "confidence": 0.90, "scene_summary_zh": "ok"})

    j1 = OmniBorderlineJudge(_StubClient({"clip_agree": True, "clip_disagree": True}), model_label="WeMM-Video-9B")
    j2 = OmniBorderlineJudge(_StubClient({"clip_agree": True, "clip_disagree": False}), model_label="Qwen3.8-Omni-Flash")
    aud = OmniDualBlindBenchmarkAuditor(j1, j2)
    rep = aud.audit_batch(
        [
            {"clip_key": "clip_agree", "frames_rgb": None, "audio_16k": None, "duration_s": 5.0},
            {"clip_key": "clip_disagree", "frames_rgb": None, "audio_16k": None, "duration_s": 5.0},
        ],
        out_json=tmp_path / "dual_audit.json",
    )
    assert rep["consensus_admit_count"] == 1
    assert rep["human_review_count"] == 1
    assert (tmp_path / "dual_audit.json").is_file()


def test_phase3_omni_media_modes_payload(tmp_path: Path) -> None:
    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42demo")
    endpoint = OmniModelEndpoint(
        "gemini", "http://stub/v1", "gemini-3.8-flash", media_mode="video_url"
    )
    client = OpenAICompatibleOmniClient(endpoint)
    payload = client.build_chat_payload(system_prompt="sys", user_prompt="usr", mp4_path=mp4)
    types = [p["type"] for p in payload["messages"][1]["content"]]
    assert "video_url" in types and types[-1] == "text"
    try:
        client.build_chat_payload(system_prompt="sys", user_prompt="usr")
    except ValueError as exc:
        assert "mp4_path" in str(exc)
    else:
        raise AssertionError("video_url mode must reject a missing mp4_path")


def test_phase3_omni_cli_video_url_wires_mp4(tmp_path: Path, monkeypatch) -> None:
    import sys

    import pyarrow as pa
    import pyarrow.parquet as pq

    from avtse_curator import cli as cli_mod
    from avtse_curator.omni.client import OpenAICompatibleOmniClient as _Client

    assets = tmp_path / "assets"
    assets.mkdir()
    np.savez(
        assets / "clip.borderline.npz",
        face_rgb=np.zeros((5, 112, 112, 3), dtype=np.uint8),
    )
    (assets / "clip.borderline.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42demo")
    pq.write_table(
        pa.table(
            {
                "clip_key": ["clip"],
                "clean_tier": ["BORDERLINE_REVIEW"],
                "asset_pack": ["clip.borderline.npz"],
                "clean_span_sec": [1.0],
                "duration_s": [1.0],
                "reject_reasons_json": ["[]"],
                "brouhaha_c50_db": [20.0],
            }
        ),
        tmp_path / "curated.parquet",
    )
    out_json = tmp_path / "omni.json"
    captured: dict[str, object] = {}

    def fake_infer_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        frames_rgb=None,
        wav_bytes=None,
        mp4_path=None,
        **_: object,
    ) -> str:
        captured["mp4_path"] = mp4_path
        captured["payload"] = self.build_chat_payload(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            frames_rgb=frames_rgb,
            wav_bytes=wav_bytes,
            mp4_path=mp4_path,
        )
        return json.dumps({"admit_as_clean_target": True, "confidence": 0.9, "scene_summary_zh": "ok"})

    monkeypatch.setattr(_Client, "infer_text", fake_infer_text)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "avtse-omni-audit",
            "--parquet",
            str(tmp_path / "curated.parquet"),
            "--assets-dir",
            str(assets),
            "--primary-url",
            "http://stub/v1",
            "--primary-model",
            "stub-omni",
            "--media-mode",
            "video_url",
            "--out-json",
            str(out_json),
        ],
    )
    cli_mod.main_omni_audit()
    assert str(captured["mp4_path"]).endswith("clip.borderline.mp4")
    payload = captured["payload"]
    assert isinstance(payload, dict)
    types = [p["type"] for p in payload["messages"][1]["content"]]
    assert "video_url" in types
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["verdicts"][0]["admit_as_clean_target"] is True
