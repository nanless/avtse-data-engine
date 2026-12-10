"""Regression tests for Phase 0 fixes: A/V alignment guard, natural-reverb self-consistency,
eye/cheek occlusion fix, tail-window coverage, fixed Parquet schema, vectorized loss & occlusion metrics.
"""
from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import soundfile as sf
import torch

from avtse_curator.audio.dsp import estimate_bgm_accompaniment_enr_db
from avtse_curator.audio.onnx_models import DNSMOSScores
from avtse_curator.config import load_config
from avtse_curator.dataset import (
    OCCLUSION_BLACKOUT,
    OCCLUSION_FREEZE,
    OCCLUSION_SOURCE_DROPOUT,
    CleanSpeechClipItem,
    LongFormAVTSEDataset,
    collate_avtse_batch,
    estimate_rt60_from_c50_db,
    load_curated_asset_pool,
    palindrome_loop_frames,
)
from avtse_curator.io.corpus_adapters import LongFormDialogCorpusAdapter, detect_hard_shot_cuts
from avtse_curator.losses.metrics import evaluate_longform_avtse_episode
from avtse_curator.losses.silence_aware_loss import (
    InferenceSilenceGateAndMemoryAnchor,
    SilenceAwareAVTSELoss,
)
from avtse_curator.pipeline.curator_worker import CURATED_PARQUET_SCHEMA
from avtse_curator.pipeline.quality_gates import VisualSpanGateMetrics, evaluate_five_stage_clean_gates
from avtse_curator.visual.cropper import (
    OCCLUSION_NONE,
    OCCLUSION_TURN_AWAY,
    _detect_crop_lip_occlusion,
)


def test_phase0_seg_invalid_rejected_and_missing_brouhaha_blocked_from_gold() -> None:
    cfg = load_config().get("quality_gates")
    rng = np.random.default_rng(123)
    wav = (rng.standard_normal(48000).astype(np.float32) * 0.14)
    mask = np.ones(75, dtype=bool)
    dns = DNSMOSScores(3.6, 4.0, 3.4, 3.7)

    # 1. Unextractable fragmented span (`segment_reject_code='silent_or_short_speech'`) MUST be REJECTED!
    dec_frag, _ = evaluate_five_stage_clean_gates(
        wav,
        speech_mask_25hz=mask,
        raw_vad_mask_25hz=mask,
        overlap_ratio=0.0,
        min_sliding_sv_cos=0.78,
        brouhaha_snr_db=22.0,
        brouhaha_c50_db=18.0,
        dnsmos=dns,
        gates_cfg=cfg,
        visual_metrics=VisualSpanGateMetrics(segment_reject_code="silent_or_short_speech"),
    )
    assert dec_frag.tier == "REJECTED"
    assert "insufficient_clean_span" in dec_frag.reject_reasons

    # 2. Missing Brouhaha SNR (`None`) MUST NOT silently promote to TIER_GOLD!
    dec_no_br, _ = evaluate_five_stage_clean_gates(
        wav,
        speech_mask_25hz=mask,
        raw_vad_mask_25hz=mask,
        overlap_ratio=0.0,
        min_sliding_sv_cos=0.80,
        brouhaha_snr_db=None,
        brouhaha_c50_db=None,
        dnsmos=dns,
        gates_cfg=cfg,
    )
    assert dec_no_br.tier == "TIER_SILVER"


def test_phase0_cropper_ignores_eyes_glasses_and_catches_real_profile_yaw() -> None:
    # Realistic face crop: warm skin everywhere, DARK eyes/eyebrows/glasses in y=[0.34H:0.49H]
    crop = np.full((112, 112, 3), [195, 155, 130], dtype=np.uint8)
    crop[38:54, 24:50] = [25, 22, 20]  # Dark left eye + glasses frame
    crop[38:54, 62:88] = [25, 22, 20]  # Dark right eye + glasses frame
    frontal_kps = np.array(
        [[38.3, 46.7], [73.5, 46.5], [56.0, 66.7], [41.5, 87.4], [70.7, 87.2]], dtype=np.float32
    )
    ot, sev = _detect_crop_lip_occlusion(crop, frontal_kps)
    assert ot == OCCLUSION_NONE and sev == 0.0

    # 55+ deg profile turn: nose shifted strongly past right-eye axis (previously unreachable with 0.64 2D ratio!)
    profile_kps = np.array(
        [[38.3, 46.7], [73.5, 46.5], [70.5, 66.7], [52.0, 87.4], [72.0, 87.2]], dtype=np.float32
    )
    ot_p, sev_p = _detect_crop_lip_occlusion(crop, profile_kps)
    assert ot_p == OCCLUSION_TURN_AWAY and sev_p >= 0.90


def test_phase0_longform_dialog_covers_tail_and_l1_shot_cut_detects_natural_scene_cut(tmp_path: Path) -> None:
    # Write a 7.2s video; with window=3.0s, hop=3.0s, old formula dropped the trailing 4.2s -> 1 window only!
    mp4_p = tmp_path / "dialog_tail.mp4"
    container = av.open(str(mp4_p), mode="w")
    vs = container.add_stream("mpeg4", rate=25)
    vs.width, vs.height, vs.pix_fmt = 96, 64, "yuv420p"
    for i in range(180):  # 7.2s @ 25fps
        img = np.full((64, 96, 3), (i * 3) % 255, dtype=np.uint8)
        for pkt in vs.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
            container.mux(pkt)
    for pkt in vs.encode():
        container.mux(pkt)
    container.close()

    adapter = LongFormDialogCorpusAdapter(tmp_path, corpus_name="candor", window_sec=3.0, hop_sec=3.0, shm_dir=tmp_path)
    items = adapter.list_items()
    # 0-3s, 3-6s, and trailing 4.2-7.2s (previously dropped!) -> must have >= 3 windows covering end >= 7.0s
    assert len(items) >= 3
    assert max(it.window_end_sec or 0.0 for it in items) >= 7.0

    # Multi-color natural-spectrum scene cut (old L2 normalize made bc > 1.0 -> bhatt = 0.0 -> missed cut!)
    rng = np.random.default_rng(7)
    shot1 = np.zeros((30, 64, 64, 3), dtype=np.uint8)
    shot1[:, :, :, 0] = rng.integers(180, 250, size=(30, 64, 64))
    shot1[:, :, :, 1] = rng.integers(80, 170, size=(30, 64, 64))
    shot1[:, :, :, 2] = rng.integers(20, 70, size=(30, 64, 64))
    shot2 = np.zeros((30, 64, 64, 3), dtype=np.uint8)
    shot2[:, :, :, 0] = rng.integers(10, 60, size=(30, 64, 64))
    shot2[:, :, :, 1] = rng.integers(90, 180, size=(30, 64, 64))
    shot2[:, :, :, 2] = rng.integers(190, 255, size=(30, 64, 64))
    spans = detect_hard_shot_cuts(np.concatenate([shot1, shot2], axis=0))
    assert spans == [(0, 30), (30, 60)]


def test_phase0_preserve_full_reverb_collar_epoch_salt_and_full_ta() -> None:
    assert 0.30 <= estimate_rt60_from_c50_db(6.0) <= 0.70

    # K=2 palindrome must NOT produce adjacent duplicate frames [A, B, B, A]
    two = np.stack([np.full((16, 16, 3), 50, dtype=np.uint8), np.full((16, 16, 3), 150, dtype=np.uint8)])
    looped2 = palindrome_loop_frames(two, target_len=10)
    diffs2 = np.mean(np.abs(looped2[1:].astype(np.float32) - looped2[:-1].astype(np.float32)), axis=(1, 2, 3))
    assert float(np.min(diffs2)) > 50.0

    rng = np.random.default_rng(42)
    pool = []
    for i in range(3):
        t = np.arange(100 * 640, dtype=np.float32) / 16000.0
        wav = (0.18 * np.sin(2 * np.pi * (160 + 40 * i) * t)).astype(np.float32)
        face = rng.integers(40, 210, size=(100, 112, 112, 3), dtype=np.uint8)
        sil = np.stack([np.full((112, 112, 3), 50 + 5 * k, dtype=np.uint8) for k in range(12)], axis=0)
        pool.append(CleanSpeechClipItem(f"c_{i}", f"spk_{i}", face, wav, silent_face_rgb=sil, brouhaha_c50_db=28.0))

    # 1. preserve_full reverb policy + reverb_tail_collar_25hz + zero GT on silent frames
    mix_cfg = {
        "episode_min_s": 16.0,
        "episode_max_s": 16.0,
        "post_lock_occlusion_prob": 1.0,
        "rir": {"enabled": True, "reverb_target_policy": "preserve_full", "rt60_range_s": [0.35, 0.55]},
    }
    ds = LongFormAVTSEDataset(pool, mix_cfg=mix_cfg, epoch_length=8, seed=2026, mode="train_dynamic")
    ep0_e0 = ds[0]
    ds.set_epoch(1)
    ep0_e1 = ds[0]
    assert not torch.allclose(ep0_e0["mixture_audio"], ep0_e1["mixture_audio"])

    # eval_deterministic ignores set_epoch
    ds_eval = LongFormAVTSEDataset(pool, mix_cfg=mix_cfg, epoch_length=4, seed=2026, mode="eval_deterministic")
    ev0 = ds_eval[0]
    ds_eval.set_epoch(99)
    ev1 = ds_eval[0]
    assert torch.allclose(ev0["mixture_audio"], ev1["mixture_audio"])

    # Check reverb_tail_collar and batch collation keys
    assert bool(ep0_e0["target_used_synthetic_rir"].item()) is True
    assert int(ep0_e0["reverb_tail_collar_25hz"].sum().item()) >= 4
    sil_m = np.repeat(ep0_e0["target_pvad"].numpy() == 0.0, 640)
    assert float(np.max(np.abs(ep0_e0["target_audio"].numpy()[sil_m]))) == 0.0

    # Check DROPOUT never emits half_occlusion (1) or full_occlusion (2)
    for k in range(8):
        ep = ds[k]
        osrc = ep["occlusion_source_25hz"].numpy()
        otype = ep["occlusion_type_25hz"].numpy()
        drop_m = osrc == OCCLUSION_SOURCE_DROPOUT
        if np.any(drop_m):
            assert set(np.unique(otype[drop_m]).tolist()).issubset({OCCLUSION_BLACKOUT, OCCLUSION_FREEZE})

    batch = collate_avtse_batch([ep0_e0, ep0_e1])
    assert "target_used_synthetic_rir" in batch and batch["target_used_synthetic_rir"].shape == (2,)
    assert "reverb_tail_collar_25hz" in batch and batch["reverb_tail_collar_25hz"].shape == batch["target_pvad"].shape

    # 2. Full Target-Absent (0% speaking) episode support
    ds_ta = LongFormAVTSEDataset(
        pool,
        mix_cfg={**mix_cfg, "full_ta_episode_prob": 1.0},
        epoch_length=2,
        seed=7,
    )
    ep_ta = ds_ta[0]
    assert float(ep_ta["target_pvad"].sum().item()) == 0.0
    assert float(ep_ta["target_audio"].abs().max().item()) == 0.0


def test_phase0_load_curated_asset_pool_preserves_c50_and_occlusion_and_isolates_neg(tmp_path: Path) -> None:
    face = np.full((30, 112, 112, 3), 120, dtype=np.uint8)
    sil = np.full((12, 112, 112, 3), 90, dtype=np.uint8)
    wav = np.zeros(30 * 640, dtype=np.float32) + 0.05
    occ_t = np.zeros(30, dtype=np.uint8)
    occ_t[15:25] = 2
    occ_s = np.where(occ_t > 0, 0.92, 0.0).astype(np.float32)

    sf.write(str(tmp_path / "c1.target.wav"), wav, 16000, subtype="PCM_16")
    np.savez_compressed(
        str(tmp_path / "c1.npz"),
        is_clean_target=np.array(True),
        group_id=np.array("spk_A"),
        face_rgb=face,
        silent_face_rgb=sil,
        brouhaha_c50_db=np.array(8.4, dtype=np.float32),
        occlusion_type_25hz=occ_t,
        occlusion_severity_25hz=occ_s,
    )
    # Negative-only asset MUST enter silent_by_spk but NEVER clean_pool
    np.savez_compressed(
        str(tmp_path / "c2.neg.npz"),
        is_clean_target=np.array(False),
        group_id=np.array("spk_A"),
        silent_face_rgb=sil,
    )
    pool, sil_map = load_curated_asset_pool(tmp_path)
    assert len(pool) == 1
    assert pool[0].brouhaha_c50_db is not None and abs(pool[0].brouhaha_c50_db - 8.4) < 1e-3
    assert pool[0].real_occlusion_type_25hz is not None and int(pool[0].real_occlusion_type_25hz[20]) == 2
    assert len(sil_map["spk_A"]) == 2


def test_phase0_vectorized_loss_anchored_memory_and_occlusion_bucket_metrics() -> None:
    crit = SilenceAwareAVTSELoss()
    B, T_f = 2, 100
    T_s = T_f * 640
    t = torch.arange(T_s, dtype=torch.float32) / 16000.0
    tar = torch.zeros((B, T_s))
    tar[:, : 50 * 640] = 0.2 * torch.sin(2 * np.pi * 220.0 * t[: 50 * 640])
    mix = tar + 0.1 * torch.randn((B, T_s))
    est = (tar + 0.01 * torch.randn((B, T_s))).requires_grad_(True)
    pvad = torch.zeros((B, T_f))
    pvad[:, :50] = 1.0
    collar = torch.zeros((B, T_f), dtype=torch.bool)
    collar[:, 50:56] = True
    out = crit(est, tar, mix, pvad, reverb_tail_collar_25hz=collar)
    # Normalized silent soft-floor loss MUST be >= 0.0 dB!
    assert float(out["loss_silent_energy"].item()) >= 0.0
    out["loss"].backward()
    assert est.grad is not None and torch.all(torch.isfinite(est.grad))

    # Anchored memory refuses update during overlap or occlusion and blends immutable initial anchor
    gate = InferenceSilenceGateAndMemoryAnchor(anchor_weight=0.50)
    m0 = torch.tensor([1.0, 0.0, 0.0])
    cand = torch.tensor([0.0, 1.0, 0.0])
    assert torch.allclose(
        gate.update_anchored_speaker_memory(m0, cand, frame_pvad_prob=0.95, face_visible=True, overlap_prob=0.50), m0
    )
    assert torch.allclose(
        gate.update_anchored_speaker_memory(m0, cand, frame_pvad_prob=0.95, face_visible=True, occlusion_severity=0.80), m0
    )
    m_cur = m0.clone()
    for _ in range(50):
        m_cur = gate.update_anchored_speaker_memory(
            m_cur, cand, frame_pvad_prob=0.95, face_visible=True, initial_anchor_vec=m0
        )
    # 50% immutable initial anchor keeps cosine to original anchor high even after 50 updates!
    assert float(torch.dot(m_cur, m0).item()) > 0.70

    # Metrics: valid_frames_25hz truncation + occlusion buckets (0-2s, 2-5s, >5s)
    T_eval = 250  # 10.0s
    t_np = np.arange(T_eval * 640, dtype=np.float32) / 16000.0
    tar_np = (0.20 * np.sin(2 * np.pi * 200.0 * t_np)).astype(np.float32)
    mix_np = (tar_np + 0.15 * np.sin(2 * np.pi * 370.0 * t_np)).astype(np.float32)
    pvad_np = np.ones(T_eval, dtype=np.float32)
    occ_t = np.zeros(T_eval, dtype=np.int64)
    occ_t[50:200] = 2  # 6.0s occlusion
    occ_el = np.zeros(T_eval, dtype=np.float32)
    occ_el[50:200] = np.arange(1, 151, dtype=np.float32) / 25.0
    # Append 20 frames of fake padded silence; valid_frames_25hz=250 must ignore padding!
    res = evaluate_longform_avtse_episode(
        np.pad(tar_np, (0, 20 * 640)),
        np.pad(tar_np, (0, 20 * 640)),
        np.pad(mix_np, (0, 20 * 640)),
        np.pad(pvad_np, (0, 20)),
        valid_frames_25hz=T_eval,
        occlusion_type_25hz=np.pad(occ_t, (0, 20)),
        occlusion_elapsed_sec_25hz=np.pad(occ_el, (0, 20)),
    )
    assert res["active_si_sdr_db"] is not None and res["active_si_sdr_db"] > 50.0
    assert res["silent_output_power_dbfs"] is None  # Padded tail ignored!
    assert res["vis_active_si_sdri_db"] is not None and res["vis_active_si_sdri_db"] > 20.0
    assert res["occ_0_2s_si_sdri_db"] is not None and res["occ_0_2s_si_sdri_db"] > 20.0
    assert res["occ_2_5s_si_sdri_db"] is not None and res["occ_2_5s_si_sdri_db"] > 20.0
    assert res["occ_5s_plus_si_sdri_db"] is not None and res["occ_5s_plus_si_sdri_db"] > 20.0


def test_phase0_fixed_parquet_schema_merges_all_none_shards_cleanly() -> None:
    base_row = {f.name: None for f in CURATED_PARQUET_SCHEMA}
    row_admitted = {
        **base_row,
        "corpus": "avspeech",
        "clip_key": "k1",
        "group_id": "g1",
        "failed_stage": None,
        "purified_raw_sv_cos": 1.0,
        "asset_pack": "k1.npz",
    }
    row_rejected = {
        **base_row,
        "corpus": "avspeech",
        "clip_key": "k2",
        "group_id": "g2",
        "failed_stage": "stage3_av_sync",
        "purified_raw_sv_cos": None,
        "asset_pack": None,
    }
    t1 = pa.Table.from_pylist([row_admitted], schema=CURATED_PARQUET_SCHEMA)
    t2 = pa.Table.from_pylist([row_rejected], schema=CURATED_PARQUET_SCHEMA)
    merged = pa.concat_tables([t1, t2])
    assert merged.num_rows == 2
    assert merged.schema.equals(CURATED_PARQUET_SCHEMA)


def test_phase0_bgm_detector_uses_speech_mask_on_pure_instrumental_pause() -> None:
    sr = 16000
    t = np.arange(48000, dtype=np.float32) / sr
    # Speech on first 1.5s, pure instrumental harmonic note during 1.5s..3.0s pause!
    rng = np.random.default_rng(11)
    wav = np.zeros(48000, dtype=np.float32)
    wav[:24000] = rng.standard_normal(24000).astype(np.float32) * 0.14
    piano_note = (0.12 * np.sin(2 * np.pi * 220.0 * t[24000:]) + 0.08 * np.sin(2 * np.pi * 440.0 * t[24000:])).astype(np.float32)
    wav[24000:] = piano_note
    mask = np.zeros(75, dtype=bool)
    mask[:37] = True
    # With speech_mask_25hz honored, the pause instrument is NOT cancelled as vocal f0 -> higher ENR!
    enr_with_mask = estimate_bgm_accompaniment_enr_db(wav, speech_mask_25hz=mask, sr=sr)
    enr_no_mask = estimate_bgm_accompaniment_enr_db(wav, speech_mask_25hz=None, sr=sr)
    assert enr_with_mask > enr_no_mask + 3.0


def test_phase0_mar_closed_mouth_picker_and_qq_never_injects_hard_lip_motion() -> None:
    from avtse_curator.dataset.longform_mixer import _pick_most_closed_mouth_frame

    # Frame 7 has true closed mouth (MAR=0.02) even though frame 2 has lower pixel contrast
    frames = np.full((10, 112, 112, 3), 120, dtype=np.uint8)
    frames[7] = 77
    mar = np.full(10, 0.30, dtype=np.float32)
    mar[7] = 0.02
    picked = _pick_most_closed_mouth_frame(frames, mar_curve=mar)
    assert int(picked[0, 0, 0]) == 77

    # Pure QQ episodes (0 interferers) MUST NEVER inject desynced speaking-lip hard negatives!
    rng = np.random.default_rng(17)
    pool = [
        CleanSpeechClipItem(
            f"spk_{i}",
            f"spk_{i}",
            rng.integers(40, 200, size=(75, 112, 112, 3), dtype=np.uint8),
            (rng.standard_normal(75 * 640) * 0.1).astype(np.float32),
            mar_curve=np.linspace(0.02, 0.35, 75, dtype=np.float32),
        )
        for i in range(2)
    ]
    ds_qq = LongFormAVTSEDataset(
        pool,
        mix_cfg={
            "interferer_count_probs": [1.0, 0.0, 0.0, 0.0],
            "qs_hard_lip_motion_prob": 1.0,
            "av_jitter_prob": 0.0,
            "post_lock_occlusion_prob": 0.0,
            "rir": {"enabled": False},
        },
        epoch_length=4,
        fixed_duration_s=10.0,
        seed=99,
    )
    for k in range(4):
        ep = ds_qq[k]
        assert int(ep["hard_neg_lip_motion_25hz"].sum().item()) == 0


def test_audit_fixes_4state_adherence_strict_qs_hard_neg_and_labeled_freeze() -> None:
    from avtse_curator.dataset.longform_mixer import REGIME_QS
    from avtse_curator.dataset.visual_augment import OCCLUSION_FREEZE

    rng = np.random.default_rng(20261211)
    pool = [
        CleanSpeechClipItem(
            f"c_{i}_{j}",
            f"spk_{i}",
            rng.integers(50, 200, size=(75, 112, 112, 3), dtype=np.uint8),
            (rng.standard_normal(75 * 640) * 0.12).astype(np.float32),
            mar_curve=np.linspace(0.02, 0.30, 75, dtype=np.float32),
        )
        for i in range(4)
        for j in range(2)
    ]
    # 1. Exact 4-state adherence & ZERO hidden unlabelled freeze when piecewise_freeze_prob=0.0
    ds_a1 = LongFormAVTSEDataset(
        pool,
        mix_cfg={
            "target_ratio_ss": 0.42,
            "target_ratio_sq": 0.23,
            "target_ratio_qs": 0.23,
            "target_ratio_qq": 0.12,
            "interferer_count_probs": [0.0, 0.70, 0.25, 0.05],
            "qs_hard_lip_motion_prob": 0.0,
            "av_jitter_prob": 0.0,
            "piecewise_freeze_prob": 0.0,
            "post_lock_occlusion_prob": 0.0,
            "rir": {"enabled": False},
        },
        epoch_length=12,
        fixed_duration_s=16.0,
        seed=303,
        mode="eval_deterministic",
    )
    ss_list, qs_list = [], []
    for k in range(12):
        ep = ds_a1[k]
        reg = ep["regime_25hz"].numpy()
        ss_list.append(float(np.mean(reg == 2)))
        qs_list.append(float(np.mean(reg == 3)))
        assert int(ep["occlusion_type_25hz"].max().item()) == 0
    assert float(np.mean(ss_list)) >= 0.34, f"SS collapsed: {np.mean(ss_list):.3f}"
    assert float(np.mean(qs_list)) >= 0.16, f"QS collapsed: {np.mean(qs_list):.3f}"

    # 2. Hard-neg lip motion MUST NEVER leak into QQ or SS/SQ even when av_jitter_prob=1.0!
    ds_hn = LongFormAVTSEDataset(
        pool,
        mix_cfg={
            "target_ratio_ss": 0.30,
            "target_ratio_sq": 0.15,
            "target_ratio_qs": 0.45,
            "target_ratio_qq": 0.10,
            "interferer_count_probs": [0.0, 1.0, 0.0, 0.0],
            "qs_hard_lip_motion_prob": 1.0,
            "av_jitter_prob": 1.0,
            "av_jitter_max_frames": 2,
            "piecewise_freeze_prob": 1.0,
            "post_lock_occlusion_prob": 0.0,
            "rir": {"enabled": False},
        },
        epoch_length=6,
        fixed_duration_s=16.0,
        seed=404,
    )
    total_hn = 0
    for k in range(6):
        ep = ds_hn[k]
        hn = ep["hard_neg_lip_motion_25hz"].numpy()
        reg = ep["regime_25hz"].numpy()
        total_hn += int(np.sum(hn))
        assert int(np.sum(hn & (reg != REGIME_QS))) == 0
        # Freeze MUST be explicitly labeled OCCLUSION_FREEZE (5)
        assert int(np.sum(ep["occlusion_type_25hz"].numpy() == OCCLUSION_FREEZE)) >= 4
    assert total_hn > 50


def test_audit_fixes_turn_away_smooth_return_and_a3_occlusion_hits_active_speech() -> None:
    from avtse_curator.dataset.visual_augment import OCCLUSION_SOURCE_SYNTHETIC, apply_post_lock_occlusion_event

    rng = np.random.default_rng(77)
    base = np.full((120, 112, 112, 3), 160, dtype=np.uint8)
    base[:, :, :20] = 60  # Realistic dark room edge
    out, sev = apply_post_lock_occlusion_event(
        base, rng, start_frame=20, end_frame=100, occlusion_type=3, occlusion_source=OCCLUSION_SOURCE_SYNTHETIC
    )
    assert sev == 1.0
    # Smooth turn-back ramp eliminates 1-frame snap-back jump (old jump was L1=75!)
    exit_jump = float(np.mean(np.abs(out[100].astype(np.float32) - out[99].astype(np.float32))))
    assert exit_jump < 22.0, f"turn_away exit jump too large: {exit_jump:.2f}"
    # Held turned-away region stays alive with subtle room grain (never frozen L1==0.00!)
    mid_diff = float(np.mean(np.abs(out[60].astype(np.float32) - out[59].astype(np.float32))))
    assert mid_diff > 0.2

    # Post-lock occlusion MUST overlap active target speech frames (never 100% empty silence!)
    pool = [
        CleanSpeechClipItem(
            f"c_{i}",
            f"spk_{i}",
            rng.integers(50, 200, size=(80, 112, 112, 3), dtype=np.uint8),
            (rng.standard_normal(80 * 640) * 0.12).astype(np.float32),
        )
        for i in range(3)
    ]
    ds_occ = LongFormAVTSEDataset(
        pool,
        mix_cfg={
            "post_lock_occlusion_prob": 1.0,
            "stratify_occlusion_horizons": True,
            "av_jitter_prob": 0.0,
            "piecewise_freeze_prob": 0.0,
            "rir": {"enabled": False},
        },
        epoch_length=6,
        fixed_duration_s=16.0,
        seed=505,
    )
    for k in range(6):
        ep = ds_occ[k]
        occ_act = int(np.sum((ep["occlusion_type_25hz"].numpy() > 0) & (ep["target_pvad"].numpy() > 0.5)))
        assert occ_act >= 10, f"Episode {k} post-lock occlusion missed active speech ({occ_act} frames)"


def test_audit_fixes_rir_noise_floor_rt60_beard_occ_and_ffmpeg_mp4_sync(tmp_path: Path) -> None:
    from avtse_curator.dataset.longform_mixer import load_curated_asset_bundle
    from avtse_curator.dataset.rir_bank import HybridRIRBank, estimate_rt60_schroeder
    from avtse_curator.visual.cropper import OCCLUSION_NONE, _detect_crop_lip_occlusion
    from avtse_curator.viz.html_inspector import encode_synced_mp4_ffmpeg, verify_mp4_audio_sync_ms

    # 1. Dry measured RIR with recording noise floor MUST NOT clamp to 1.500s!
    rng = np.random.default_rng(13)
    ir_dry = rng.standard_normal(16000).astype(np.float32) * 0.002  # Realistic RWCP floor noise
    ir_dry[16] = 1.0
    ir_dry[17:1600] += (rng.standard_normal(1583) * 0.03 * np.exp(-np.arange(1583) / 350.0)).astype(np.float32)
    est_dry_rt = estimate_rt60_schroeder(ir_dry, sr=16000)
    assert est_dry_rt < 0.35, f"Dry noisy RIR falsely inflated RT60={est_dry_rt}s"

    # 2. HybridRIRBank with allow_dry=False & rt60_range_s=(0.45, 0.85) NEVER returns None or dry room!
    rir_dir = tmp_path / "rirs" / "real_rirs_isotropic_noises"
    rir_dir.mkdir(parents=True)
    sf.write(str(rir_dir / "dry_0.wav"), ir_dry, 16000)
    (rir_dir / "rir_list").write_text("--rir-id 00001 --room-id DRY01 rirs/real_rirs_isotropic_noises/dry_0.wav\n", encoding="utf-8")
    hb = HybridRIRBank(tmp_path / "rirs", split="all", real_prob=0.80, sim_prob=0.10)
    for _ in range(10):
        b = hb.sample_bundle(rng, n_interferers=1, rt60_range_s=(0.45, 0.85), allow_dry=False)
        assert b is not None and b.rt60_s >= 0.43

    # 3. Beard / chin-shadow lighting drop MUST NOT falsely trigger occlusion!
    face_beard = np.full((112, 112, 3), [215, 172, 160], dtype=np.uint8)
    # Textured lower-face beard/shadow (lum ~ 0.45x forehead, std ~ 24)
    face_beard[58:106, 22:90] = np.clip(
        np.array([105, 82, 74], dtype=np.float32) + rng.normal(0, 24, size=(48, 68, 3)), 0, 255
    ).astype(np.uint8)
    k5 = np.array([[38.3, 46.7], [73.5, 46.5], [56.0, 66.7], [41.5, 87.4], [70.7, 87.2]], dtype=np.float32)
    ot, _ = _detect_crop_lip_occlusion(face_beard, k5)
    assert ot == OCCLUSION_NONE

    # 4. load_curated_asset_bundle blocks mixed STATE_B_HARD_MOTION from silent_by_spk & honors dedup quarantine
    adir = tmp_path / "assets"
    adir.mkdir()
    face_ok = np.full((30, 112, 112, 3), 120, dtype=np.uint8)
    wav_ok = (rng.standard_normal(30 * 640) * 0.1).astype(np.float32)
    sf.write(str(adir / "c_keep.target.wav"), wav_ok, 16000)
    np.savez_compressed(str(adir / "c_keep.npz"), is_clean_target=True, group_id="g_raw", face_rgb=face_ok)
    sf.write(str(adir / "c_drop.target.wav"), wav_ok, 16000)
    np.savez_compressed(str(adir / "c_drop.npz"), is_clean_target=True, group_id="g_leak", face_rgb=face_ok)
    # Dirty v2.2 .neg.npz: empty silent_static_face_rgb, non-empty silent_face_rgb & hard_motion -> MUST NOT enter sil_map!
    np.savez_compressed(
        str(adir / "c_dirty.neg.npz"),
        is_clean_target=False,
        group_id="g_raw",
        silent_face_rgb=face_ok[:12],
        silent_static_face_rgb=np.zeros((0, 112, 112, 3), dtype=np.uint8),
        silent_hard_motion_face_rgb=face_ok[:12],
    )
    dm_p = tmp_path / "dedup.json"
    dm_p.write_text(
        '{"quarantined_clip_ids": ["c_drop"], "clip_to_cluster_id": {"c_keep": "gspk_000001", "g_raw": "gspk_000001"}}',
        encoding="utf-8",
    )
    pool, sil_map, hm_map = load_curated_asset_bundle(adir, dedup_manifest_path=dm_p)
    assert [c.clip_id for c in pool] == ["c_keep"]
    assert pool[0].speaker_group_id == "gspk_000001"
    assert "gspk_000001" not in sil_map
    assert len(hm_map.get("gspk_000001", [])) == 1

    # 5. FFmpeg synced MP4 encoding eliminates +64ms AAC priming lag & puts moov before mdat!
    t_s = np.arange(50 * 640, dtype=np.float32) / 16000.0
    chirp = (0.25 * np.sin(2.0 * np.pi * (220.0 + 400.0 * t_s) * t_s) * np.hanning(len(t_s))).astype(np.float32)
    mp4_out = encode_synced_mp4_ffmpeg(rng.integers(40, 200, size=(50, 112, 112, 3), dtype=np.uint8), chirp, tmp_path / "sync.mp4")
    sync_rep = verify_mp4_audio_sync_ms(mp4_out, chirp)
    assert sync_rep["moov_first"] is True
    assert sync_rep["lag_ms"] is not None and abs(float(sync_rep["lag_ms"])) <= 5.0, f"Bad MP4 lag: {sync_rep}"


def test_audit_fixes_zero_sentence_repetition_with_multi_utterance_speakers() -> None:
    rng = np.random.default_rng(808)
    # 2 rich multi-utterance speakers (each 5 distinct 2.4s clips = 12s unique speech) + 2 short 1-clip interferer speakers
    pool: list[CleanSpeechClipItem] = []
    for spk in ("rich_A", "rich_B"):
        for u_i in range(5):
            pool.append(
                CleanSpeechClipItem(
                    f"{spk}_u{u_i}",
                    spk,
                    rng.integers(50, 200, size=(60, 112, 112, 3), dtype=np.uint8),
                    (rng.standard_normal(60 * 640) * 0.12).astype(np.float32),
                )
            )
    for spk in ("short_C", "short_D"):
        pool.append(
            CleanSpeechClipItem(
                f"{spk}_u0",
                spk,
                rng.integers(50, 200, size=(35, 112, 112, 3), dtype=np.uint8),
                (rng.standard_normal(35 * 640) * 0.12).astype(np.float32),
            )
        )
    ds = LongFormAVTSEDataset(
        pool,
        mix_cfg={
            "prefer_non_repeating_targets": True,
            "av_jitter_prob": 0.0,
            "piecewise_freeze_prob": 0.0,
            "post_lock_occlusion_prob": 0.0,
            "rir": {"enabled": False},
        },
        epoch_length=6,
        fixed_duration_s=16.0,
        seed=909,
        mode="eval_deterministic",
    )
    for k in range(6):
        ep = ds[k]
        assert int(ep["target_repeated_clips"].item()) == 0
        assert int(ep["target_unique_clips_used"].item()) >= 3


def test_audit_fixes_natural_acoustics_spatial_noise_and_zero_qq_qs_visual_jump() -> None:
    from avtse_curator.dataset.acoustic_scenes import sample_acoustic_scene
    from avtse_curator.dataset.noise_bank import _passes_acoustic_quality_gate
    from avtse_curator.dataset.rir_acoustics import sample_shared_room_rirs

    rng = np.random.default_rng(202612)
    sr = 16000
    t = np.arange(3 * sr, dtype=np.float32) / sr

    # 1. Noise quality gate MUST reject 4.2kHz screech whistle, clipping & dead silence, while passing warm pink noise
    whistle = (0.15 * np.sin(2.0 * np.pi * 4200.0 * t)).astype(np.float32)
    assert _passes_acoustic_quality_gate(whistle, kind="ambient", sr=sr) is False
    assert _passes_acoustic_quality_gate(whistle, kind="burst", sr=sr) is False
    assert _passes_acoustic_quality_gate(np.zeros_like(t), kind="ambient", sr=sr) is False
    # Warm natural brown/pink room noise passes cleanly
    white = rng.standard_normal(len(t)).astype(np.float32)
    freqs = np.fft.rfftfreq(len(t), d=1.0 / sr)
    pink = np.fft.irfft(np.fft.rfft(white) / np.maximum(freqs, 40.0), n=len(t)).astype(np.float32)
    pink = pink / max(float(np.std(pink)), 1e-6) * 0.05
    assert _passes_acoustic_quality_gate(pink, kind="ambient", sr=sr) is True

    # 2. Shared room RIR enforces near-field target DRR > far interferer DRR & supplies burst/BGM/diffuse RIRs
    scene = sample_acoustic_scene(rng, allowed_scenes=["open_office"])
    bundle = sample_shared_room_rirs(
        rng, n_interferers=2, rt60_range_s=scene.rt60_range_s,
        target_dist_range_m=scene.target_dist_range_m, interf_dist_range_m=scene.interf_dist_range_m,
    )
    assert bundle.bgm_speaker_rir is not None and len(bundle.burst_rirs) == 2 and bundle.diffuse_late_rir is not None
    assert bundle.target_drr_db is not None and bundle.target_drr_db > float(np.mean(bundle.interferer_drrs_db)) - 2.0

    # 3. QQ <-> QS visual continuity: no jump-cut when off-screen interferer starts talking during target silence!
    pool = []
    for spk_i in range(3):
        for u_i in range(4):
            face = np.full((70, 112, 112, 3), 80 + spk_i * 40 + u_i * 5, dtype=np.uint8)
            sil_a = np.stack([np.full((112, 112, 3), 50 + k, dtype=np.uint8) for k in range(30)], axis=0)
            sil_b = np.stack([np.full((112, 112, 3), 180 + k, dtype=np.uint8) for k in range(30)], axis=0)
            pool.append(
                CleanSpeechClipItem(
                    f"s{spk_i}_u{u_i}", f"spk_{spk_i}", face,
                    (rng.standard_normal(70 * 640) * 0.1).astype(np.float32),
                    silent_static_face_rgb=(sil_a if u_i % 2 == 0 else sil_b),
                )
            )
    ds = LongFormAVTSEDataset(
        pool,
        mix_cfg={
            "qs_hard_lip_motion_prob": 0.0,
            "av_jitter_prob": 0.0,
            "piecewise_freeze_prob": 0.0,
            "post_lock_occlusion_prob": 0.0,
            "rir": {"enabled": False},
        },
        epoch_length=4,
        fixed_duration_s=16.0,
        seed=777,
    )
    for k in range(4):
        ep = ds[k]
        reg = ep["regime_25hz"].numpy()
        vid = (ep["target_video"].numpy() * 255.0).astype(np.float32)
        for fi in range(1, len(reg)):
            # Across any QQ <-> QS transition (both target quiet), frame diff MUST stay smooth (no clip swap jump!)
            if {int(reg[fi - 1]), int(reg[fi])} == {0, 3}:
                diff = float(np.mean(np.abs(vid[fi] - vid[fi - 1])))
                assert diff < 10.0, f"QQ<->QS visual jump detected: diff={diff:.2f} at frame {fi}"




