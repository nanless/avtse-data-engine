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

