"""Unit tests for 15s–60s 4-state dynamic mixing, anti-leakage identity lock, palindrome faces & early RIR."""
from __future__ import annotations

import numpy as np
import pytest
from torch.utils.data import DataLoader

from avtse_curator.dataset.longform_mixer import (
    CleanSpeechClipItem,
    LongFormAVTSEDataset,
    collate_avtse_batch,
)
from avtse_curator.dataset.rir_acoustics import convolve_rir_same_length, sample_shared_room_rirs
from avtse_curator.dataset.visual_augment import (
    apply_global_av_micro_jitter,
    apply_natural_lip_occlusion_or_dropout,
    apply_piecewise_freeze_and_catchup,
    palindrome_loop_frames,
)


def test_palindrome_loop_eliminates_zero_frame_difference_shortcut() -> None:
    base = np.stack(
        [np.full((64, 64, 3), 80 + 4 * k, dtype=np.uint8) for k in range(8)], axis=0
    )
    looped = palindrome_loop_frames(base, target_len=35)
    assert looped.shape == (35, 64, 64, 3)
    diffs = np.mean(np.abs(looped[1:].astype(np.float32) - looped[:-1].astype(np.float32)), axis=(1, 2, 3))
    assert float(np.min(diffs)) > 0.5
    assert float(np.max(diffs)) <= 4.5

    # Single-frame input (K=1) MUST synthesize natural micro-motion rather than freezing dV/dt == 0!
    single = np.full((1, 64, 64, 3), 120, dtype=np.uint8)
    micro = palindrome_loop_frames(single, target_len=16)
    assert micro.shape == (16, 64, 64, 3)
    assert float(np.mean(np.abs(micro[1:].astype(np.float32) - micro[:-1].astype(np.float32)))) > 0.2

    with pytest.raises(ValueError):
        palindrome_loop_frames(np.zeros((0, 32, 32, 3), dtype=np.uint8), target_len=10)


def test_visual_augmentations_short_and_normal_copy_safety() -> None:
    rng = np.random.default_rng(31)
    short = np.full((4, 64, 64, 3), 100, dtype=np.uint8)

    # Copy safety when offset=0
    jit0 = apply_global_av_micro_jitter(short, 0)
    jit0[:] = 0
    assert int(short[0, 0, 0, 0]) == 100

    # Positive, negative, and extreme offsets
    assert apply_global_av_micro_jitter(short, 2).shape == short.shape
    assert apply_global_av_micro_jitter(short, -2).shape == short.shape
    assert apply_global_av_micro_jitter(short, 99).shape == short.shape

    # Short sequence occlusion (< 8 frames) does not overflow or crash
    occ, mask = apply_natural_lip_occlusion_or_dropout(short, rng, full_blackout=False)
    assert occ.shape == short.shape and mask.shape == (4,)
    assert 1 <= int(mask.sum()) <= 2

    # Freeze & catchup on normal 40-frame clip
    norm = np.stack([np.full((32, 32, 3), i * 5, dtype=np.uint8) for i in range(40)], axis=0)
    frz = apply_piecewise_freeze_and_catchup(norm, rng, freeze_len_frames=6)
    assert frz.shape == norm.shape
    assert np.any(np.all(frz[1:] == frz[:-1], axis=(1, 2, 3)))


def test_shared_room_rir_bounded_direct_lag_and_unit_early_norm() -> None:
    """Verify Bug #8 fix: direct-path lag is bounded to <= 32 samples (2.0ms) and ||h_early||_2 == 1.0."""
    rng = np.random.default_rng(77)
    bundle = sample_shared_room_rirs(
        rng, n_interferers=2, rt60_range_s=(0.35, 0.55), early_reflection_ms=50.0, sr=16000
    )
    assert len(bundle.interferer_rirs) == 2
    d_idx = int(np.argmax(np.abs(bundle.target_rir_full)))
    assert d_idx <= 32, f"Expected direct path within 2ms (32 samples), got {d_idx}"
    assert abs(float(np.linalg.norm(bundle.target_rir_early)) - 1.0) < 1e-4

    early_limit = d_idx + int(0.050 * 16000)
    if early_limit < len(bundle.target_rir_early):
        assert float(np.max(np.abs(bundle.target_rir_early[early_limit:]))) == 0.0
    sig_in = rng.standard_normal(16000).astype(np.float32) * 0.1
    y = convolve_rir_same_length(sig_in, bundle.target_rir_early)
    assert y.shape == sig_in.shape


def test_single_speaker_pool_rejected_preventing_same_speaker_interferer_leakage() -> None:
    """Verify Bug #7 fix: < 2 distinct speaker groups raises ValueError instead of self-mixing!"""
    wav = np.zeros(3 * 16000, dtype=np.float32)
    face = np.full((75, 112, 112, 3), 100, dtype=np.uint8)
    only_one_spk = [
        CleanSpeechClipItem("c1", "same_spk", face, wav),
        CleanSpeechClipItem("c2", "same_spk", face, wav),
    ]
    with pytest.raises(ValueError, match="distinct speaker_group_id"):
        LongFormAVTSEDataset(only_one_spk)


def test_same_speaker_silent_face_identity_lock_no_cross_speaker_splicing() -> None:
    """Verify Bug #7 fix: when Speaker A has NO `silent_face_rgb` while Speaker B has a bright-red
    `silent_face_rgb`, Speaker A's silent `QS`/`QQ` frames NEVER borrow Speaker B's red face!
    """
    T_c = 75
    t = np.arange(T_c * 640, dtype=np.float32) / 16000.0
    wav_a = (0.2 * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32)
    wav_b = (0.2 * np.sin(2 * np.pi * 290.0 * t)).astype(np.float32)

    # Speaker A has a pure BLUE face (R=20, G=30, B=200) and NO State-B silent clip
    face_a = np.zeros((T_c, 112, 112, 3), dtype=np.uint8)
    face_a[:, :, :, 0] = 20
    face_a[:, :, :, 1] = 30
    face_a[:, :, :, 2] = 200

    # Speaker B has a pure RED face (R=230, G=20, B=20) AND a pure RED State-B silent clip
    face_b = np.zeros((T_c, 112, 112, 3), dtype=np.uint8)
    face_b[:, :, :, 0] = 230
    face_b[:, :, :, 1] = 20
    face_b[:, :, :, 2] = 20
    sil_b = face_b[:20].copy()

    ds = LongFormAVTSEDataset(
        [
            CleanSpeechClipItem("a1", "spk_blue", face_a, wav_a, silent_face_rgb=None),
            CleanSpeechClipItem("b1", "spk_red", face_b, wav_b, silent_face_rgb=sil_b),
        ],
        epoch_length=12,
        fixed_duration_s=15.0,
        mix_cfg={
            "visual_occlusion_prob": 0.0,
            "full_visual_dropout_prob": 0.0,
            "qs_hard_lip_motion_prob": 0.0,
            "av_jitter_prob": 0.0,
            "rir": {"enabled": False},
        },
        seed=101,
    )

    checked_blue = 0
    for idx in range(len(ds)):
        ep = ds[idx]
        vid = ep["target_video"].numpy()  # (T, 3, 112, 112) in [0, 1]
        pvad = ep["target_pvad"].numpy()
        act_mean_b = float(vid[pvad > 0.5, 2].mean())
        if act_mean_b > 0.5:  # Target is spk_blue!
            checked_blue += 1
            sil_frames = vid[pvad < 0.5]
            assert len(sil_frames) > 10
            # Silent frames MUST remain blue (channel 2 >> channel 0), NEVER Speaker B's red face!
            assert float(sil_frames[:, 2].mean()) > 0.65
            assert float(sil_frames[:, 0].mean()) < 0.20
    assert checked_blue >= 2


def test_longform_4state_mixer_guarantees_zero_gt_on_silent_intervals() -> None:
    rng = np.random.default_rng(2026)
    pool = []
    for spk in range(3):
        T_c = 75
        t = np.arange(T_c * 640, dtype=np.float32) / 16000.0
        wav = (0.2 * np.sin(2 * np.pi * (140 + 40 * spk) * t)).astype(np.float32)
        face = rng.integers(30, 220, size=(T_c, 112, 112, 3), dtype=np.uint8)
        sil = np.stack([np.full((112, 112, 3), 60 + 2 * k, dtype=np.uint8) for k in range(12)], axis=0)
        pool.append(
            CleanSpeechClipItem(
                clip_id=f"c_{spk}",
                speaker_group_id=f"g_{spk}",
                face_rgb=face,
                clean_audio_16k=wav,
                silent_face_rgb=sil,
            )
        )

    ds = LongFormAVTSEDataset(pool, epoch_length=6, fixed_duration_s=16.0, seed=55)
    loader = DataLoader(ds, batch_size=2, collate_fn=collate_avtse_batch)
    batch = next(iter(loader))

    assert batch["mixture_audio"].shape == (2, 400 * 640)
    assert batch["target_video"].shape == (2, 400, 3, 112, 112)
    assert batch["target_lip_avhubert"].shape == (2, 1, 400, 88, 88)
    pvad0 = batch["target_pvad"][0].numpy()
    tar0 = batch["target_audio"][0].numpy()
    mix0 = batch["mixture_audio"][0].numpy()

    assert 0.20 <= float(np.mean(pvad0 == 0.0)) <= 0.75
    silent_samples = np.repeat(pvad0 == 0.0, 640)
    assert float(np.max(np.abs(tar0[silent_samples]))) == 0.0
    assert float(np.sqrt(np.mean(mix0[silent_samples] ** 2))) > 1e-4
