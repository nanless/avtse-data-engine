"""Unit tests for 15s–60s 4-state dynamic mixing, palindrome silent faces & early-RIR targets."""
from __future__ import annotations

import numpy as np
from torch.utils.data import DataLoader

from avtse_curator.dataset.longform_mixer import (
    CleanSpeechClipItem,
    LongFormAVTSEDataset,
    collate_avtse_batch,
)
from avtse_curator.dataset.rir_acoustics import convolve_rir_same_length, sample_shared_room_rirs
from avtse_curator.dataset.visual_augment import palindrome_loop_frames


def test_palindrome_loop_eliminates_zero_frame_difference_shortcut() -> None:
    rng = np.random.default_rng(123)
    # 8-frame authentic micro-motion silent clip
    base = np.stack(
        [np.full((64, 64, 3), 80 + 4 * k, dtype=np.uint8) for k in range(8)], axis=0
    )
    looped = palindrome_loop_frames(base, target_len=35)
    assert looped.shape == (35, 64, 64, 3)
    diffs = np.mean(np.abs(looped[1:].astype(np.float32) - looped[:-1].astype(np.float32)), axis=(1, 2, 3))
    # Every adjacent transition has smooth non-zero delta (no jump cut > 4 and no static freeze == 0!)
    assert float(np.min(diffs)) > 0.5
    assert float(np.max(diffs)) <= 4.5
    _ = rng


def test_shared_room_rir_early_reflection_truncation() -> None:
    rng = np.random.default_rng(77)
    bundle = sample_shared_room_rirs(
        rng, n_interferers=2, rt60_range_s=(0.35, 0.55), early_reflection_ms=50.0, sr=16000
    )
    assert len(bundle.interferer_rirs) == 2
    d_idx = int(np.argmax(np.abs(bundle.target_rir_full)))
    early_limit = d_idx + int(0.050 * 16000)
    if early_limit < len(bundle.target_rir_early):
        assert float(np.max(np.abs(bundle.target_rir_early[early_limit:]))) == 0.0
    sig_in = rng.standard_normal(16000).astype(np.float32) * 0.1
    y = convolve_rir_same_length(sig_in, bundle.target_rir_early)
    assert y.shape == sig_in.shape


def test_longform_4state_mixer_guarantees_zero_gt_on_silent_intervals() -> None:
    rng = np.random.default_rng(2026)
    pool = []
    for spk in range(3):
        T_c = 75  # 3.0s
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
    pvad0 = batch["target_pvad"][0].numpy()
    tar0 = batch["target_audio"][0].numpy()
    mix0 = batch["mixture_audio"][0].numpy()

    # Must contain both active target turns and silent negative turns!
    assert 0.20 <= float(np.mean(pvad0 == 0.0)) <= 0.75
    silent_samples = np.repeat(pvad0 == 0.0, 640)
    # Target GT on silent intervals MUST be mathematically 0.0, while mixture contains noise/interferers!
    assert float(np.max(np.abs(tar0[silent_samples]))) == 0.0
    assert float(np.sqrt(np.mean(mix0[silent_samples] ** 2))) > 1e-4
