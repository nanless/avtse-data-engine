"""Regression tests for Fix-5: 3-pathway post-lock lip occlusion & natural-reverb double-RIR guard."""
from __future__ import annotations

import numpy as np

from avtse_curator.dataset.longform_mixer import (
    CleanSpeechClipItem,
    LongFormAVTSEDataset,
    collate_avtse_batch,
)
from avtse_curator.dataset.visual_augment import (
    OCCLUSION_SOURCE_DROPOUT,
    OCCLUSION_SOURCE_SYNTHETIC,
    apply_post_lock_occlusion_event,
    compute_occlusion_elapsed_sec_25hz,
)


def test_fix5_synthetic_and_dropout_occluders_preserve_eyes_and_span_long_horizons() -> None:
    rng = np.random.default_rng(20261210)
    T, H, W = 220, 112, 112  # 8.80s @ 25fps
    base = rng.integers(45, 215, size=(T, H, W, 3), dtype=np.uint8)
    eye_h = int(0.50 * H)

    # 1. Synthetic full_occlusion (type=2) spanning >5s (150 frames = 6.0s after 2.0s lock)
    full_out, full_sev = apply_post_lock_occlusion_event(
        base,
        rng,
        start_frame=50,
        end_frame=200,
        occlusion_type=2,
        occlusion_source=OCCLUSION_SOURCE_SYNTHETIC,
    )
    assert 0.88 <= full_sev <= 1.0
    assert np.array_equal(full_out[:50], base[:50])
    assert np.array_equal(full_out[200:], base[200:])
    # Upper-face eye band [0 : 0.50*H] MUST remain 100% intact to distinguish occlusion from blackout
    assert np.array_equal(full_out[50:200, :eye_h], base[50:200, :eye_h])
    lower_diff = np.mean(
        np.abs(
            full_out[50:200, int(0.58 * H) :, int(0.24 * W) : int(0.76 * W)].astype(np.float32)
            - base[50:200, int(0.58 * H) :, int(0.24 * W) : int(0.76 * W)].astype(np.float32)
        )
    )
    assert lower_diff > 12.0

    # 2. Synthetic half_occlusion (type=1): eyes intact, partial lower-mouth altered, moderate severity
    half_out, half_sev = apply_post_lock_occlusion_event(
        base,
        rng,
        start_frame=50,
        end_frame=125,
        occlusion_type=1,
        occlusion_source=OCCLUSION_SOURCE_SYNTHETIC,
    )
    assert 0.40 <= half_sev <= 0.65
    assert np.array_equal(half_out[50:125, :eye_h], base[50:125, :eye_h])
    assert (
        float(
            np.mean(
                np.abs(
                    half_out[50:125, eye_h:].astype(np.float32)
                    - base[50:125, eye_h:].astype(np.float32)
                )
            )
        )
        > 4.0
    )

    # 3. Synthetic turn_away (type=3): progressive foreshortening + lateral exit with severity == 1.0
    turn_out, turn_sev = apply_post_lock_occlusion_event(
        base,
        rng,
        start_frame=50,
        end_frame=130,
        occlusion_type=3,
        occlusion_source=OCCLUSION_SOURCE_SYNTHETIC,
    )
    assert turn_sev == 1.0
    assert np.array_equal(turn_out[:50], base[:50])
    assert (
        float(
            np.mean(
                np.abs(turn_out[70:130].astype(np.float32) - base[70:130].astype(np.float32))
            )
        )
        > 20.0
    )

    # 4. Visual dropout (source=OCCLUSION_SOURCE_DROPOUT): blackout or frozen-frame stall
    drop_out, drop_sev = apply_post_lock_occlusion_event(
        base,
        np.random.default_rng(7),
        start_frame=60,
        end_frame=110,
        occlusion_type=3,
        occlusion_source=OCCLUSION_SOURCE_DROPOUT,
    )
    assert drop_sev == 1.0
    assert int(drop_out[60:110].max()) == 0

    # 5. Elapsed post-occlusion horizon tracker covers 0-2s, 2-5s, and >5s (6.00s)
    occ_types = np.zeros(T, dtype=np.int32)
    occ_types[50:200] = 2  # 150 frames = 6.00s
    elapsed = compute_occlusion_elapsed_sec_25hz(occ_types)
    assert float(elapsed[49]) == 0.0
    assert abs(float(elapsed[50]) - 0.04) < 1e-4
    assert abs(float(elapsed[99]) - 2.00) < 1e-4
    assert abs(float(elapsed[174]) - 5.00) < 1e-4
    assert abs(float(elapsed[199]) - 6.00) < 1e-4
    assert float(elapsed[200]) == 0.0


def _make_clip_item(
    clip_id: str,
    speaker_group: str,
    c50_db: float,
    dur_frames: int = 120,
    seed: int = 1,
) -> CleanSpeechClipItem:
    rng = np.random.default_rng(seed)
    t = np.arange(dur_frames * 640, dtype=np.float32) / 16000.0
    wav = (0.18 * np.sin(2.0 * np.pi * (170.0 + 25.0 * seed) * t)).astype(np.float32)
    face = rng.integers(40, 220, size=(dur_frames, 112, 112, 3), dtype=np.uint8)
    sil = rng.integers(40, 220, size=(30, 112, 112, 3), dtype=np.uint8)
    return CleanSpeechClipItem(
        clip_id=clip_id,
        speaker_group_id=speaker_group,
        face_rgb=face,
        clean_audio_16k=wav,
        silent_face_rgb=sil,
        brouhaha_c50_db=c50_db,
        real_occlusion_type_25hz=np.zeros(dur_frames, dtype=np.uint8),
        real_occlusion_severity_25hz=np.zeros(dur_frames, dtype=np.float32),
    )


def test_fix5_double_reverb_rir_guard_and_dataset_post_lock_occlusion() -> None:
    mix_cfg = {
        "episode_min_s": 14.0,
        "episode_max_s": 15.0,
        "post_lock_occlusion_prob": 1.0,
        "rir": {
            "enabled": True,
            "rt60_range_s": [0.25, 0.55],
            "natural_reverb_c50_guard_db": 15.0,
        },
    }
    # Case A: Low C50 (< 15.0 dB natural room reverb) -> Double-Reverb RIR Guard MUST bypass synthetic RIR
    low_pool = [
        _make_clip_item("clip_reverb_a", "spk_A", c50_db=7.5, seed=1),
        _make_clip_item("clip_reverb_b", "spk_B", c50_db=9.2, seed=2),
    ]
    ds_low = LongFormAVTSEDataset(low_pool, mix_cfg=mix_cfg, epoch_length=4, seed=2026)
    for i in range(len(ds_low)):
        assert bool(ds_low[i]["target_used_synthetic_rir"].item()) is False

    # Case B: High C50 (>= 15.0 dB dry speech) -> Synthetic room RIR applied + stratified post-lock occlusion (>5s)
    high_pool = [
        _make_clip_item("clip_dry_a", "spk_A", c50_db=28.0, seed=3),
        _make_clip_item("clip_dry_b", "spk_B", c50_db=31.5, seed=4),
    ]
    ds_high = LongFormAVTSEDataset(high_pool, mix_cfg=mix_cfg, epoch_length=12, seed=2026)
    saw_long_gt5s = False
    episodes = []
    for idx in range(len(ds_high)):
        ep = ds_high[idx]
        episodes.append(ep)
        assert bool(ep["target_used_synthetic_rir"].item()) is True
        occ_np = ep["occlusion_type_25hz"].numpy()
        assert int((occ_np > 0).sum()) >= 16
        first_occ = int(np.flatnonzero(occ_np > 0)[0])
        assert first_occ >= 8
        assert int((ep["target_pvad"][:first_occ] > 0.5).sum().item()) >= 8
        if float(ep["occlusion_elapsed_sec_25hz"].max().item()) > 5.0:
            saw_long_gt5s = True
    assert saw_long_gt5s

    batch = collate_avtse_batch(episodes[:2])
    assert batch["occlusion_severity_25hz"].shape == batch["target_pvad"].shape
    assert batch["occlusion_elapsed_sec_25hz"].shape == batch["target_pvad"].shape
