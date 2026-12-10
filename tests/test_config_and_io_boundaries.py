"""Comprehensive normal, boundary & exception tests for Config, Tar/PyAV IO, CSV indexing & Corpus Adapters."""
from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf

from avtse_curator.config import CuratorConfig, load_config
from avtse_curator.io.avspeech_meta import AVSpeechMetadataIndex
from avtse_curator.io.companion_corpora import export_companion_inventory_json, inspect_companion_corpora
from avtse_curator.io.corpus_adapters import (
    DirectoryVideoCorpusAdapter,
    LongFormDialogCorpusAdapter,
    decode_local_video_25fps_16k,
)
from avtse_curator.io.tos_conformed import decode_local_pair_25fps_16k, parse_clip_stem
from avtse_curator.pipeline.curator_worker import build_corpus_adapter


def _write_synthetic_mp4(
    mp4_path: Path,
    *,
    duration_s: float = 3.2,
    fps: int = 25,
    sr: int = 16000,
    with_audio: bool = True,
) -> None:
    n_frames = int(round(duration_s * fps))
    container = av.open(str(mp4_path), mode="w")
    v_stream = container.add_stream("mpeg4", rate=fps)
    v_stream.width = 160
    v_stream.height = 120
    v_stream.pix_fmt = "yuv420p"

    a_stream = None
    if with_audio:
        a_stream = container.add_stream("aac", rate=sr)
        a_stream.layout = "mono"

    for idx in range(n_frames):
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        img[:, :, 0] = (idx * 7) % 255
        img[30:90, 50:110, 1] = 180
        vf = av.VideoFrame.from_ndarray(img, format="rgb24")
        for pkt in v_stream.encode(vf):
            container.mux(pkt)

    for pkt in v_stream.encode():
        container.mux(pkt)

    if a_stream is not None:
        total_samples = n_frames * (sr // fps)
        t = np.arange(total_samples, dtype=np.float32) / sr
        tone = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        chunk = 1024
        for s0 in range(0, total_samples, chunk):
            seg = tone[s0 : s0 + chunk][None, :]
            af = av.AudioFrame.from_ndarray(seg, format="fltp", layout="mono")
            af.sample_rate = sr
            for pkt in a_stream.encode(af):
                container.mux(pkt)
        for pkt in a_stream.encode():
            container.mux(pkt)

    container.close()


def test_config_validation_accepts_default_and_rejects_broken_invariants() -> None:
    cfg = load_config()
    cfg.validate()

    # 1. normalize_audio=True is strictly prohibited in silence-aware AV-TSE
    bad1 = CuratorConfig(raw={**cfg.raw, "pipeline": {**cfg.raw["pipeline"], "normalize_audio": True}})
    with pytest.raises(ValueError, match="normalize_audio"):
        bad1.validate()

    # 2. Non-integer samples_per_video_frame mismatch
    bad2 = CuratorConfig(
        raw={**cfg.raw, "pipeline": {**cfg.raw["pipeline"], "samples_per_video_frame": 641}}
    )
    with pytest.raises(ValueError, match="samples_per_video_frame"):
        bad2.validate()

    # 3. Gold bandwidth < Stage-1 bandwidth monotonicity violation
    bad3 = CuratorConfig(
        raw={
            **cfg.raw,
            "quality_gates": {
                **cfg.raw["quality_gates"],
                "tier_gold": {**cfg.raw["quality_gates"]["tier_gold"], "min_eff_bandwidth_hz": 5000.0},
                "stage1_signal": {**cfg.raw["quality_gates"]["stage1_signal"], "min_eff_bandwidth_hz": 6400.0},
            },
        }
    )
    with pytest.raises(ValueError, match="min_eff_bandwidth_hz"):
        bad3.validate()

    # 4. Non-unit 4-state ratio sum
    bad4 = CuratorConfig(
        raw={
            **cfg.raw,
            "dynamic_mixing": {
                **cfg.raw["dynamic_mixing"],
                "target_ratio_ss": 0.0,
                "target_ratio_sq": 0.0,
                "target_ratio_qs": 0.0,
                "target_ratio_qq": 0.0,
            },
        }
    )
    with pytest.raises(ValueError, match="ratios"):
        bad4.validate()


def test_parse_clip_stem_strict_avspeech_vs_generic_multi_corpus(tmp_path: Path) -> None:
    yt, st, ed = parse_clip_stem("-CSDfS0qDIQ_270.120000-273.120000")
    assert yt == "-CSDfS0qDIQ"
    assert abs(st - 270.12) < 1e-6
    assert abs(ed - 273.12) < 1e-6

    with pytest.raises(ValueError):
        parse_clip_stem("voxceleb2:id00012/21Uxsk56VDQ_00001")

    # Generic stem succeeds cleanly in decode_local_pair_25fps_16k(..., allow_generic_stem=True)
    mp4_p = tmp_path / "generic_001.mp4"
    wav_p = tmp_path / "generic_001.wav"
    _write_synthetic_mp4(mp4_p, duration_s=1.2, with_audio=False)
    sf.write(str(wav_p), np.zeros(int(1.2 * 16000), dtype=np.float32), 16000)
    dec = decode_local_pair_25fps_16k(
        mp4_p,
        wav_p,
        clip_key="voxceleb2:id00012/generic_001",
        allow_generic_stem=True,
        group_id_override="voxceleb2:id00012",
    )
    assert dec.youtube_id == "voxceleb2:id00012"
    assert len(dec.audio_16k) == len(dec.frames_rgb) * 640


def test_avspeech_csv_fast_prefix_filter_and_coordinate_sanitization(tmp_path: Path) -> None:
    csv_p = tmp_path / "avspeech_train.csv"
    csv_p.write_text(
        "-CSDfS0qDIQ,270.120000,273.120000,0.520000,0.410000\n"
        "-CSDfS0qDIQ,280.000000,285.000000,-0.040000,1.030000\n"  # slight margin clamped into [0, 1]
        "BADCOORD123,10.000000,15.000000,1.85,0.50\n"             # wildly out-of-frame -> skipped
        "OTHERYTID99,1.000000,4.000000,0.30,0.30\n",
        encoding="utf-8",
    )
    idx = AVSpeechMetadataIndex.from_csv_files(
        tmp_path,
        target_stems={"-CSDfS0qDIQ_270.120000-273.120000", "BADCOORD123_10.000000-15.000000"},
        splits=("train",),
    )
    assert len(idx.by_stem) == 2
    assert idx.lookup("OTHERYTID99_1.000000-4.000000") is None
    assert idx.lookup("BADCOORD123_10.000000-15.000000") is None

    clamped = idx.lookup("-CSDfS0qDIQ_280.000000-285.000000")
    assert clamped is not None
    assert clamped.face_x == 0.0
    assert clamped.face_y == 1.0


def test_decode_local_video_25fps_16k_and_subwindow_seeking(tmp_path: Path) -> None:
    mp4_p = tmp_path / "sample.mp4"
    _write_synthetic_mp4(mp4_p, duration_s=4.0, fps=25, sr=16000, with_audio=True)

    full = decode_local_video_25fps_16k(
        mp4_p,
        audio_path=None,
        item_key="candor:session_01:spkA",
        shm_dir=tmp_path,
    )
    assert full.frames_rgb.ndim == 4 and full.frames_rgb.shape[1:] == (120, 160, 3)
    assert len(full.audio_16k) == len(full.frames_rgb) * 640
    assert 3.6 <= full.duration_s <= 4.2

    # Sub-window extraction [1.0s, 2.6s] (~1.6s = 40 frames)
    sub = decode_local_video_25fps_16k(
        mp4_p,
        audio_path=None,
        item_key="candor:session_01:spkA_win1",
        shm_dir=tmp_path,
        window_start_sec=1.0,
        window_end_sec=2.6,
    )
    assert 35 <= len(sub.frames_rgb) <= 45
    assert len(sub.audio_16k) == len(sub.frames_rgb) * 640


def test_directory_and_longform_dialog_corpus_adapters_and_factory(tmp_path: Path) -> None:
    cfg = load_config(overrides=[f"paths.shm_staging_dir={tmp_path}"])

    # 1. DirectoryVideoCorpusAdapter with external .wav and non-AVSpeech colon group_id
    spk_dir = tmp_path / "vox2" / "id10270" / "x6uYqmx31kE"
    spk_dir.mkdir(parents=True)
    mp4_p = spk_dir / "00001.mp4"
    wav_p = spk_dir / "00001.wav"
    _write_synthetic_mp4(mp4_p, duration_s=2.4, with_audio=False)
    t = np.arange(int(2.4 * 16000), dtype=np.float32) / 16000.0
    sf.write(str(wav_p), 0.15 * np.sin(2 * np.pi * 300.0 * t), 16000, subtype="PCM_16")

    dir_adapter = build_corpus_adapter(
        cfg,
        corpus_type="directory_tree",
        corpus_name="voxceleb2",
        source_path=str(tmp_path / "vox2"),
    )
    assert isinstance(dir_adapter, DirectoryVideoCorpusAdapter)
    items = dir_adapter.list_items()
    assert len(items) == 1
    assert ":" in items[0].group_id
    decoded = dir_adapter.decode_item(items[0])
    assert len(decoded.audio_16k) == len(decoded.frames_rgb) * 640

    # 2. LongFormDialogCorpusAdapter auto-windowing a 6.0s video into overlapping 3.0s windows (hop 1.5s)
    long_dir = tmp_path / "candor_raw" / "conv_001"
    long_dir.mkdir(parents=True)
    long_mp4 = long_dir / "speaker_left.mp4"
    _write_synthetic_mp4(long_mp4, duration_s=6.0, with_audio=True)

    lf_adapter = LongFormDialogCorpusAdapter(
        tmp_path / "candor_raw",
        corpus_name="candor",
        window_sec=3.0,
        hop_sec=1.5,
        shm_dir=tmp_path,
    )
    lf_items = lf_adapter.list_items()
    assert len(lf_items) >= 3
    w_dec = lf_adapter.decode_item(lf_items[1])
    assert 60 <= len(w_dec.frames_rgb) <= 85
    assert len(w_dec.audio_16k) == len(w_dec.frames_rgb) * 640

    with pytest.raises(ValueError, match="Unsupported corpus_type"):
        build_corpus_adapter(cfg, corpus_type="nonexistent_type", corpus_name="x")


def test_companion_corpora_inspector_handles_present_and_missing(tmp_path: Path) -> None:
    candor_dir = tmp_path / "candor" / "raw"
    candor_dir.mkdir(parents=True)
    (tmp_path / "candor" / "archive_receipt.json").write_text("{}", encoding="utf-8")
    (candor_dir / "part_00.tar").write_bytes(b"0123456789")

    statuses = inspect_companion_corpora(tmp_path, slugs=("candor", "roomreader"))
    assert len(statuses) == 2
    assert statuses[0].slug == "candor" and statuses[0].exists and statuses[0].total_size_bytes == 10
    assert statuses[1].slug == "roomreader" and not statuses[1].exists

    out_j = tmp_path / "inv.json"
    recs = export_companion_inventory_json(tmp_path, out_j, slugs=("candor",))
    assert out_j.is_file() and len(recs) == 1
