"""Real cold-storage (`conformed`) & GPU integration tests on `dev_a800_2gpus`.

Automatically runs against real `/aispeech-cfs/.../conformed` volumes, official 2.62M-row AVSpeech
CSVs, and CUDA ONNX / InsightFace `buffalo_l` models when present on `dev_a800_2gpus`, and skips
cleanly on machines without the cold-storage mount.
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import pytest

from avtse_curator.config import load_config
from avtse_curator.io.avspeech_meta import AVSpeechMetadataIndex
from avtse_curator.io.tos_conformed import ConformedColdSnapshot
from avtse_curator.pipeline.curator_worker import build_corpus_adapter, run_adapter_curation

REPO_ROOT = Path(__file__).resolve().parents[1]
A800_CFG_PATH = REPO_ROOT / "configs" / "dev_a800_2gpus.yaml"


def _a800_cold_storage_ready() -> bool:
    if not A800_CFG_PATH.is_file():
        return False
    cfg = load_config(A800_CFG_PATH)
    conformed_root = Path(cfg.get("paths.tos_conformed_root"))
    ann_dir = Path(cfg.get("paths.avspeech_annotations_dir"))
    return (conformed_root / "receipt.json").is_file() and (ann_dir / "avspeech_test.csv").is_file()


pytestmark = pytest.mark.skipif(
    not _a800_cold_storage_ready(),
    reason="dev_a800_2gpus cold-storage conformed mount not present on this host",
)


def test_real_cold_storage_tar_pread_and_exact_pts_25fps_16k_lock(tmp_path: Path) -> None:
    cfg = load_config(A800_CFG_PATH)
    snap = ConformedColdSnapshot(cfg.get("paths.tos_conformed_root"))
    clips = snap.list_paired_clips("test-00-07")
    assert len(clips) > 100

    with snap.open_volume("test-00-07", shm_dir=tmp_path, min_shm_free_mb=256) as reader:
        decoded = reader.decode_clip_25fps_16k(clips[0])

    assert decoded.frames_rgb.ndim == 4 and decoded.frames_rgb.shape[-1] == 3
    assert len(decoded.frames_rgb) >= 25
    assert len(decoded.audio_16k) == len(decoded.frames_rgb) * 640
    assert len(decoded.mp4_sha256) == 64 and len(decoded.wav_sha256) == 64
    assert np.all(np.isfinite(decoded.audio_16k))


def test_real_avspeech_2_6m_csv_prefix_filtered_index_speed() -> None:
    cfg = load_config(A800_CFG_PATH)
    snap = ConformedColdSnapshot(cfg.get("paths.tos_conformed_root"))
    ann_dir = Path(cfg.get("paths.avspeech_annotations_dir"))

    sample_keys = snap.list_paired_clips("train-00-01")[:20]
    target_stems = {k.split("/")[-1] for k in sample_keys}

    t0 = time.perf_counter()
    idx = AVSpeechMetadataIndex.from_csv_files(
        ann_dir,
        target_stems=target_stems,
        splits=("train",),
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 4.0, f"Prefix-filtered 2.62M CSV scan took {elapsed:.2f}s (expected < 4.0s)"
    assert len(idx.by_stem) >= len(sample_keys)
    hit = idx.lookup(sample_keys[0])
    assert hit is not None
    assert 0.0 <= hit.face_x <= 1.0 and 0.0 <= hit.face_y <= 1.0


def test_real_gpu_end_to_end_curation_asset_isolation_and_resume(tmp_path: Path) -> None:
    cfg = load_config(
        A800_CFG_PATH,
        overrides=[f"paths.shm_staging_dir={tmp_path / 'shm'}", "paths.min_shm_free_mb=256"],
    )
    adapter = build_corpus_adapter(
        cfg,
        corpus_type="avspeech_conformed",
        corpus_name="avspeech",
        volume_label="test-00-07",
    )
    out_dir = tmp_path / "curated_out"

    summary1 = run_adapter_curation(
        cfg,
        adapter,
        shard_label="it_real_6",
        max_clips=6,
        out_dir=out_dir,
        device_id=0,
        save_curated_assets=True,
        skip_if_done=True,
    )
    assert summary1["processed_ok"] == 6
    assert summary1["error_count"] == 0
    pq_path = Path(summary1["parquet_path"])
    done_path = out_dir / "it_real_6.done.json"
    assert pq_path.is_file() and done_path.is_file()

    table = pq.read_table(pq_path)
    assert table.num_rows == 6

    # Verify asset isolation: any `.neg.npz` file MUST NOT have a companion `.target.wav`
    assets_dir = out_dir / "assets" / "it_real_6"
    if assets_dir.is_dir():
        for neg_npz in assets_dir.glob("*.neg.npz"):
            data = np.load(neg_npz)
            assert bool(data["is_clean_target"]) is False
            stem_base = neg_npz.name[: -len(".neg.npz")]
            assert not (assets_dir / f"{stem_base}.target.wav").exists()
        for clean_wav in assets_dir.glob("*.target.wav"):
            clean_npz = assets_dir / f"{clean_wav.name[: -len('.target.wav')]}.npz"
            assert clean_npz.is_file()
            cdata = np.load(clean_npz)
            assert bool(cdata["is_clean_target"]) is True
            assert len(cdata["face_rgb"]) >= 25

    # Verify `--resume` (`skip_if_done=True`) instant SHA-256 receipt fast-path (< 0.25s!)
    t_res = time.perf_counter()
    summary2 = run_adapter_curation(
        cfg,
        adapter,
        shard_label="it_real_6",
        max_clips=6,
        out_dir=out_dir,
        device_id=0,
        save_curated_assets=True,
        skip_if_done=True,
    )
    assert (time.perf_counter() - t_res) < 0.5
    assert summary2["parquet_sha256"] == summary1["parquet_sha256"]
