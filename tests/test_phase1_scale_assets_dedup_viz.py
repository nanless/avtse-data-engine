"""Unit & local-asset tests for Phase 1: CANDOR/RoomReader adapters, Measured RIR & 3-Layer Noise Banks,
Stage-1.5 Bimodal Speaker Deduplication/Quarantine, and Interactive Offline HTML Inspector.
"""
from __future__ import annotations

from pathlib import Path
import zipfile

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from avtse_curator.dataset import (
    CleanSpeechClipItem,
    HybridRIRBank,
    LongFormAVTSEDataset,
    RealMeasuredRIRBank,
    ThreeLayerNoiseBank,
)
from avtse_curator.io import CANDORZipDialogAdapter, RoomReaderDialogAdapter, decode_pair_bytes_25fps_16k
from avtse_curator.pipeline.curator_worker import CURATED_PARQUET_SCHEMA
from avtse_curator.pipeline.speaker_dedup import (
    SpeakerIdentityRecord,
    cluster_and_quarantine_speaker_leakage,
)
from avtse_curator.viz import build_curation_inspection_html, build_mixing_inspection_html


def _make_mp4_bytes(tmp_path: Path, name: str, dur_s: float = 2.0) -> Path:
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(p), mode="w")
    vs = container.add_stream("mpeg4", rate=25)
    vs.width, vs.height, vs.pix_fmt = 96, 64, "yuv420p"
    as_ = container.add_stream("aac", rate=16000)
    as_.layout = "mono"
    n_f = int(round(dur_s * 25))
    for i in range(n_f):
        img = np.full((64, 96, 3), (40 + i * 3) % 255, dtype=np.uint8)
        for pkt in vs.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
            container.mux(pkt)
    for pkt in vs.encode():
        container.mux(pkt)
    tot = n_f * 640
    t = np.arange(tot, dtype=np.float32) / 16000.0
    tone = (0.15 * np.sin(2 * np.pi * 260.0 * t)).astype(np.float32)
    for s0 in range(0, tot, 1024):
        af = av.AudioFrame.from_ndarray(tone[s0 : s0 + 1024][None, :], format="fltp", layout="mono")
        af.sample_rate = 16000
        for pkt in as_.encode(af):
            container.mux(pkt)
    for pkt in as_.encode():
        container.mux(pkt)
    container.close()
    return p


def test_phase1_bytesio_decode_and_candor_roomreader_adapters(tmp_path: Path) -> None:
    mp4_p = _make_mp4_bytes(tmp_path, "src.mp4", dur_s=2.0)
    wav_p = tmp_path / "src.wav"
    sf.write(str(wav_p), np.zeros(2 * 16000, dtype=np.float32) + 0.05, 16000)

    # 1. Zero-disk RAM BytesIO decode
    dec = decode_pair_bytes_25fps_16k(
        mp4_p.read_bytes(), wav_p.read_bytes(), clip_key="generic_mem", allow_generic_stem=True
    )
    assert len(dec.frames_rgb) >= 40
    assert len(dec.audio_16k) == len(dec.frames_rgb) * 640

    # 2. CANDORZipDialogAdapter preserves Prolific speaker ID and ignores merged conv UUID mp4
    candor_root = tmp_path / "candor"
    candor_root.mkdir()
    zpath = candor_root / "part_001.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(mp4_p, arcname="67836c1d-1334-41a0-a33a-4f788e8b6fb3/processed/5cc604bd3bbb120018a3c0e2.mp4")
        zf.write(mp4_p, arcname="67836c1d-1334-41a0-a33a-4f788e8b6fb3/processed/67836c1d-1334-41a0-a33a-4f788e8b6fb3.mp4")
    c_ad = CANDORZipDialogAdapter(candor_root, window_sec=3.0, max_windows_per_video=1, shm_dir=tmp_path, min_shm_free_mb=64)
    c_items = c_ad.list_items()
    assert len(c_items) == 1
    assert c_items[0].speaker_id == "5cc604bd3bbb120018a3c0e2"
    assert c_items[0].group_id == "candor:5cc604bd3bbb120018a3c0e2"
    with c_ad.open_session() as sess:
        c_dec = sess.decode_item(c_items[0])
    assert len(c_dec.audio_16k) == len(c_dec.frames_rgb) * 640

    # 3. RoomReaderDialogAdapter preserves cross-session tutor ID T001 across S01 & S02
    rr_root = tmp_path / "roomreader"
    _make_mp4_bytes(rr_root, "raw/video/individual_participants/individual_participants_audio_all/S01/S01_T001_Nolan_all.mp4", dur_s=2.0)
    _make_mp4_bytes(rr_root, "raw/video/individual_participants/individual_participants_audio_all/S02/S02_T001_Nolan_all.mp4", dur_s=2.0)
    rr_ad = RoomReaderDialogAdapter(rr_root, audio_mode="audio_all", window_sec=3.0, shm_dir=tmp_path, min_shm_free_mb=64)
    rr_items = rr_ad.list_items()
    assert len(rr_items) == 2
    assert {it.group_id for it in rr_items} == {"roomreader:T001"}


def test_phase1_measured_rir_bank_room_disjoint_and_three_layer_noise_bank(tmp_path: Path) -> None:
    rir_dir = tmp_path / "rirs" / "real_rirs_isotropic_noises"
    rir_dir.mkdir(parents=True)
    lines = []
    rng = np.random.default_rng(7)
    for r_i in range(20):
        rid = f"ROOM_{r_i:03d}"
        for p_i in range(2):
            fn = f"rir_{rid}_pos{p_i}.wav"
            ir = np.zeros(3200, dtype=np.float32)
            ir[20] = 1.0
            ir[21:] = (rng.standard_normal(3179) * 0.05 * np.exp(-np.arange(3179) / 600.0)).astype(np.float32)
            sf.write(str(rir_dir / fn), ir, 16000)
            lines.append(f"--rir-id {r_i*2+p_i:05d} --room-id {rid} rirs/real_rirs_isotropic_noises/{fn}")
    (rir_dir / "rir_list").write_text("\n".join(lines) + "\n", encoding="utf-8")

    b_tr = RealMeasuredRIRBank(tmp_path / "rirs", split="train")
    b_va = RealMeasuredRIRBank(tmp_path / "rirs", split="val")
    b_te = RealMeasuredRIRBank(tmp_path / "rirs", split="test")
    assert set(b_tr.room_ids).isdisjoint(set(b_va.room_ids))
    assert set(b_tr.room_ids).isdisjoint(set(b_te.room_ids))
    assert set(b_va.room_ids).isdisjoint(set(b_te.room_ids))
    assert len(b_tr) + len(b_va) + len(b_te) == 40

    hybrid = HybridRIRBank(tmp_path / "rirs", split="all", real_prob=1.0, sim_prob=0.0)
    bundle = hybrid.sample_bundle(rng, n_interferers=2)
    assert bundle is not None and len(bundle.interferer_rirs) == 2
    assert int(np.argmax(np.abs(bundle.target_rir_full))) <= 32

    # 3-Layer real noise bank
    amb_d, burst_d, mus_d = tmp_path / "amb", tmp_path / "burst", tmp_path / "mus"
    for d in (amb_d, burst_d, mus_d):
        d.mkdir()
        sf.write(str(d / "clip_01.wav"), (rng.standard_normal(24000) * 0.1).astype(np.float32), 16000)
    nb = ThreeLayerNoiseBank(ambient_dirs=[amb_d], burst_dirs=[burst_d], music_dirs=[mus_d], split="all", burst_prob=1.0, bgm_prob=1.0)
    noise_wav, meta = nb.sample_episode_noise(rng, 16000 * 4)
    assert noise_wav.shape == (64000,)
    assert meta["has_real_ambient"] and meta["num_bursts"] >= 1 and meta["has_bgm"]

    # Plug HybridRIRBank + ThreeLayerNoiseBank directly into LongFormAVTSEDataset
    pool = [
        CleanSpeechClipItem(f"c{i}", f"spk{i}", rng.integers(50, 200, (75, 112, 112, 3), dtype=np.uint8), (rng.standard_normal(75 * 640) * 0.1).astype(np.float32), brouhaha_c50_db=28.0)
        for i in range(2)
    ]
    ds = LongFormAVTSEDataset(pool, rir_bank=hybrid, noise_bank=nb, fixed_duration_s=10.0, epoch_length=2, seed=5)
    ep = ds[0]
    assert ep["mixture_audio"].shape == (250 * 640,)


def test_phase1_bimodal_speaker_dedup_and_zero_leakage_quarantine() -> None:
    rng = np.random.default_rng(19)
    q_sv, _ = np.linalg.qr(rng.standard_normal((192, 4)))
    q_fc, _ = np.linalg.qr(rng.standard_normal((512, 4)))
    sv_a, sv_b, sv_c = q_sv[:, 0].astype(np.float32), q_sv[:, 1].astype(np.float32), q_sv[:, 2].astype(np.float32)
    fc_a, fc_b, fc_c = q_fc[:, 0].astype(np.float32), q_fc[:, 1].astype(np.float32), q_fc[:, 2].astype(np.float32)

    records = [
        # Same speaker A across two different YouTube videos in train & test -> MUST be quarantined from train!
        SpeakerIdentityRecord("tr_leak_vid", "avspeech", "train", "YT_TRAIN_01", youtube_id="YT_TRAIN_01", voiceprint_192d=sv_a, face_emb_512d=fc_a),
        SpeakerIdentityRecord("te_anchor_a", "avspeech", "test", "YT_TEST_001", youtube_id="YT_TEST_001", voiceprint_192d=sv_a + 0.05 * sv_c, face_emb_512d=fc_a + 0.05 * fc_c),
        # Clean distinct train speaker B -> MUST survive!
        SpeakerIdentityRecord("tr_clean_b1", "avspeech", "train", "YT_TRAIN_02", youtube_id="YT_TRAIN_02", voiceprint_192d=sv_b, face_emb_512d=fc_b),
        SpeakerIdentityRecord("tr_clean_b2", "voxceleb2", "train", "vox:id002", native_speaker_id="id002", voiceprint_192d=sv_b, face_emb_512d=fc_b),
    ]
    res = cluster_and_quarantine_speaker_leakage(records)
    assert res["train_eval_cluster_overlap"] == 0
    assert res["quarantined_train_ids"] == ["tr_leak_vid"]
    assert res["clean_train_ids"] == ["tr_clean_b1", "tr_clean_b2"]
    # Speaker B's AVSpeech and VoxCeleb2 clips merged into the same global cluster!
    assert res["cluster_ids"]["tr_clean_b1"] == res["cluster_ids"]["tr_clean_b2"]


def test_phase1_offline_html_inspector_curation_and_mixing_modes(tmp_path: Path) -> None:
    # 1. Mixing HTML report
    mix_html = build_mixing_inspection_html(out_html=tmp_path / "mix_report.html", num_episodes=2, episode_sec=8.0, seed=11)
    assert mix_html.is_file()
    txt = mix_html.read_text(encoding="utf-8")
    assert "AudioContext" in txt and "data:audio/wav;base64," in txt and "小白 5 步听感验收清单" in txt

    # 2. Curation HTML report
    row = {f.name: None for f in CURATED_PARQUET_SCHEMA}
    row.update({"corpus": "avspeech", "clip_key": "demo_clip_0", "group_id": "g0", "duration_s": 4.0, "num_frames_25hz": 100, "clean_tier": "REJECTED", "failed_stage": "stage3_av_sync", "reject_reasons_json": '["static_lip_voiceover"]', "brouhaha_c50_db": 12.5})
    pq_p = tmp_path / "demo.curated.parquet"
    pq.write_table(pa.Table.from_pylist([row], schema=CURATED_PARQUET_SCHEMA), str(pq_p))
    cur_html = build_curation_inspection_html(parquet_path=pq_p, assets_dir=None, out_html=tmp_path / "cur_report.html", max_samples=4)
    assert cur_html.is_file()
    cur_txt = cur_html.read_text(encoding="utf-8")
    assert "画面嘴唇几乎没动" in cur_txt and "自然混响提示" in cur_txt
