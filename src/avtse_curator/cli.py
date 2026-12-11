"""Unified CLI entrypoints for `avtse-data-engine`."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from avtse_curator.config import load_config
from avtse_curator.dataset.longform_mixer import (
    CleanSpeechClipItem,
    LongFormAVTSEDataset,
    collate_avtse_batch,
    load_curated_asset_pool,
)
from avtse_curator.io.companion_corpora import export_companion_inventory_json, inspect_companion_corpora
from avtse_curator.losses.metrics import evaluate_longform_avtse_episode
from avtse_curator.losses.silence_aware_loss import (
    InferenceSilenceGateAndMemoryAnchor,
    SilenceAwareAVTSELoss,
)
from avtse_curator.pipeline.curator_worker import build_corpus_adapter, run_adapter_curation


def main_download_models() -> None:
    """Verify required server ONNX weights & optionally fetch InsightFace `buffalo_l`."""
    ap = argparse.ArgumentParser(description="Verify & provision weights for avtse-data-engine")
    ap.add_argument("--config", default=None, help="Optional YAML config override")
    ap.add_argument("--fetch-insightface", action="store_true", help="Download InsightFace buffalo_l ONNX pack")
    args = ap.parse_args()

    cfg = load_config(args.config)
    keys = [
        ("nemotron3_diar_onnx", True),
        ("redimnet2_plus_onnx", True),
        ("brouhaha_onnx", True),
        ("silero_vad_onnx", False),
        ("dnsmos_primary_onnx", True),
        ("dnsmos_p808_onnx", False),
    ]
    print("=== avtse-data-engine Model Registry Audit ===")
    missing_req = []
    for k, req in keys:
        p = cfg.model_path(k)
        ok = p.is_file()
        tag = "OK" if ok else ("MISSING (REQUIRED)" if req else "MISSING (OPTIONAL)")
        print(f"  {k:<22} : {tag} -> {p}")
        if req and not ok:
            missing_req.append(k)

    if args.fetch_insightface:
        root = cfg.model_path("insightface_root")
        pack_dir = root / "models" / "buffalo_l"
        pack_dir.mkdir(parents=True, exist_ok=True)
        if not (pack_dir / "det_10g.onnx").is_file():
            try:
                os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
                from huggingface_hub import hf_hub_download

                zp = hf_hub_download(
                    repo_id="Gourieff/ReActor",
                    repo_type="dataset",
                    filename="models/buffalo_l.zip",
                )
                with zipfile.ZipFile(zp, "r") as zf:
                    for member in zf.namelist():
                        if member.endswith(".onnx"):
                            (pack_dir / Path(member).name).write_bytes(zf.read(member))
            except Exception as exc:
                print(f"  [WARN] HF mirror fetch fallback ({exc}); trying InsightFace default...")

        from insightface.app import FaceAnalysis

        fa = FaceAnalysis(
            name="buffalo_l",
            root=str(root),
            allowed_modules=["detection", "recognition", "landmark_2d_106"],
            providers=["CPUExecutionProvider"],
        )
        fa.prepare(ctx_id=-1, det_size=(320, 320))
        print(f"  insightface_buffalo_l  : OK -> {pack_dir}")

    if missing_req:
        raise SystemExit(f"Missing required ONNX weights: {missing_req}")
    print("All required ONNX weights verified.")


def main_inspect_corpora() -> None:
    """Audit `/aispeech-cfs/voiceprint/data/multimodal` companion datasets."""
    ap = argparse.ArgumentParser(description="Inspect multimodal corpora on cold/hot storage")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    mroot = cfg.get("paths.companion_multimodal_root")
    statuses = inspect_companion_corpora(mroot)
    for s in statuses:
        gb = s.total_size_bytes / (1024**3)
        print(
            f"[{s.slug:<16}] exists={str(s.exists):<5} files={s.archive_files:<4} "
            f"size={gb:7.2f} GiB | {s.role_in_avtse}"
        )
    if args.out_json:
        export_companion_inventory_json(mroot, args.out_json)
        print(f"Saved inventory JSON -> {args.out_json}")


def main_pilot_audit() -> None:
    """Run a pilot or production curation shard on GPU and emit Zstd Parquet + `.done.json`."""
    ap = argparse.ArgumentParser(description="Run multi-corpus GPU curation")
    ap.add_argument("--config", default=None)
    ap.add_argument(
        "--corpus-type",
        default="avspeech_conformed",
        choices=["avspeech_conformed", "directory_tree", "longform_dialog", "candor_zip", "roomreader", "jsonl_manifest"],
    )
    ap.add_argument("--corpus-name", default="avspeech")
    ap.add_argument("--source-path", default=None)
    ap.add_argument("--volume-label", default=None, help="Specific conformed volume (auto-picks first if omitted)")
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--save-assets", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Skip shard if verified .done.json already exists")
    args = ap.parse_args()

    cfg = load_config(args.config)
    vol = args.volume_label
    if args.corpus_type == "avspeech_conformed" and not vol:
        from avtse_curator.io.tos_conformed import ConformedColdSnapshot

        snap = ConformedColdSnapshot(args.source_path or cfg.get("paths.tos_conformed_root"))
        vols = snap.list_volumes()
        if not vols:
            raise SystemExit("No conformed volumes found in snapshot receipt")
        vol = vols[0]

    adapter = build_corpus_adapter(
        cfg,
        corpus_type=args.corpus_type,
        corpus_name=args.corpus_name,
        source_path=args.source_path,
        volume_label=vol or "pilot",
    )
    suffix = f"_n{args.max_clips}" if args.max_clips else ""
    shard_label = f"{adapter.corpus_name}_{vol or 'shard'}{suffix}"
    summary = run_adapter_curation(
        cfg,
        adapter,
        shard_label=shard_label,
        max_clips=args.max_clips,
        out_dir=args.out_dir,
        device_id=args.device_id,
        save_curated_assets=args.save_assets,
        skip_if_done=args.resume,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main_curate_shard() -> None:
    """Production shard curation worker across any supported corpus adapter."""
    main_pilot_audit()


class _TinyAVTSERefProbeNet(nn.Module):
    """Lightweight differentiable AV-TSE + parallel 25Hz `pVAD` probe verifying E2E gradient flow."""

    def __init__(self) -> None:
        super().__init__()
        self.vis_enc = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=4, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.aud_frame_enc = nn.Linear(640, 32)
        self.fusion = nn.GRU(16 + 32, 32, batch_first=True, bidirectional=True)
        self.pvad_head = nn.Linear(64, 1)
        self.frame_mask_head = nn.Sequential(nn.Linear(64, 640), nn.Sigmoid())

    def forward(self, mix_audio: torch.Tensor, video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T_f, C, H, W = video.shape
        v_feat = self.vis_enc(video.reshape(B * T_f, C, H, W)).reshape(B, T_f, 16)
        a_frames = mix_audio[:, : T_f * 640].reshape(B, T_f, 640)
        a_feat = torch.tanh(self.aud_frame_enc(a_frames))
        h, _ = self.fusion(torch.cat([v_feat, a_feat], dim=-1))
        pvad_logits = self.pvad_head(h).squeeze(-1)
        mask = self.frame_mask_head(h).reshape(B, T_f * 640)
        est = mix_audio[:, : T_f * 640] * mask
        return est, pvad_logits


def main_verify_e2e() -> None:
    """Verify 15s–30s 4-state dynamic mixing DataLoader + SilenceAwareAVTSELoss forward/backward on GPU."""
    ap = argparse.ArgumentParser(description="Verify LongFormAVTSEDataset + SilenceAwareAVTSELoss E2E")
    ap.add_argument("--config", default=None, help="Optional YAML config override")
    ap.add_argument("--assets-dir", default=None, help="Optional curated .npz/.target.wav directory")
    ap.add_argument("--episode-sec", type=float, default=16.0)
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()

    cfg = load_config(args.config)
    pool: list[CleanSpeechClipItem] = []
    silent_by_spk: dict[str, list[np.ndarray]] = {}

    if args.assets_dir and Path(args.assets_dir).is_dir():
        pool, silent_by_spk = load_curated_asset_pool(args.assets_dir, max_clips=40, min_frames=25)

    distinct_spks = {it.speaker_group_id for it in pool}
    if len(distinct_spks) < 2:
        rng = np.random.default_rng(42)
        for spk_i in range(4):
            T_c = 75
            t_ax = np.arange(T_c * 640, dtype=np.float32) / 16000.0
            f0 = 125.0 + 35.0 * spk_i
            clean_w = (0.18 * np.sin(2 * np.pi * f0 * t_ax) + 0.08 * np.sin(4 * np.pi * f0 * t_ax)).astype(
                np.float32
            )
            face_c = rng.integers(40, 200, size=(T_c, 112, 112, 3), dtype=np.uint8)
            sil_c = rng.integers(40, 200, size=(20, 112, 112, 3), dtype=np.uint8)
            pool.append(
                CleanSpeechClipItem(
                    clip_id=f"synth_clip_{spk_i}",
                    speaker_group_id=f"spk_{spk_i}",
                    face_rgb=face_c,
                    clean_audio_16k=clean_w,
                    silent_face_rgb=sil_c,
                )
            )

    mix_cfg = dict(cfg.get("dynamic_mixing", {}))
    mix_cfg["full_ta_episode_prob"] = 0.0
    ds = LongFormAVTSEDataset(
        pool,
        silent_face_by_speaker=silent_by_spk,
        mix_cfg=mix_cfg,
        epoch_length=max(4, args.batch_size * 2),
        fixed_duration_s=args.episode_sec,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, collate_fn=collate_avtse_batch)
    batch = next(iter(loader))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _TinyAVTSERefProbeNet().to(device)
    criterion = SilenceAwareAVTSELoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    mix = batch["mixture_audio"].to(device)
    tar = batch["target_audio"].to(device)
    vid = batch["target_video"].to(device)
    pvad = batch["target_pvad"].to(device)
    vf = batch["valid_frames_25hz"].to(device)
    collar = batch["reverb_tail_collar_25hz"].to(device)

    opt.zero_grad()
    est, pvad_logits = model(mix, vid)
    losses = criterion(
        est,
        tar,
        mix,
        pvad,
        pred_pvad_logits_25hz=pvad_logits,
        valid_frames_25hz=vf,
        reverb_tail_collar_25hz=collar,
    )
    losses["loss"].backward()
    grad_norm = float(
        torch.sqrt(sum(torch.sum(p.grad**2) for p in model.parameters() if p.grad is not None)).item()
    )
    opt.step()

    gate = InferenceSilenceGateAndMemoryAnchor()
    clamped = gate.apply_hysteresis_clamp(est.detach(), torch.sigmoid(pvad_logits.detach()))
    vf0 = int(vf[0].item())
    reg = batch["regime_25hz"][0, :vf0].numpy()
    metrics = evaluate_longform_avtse_episode(
        clamped[0].cpu().numpy(),
        tar[0].cpu().numpy(),
        mix[0].cpu().numpy(),
        pvad[0].cpu().numpy(),
        regime_25hz=reg,
        valid_frames_25hz=vf0,
        reverb_tail_collar_25hz=batch["reverb_tail_collar_25hz"][0].numpy(),
        occlusion_type_25hz=batch["occlusion_type_25hz"][0].numpy(),
        occlusion_elapsed_sec_25hz=batch["occlusion_elapsed_sec_25hz"][0].numpy(),
    )
    regime_dist = {
        "QQ": round(float(np.mean(reg == 0)), 3),
        "SQ": round(float(np.mean(reg == 1)), 3),
        "SS": round(float(np.mean(reg == 2)), 3),
        "QS": round(float(np.mean(reg == 3)), 3),
    }
    report = {
        "device": str(device),
        "pool_clips_used": len(pool),
        "batch_mixture_shape": list(mix.shape),
        "batch_video_shape": list(vid.shape),
        "batch_lip88_shape": list(batch["target_lip_avhubert"].shape),
        "sample0_regime_distribution": regime_dist,
        "loss_total": round(float(losses["loss"].item()), 4),
        "loss_active_sdr": round(float(losses["loss_active_sdr"].item()), 4),
        "loss_active_stft": round(float(losses["loss_active_stft"].item()), 4),
        "loss_silent_energy": round(float(losses["loss_silent_energy"].item()), 4),
        "loss_pvad_bce": round(float(losses["loss_pvad_bce"].item()), 4),
        "grad_norm_finite": bool(np.isfinite(grad_norm) and grad_norm > 0.0),
        "grad_norm": round(grad_norm, 6),
        "sample0_eval_metrics": metrics,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main_curate_fleet() -> None:
    """Multi-GPU spawn-isolated volume curation fleet."""
    from avtse_curator.pipeline.fleet_runner import resolve_volume_list, run_fleet_avspeech_volumes

    ap = argparse.ArgumentParser(description="Run multi-GPU spawn-isolated AVSpeech curation fleet")
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default=None, choices=["train", "test"])
    ap.add_argument("--volumes", nargs="*", default=[])
    ap.add_argument("--max-volumes", type=int, default=None)
    ap.add_argument("--max-clips-per-volume", type=int, default=None)
    ap.add_argument("--gpu-ids", default="0,1")
    ap.add_argument("--workers-per-gpu", type=int, default=2)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--save-assets", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    vols = resolve_volume_list(args.config, split=args.split, explicit=args.volumes)
    if args.max_volumes is not None:
        vols = vols[: args.max_volumes]
    gpus = [int(x.strip()) for x in args.gpu_ids.split(",") if x.strip()]
    summary = run_fleet_avspeech_volumes(
        config_path=args.config,
        volumes=vols,
        out_dir=args.out_dir,
        gpu_ids=gpus,
        workers_per_gpu=args.workers_per_gpu,
        max_clips_per_volume=args.max_clips_per_volume,
        save_assets=args.save_assets,
        resume=args.resume,
        cpu_threads_per_worker=args.cpu_threads,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main_inspect_html() -> None:
    """Generate a zero-CDN interactive offline HTML inspection & A/B listening report."""
    from avtse_curator.viz.html_inspector import build_curation_inspection_html, build_mixing_inspection_html

    ap = argparse.ArgumentParser(description="Build interactive offline HTML inspection & A/B listening report")
    ap.add_argument("--mode", choices=["curation", "mixing"], required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--parquet", default=None)
    ap.add_argument("--assets-dir", default=None)
    ap.add_argument("--out-html", required=True)
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--episode-sec", type=float, default=18.0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.mode == "curation":
        if not args.parquet:
            raise SystemExit("--parquet is required for --mode curation")
        out_p = build_curation_inspection_html(
            parquet_path=args.parquet,
            assets_dir=args.assets_dir,
            out_html=args.out_html,
            max_samples=args.samples,
        )
    else:
        out_p = build_mixing_inspection_html(
            assets_dir=args.assets_dir,
            mix_cfg=cfg.get("dynamic_mixing", {}),
            out_html=args.out_html,
            num_episodes=args.samples,
            episode_sec=args.episode_sec,
            seed=args.seed,
        )
    print(json.dumps({"mode": args.mode, "out_html": str(out_p)}, indent=2, ensure_ascii=False))


def main_build_benchmark() -> None:
    """Build deterministic Track A frozen 6-bucket long-form AV-TSE benchmark."""
    from avtse_curator.benchmark.frozen_builder import BENCHMARK_BUCKETS, build_frozen_longform_benchmark
    from avtse_curator.dataset.longform_mixer import load_curated_asset_bundle
    from avtse_curator.dataset.noise_bank import ThreeLayerNoiseBank, discover_default_natural_noise_dirs
    from avtse_curator.dataset.rir_bank import HybridRIRBank
    from avtse_curator.dataset.visual_degradation import AlphaMattingOccluderBank

    ap = argparse.ArgumentParser(description="Build frozen bit-reproducible Track A AV-TSE benchmark")
    ap.add_argument("--assets-dir", required=True, help="Curated test-split .npz/.target.wav directory")
    ap.add_argument("--out-dir", required=True, help="Benchmark output directory")
    ap.add_argument("--dedup-manifest", default=None, help="Optional dedup_manifest.json from avtse-dedup-speakers")
    ap.add_argument("--rir-root", default=None, help="Optional real measured RIR root (uses test split)")
    ap.add_argument("--noise-root", default=None, help="Auto-discover WHAM/DEMAND/CHiME4/QUT/manual/DNS5/MUSAN under noise root")
    ap.add_argument("--ambient-noise-dir", nargs="*", default=None)
    ap.add_argument("--burst-noise-dir", nargs="*", default=None)
    ap.add_argument("--music-dir", nargs="*", default=None)
    ap.add_argument("--occluder-dir", default=None, help="Optional RGBA PNG occluder directory (uses test split)")
    ap.add_argument("--scale", type=float, default=1.0, help="Scale default 600-episode bucket counts (e.g. 0.1 = 60)")
    ap.add_argument("--duration-sec", type=float, default=None, help="Optional uniform episode duration override")
    ap.add_argument("--seed", type=int, default=202601)
    ap.add_argument("--name", default="avtse_bench_v1")
    args = ap.parse_args()

    pool, sil_map, hm_map = load_curated_asset_bundle(
        args.assets_dir, dedup_manifest_path=args.dedup_manifest
    )
    if len({c.speaker_group_id for c in pool}) < 2:
        raise SystemExit(f"Need >= 2 distinct speakers in {args.assets_dir} to build benchmark")

    rir_b = HybridRIRBank(args.rir_root, split="test") if args.rir_root else None
    noise_b = None
    amb_dirs: list[str | Path] = list(args.ambient_noise_dir or [])
    bst_dirs: list[str | Path] = list(args.burst_noise_dir or [])
    mus_dirs: list[str | Path] = list(args.music_dir or [])
    if args.noise_root:
        disc = discover_default_natural_noise_dirs(args.noise_root)
        amb_dirs = amb_dirs or disc["ambient_dirs"]
        bst_dirs = bst_dirs or disc["burst_dirs"]
        mus_dirs = mus_dirs or disc["music_dirs"]
    if amb_dirs or bst_dirs or mus_dirs:
        noise_b = ThreeLayerNoiseBank(
            ambient_dirs=amb_dirs,
            burst_dirs=bst_dirs,
            music_dirs=mus_dirs,
            split="test",
        )
    occ_b = AlphaMattingOccluderBank(args.occluder_dir, split="test") if args.occluder_dir else None
    counts = {k: max(1, int(round(v["default_count"] * float(args.scale)))) for k, v in BENCHMARK_BUCKETS.items()}
    card = build_frozen_longform_benchmark(
        pool,
        out_dir=args.out_dir,
        silent_face_by_speaker=sil_map,
        silent_hard_motion_by_speaker=hm_map,
        rir_bank=rir_b,
        noise_bank=noise_b,
        occluder_bank=occ_b,
        bucket_counts=counts,
        duration_override_s=args.duration_sec,
        seed=args.seed,
        benchmark_name=args.name,
    )
    print(json.dumps(card, indent=2, ensure_ascii=False))


def main_eval_benchmark() -> None:
    """Evaluate predictions (or raw mixture passthrough baseline) on a frozen Track A benchmark."""
    from avtse_curator.benchmark.evaluator import evaluate_benchmark_directory

    ap = argparse.ArgumentParser(description="Evaluate model predictions on Track A frozen AV-TSE benchmark")
    ap.add_argument("--benchmark-dir", required=True)
    ap.add_argument("--predictions-dir", default=None, help="Directory of <episode_id>.wav (omitted = mixture baseline)")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    rep = evaluate_benchmark_directory(
        args.benchmark_dir, predictions_dir=args.predictions_dir, out_json=args.out_json
    )
    print(json.dumps({"total_episodes": rep["total_episodes"], "overall": rep["overall"], "by_bucket": rep["by_bucket"]}, indent=2, ensure_ascii=False))


def main_omni_audit() -> None:
    """Audit BORDERLINE_REVIEW or test-set clips with local (Qwen3-Omni / optional WeMM) or cloud Omni LLMs."""
    import pyarrow.parquet as pq
    import soundfile as sf

    from avtse_curator.omni import (
        OmniBorderlineJudge,
        OmniDualBlindBenchmarkAuditor,
        OmniModelEndpoint,
        OpenAICompatibleOmniClient,
    )

    ap = argparse.ArgumentParser(description="Run 2026 Omni LLM borderline judge or dual-blind benchmark audit")
    ap.add_argument("--parquet", required=True, help="Curated parquet file")
    ap.add_argument("--assets-dir", required=True, help="Curated assets dir containing .npz & .target.wav")
    ap.add_argument("--tiers", nargs="+", default=["BORDERLINE_REVIEW"], help="Filter tiers to audit")
    ap.add_argument("--max-clips", type=int, default=50)
    ap.add_argument(
        "--media-mode",
        choices=("frames_plus_audio", "video_url", "audio_only"),
        default="frames_plus_audio",
        help="frames_plus_audio = 2fps JPEG frames + full WAV (default); video_url = native MP4; audio_only = WAV only",
    )
    ap.add_argument("--sample-fps", type=float, default=2.0, help="Frame sampling rate for frames_plus_audio mode")
    ap.add_argument("--max-frames", type=int, default=24, help="Maximum JPEG frames per clip for frames_plus_audio mode")
    ap.add_argument("--primary-url", required=True, help="OpenAI-compatible base URL (local vLLM or cloud)")
    ap.add_argument("--primary-model", required=True, help="e.g. tencent/WeMM-Video-9B or qwen3.8-omni-flash")
    ap.add_argument("--primary-key-env", default="AVTSE_OMNI_API_KEY")
    ap.add_argument("--secondary-url", default=None, help="Optional 2nd Omni base URL for dual-blind voting")
    ap.add_argument("--secondary-model", default=None)
    ap.add_argument("--secondary-key-env", default="AVTSE_OMNI_SECONDARY_API_KEY")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    if bool(args.secondary_url) != bool(args.secondary_model):
        raise SystemExit("Both --secondary-url and --secondary-model must be provided together for dual-blind mode")

    rows = pq.read_table(args.parquet).to_pylist()
    allowed_tiers = set(args.tiers)
    picked = [r for r in rows if r.get("clean_tier") in allowed_tiers][: int(args.max_clips)]
    assets_p = Path(args.assets_dir)

    items = []
    for r in picked:
        an = r.get("asset_pack")
        face, wav, mp4 = None, None, None
        if an:
            ap_npz = assets_p / str(an)
            if ap_npz.is_file():
                with np.load(str(ap_npz)) as d:
                    if "face_rgb" in d:
                        face = d["face_rgb"]
                base_stem = (
                    ap_npz.name[: -len(".borderline.npz")]
                    if ap_npz.name.endswith(".borderline.npz")
                    else ap_npz.stem
                )
                for suffix in (".borderline.wav", ".target.wav"):
                    wp = ap_npz.with_name(base_stem + suffix)
                    if wp.is_file():
                        wav, _ = sf.read(str(wp), dtype="float32")
                        break
                for suffix in (".mp4", ".borderline.mp4"):
                    vp = ap_npz.with_name(base_stem + suffix)
                    if vp.is_file():
                        mp4 = str(vp)
                        break
        if face is None and wav is None and mp4 is None:
            continue
        items.append(
            {
                "clip_key": r["clip_key"],
                "frames_rgb": face,
                "audio_16k": wav,
                "mp4_path": mp4,
                "duration_s": float(r.get("clean_span_sec") or r.get("duration_s") or 0.0),
                "preliminary_flags": json.loads(r.get("reject_reasons_json") or "[]"),
                "c50_db": r.get("brouhaha_c50_db"),
            }
        )

    j1 = OmniBorderlineJudge(
        OpenAICompatibleOmniClient(
            OmniModelEndpoint(
                "primary",
                args.primary_url,
                args.primary_model,
                api_key_env=args.primary_key_env,
                media_mode=args.media_mode,
                sample_fps=args.sample_fps,
                max_frames=args.max_frames,
            )
        )
    )
    if args.secondary_url and args.secondary_model:
        j2 = OmniBorderlineJudge(
            OpenAICompatibleOmniClient(
                OmniModelEndpoint(
                    "secondary",
                    args.secondary_url,
                    args.secondary_model,
                    api_key_env=args.secondary_key_env,
                    media_mode=args.media_mode,
                    sample_fps=args.sample_fps,
                    max_frames=args.max_frames,
                )
            )
        )
        rep = OmniDualBlindBenchmarkAuditor(j1, j2).audit_batch(items, out_json=args.out_json)
    else:
        verdicts = [
            j1.judge_clip(
                clip_key=it["clip_key"],
                frames_rgb=it["frames_rgb"],
                audio_16k=it["audio_16k"],
                duration_s=it["duration_s"],
                preliminary_flags=it["preliminary_flags"],
                c50_db=it["c50_db"],
                mp4_path=it.get("mp4_path"),
            ).to_dict()
            for it in items
        ]
        rep = {"model": args.primary_model, "total_audited": len(verdicts), "verdicts": verdicts}
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("verdicts", "consensus_admit", "consensus_reject", "human_review_queue")}, indent=2, ensure_ascii=False))


def main_dedup_speakers() -> None:
    """Run Stage-1.5 bimodal speaker deduplication & train/test quarantine manifest generation."""
    from avtse_curator.pipeline.speaker_dedup import (
        cluster_and_quarantine_speaker_leakage,
        load_identity_records_from_assets,
    )

    ap = argparse.ArgumentParser(description="Stage-1.5 bimodal speaker deduplication & train/test leakage quarantine")
    ap.add_argument("--train-assets-dirs", nargs="+", required=True, help="One or more curated train asset directories")
    ap.add_argument("--eval-assets-dirs", nargs="*", default=[], help="Curated val/test asset directories (protected)")
    ap.add_argument("--out-manifest", required=True, help="Output dedup_manifest.json path")
    ap.add_argument("--bimodal-sv-thresh", type=float, default=0.62)
    ap.add_argument("--bimodal-face-thresh", type=float, default=0.55)
    args = ap.parse_args()

    records = []
    for d in args.train_assets_dirs:
        records.extend(load_identity_records_from_assets(d, split="train"))
    for d in args.eval_assets_dirs:
        records.extend(load_identity_records_from_assets(d, split="test"))
    res = cluster_and_quarantine_speaker_leakage(
        records,
        bimodal_sv_thresh=float(args.bimodal_sv_thresh),
        bimodal_face_thresh=float(args.bimodal_face_thresh),
    )
    # Include both clip_id -> cluster_id AND group_id -> cluster_id so `.neg.npz` files stay mapped to the exact same cluster!
    clip_to_cluster = dict(res["cluster_ids"])
    for rec in records:
        if rec.clip_id in clip_to_cluster and rec.group_id not in clip_to_cluster:
            clip_to_cluster[rec.group_id] = clip_to_cluster[rec.clip_id]
    payload = {
        "total_records": res["total_records"],
        "num_clusters": res["num_clusters"],
        "train_eval_cluster_overlap": res["train_eval_cluster_overlap"],
        "quarantined_clip_ids": list(res["quarantined_train_ids"]),
        "quarantine_reasons": dict(res["quarantine_reasons"]),
        "clip_to_cluster_id": clip_to_cluster,
    }
    out_p = Path(args.out_manifest)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "clip_to_cluster_id"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main_verify_e2e()
