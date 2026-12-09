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
        choices=["avspeech_conformed", "directory_tree", "longform_dialog", "jsonl_manifest"],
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
        vol = vols[0]

    adapter = build_corpus_adapter(
        cfg,
        corpus_type=args.corpus_type,
        corpus_name=args.corpus_name,
        source_path=args.source_path,
        volume_label=vol or "pilot",
    )
    suffix = f"_n{args.max_clips}" if args.max_clips else ""
    shard_label = f"{args.corpus_name}_{vol or 'shard'}{suffix}"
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
    ap.add_argument("--assets-dir", default=None, help="Optional curated .npz/.target.wav directory")
    ap.add_argument("--episode-sec", type=float, default=16.0)
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()

    pool: list[CleanSpeechClipItem] = []
    silent_by_spk: dict[str, list[np.ndarray]] = {}

    if args.assets_dir and Path(args.assets_dir).is_dir():
        import soundfile as sf

        for npz_p in sorted(Path(args.assets_dir).rglob("*.npz"))[:40]:
            data = np.load(str(npz_p))
            grp = str(data["group_id"]) if "group_id" in data else (
                npz_p.stem.split("__")[1] if "__" in npz_p.stem else npz_p.stem
            )
            if "silent_face_rgb" in data and len(data["silent_face_rgb"]) >= 4:
                silent_by_spk.setdefault(grp, []).append(data["silent_face_rgb"])

            if npz_p.name.endswith(".neg.npz"):
                continue
            wav_p = npz_p.with_name(npz_p.stem + ".target.wav")
            if not wav_p.is_file():
                continue
            wav, _ = sf.read(str(wav_p), dtype="float32")
            face = data["face_rgb"]
            sil_f = data["silent_face_rgb"] if ("silent_face_rgb" in data and len(data["silent_face_rgb"]) >= 4) else None
            if len(face) >= 25 and len(wav) >= len(face) * 640:
                pool.append(
                    CleanSpeechClipItem(
                        clip_id=npz_p.stem,
                        speaker_group_id=grp,
                        face_rgb=face,
                        clean_audio_16k=wav[: len(face) * 640],
                        silent_face_rgb=sil_f,
                    )
                )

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

    ds = LongFormAVTSEDataset(
        pool,
        silent_face_by_speaker=silent_by_spk,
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

    opt.zero_grad()
    est, pvad_logits = model(mix, vid)
    losses = criterion(est, tar, mix, pvad, pred_pvad_logits_25hz=pvad_logits, valid_frames_25hz=vf)
    losses["loss"].backward()
    grad_norm = float(
        torch.sqrt(sum(torch.sum(p.grad**2) for p in model.parameters() if p.grad is not None)).item()
    )
    opt.step()

    gate = InferenceSilenceGateAndMemoryAnchor()
    clamped = gate.apply_hysteresis_clamp(est.detach(), torch.sigmoid(pvad_logits.detach()))
    reg = batch["regime_25hz"][0].numpy()
    metrics = evaluate_longform_avtse_episode(
        clamped[0].cpu().numpy(),
        tar[0].cpu().numpy(),
        mix[0].cpu().numpy(),
        pvad[0].cpu().numpy(),
        regime_25hz=reg,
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


if __name__ == "__main__":
    main_verify_e2e()
