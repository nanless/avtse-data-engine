# 全量 CLI 命令与核心 Python API 参考

> 与 `pyproject.toml` `[project.scripts]` 保持 100% 自动同步（由 `tests/test_docs_sync.py` 强制校验）。

---

## 一、全部 11 个注册 CLI 命令行工具

| CLI 命令 | 入口模块函数 | 核心用途与关键参数 |
| :--- | :--- | :--- |
| **`avtse-download-models`** | `avtse_curator.cli:main_download_models` | 核查全部必需/可选 ONNX 权重，加 `--fetch-insightface` 自动拉取 `buffalo_l` |
| **`avtse-inspect-corpora`** | `avtse_curator.cli:main_inspect_corpora` | 递归盘点多模态冷库目录容量与文件数（`--config`, `--out-json`） |
| **`avtse-pilot-audit`** | `avtse_curator.cli:main_pilot_audit` | 小样本 GPU 提纯试跑与审计（`--corpus-type`, `--source-path`, `--volume-label`, `--max-clips`, `--device-id`, `--out-dir`, `--save-assets`, `--resume`） |
| **`avtse-curate-corpus`** | `avtse_curator.cli:main_curate_shard` | 单卡生产分片提纯（支持 `avspeech_conformed`, `directory_tree`, `longform_dialog`, `candor_zip`, `roomreader`, `jsonl_manifest`） |
| **`avtse-curate-fleet`** | `avtse_curator.cli:main_curate_fleet` | 多卡 `spawn` 隔离多进程并发提纯调度器（`--split`, `--volumes`, `--gpu-ids 0,1`, `--workers-per-gpu 4`, `--cpu-threads 4`, `--out-dir`, `--save-assets`, `--resume`） |
| **`avtse-dedup-speakers`** | `avtse_curator.cli:main_dedup_speakers` | Stage-1.5 跨语料声纹+人脸双模态去重与 Train/Test 防泄漏隔离清单（`--train-assets-dirs`, `--eval-assets-dirs`, `--out-manifest`） |
| **`avtse-inspect-html`** | `avtse_curator.cli:main_inspect_html` | 生成交互式离线/25fps 外链 HTML 数据体检与 1/2 键热切换试听报告（`--mode curation\|mixing`, `--parquet`, `--assets-dir`, `--out-html`, `--samples`, `--episode-sec`） |
| **`avtse-build-benchmark`** | `avtse_curator.cli:main_build_benchmark` | 构建比特可复现 Track A 6 大分桶固化长视频测试基准（`--assets-dir`, `--out-dir`, `--dedup-manifest`, `--rir-root`, `--ambient-noise-dir`, `--burst-noise-dir`, `--music-dir`, `--occluder-dir`, `--scale`, `--seed`） |
| **`avtse-eval-benchmark`** | `avtse_curator.cli:main_eval_benchmark` | 评测模型输出目录（或空参跑原始混音 0 dB 基线）在 Track A 全桶与遮挡分桶指标（`--benchmark-dir`, `--predictions-dir`, `--out-json`） |
| **`avtse-omni-audit`** | `avtse_curator.cli:main_omni_audit` | 调用本地 OpenAI 兼容 vLLM（`Qwen3-Omni-30B`；`WeMM-Video-9B` 为可选、需单独下载/patched vLLM）或云端（`Qwen3.8-Omni-Flash` / `Gemini`）执行灰区裁判或双盲投票。默认 `--media-mode frames_plus_audio`（2 fps、最多 24 帧 JPEG + 全 WAV）；`--media-mode video_url` 传原生 MP4。参数：`--parquet`, `--assets-dir`, `--tiers`, `--max-clips`, `--media-mode`, `--sample-fps`, `--max-frames`, `--primary-url`, `--primary-model`, `--secondary-url`, `--secondary-model`, `--out-json`。本地 WeMM 可用 `scripts/run_wemm_server.sh --port 8010` 暴露 OpenAI-compatible endpoint。 |
| **`avtse-verify-e2e`** | `avtse_curator.cli:main_verify_e2e` | 端到端动态混音 + 视觉桥接 + 损失前反向 + 施密特静音门 + 四态/遮挡评测冒烟验证（`--config`, `--assets-dir`, `--episode-sec`, `--batch-size`） |

---

## 二、核心 Python API 速查

### 1. 离线资产加载与在线混音（`avtse_curator.dataset`）
- `load_curated_asset_pool(assets_dir, *, max_clips=None, min_frames=25) -> (clean_pool, silent_face_by_speaker)`
- `LongFormAVTSEDataset(clean_pool, *, silent_face_by_speaker=None, rir_bank=None, noise_bank=None, mix_cfg=None, epoch_length=2000, fixed_duration_s=None, seed=2026, mode="train_dynamic")`（训练时每轮调用 `.set_epoch(epoch)`）
- `collate_avtse_batch(batch) -> dict[str, torch.Tensor]`
- `HybridRIRBank(real_rir_root, *, split="train", sr=16000, real_prob=0.55, sim_prob=0.35)`
- `ThreeLayerNoiseBank(*, ambient_dirs=(), burst_dirs=(), music_dirs=(), split="train", burst_prob=0.50, bgm_prob=0.22)`
- `AlphaMattingOccluderBank(occluder_dir, *, split="train")` & `apply_compound_video_degradation(video_frames, rng)`

### 2. 防泄漏去重、基准与 Omni 裁判
- `avtse_curator.pipeline.speaker_dedup.cluster_and_quarantine_speaker_leakage(records)`
- `avtse_curator.benchmark.build_frozen_longform_benchmark(...)` / `evaluate_benchmark_directory(...)`
- `avtse_curator.benchmark.evaluate_bidirectional_visual_bypass(...)` / `evaluate_reference_free_real_episode(...)`
- `avtse_curator.omni.{OmniModelEndpoint, OpenAICompatibleOmniClient, OmniBorderlineJudge, OmniDualBlindBenchmarkAuditor}`

### 3. 双流视觉、损失与评测
- `avtse_curator.visual.{extract_avhubert_lip_from_112, split_face_and_avhubert_lip, DualStreamFaceLipFusionBridge}`
- `avtse_curator.losses.{SilenceAwareAVTSELoss, InferenceSilenceGateAndMemoryAnchor, compute_si_sdr_db, evaluate_longform_avtse_episode}`
