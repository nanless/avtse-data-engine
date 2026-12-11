# 双卡 A800（`dev_a800_2gpus`）生产运维与资产清单

---

## 一、主机硬件与存储红线

| 资源 | 实测配置 | 运维红线 |
| :--- | :--- | :--- |
| **GPU** | `2 × NVIDIA A800-SXM4-80GB`（CUDA 12.8） | 单 Worker 显存 ~4–5 GiB；推荐每卡开 4–5 路并发（共 8–10 路） |
| **CPU / 内存** | 128 逻辑核 / **503 GiB RAM**（可用 463 GiB） | 每 Worker 限 `OMP_NUM_THREADS=4`、`cv2.setNumThreads(2)`；AVSpeech `.tar` 走纯内存 `BytesIO` 零磁盘写 |
| **系统盘 `/`** | 370G（**仅剩 24G，94% 已用** ⚠️） | **严禁向 `/` 或 `/tmp` 写缓存、临时文件或产物！** `TMPDIR` 与 `--basetemp` 绑定仓库 `.tmp` / `.pytest_tmp` |
| **`/root/group-shared`** | 1.1P（可用 **106T**） | 生产产物、模型权重、基准测试集与暂存目录首选盘 |
| **`/aispeech-cfs`** | 300T（可用 14T，只读冷库） | 全部原始冷存储语料严禁写入或原地解压 |

---

## 二、本机已落盘可直接复用的黄金资产一览

### 1. 语料与声学库
- **大规模野生底池**：`AVSpeech`（`2.4T` 161 卷 `.tar`）、`VoxCeleb2`（`1.3T` + 热盘 `622G`）、`LRS2/LRS3/MuAViC`（`464G`）、`Chinese-LiPS`（`23G`，另有 `mandarin_avsr` 等目录；合计约 `134G`）；
- **自然多方对话（强烈优先接入！）**：**`CANDOR`（`887G`，166 个 `.zip` 1,656 场独立双轨对话）**、**`RoomReader`（`149G`，322 个 mp4 clip，30 场多方会议）**、**`MISP`（`184G`，远场客厅/会议）**；
- **真实世界测试基准**：`RealSSA`（`80G`，含 `faces/mouth/transcripts/metadata.jsonl`）、`Real-World-AVSE`（`8.8G`）、`UniTalk-ASD`（`101G`）、`AVCocktail`（`39G`）；
- **真实 RIR 与三层自然噪声库**（`/root/group-shared/voiceprint/data/noise/`）：`OpenSLR28 RIRS_NOISES`（`real_rirs_isotropic_noises` 下 417 个 wav；其中 325 条带 `room_id` 的实测 RIR，其余为 isotropic noise）、`wham-noise`（2.8 万真实咖啡馆/酒吧）、`chime4noise`（50 小时咖啡/街景/公交）、`DEMAND-noise`（净场景）、`QUT-noise`、`manually_recorded_noises`（白名单日常事件）、`freesound_downloaded_noises`（白名单事件）、`musan/music`（仅 `ANNOTATIONS vocal==N` 纯器乐）。`DNS5`/`AudioSet` 因含大量警笛/尖啸/人声，默认不再作为主噪声源。

### 2. 已下载强力模型权重
- 现行提纯核心：`Nemotron-3 Diarization`、`ReDimNet2-Plus`、`Brouhaha`、`DNSMOS`、`InsightFace buffalo_l`；
- 可扩展升级权重（路径与状态已核验）：`WeMM-Video-9B`（20.98G，GitCode LFS，5 shard SHA OK）、`Qwen3-Omni-30B-A3B-Instruct`（66G）、`Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`（62G）、`MiniCPM-o-4_5`（19G）、`nvidia/audio-flamingo-next-hf`（16G）、`SAM-Audio large`（14.86G）、`SAM-Audio judge`（6.14G）、`StableSyncNet`（1.61G `.pt` + 1.61G ONNX）、`FireRedVAD`（6.8M）、`BiSeNet 79999_iter.pth` + `bisenet_face_parsing.onnx`（147M）、`Qwen3-ASR-1.7B` + `Qwen3-ForcedAligner-0.6B`、`PE-A-Frame-Large`（5.5G）、`AV-HuBERT` 代码仓。完整路径/体积/许可见 [`model_asset_manifest.md`](model_asset_manifest.md)；WeMM 的 Transformers smoke 运行说明见 [`wemm_runtime.md`](wemm_runtime.md)。

---

## 三、`v2.2.0` 实测性能基准（双卡 A800）

| 版本 | 单 Worker 稳态耗时 | 单 Worker 速度 | 纯静音废片早退耗时 | 双卡 A800 (10 Workers) 推算 | 跑完 200 万 AVSpeech |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `v2.1.0` 旧版 | `23.5–25.8 s/clip` | ~145 clips/h | `23,500 ms` | ~1,450 clips/h (6W) | ~58 天 |
| **`v2.2.0` 现版** | **中位 `1.41 s/clip`（`18.3×`）；均值 `2.10 s/clip`（`12.3×`）** | **`~1,700–2,550 clips/h`** | **`20.8 ms`**（**1,130×**） | **`~17,000–25,500 clips/h`** | **~3.3–4.9 天** |

> 注：`1.41/2.10 s/clip` 由 `outputs/v2p2_audit_run/*.curated.parquet` 的 `elapsed_ms` 逐条复算（60 条；首条含约 17 s 模型加载）；`20.8 ms` 早退为单次实测，逐条日志未归档。

---

## 四、生产并发启动模板

```bash
export TMPDIR=/root/code/github_repos/avtse-data-engine/.tmp
source /root/miniforge3/bin/activate avtse-data-engine

avtse-curate-fleet \
  --config configs/dev_a800_2gpus.yaml \
  --split train \
  --gpu-ids 0,1 \
  --workers-per-gpu 4 \
  --cpu-threads 4 \
  --out-dir /root/group-shared/voiceprint/data/multimodal/multimodal/audio-visual/derived/avtse_curated_v2p2 \
  --save-assets \
  --resume
```
