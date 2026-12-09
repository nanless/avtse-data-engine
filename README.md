# avtse-data-engine

**面向长视频音视频目标说话人提取与语音分离（Long-Form AV-TSE / AVSS）的跨数据集多模态数据提纯、三模态 25Hz 状态仲裁与四态动态混音引擎**

- **Python**: `3.10+`
- **Runtime**: `PyTorch 2.4+ (CUDA 12.x)` · `ONNXRuntime-GPU (CUDAExecutionProvider)` · `PyAV` · `PyArrow (Zstd)`
- **Author**: `nanless`
- **License**: `Apache-2.0`

`avtse-data-engine` 是一套专为**长时连续视频音视频目标说话人语音分离/提取（Audio-Visual Target Speaker Extraction, AV-TSE）**设计的工业级跨语料数据处理与在线动态混音训练引擎，原生支持 **AVSpeech**、**VoxCeleb2**、**VoxBlink2**、**LRS2 / LRS3**、**MuAViC**、**CANDOR**、**RoomReader**、**UniTalk-ASD**、**Real-World-AVSE** 以及任意自定义 JSONL 多模态清单。

本引擎聚焦解决的核心业务契约是：
- **模型输入**：较长的连续完整视频流 + 完整的带噪/多人混合音频流；
- **模型输出**：**仅当目标说话人真实发声说话（伴随同步发声唇动）时**，无损分离出该目标说话人的**唯一纯净干声**（彻底剥离背景噪声、BGM、晚期混响与其他所有说话人声音）；**当目标说话人不说话时**（包括画面中闭嘴倾听、点头、微笑、咀嚼等非发声唇动，或背景存在高能量旁人说话与噪声），**必须将一切声音彻底抑制归零（输出全静音）**。

## 目录（Table of Contents）

1. [为什么传统野生数据集与 AVSR 预处理管线会导致 AV-TSE 彻底失效？](#1-为什么传统野生数据集与-avsr-预处理管线会导致-av-tse-彻底失效)
2. [核心架构总览：离线多门控提纯 + 在线四态动态声学重混](#2-核心架构总览离线多门控提纯--在线四态动态声学重混)
3. [五大核心技术创新与防退化机制](#3-五大核心技术创新与防退化机制)
4. [仓库目录结构](#4-仓库目录结构)
5. [Conda 环境配置与模型权重绑定（`avtse-data-engine`）](#5-conda-环境配置与模型权重绑定avtse-data-engine)
6. [跨数据集离线提纯全流程指南（AVSpeech / VoxCeleb2 / CANDOR / 自定义清单）](#6-跨数据集离线提纯全流程指南avspeech--voxceleb2--candor--自定义清单)
7. [15s~60s 四态（SS/SQ/QS/QQ）在线动态混音 DataLoader 与静音感知损失接入](#7-15s60s-四态sssqqsqq在线动态混音-dataloader-与静音感知损失接入)
8. [输出 Parquet Schema 与五级质检门控阈值规范](#8-输出-parquet-schema-与五级质检门控阈值规范)
9. [双 A800 服务器（`dev_a800_2gpus`）实测验证与运维规范](#9-双-a800-服务器dev_a800_2gpus实测验证与运维规范)
10. [深度技术文档索引](#10-深度技术文档索引)

## 1. 为什么传统野生数据集与 AVSR 预处理管线会导致 AV-TSE 彻底失效？

在主流唇读与音视频语音识别（AVSR，如 `Auto-AVSR`、`AV-HuBERT`、`MMS-LLaMA`、`Whisper-Flamingo`）复现管线中，对 AVSpeech / VoxCeleb2 等语料的标准预处理方式与长视频静音抑制型 AV-TSE 存在 **6 项根本性物理冲突**：

| 核心维度 | 传统 AVSR 预处理产物（如 `auto_avsr` / `avspeech_video_seg16s`） | 长视频静音抑制型 AV-TSE 真实需求 | 直接混用导致的模型退化后果 |
| :--- | :--- | :--- | :--- |
| **1. 目标身份锚定** | 忽略官方起始坐标 `(face_x, face_y)`，每帧盲取最大人脸框 `max(w+h)` | 全程锁定唯一目标说话人轨迹 + 保留同框竞争人脸框 | 双人对话镜头频繁发生**身份跳变串人（Track Swap）** |
| **2. 视觉视野与平滑** | 仅裁 `96×96`（输入 `88×88` 灰度）局部嘴唇；12 帧单向队列平滑滞后 240ms | `112×112` 全脸 RGB（保留下颌、面颊、点头与闭嘴上下文）+ 零相位刚性防抖 | 丢失同框旁人排他线索（ISAM），无法区分发声唇动与无声微笑/咀嚼 |
| **3. 静默负样本比例** | 经 Whisper 非空文本过滤，**100% 持续说话短句，0% 目标闭嘴反例** | 必须包含 **20%~25% `QS` 反例**（目标人在场闭嘴/微动，旁人高声说话） | 模型先验退化为恒开通道：目标人一闭嘴，立刻漏出旁人语音（高误提取率 FER） |
| **4. 音频回归真值** | 原样保留 `16kHz` 野生带噪音频（AVSpeech 官方未用 SyncNet，仅卡 17dB 伪信噪比） | **零串音、零 BGM、低混响的唯一目标人纯净声音** | 画外提问、笑声、礼堂混响（$RT_{60} \approx 0.4\text{--}0.8\text{s}$）与垫乐污染真值，模型学会保噪与漏音 |
| **5. 伪标签相位陷阱** | 若直接用“原始带噪音轨 → 神经降噪伪干声”成对回归，或用生成式声码器重写波形 | 物理线性可加性：$x_{\text{mix}} = h_{\text{RIR}} * s_{\text{tar}} + \sum h_k * s_{\text{int},k} + n$ | 声码器重写相位导致高频齿音被抵消抹平；单人原片直接训练诱发**视觉旁路退化** |
| **6. 序列长度与损失** | `3~12s` 孤立短句 + 句级 `layer_norm` + 标准尺度不变 `SI-SDR` | **15s~60s 连续多轮对话流** + `normalize_audio=False` + 静音感知尺度敏感损失 | `SI-SDR` 在零真值区间触发 `0/0` 与 $\log(0)$ 崩溃；滑窗归一化把 `-70dB` 底噪放大成爆音 |

## 2. 核心架构总览：离线多门控提纯 + 在线四态动态声学重混

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                       OFFLINE MULTI-CORPUS CURATION PIPELINE                           │
│                                                                                        │
│  [Read-Only Cold/Hot Corpora]                                                          │
│   ├── AVSpeech conformed (161 tar vols, 2.01M pairs) ──► os.pread() ──► /dev/shm tmpfs │
│   ├── VoxCeleb2 / VoxBlink2 / LRS3 / Mandarin-AVSR   ──► DirectoryVideoCorpusAdapter   │
│   └── CANDOR / RoomReader / UniTalk / Real-World-AVSE──► JSONLManifestCorpusAdapter    │
│                              │                                                         │
│                              ▼  Exact PTS Lock: 25.0 fps + 16,000 Hz (1 frame = 640)   │
│  [Stage 1: Visual Tracking]  Anchor (face_x,face_y) + 2-State Viterbi Anti-Swap        │
│                              + Zero-Phase Savitzky-Golay Rigid Upper-Face 112x112 RGB  │
│                              │  (Zero mouth-point smoothing; occluded frames -> black) │
│                              ▼                                                         │
│  [Stage 2: 25Hz Tri-Modal Joint Arbitration FSM]                                       │
│     ├─ Multi-Context Spatial Explaining-Away ASD  P_asd(t)                             │
│     ├─ 21-Lag ([-400ms,+400ms]) Phase-Lock & Synchronizability  P_sync(t)              │
│     └─ Nemotron-3 10ms 8-Spk Overlap + 2-Pass Platinum ReDimNet2-Plus SV  S_sv(t)      │
│          ├──► STATE_A_CLEAN   ──► [Stage 3: 5-Stage Clean Vocal Funnel]                │
│          │                          ├─ TIER_GOLD   (100% Raw Waveform: SNR≥25, C50≥18, │
│          │                          │               BGM≤-22dB, Ovl=0, SV≥0.82, BAK≥4.1)│
│          │                          └─ TIER_SILVER (Zero-Phase-Shift Mask, SV_pur≥0.85)│
│          └──► STATE_B_STATIC & STATE_B_HARD_MOTION (Voiceprint Veto + ±120ms Collar)   │
│                 └──► Authentic Silent & Non-Vocal Lip-Motion Negative Visual Pool      │
└────────────────────────────────────────────────────────────────────────────────────────┘
                                              │
                                              ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│               ONLINE 15s–60s 4-STATE DYNAMIC MIXING & SILENCE-AWARE LOSS               │
│                                                                                        │
│  • Same-Session / Multi-Turn Timeline Assembly (15s–60s continuous stream):            │
│      SS (42% Target+1~3 Interferers) + SQ (23% Target+Noise)                           │
│    + QS (23% Target Silent/Palindrome/30% Non-Vocal Lip Motion + Loud Interferer, GT=0)│
│    + QQ (12% Pure Noise, GT=0) + ±3f A/V Micro-Jitter + Orthogonal Lip Occlusion       │
│  • Shared-Room 3D ShoeBox RIR Convolution:                                             │
│      Input  x_mix = h_full * s_tar + Σ h_k * s_int,k + noise                           │
│      Target y_gt  = M_active · (h_[0:50ms] * s_tar)   (Zero late reverb, zero noise!)  │
│  • SilenceAwareAVTSELoss + InferenceSilenceGateAndMemoryAnchor:                        │
│      Active Scale-SDR + |S|^0.3 Complex STFT + (-35dB Soft-Floor) Silent Log-Energy    │
│      + Parallel 25Hz pVAD BCE + Anchored Speaker Memory Freezing during long silences  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

## 3. 五大核心技术创新与防退化机制

1. **免解压冷库字节偏移流式直读（Zero-Untar Cold-Storage Streaming）**：直接解析 `.members.jsonl.gz` 字节偏移，通过 `os.pread()` 将数 TB 的未压缩 `.tar` 冷库样本逐对流式读入 `/dev/shm` 内存盘并校验 SHA-256，源盘 100% 只读、零本地磁盘膨胀。
2. **声纹一票否决（Voiceprint Veto）拦截“非发声唇动 + 画外音”假阳性**：当画面内目标说话人正在微笑、咀嚼、抿嘴或无声大笑，而画外主持人或旁人正在说话时，单靠视觉或常规 ASD 极易误标为正样本。三模态状态机利用两阶段自举的 `ReDimNet2-Plus` 白金声纹锚点（单人声纹余弦 $S_{\text{sv}} < 0.34$ 一票否决）与 21 延迟同步熵门控，将其精准截获为 **`STATE_B_HARD_MOTION` 黄金硬负例**。
3. **发音预备期保护领（`±120 ms / ±3 帧` Pre-Articulation Guard Collar）**：人类发双唇音或开口元音前 `60~120 ms` 嘴唇已提前张开。状态机自动将所有 `State A / C` 发声段向两侧膨胀 3 帧并从相邻 `State B` 负样本中腐蚀移入 `QUARANTINE_IGNORE`，彻底防止模型切掉句首第 1 个音节。
4. **杜绝“静态单帧冻结捷径（Frame-Freeze Shortcut）”的乒乓回放机制**：在合成 `15s~60s` 序列的目标静默段（`QS / QQ`）时，绝不静态复制单帧（$\Delta V_t \equiv 0$ 会让 3D-CNN 几轮内学到“零帧差=静音”的作弊捷径），而是使用真实 `State B` 静默微动人脸序列做**首尾对称乒乓循环（$t_0 \to t_{K-1} \to t_1$）**，并以 `30%` 概率注入失步张嘴硬负例。
5. **抗除零与抗门控坍缩的静音感知解耦损失（`SilenceAwareAVTSELoss`）**：有声区间采用**尺度敏感 SDR + 0.3 次幂压缩复数 STFT 损失**锁定真实幅度与高频相位；静音反例区间采用带 **`-35 dB` 混合能量软地板**的对数能量惩罚 + 并联 25Hz `pVAD` 头，支持全静音（100% Target-Absent）批次零 `NaN` 稳定反向传播，并在长静默期自动冻结说话人声纹记忆库更新。

## 4. 仓库目录结构

```text
avtse-data-engine/
├── configs/
│   ├── default.yaml                         # 全局物理时钟、三模态状态机、五级门控、动态混音与损失默认配置
│   └── dev_a800_2gpus.yaml                  # 双卡 A800 服务器生产路径绑定配置（冷库 conformed + V8 ONNX 模型池）
├── docs/
│   ├── 01_PIPELINE_MISMATCH_AUDIT.md        # 野生语料与传统 AVSR 预处理管线六大结构冲突深度审计
│   ├── 02_TRIMODAL_FSM_AND_CLEAN_GATES.md   # 25fps/16kHz 零漂移解码、三模态状态机与五级金银池门控规范
│   ├── 03_DYNAMIC_MIXING_AND_LOSS_MATH.md   # 15-60s 四态动态混音、同室早期反射 RIR 与静音感知损失数学推导
│   └── 04_MULTI_CORPUS_AND_A800_OPS.md      # 多数据集适配器扩展矩阵与双 A800 生产分片运维手册
├── env/
│   ├── environment.yml                      # Conda 环境定义（avtse-data-engine, Python 3.10 + CUDA 12.x）
│   ├── requirements.txt                     # Python 运行时与测试依赖包清单
│   └── setup_env.sh                         # 幂等一键环境构建与 GPU / ONNXRuntime CUDA EP 自检脚本
├── scripts/
│   ├── download_models.py                   # 校验本地 ONNX 权重清单并可选自动拉取 InsightFace buffalo_l
│   ├── inspect_companion_corpora.py         # 盘点冷库多模态辅助数据集（CANDOR / RoomReader / Real-World-AVSE 等）
│   ├── run_pilot_audit.py                   # GPU 先导抽样提纯与留存率审计脚本
│   ├── run_corpus_curation.py               # 跨数据集生产级分片提纯入口
│   └── verify_e2e_training_step.py          # 15-60s 动态混音 DataLoader + SilenceAwareAVTSELoss 端到端梯度验证
├── src/avtse_curator/
│   ├── config.py                            # 分层 YAML + 环境变量配置解析器
│   ├── cli.py                               # 命令行工具集统一实现
│   ├── io/
│   │   ├── tos_conformed.py                 # 免解压 tar 字节偏移 pread 直读与 PyAV PTS 25fps/16kHz 零漂移解码
│   │   ├── avspeech_meta.py                 # 官方 CSV (face_x, face_y) 锚点快速索引与同源母视频多切片聚类
│   │   ├── corpus_adapters.py               # 多语料可插拔适配器（AVSpeech / 目录树 / 通用 JSONL + 镜头硬切检测）
│   │   └── companion_corpora.py             # 冷库长对话语料台账与角色映射
│   ├── visual/
│   │   ├── face_tracker.py                  # 起始坐标锚定多人脸检测 + 二状态 Viterbi 防跳变轨迹解码
│   │   ├── cropper.py                       # 零相位 Savitzky-Golay 上脸刚性防抖 + 112x112 全脸 RGB 裁剪 + MAR 能量
│   │   └── asd_sync.py                      # 同框空间排他 ASD + 21 延迟音画锁相与可同步性熵门控
│   ├── audio/
│   │   ├── dsp.py                           # 20Hz 零相位高通、Welch 有效带宽检测、伴奏能量比与 20ms 半汉宁淡入淡出
│   │   ├── onnx_models.py                   # Nemotron-3 10ms 重叠检测、ReDimNet2-Plus 声纹、Brouhaha 与 DNSMOS P.835
│   │   └── mask_purifier.py                 # Tier-Silver 零相移复数谱维纳掩码轻度净化器
│   ├── pipeline/
│   │   ├── state_machine.py                 # 25Hz 三模态联合仲裁有限状态机（含声纹否决与 ±120ms 预备期保护领）
│   │   ├── quality_gates.py                 # 五级单人干声准入漏斗（Tier-Gold / Tier-Silver / Rejected）
│   │   └── curator_worker.py                # 多数据集 GPU 分片执行器（输出 Zstd Parquet + SHA-256 .done.json）
│   ├── dataset/
│   │   ├── rir_acoustics.py                 # 3D 同室多声源 RIR 仿真与直达声+前 50ms 早期反射真值分离
│   │   ├── visual_augment.py                # 真实静默人脸乒乓循环、±3 帧音画微失步、掉帧追帧与自然嘴部遮挡
│   │   └── longform_mixer.py                # PyTorch LongFormAVTSEDataset（15s-60s SS/SQ/QS/QQ 动态在线混音）
│   └── losses/
│       ├── silence_aware_loss.py            # SilenceAwareAVTSELoss + 施密特迟滞静音钳位 + 锚定声纹记忆冻结器
│       └── metrics.py                       # 长视频评测套件（有声段 SI-SDRi/SDR + 静音段 ESR_dB / CSR / FER）
└── tests/                                   # 覆盖 DSP、状态机、视觉追踪、多语料适配、动态混音与损失函数的完整测试集
```

## 5. Conda 环境配置与模型权重绑定（`avtse-data-engine`）

### 5.1 一键构建专用 Conda 环境

在配备 NVIDIA GPU 的 Linux 服务器（如 `dev_a800_2gpus`）上执行：

```bash
cd /root/code/github_repos/avtse-data-engine
bash env/setup_env.sh
conda activate avtse-data-engine
```

`env/setup_env.sh` 具备幂等性：在已有基础语音环境的服务器上自动通过硬链接快速克隆底层 CUDA 12.8 / PyTorch 2.10 / ONNXRuntime-GPU 1.23 环境并补齐增量包与 `avtse-data-engine` 可编辑包；在全新机器上则自动从 `env/environment.yml` 完整创建。

### 5.2 核验与准备模型权重

```bash
# 核验 Nemotron-3 Diarization、ReDimNet2-Plus、Brouhaha、DNSMOS P.835 等 ONNX 模型
avtse-download-models --config configs/dev_a800_2gpus.yaml

# （可选）自动准备 InsightFace buffalo_l (SCRFD 10G + ArcFace w600k_r50 + 2d106det) 权重包
avtse-download-models --config configs/dev_a800_2gpus.yaml --fetch-insightface
```

## 6. 跨数据集离线提纯全流程指南（AVSpeech / VoxCeleb2 / CANDOR / 自定义清单）

### 6.1 盘点服务器冷库现存多模态数据集

```bash
avtse-inspect-corpora --config configs/dev_a800_2gpus.yaml --out-json outputs/corpora_inventory.json
```

### 6.2 处理 AVSpeech（直接从冷库 `conformed` `.tar` 分卷免解压流式提纯进 `/dev/shm`）

```bash
# 先导抽样审计（在 GPU 0 上从 test-00-07 分卷实测 20 条并导出提纯后的 112x112 视觉与干声资产）
avtse-pilot-audit \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type avspeech_conformed \
  --corpus-name avspeech \
  --volume-label test-00-07 \
  --max-clips 20 \
  --device-id 0 \
  --save-assets \
  --out-dir /dev/shm/avtse_pilot_run

# 双卡 A800 并行跑全量生产分卷（省去 --max-clips 即可处理整卷）
avtse-curate-corpus --config configs/dev_a800_2gpus.yaml --corpus-type avspeech_conformed --volume-label train-00-01 --device-id 0 --save-assets --out-dir /root/group-shared/voiceprint/data/multimodal/multimodal/audio-visual/derived/avtse_curated_v1/avspeech &
avtse-curate-corpus --config configs/dev_a800_2gpus.yaml --corpus-type avspeech_conformed --volume-label train-02-03 --device-id 1 --save-assets --out-dir /root/group-shared/voiceprint/data/multimodal/multimodal/audio-visual/derived/avtse_curated_v1/avspeech &
wait
```

### 6.3 处理 VoxCeleb2 / VoxBlink2 / LRS3 / Mandarin-AVSR（目录树模式）

```bash
avtse-curate-corpus \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type directory_tree \
  --corpus-name voxceleb2 \
  --source-path /path/to/voxceleb2/dev/mp4 \
  --device-id 0 \
  --save-assets \
  --out-dir /root/group-shared/voiceprint/data/multimodal/multimodal/audio-visual/derived/avtse_curated_v1/voxceleb2
```

### 6.4 处理 CANDOR / RoomReader / UniTalk-ASD / 私有长对话集（通用 JSONL 清单模式）

准备每行一条记录的 `manifest.jsonl`（`audio_path`、`face_x`、`face_y` 均为可选，未提供 `audio_path` 时自动无损提取视频内嵌音轨）：

```json
{"item_key": "candor_001_chA", "video_path": "/path/to/candor_001.mp4", "group_id": "candor_001", "speaker_id": "spk_A", "face_x": 0.28, "face_y": 0.48}
```

执行提纯：

```bash
avtse-curate-corpus \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type jsonl_manifest \
  --corpus-name candor \
  --source-path manifests/candor.jsonl \
  --device-id 0 \
  --save-assets \
  --out-dir /root/group-shared/voiceprint/data/multimodal/multimodal/audio-visual/derived/avtse_curated_v1/candor
```

## 7. 15s~60s 四态（SS/SQ/QS/QQ）在线动态混音 DataLoader 与静音感知损失接入

在你的 AV-TSE 模型（如 `AV-TFGridNet + ISAM`、`AV-MossFormer2`、`USEV` 或 `AV-Mamba`）训练代码中，可直接导入 `LongFormAVTSEDataset` 与 `SilenceAwareAVTSELoss`：

```python
import torch
from torch.utils.data import DataLoader
from avtse_curator.dataset import CleanSpeechClipItem, LongFormAVTSEDataset, collate_avtse_batch
from avtse_curator.losses import InferenceSilenceGateAndMemoryAnchor, SilenceAwareAVTSELoss

dataset = LongFormAVTSEDataset(
    clean_pool=curated_clean_items,       # List[CleanSpeechClipItem] (Tier-Gold / Tier-Silver)
    silent_face_pool=state_b_face_clips,  # List[np.ndarray] (真实 State-B 静默与硬负例微动人脸)
    noise_pool=audioset_noise_clips,      # List[np.ndarray] (AudioSet / DNS5 真实环境噪声)
    epoch_length=20000,
)
loader = DataLoader(dataset, batch_size=4, num_workers=8, collate_fn=collate_avtse_batch)

criterion = SilenceAwareAVTSELoss(
    stft_weight=0.50,
    silent_weight=0.05,
    silent_soft_floor=10.0 ** -3.5,       # -35 dB 混合能量软地板，压灭串音且防弱辅音门控坍缩
    pvad_bce_weight=0.20,
).cuda()

for batch in loader:
    mix_audio = batch["mixture_audio"].cuda()         # (B, T_samples) 完整带噪多人混合音频
    tar_audio = batch["target_audio"].cuda()          # (B, T_samples) 有声段为直达+早期反射干声，静音段严格为 0
    tar_video = batch["target_video"].cuda()          # (B, T_frames, 3, 112, 112) 全长 25fps 对齐全脸 RGB 流
    tar_lip88 = batch["target_lip_avhubert"].cuda()   # (B, 1, T_frames, 88, 88) 原位派生的 AV-HuBERT 标准灰度嘴唇流
    tar_pvad = batch["target_pvad"].cuda()            # (B, T_frames) 25Hz 帧级发声真值标签 (0 或 1)
    valid_f = batch["valid_frames_25hz"].cuda()

    est_audio, pred_pvad_logits = model(mix_audio, tar_video)

    loss_dict = criterion(
        est_audio,
        tar_audio,
        mix_audio,
        tar_pvad,
        pred_pvad_logits_25hz=pred_pvad_logits,
        valid_frames_25hz=valid_f,
    )
    loss_dict["loss"].backward()

# 长视频流式/滑窗推理：严禁局部 RMS 归一化！使用施密特迟滞静音钳位与锚定声纹记忆冻结
gate = InferenceSilenceGateAndMemoryAnchor(open_thresh=0.45, close_thresh=0.25)
clean_output = gate.apply_hysteresis_clamp(est_audio, torch.sigmoid(pred_pvad_logits))
```

也可以直接运行内置端到端验证命令检验完整数据流与反向传播梯度：

```bash
avtse-verify-e2e --assets-dir /dev/shm/avtse_pilot_run/assets --episode-sec 16.0 --batch-size 2
```

## 8. 输出 Parquet Schema 与五级质检门控阈值规范

每个分片产出的 `*.curated.parquet`（Zstd 压缩）包含以下核心审计列：

| 字段名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `corpus` / `clip_key` / `group_id` | `string` | 数据集标识、样本唯一键与同源会话/母视频聚类 ID（用于长时多段拼接） |
| `duration_s` / `num_frames_25hz` | `float` / `int` | 严格满足 `1 frame == 640 samples (40.0ms)` 锁定后的对齐时长与帧数 |
| `anchor_found` / `anchor_norm_dist` | `bool` / `float` | 首帧目标人脸与官方 `(face_x, face_y)` 的归一化匹配距离 |
| `valid_face_ratio` / `max_competitor_faces` | `float` / `int` | 目标人脸有效在场帧率及画面内最大同框竞争说话人数 |
| `clean_tier` | `string` | `TIER_GOLD`（原生态超纯净干声）/ `TIER_SILVER`（零相移掩码净化）/ `REJECTED` |
| `has_usable_negative_span` / `has_hard_lip_motion_negative` | `bool` | 是否捕获到 `≥0.4s` 的黄金闭嘴静默段或**声纹否决型非发声唇动硬负例** |
| `state_a_clean_sec` / `state_b_negative_sec` | `float` | 净目标发声时长与有效目标不说话反例时长（秒） |
| `state_ratios_json` / `spans_json` | `string (JSON)` | 8 类帧级状态占比统计与精确到帧（40ms）的区间列表 |
| `eff_bandwidth_hz` / `bgm_enr_db` / `overlap_ratio` | `float` | 真实有效高频截止带宽、背景伴奏能量比（dB）与多说话人重叠占比 |
| `min_sliding_sv_cos` / `purified_raw_sv_cos` | `float` | `ReDimNet2-Plus` 滑窗声纹一致性下界及掩码净化前后声纹保真余弦 |
| `brouhaha_snr_db` / `brouhaha_c50_db` | `float` | `Brouhaha ONNX` 实测语音段信噪比（dB）与房间早期混响清晰度 $C_{50}$（dB） |
| `dnsmos_sig` / `dnsmos_bak` / `dnsmos_ovrl` / `dnsmos_p808` | `float` | 微软 ITU-T P.835 三维解耦音质得分（重点卡 `BAK` 背景洁净度） |
| `mp4_sha256` / `wav_sha256` | `string` | 源媒体 SHA-256 完整性回执，确保 100% 可追溯 |

## 9. 双 A800 服务器（`dev_a800_2gpus`）实测验证与运维规范

本仓库已在 `dev_a800_2gpus`（2× NVIDIA A800-SXM4-80GB, 128 核 Xeon Platinum 8336C, 463 GiB RAM）上完成全链路构建与冷库实测校验：

- **Conda 运行时环境（`/root/miniforge3/envs/avtse-data-engine`）**：`Python 3.10.20` · `PyTorch 2.10.0+cu128` · `Torchaudio 2.10.0+cu128` · `ONNXRuntime-GPU 1.23.2`（`CUDAExecutionProvider` & `TensorrtExecutionProvider` 激活）· `PyAV 17.1.0` · `OpenCV 5.1.0` · `PyArrow 23.0.1` · `InsightFace 2.1` · `Pyroomacoustics 0.10.1`
- **单元测试与静态审查**：`pytest -v` **16 / 16 全部通过**，`ruff check src tests scripts` **0 告警**
- **冷库 `conformed` 流式提纯实测**：在 `test-00-07` 分卷上免解压 `os.pread()` 流式读入 `/dev/shm` 处理 24 条野生视频（`24/24 processed_ok, error_count=0`，产出 38 列 Zstd Parquet `sha256: d1559ee02c045c8717e4e0db3986374931b4740beeb7675ea6c1c507ddddcb6e`，捕获 6 段真实 `State B` 闭嘴负例与 1 段声纹否决型非发声唇动硬负例）
- **四态动态混音与静音感知损失 GPU 端到端梯度实测**：基于实测提纯资产在 A800 GPU 上合成 `16.0s` 四态序列（音频 `[2, 256000]` + 全脸 RGB 视频 `[2, 400, 3, 112, 112]`），`SilenceAwareAVTSELoss` 前向/反向传播梯度有界无 `NaN`（`grad_norm=0.159278`）。

在服务器上运行测试与代码审查：

```bash
# 运行完整单元测试套件
pytest -v

# 代码规范静态检查
ruff check src tests scripts
```

两条核心生产运维铁律：
1. **源数据 100% 只读**：所有冷库 `.tar` 与原始视频只读挂载，解码与临时抽帧仅在 `/dev/shm` 内完成并随上下文自动释放。
2. **全程禁用滑窗局部能量归一化（`normalize_audio: false`）**：无论训练还是长视频滑窗 Overlap-Add 推理，严禁对单窗口独立做 RMS/Peak 归一化，确保 `QS / QQ` 静音反例段物理归零。

## 10. 深度技术文档索引

- [`docs/01_PIPELINE_MISMATCH_AUDIT.md`](docs/01_PIPELINE_MISMATCH_AUDIT.md)：野生多模态数据集与传统 AVSR 预处理管线的结构性缺陷审计
- [`docs/02_TRIMODAL_FSM_AND_CLEAN_GATES.md`](docs/02_TRIMODAL_FSM_AND_CLEAN_GATES.md)：多数据集零漂移流式接入、三模态 25Hz 状态机与五级干声准入门控
- [`docs/03_DYNAMIC_MIXING_AND_LOSS_MATH.md`](docs/03_DYNAMIC_MIXING_AND_LOSS_MATH.md)：长序列（15s~60s）四态动态混音与静音感知损失函数数学规范
- [`docs/04_MULTI_CORPUS_AND_A800_OPS.md`](docs/04_MULTI_CORPUS_AND_A800_OPS.md)：跨数据集扩展指南与双 A800 服务器生产运维手册

## Author & License

- **Author**: `nanless`
- **License**: [Apache License 2.0](LICENSE)
