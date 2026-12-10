# avtse-data-engine

**面向长视频音视频目标说话人提取与语音分离（Long-Form AV-TSE / AVSS）的跨数据集多模态数据提纯、三模态 25Hz 状态仲裁、全脸-唇部双流桥接与四态动态声学重混引擎**

- **Python**: `3.10+`
- **Core Runtime**: `PyTorch 2.4+ (CUDA 12.x)` · `ONNXRuntime-GPU (CUDAExecutionProvider)` · `InsightFace (SCRFD + ArcFace + 2d106det)` · `PyAV` · `Pyroomacoustics` · `PyArrow (Zstd)`
- **Author**: `nanless`
- **License**: `Apache-2.0`

`avtse-data-engine` 是一套专为**长时连续视频音视频目标说话人语音分离/提取（Long-Form Audio-Visual Target Speaker Extraction, AV-TSE）**构建的工业级跨语料离线数据提纯与在线动态声学重混引擎。系统原生支持 **AVSpeech（冷库免解压 `.tar` 流式直读）**、**VoxCeleb2**、**VoxBlink2**、**LRS2 / LRS3**、**MuAViC**、**CANDOR**、**RoomReader**、**UniTalk-ASD**、**Real-World-AVSE** 以及任意自定义长对话目录或 JSONL 多模态清单。

本引擎严格服务于长视频静音抑制型 AV-TSE 的核心物理契约：
- **输入**：长时连续完整视频流（提取并对齐目标说话人视觉轨迹） + 完整带噪/混响/多人重叠混合音频流 $x_{\text{mix}}(t)$；
- **有声段输出（`SQ / SS`）**：**仅当目标说话人真实发声说话时**，无损提取该目标说话人的唯一纯净干声（直达声 + 前 `50 ms` 早期反射，彻底剥离其他所有同框/画外说话人、环境噪声、背景音乐 BGM 与晚期混响）；
- **静默段输出（`QS / QQ`）**：**当目标说话人未发声说话时**（包括闭嘴倾听、点头附和、微笑、咀嚼、抿嘴等非发声唇动，哪怕此时背景存在高能量旁人说话或强噪声），**必须将输出彻底压制归零（输出严格静音）**。


## `v2.1.0` 核心升级摘要（自然混响保留口径 · 三路径唇部遮挡 · 实测留存率溯源）

- **自然混响完全接受，严禁仅因混响/房间反射拒收或篡改波形**：目标语音真值不必须是消声室干声，带自然房间混响的目标语音更贴近真实评测条件；`quality_gates.py` 不再因 `brouhaha_c50_db` 或受混响影响的 `DNSMOS` 拒收样本，且彻底废除谱掩码波形修改（`used_phase_mask_purifier=False`）。在线混音内置 **防双重混响门（`natural_reverb_c50_guard_db = 15.0 dB`）**，对原片已带自然混响的样本自动跳过合成 RIR 二次卷积。
- **目标锁定后唇部遮挡三路径构造（`full_occlusion` / `half_occlusion` / `turn_away` / `visual_dropout`）**：覆盖真实遮挡挖掘（`real_curated`）、合成物理遮挡物（`synthetic_occluder`，全遮挡保留上半脸眼部区以区分黑屏与物理遮挡）及视觉流中断（`visual_dropout`），并按锁定后 `0–2s`、`2–5s`、`>5s` 分层扩充。
- **版本与引擎 Commit Hash 强溯源 + 100% 实测留存率入档**：`<shard>.done.json` 强制写入 `pipeline_version: "2.1.0"`、`engine_commit_hash` 与 `engine_git_dirty`；冷存储真实 `AVSpeech` 历次实测留存率（`v1.0.0` 初版 `0/600 = 0.00%`、`v1.0.0-patched` `205/1000 = 20.50%` [`train 153/750=20.40%, test 52/250=20.80%`]、`v2.0.0` 300 条全量审计 `79/300 = 26.33%`、`v2.1.0` 30 条小样本冒烟复核 `12/30 = 40.00%` [小样本统计意义有限]）及逐级拒绝分布详见 [`docs/06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md`](docs/06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md)。

## 目录（Table of Contents）

1. [为什么传统野生数据集与 AVSR 预处理管线会导致 AV-TSE 彻底失效？](#1-为什么传统野生数据集与-avsr-预处理管线会导致-av-tse-彻底失效)
2. [系统整体架构总览](#2-系统整体架构总览)
3. [核心数学原理与算法推导](#3-核心数学原理与算法推导)
4. [全模块逐文件功能详解](#4-全模块逐文件功能详解)
5. [全量 YAML 配置参数逐项字典（Every Parameter Explained）](#5-全量-yaml-配置参数逐项字典every-parameter-explained)
6. [Conda 环境安装与模型权重绑定](#6-conda-环境安装与模型权重绑定)
7. [跨数据集离线提纯与在线训练接入实战指南](#7-跨数据集离线提纯与在线训练接入实战指南)
8. [输出资产协议与 38 列 Zstd Parquet Schema](#8-输出资产协议与-38-列-zstd-parquet-schema)
9. [双 A800 服务器（`dev_a800_2gpus`）测试、性能与实测基准](#9-双-a800-服务器dev_a800_2gpus测试性能与实测基准)
10. [已知物理与工程限制（Known Limitations）](#10-已知物理与工程限制known-limitations)
11. [深度高频问答（Exhaustive FAQ）](#11-深度高频问答exhaustive-faq)
12. [深度技术文档索引](#12-深度技术文档索引)

## 1. 为什么传统野生数据集与 AVSR 预处理管线会导致 AV-TSE 彻底失效？

主流唇读与音视频语音识别（AVSR，如 `Auto-AVSR`、`AV-HuBERT`、`MMS-LLaMA`、`Whisper-Flamingo`）对 AVSpeech / VoxCeleb2 的标准预处理产物与长视频静音抑制型 AV-TSE 存在 **6 项根本性结构冲突**：

| 审计维度 | 传统 AVSR 预处理管线产物 | 长视频静音抑制型 AV-TSE 物理需求 | 直接混用引发的模型退化症状 |
| :--- | :--- | :--- | :--- |
| **1. 目标身份锁定** | 忽略官方起始锚点 `(face_x, face_y)`，逐帧盲取最大框 `max(w+h)` | 首帧坐标锚定 + 二状态 Viterbi 全局防跳变解码 + 同框竞争脸保留 | 双人访谈镜头频繁发生**身份串人跳变（Track Swap）** |
| **2. 视觉视野与桥接** | 仅存 `96×96`（输入 `88×88` 灰度）局部嘴唇；12 帧单向均值滤波滞后 `240 ms` | 存 `112×112` 零相位刚性对齐全脸 RGB，GPU 原位零开销派生 `88×88` `AV-HuBERT` 唇部流 | 仅存嘴唇丢失下颌协同发音、点头倾听负例与遮挡先验；仅喂全脸进 `AV-HuBERT` 则唇部分辨率坍缩 4 倍 |
| **3. 静音负例占比** | 经 Whisper 非空文本过滤，**100% 持续说话短句，0% 目标闭嘴反例** | 每条长序列必须包含 **~35% 目标静默区间（`23% QS + 12% QQ`）** | 模型退化为“恒开声道”：目标人一闭嘴，立刻漏出高能量旁人语音（高误提取率 `FER`） |
| **4. 干声真值纯净度** | 原样保留野生 `16 kHz` 音轨（仅卡 `17 dB` 伪信噪比，含垫乐、礼堂混响与画外插话） | 零重叠、零 BGM（`ENR <= -22 dB`）、单人无串音目标语音（**完全接受带自然房间混响与反射的真实语音，绝不因混响拒收**） | 垫乐与混响污染回归真值 $y_{\text{gt}}$，模型学会主动保噪与漏音 |
| **5. 伪真值相位陷阱** | 用生成式声码器（HiFi-GAN / VoiceFixer / Sidon）重写波形充当伪真值 | 100% 原始只读波形（`TIER_GOLD`）或 100% 保原始 STFT 相位的实值谱掩码（`TIER_SILVER`） | 声码器重写瞬时相位导致高频清擦音（`4~8 kHz`）在 `SI-SDR` / 复数谱损失下相消发闷 |
| **6. 序列尺度与损失** | `3~12 s` 孤立短句 + 窗口级 `RMS / LayerNorm` + 标准尺度不变 `SI-SDR` | `15s~60s` 多轮连续流 + `normalize_audio: false` + 带 `-35 dB` 软地板的尺度敏感静音感知损失 | 标准 `SI-SDR` 在零真值区间触发 `0/0` 与 $\log(0)$ 梯度爆炸；滑窗独立归一化把 `-70 dB` 底噪放大成爆音 |

## 2. 系统整体架构总览

```text
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│                     PART A: OFFLINE MULTI-CORPUS GPU CURATION ENGINE                     │
│                                                                                          │
│  [Read-Only Media Sources]                                                               │
│   ├── AVSpeech conformed (161 .tar vols, 2.01M pairs) ─► os.pread() ─► project staging   │
│   ├── VoxCeleb2 / VoxBlink2 / LRS3 / MuAViC           ─► DirectoryVideoCorpusAdapter     │
│   └── CANDOR / RoomReader / UniTalk / Real-World-AVSE ─► LongFormDialog / JSONL Adapter  │
│                                │                                                         │
│                                ▼  Exact PTS Lock: 25.0 fps + 16,000 Hz (1 frame = 640)   │
│  [1. Visual Tracking & Crop]   CSV Anchor (face_x,face_y) + 2-State Viterbi Anti-Swap    │
│                                + Zero-Phase Savitzky-Golay Rigid 5-Pt Upper-Face 112x112 │
│                                + Empirically Calibrated 2d106det Inner/Outer Lip MAR     │
│                                │                                                         │
│                                ▼                                                         │
│  [2. 25Hz Tri-Modal FSM]       Spatial Explaining-Away ASD P_asd(t)                      │
│                                + Vectorized 21-Lag ([-400ms,+400ms]) Phase-Lock P_sync(t)│
│                                + Nemotron-3 10ms 8-Spk Overlap + 2-Pass ReDimNet2 SV     │
│       ├──► Best Clean Span [f0:f1] (100% STATE_A_CLEAN)                                  │
│       │       └──► [3. 5-Stage Clean Vocal Funnel]                                       │
│       │               ├─ TIER_GOLD   (.npz + .target.wav, 100% Raw HPF Waveform)         │
│       │               └─ TIER_SILVER (.npz + .target.wav, Zero-Phase Mask, SV_cos>=0.85) │
│       └──► Voiceprint-Vetoed Negatives (STATE_B_STATIC + STATE_B_HARD_MOTION, ±120ms     │
│            Guard Collar Eroded) ──► Isolated .neg.npz (is_clean_target=False, NO .wav!)  │
└──────────────────────────────────────────────────────────────────────────────────────────┘
                                              │
                                              ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│           PART B: ONLINE 15s–60s 4-STATE DYNAMIC MIXING & DUAL-STREAM BRIDGE             │
│                                                                                          │
│  • Multi-Turn 4-State Episode Assembly (SS 42% / SQ 23% / QS 23% / QQ 12%):              │
│      - Same-Speaker Identity-Locked Palindrome Silent Faces (Zero Cross-Speaker Splice!) │
│      - 30% Non-Vocal Lip-Motion Hard Negatives during QS + ±3f Global A/V Micro-Jitter   │
│      - Orthogonal Lower-Face Occlusion & Packet-Freeze-Catchup across Active & Silent    │
│  • Bounded-Delay (<=2.0ms) Shared-Room 3D ShoeBox RIR Convolution:                       │
│      - Mixture x_mix = h_full * s_tar + Σ h_k * s_int,k + noise                          │
│      - Target  y_gt  = SmoothEnv(M_active) · (h_early[0:50ms] * s_tar), ||h_early||_2=1  │
│  • Zero-Overhead On-GPU Dual-Stream Visual Bridge (face_lip_bridge.py):                  │
│      - 112x112 Full-Face RGB ──► Full-Face Kinematics & Occlusion Visibility Prior       │
│      - In-Place Slice y=[57:112], x=[28:84] ──► 88x88 Grayscale AV-HuBERT Normalized Lip │
│  • AMP-Safe SilenceAwareAVTSELoss + 160ms Plosive-Hold Schmitt Silence Gate              │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

## 3. 核心数学原理与算法推导

### 3.1 严格音画整数时钟锁定与容器起始偏移补偿

系统全局固定视频帧率 $f_v = 25\text{ fps}$（帧周期 $T_v = 40.0\text{ ms}$），音频采样率 $f_a = 16000\text{ Hz}$，实现精确无理数零累积误差锁定：

$$N_{\text{spf}} = \frac{f_a}{f_v} = \frac{16000}{25} = 640\text{ samples/frame}$$

解码器按每帧真实显示时间戳 $t_{\text{pts}} = \text{PTS} \cdot \text{time\_base}$ 映射至离散 `25 Hz` 栅格 $k = \text{round}(t_{\text{pts}} \cdot 25)$。针对 MP4 容器常见的 B 帧合成时间偏移（$0 \le t_{v,0} \le 0.50\text{ s}$），内嵌音频重采样后按 $\Delta n = \text{round}((t_{v,0} - t_{a,0}) \cdot f_a)$ 进行精确采样点补偿，并统一裁剪为 $L_{\text{audio}} = T_{\text{frames}} \times 640$，彻底消除亚帧级音画初相漂移。

### 3.2 起始锚点约束的二状态 Viterbi 全局防跳变人脸追踪

给定第 $t$ 帧经余弦去重（$\cos(\mathbf{e}_i, \mathbf{e}_j) \ge 0.92$ 且 $\text{IoU} > 0.35$ 合并）后的候选人脸集合 $\{\mathcal{D}_{t,i}\}_{i=1}^{M_t}$ 及首帧归一化锚点 $\mathbf{p}_{\text{anc}} = (x_{\text{csv}}, y_{\text{csv}}) \in [0, 1]^2$，先由锚点邻域（归一化欧氏距离 $\le 0.28$）锁定目标参考声纹-人脸表征 $\bar{\mathbf{e}}_{\text{ref}}$。随后在状态空间 $s_t \in \{0\text{ (缺失/遮挡)}, 1, \dots, M_t\}$ 上求解全局最大后验路径：

$$V_t(i) = \phi_t(i) + \max_{j \in \{0,\dots,M_{t-1}\}} \Big( V_{t-1}(j) + \psi(j \to i) \Big)$$

其中观测发射得分 $\phi_t(i) = 0.65 \cos(\mathbf{e}_{t,i}, \bar{\mathbf{e}}_{\text{ref}}) + 0.20 c_{t,i} + 0.15 a_{t,i}$（$c_{t,i}$ 为检测置信度，$a_{t,i}$ 为相对框面积先验），相邻帧状态转移势函数为：

$$\psi(j \to i) = 0.55 \cos(\mathbf{e}_{t-1,j}, \mathbf{e}_{t,i}) + 0.45\,\text{IoU}(B_{t-1,j}, B_{t,i}) - \lambda_{\text{sw}} \cdot \mathbb{I}\big[\cos(\mathbf{e}_{t-1,j}, \mathbf{e}_{t,i}) < 0.45\big]$$

跳变惩罚项 $\lambda_{\text{sw}} = 0.35$ 从数学上阻止了当同框竞争说话人框面积更大或目标人短暂低头时发生身份串人。

### 3.3 零相位上脸刚性防抖、`2d106det` 实证唇动孔径与双流 `112×112 → 88×88` 几何证明

- **零相位刚性防抖（严禁平滑嘴唇点）**：对 `InsightFace` 5 个关键点中的上半脸刚性结构（双目 + 鼻尖，嘴角权重压低）沿时间轴双向施加窗口长度 $W=9$（`360 ms`）、二阶多项式的零相位 Savitzky-Golay 滤波后求解 2D 相似变换矩阵 $M_t \in \mathbb{R}^{2\times 3}$ 映射至 `CANONICAL_112_KPS5`。这保证了零群延迟且 `100%` 保留真实高频唇动微速度 $\Delta \text{MAR}_t$；目标缺失帧（$s_t = 0$）严格填纯黑 `0`，绝不重复上一帧。
- **`2d106det` 唇动纵横比（MAR）实证拓扑公式**：经实测 `InsightFace buffalo_l` 的 `2d106det` 106 点拓扑，左/右外嘴角为索引 `52 / 61`，上/下内唇正中点为 `62 / 60`，上/下外唇正中点为 `71 / 53`（注：索引 `66` 为左上唇侧点，绝不可用于垂直开口度计算）：

$$\text{MAR}_t = \frac{\|\mathbf{p}_{t,60} - \mathbf{p}_{t,62}\|_2 + 0.30\,\|\mathbf{p}_{t,53} - \mathbf{p}_{t,71}\|_2}{\|\mathbf{p}_{t,61} - \mathbf{p}_{t,52}\|_2 + \epsilon}$$

- **`112×112` 全脸原位切片派生 `88×88` `AV-HuBERT` 标准唇部张量**：在 `CANONICAL_112_KPS5` 中，左右嘴角固定在 $(41.55, 87.37)$ 与 $(70.73, 87.20)$。原位切片 $y \in [57, 112), x \in [28, 84)$（`55×56` 像素）并双线性重采样至 `88×88` 灰度图后：

$$I_{\text{lip},88}(t) = \begin{cases} \dfrac{\text{Resize}_{88\times 88}\big(0.299 R + 0.587 G + 0.114 B\big) - 0.421}{0.165}, & \max(I_{\text{gray},t}) > 10^{-4} \\ 0, & \text{otherwise (occluded / padded)} \end{cases}$$

不仅嘴宽精确落入 `AV-HuBERT` 预训练期望的 `~52 px` 尺度，而且遮挡黑帧保持严格 `0.0`（避免变成 $(0 - 0.421)/0.165 = -2.55$ 虚假高激活偏置）。

### 3.4 21 延迟向量化音画锁相熵门控与空间排他（Explaining-Away）ASD

令局部 z-score 标准化后的对数声学帧包络为 $\tilde{a}_t$，目标唇动一阶动量组合特征为 $\tilde{m}_{\text{tar},t}$。预构造 21 个离散延迟 $\tau \in \{-10, -9, \dots, +10\}$（对应 `[-400 ms, +400 ms]`，步长 `40 ms`）的移位矩阵 $\mathbf{M} \in \mathbb{R}^{21 \times T}$，在 `1.0 s`（25 帧）滑动窗内计算延迟响应分布 $r_t(\tau)$ 及温度 $\beta=6.0$ 的软最大概率 $q_t(\tau) = \text{softmax}_\tau(\beta r_t(\tau))$：

$$P_{\text{sync}}(t) = \text{clip}\!\left(\frac{q_t(\tau=0) + q_t(\tau=-1) + q_t(\tau=+1) - \frac{3}{21}}{0.55}, 0, 1\right) \cdot \left(1 - \frac{H(q_t)}{\ln 21}\right)^{0.6}$$

当画面中存在 $K$ 个同框竞争人脸 $\{c_1, \dots, c_K\}$ 时，若旁人唇动与当前声学包络锁相得分 $u_{c_k}(t)$ 远高于目标人静态嘴唇得分 $u_{\text{tar}}(t)$，空间排他软竞争机制自动压低目标发声后验：

$$P_{\text{asd}}(t) = \frac{\exp(\gamma u_{\text{tar}}(t))}{\exp(\gamma u_{\text{tar}}(t)) + \sum_{k=1}^{K}\exp(\gamma u_{c_k}(t)) + \exp(\gamma u_{\text{bg}})}$$

### 3.5 25Hz 三模态联合仲裁有限状态机（FSM）与声纹一票否决

结合 `Nemotron-3 Diarization` 10ms 8 说话人排序池化得到的帧级语音活动度 $P_{\text{vad}}(t) = \text{mean}_{4}(p_{(1)})$ 与多人重叠概率 $P_{\text{ovl}}(t) = \max_{4}(p_{(2)})$，以及两阶段自举白金声纹锚点余弦相似度 $S_{\text{sv}}(t) = \cos(\mathbf{v}_t, \bar{\mathbf{v}}_{\text{plat}})$：

1. **`STATE_A_CLEAN`（纯净目标单人发声）**：$M_{\text{vis}}=1 \land P_{\text{vad}} \ge 0.55 \land P_{\text{ovl}} < 0.28 \land P_{\text{asd}} \ge 0.60 \land P_{\text{sync}} \ge 0.50 \land S_{\text{sv}} \ge 0.52$。
2. **`STATE_B_HARD_MOTION`（声纹否决型非发声唇动黄金硬负例）**：$M_{\text{vis}}=1 \land P_{\text{vad}} \ge 0.45 \land P_{\text{ovl}} < 0.25$，此时虽有语音甚至有嘴部动作（$\Delta\text{MAR}_t \ge 0.015$，如微笑/咀嚼），但**声纹一票否决 $S_{\text{sv}}(t) < 0.34$**（或 $S_{\text{sv}} < 0.44 \land P_{\text{sync}} < 0.32$），精确锁定“画外别人在说、画面目标人在动嘴但未发声”的最难反例。
3. **`±120 ms`（`±3 帧`）发音预备期保护领**：人类发双唇音前 `60~120 ms` 唇部已开始预张开。所有发声区间向两侧膨胀 3 帧并将落入其中的相邻 `State B` 边界帧降级为 `QUARANTINE_IGNORE`，彻底消除训练真值切掉句首第 1 个辅音的病灶。

### 3.6 伴奏谐波脊检测、有界延迟同室早期反射 RIR 与静音感知解耦损失

- **持续伴奏谐波脊能量比（`ENR_inst`）**：对幅度谱 $|X(f,t)|$ 先沿时间轴做 `~510 ms`（51 帧）中值滤波提取持续稳态分量 $H(f,t)$，再沿频率轴做 `17 bins`（`~531 Hz`）中值滤波估计宽带共振峰包络基底 $B(f,t)$，剥离出窄带持续乐器/和弦谐波脊 $R(f,t) = \min(|X|, \max(H - 1.4 B, 0))$，即使在无停顿连续说话期间也能精准检出 `>-22 dB` 的垫乐。
- **有界预延迟同室早期反射真值**：令目标直达声峰值索引为 $d_0 \le 32\text{ samples }(2.0\text{ ms})$，早期反射截断窗为 $d_{\text{early}} = d_0 + 0.050 f_a$（`50 ms`）。以早期脉冲响应范数 $Z = \|h_{\text{tar}}[0:d_{\text{early}}]\|_2$ 同步归一化完整混响核与早期目标核：

$$\tilde{h}_{\text{full}} = \frac{h_{\text{tar}}}{Z}, \qquad \tilde{h}_{\text{early}} = \frac{h_{\text{tar}} \cdot \mathbb{I}[n < d_{\text{early}}]}{Z}$$

混合输入为 $x_{\text{mix}} = \tilde{h}_{\text{full}} * s_{\text{tar}} + \sum_{k=1}^{K} h_{\text{int},k} * s_{\text{int},k} + n$，目标真值为 $y_{\text{gt}} = \mathcal{S}_{10\text{ms}}(M_{\text{active}}) \odot (\tilde{h}_{\text{early}} * s_{\text{tar}})$，其中 $\mathcal{S}_{10\text{ms}}$ 为消除边缘截断咔哒声的 `10 ms` 升余弦平滑包络，静音段（$M_{\text{active}}=0$）严格满足 $y_{\text{gt}}(t) \equiv 0$。
- **抗除零与抗坍缩静音感知损失（`SilenceAwareAVTSELoss`）**：将每个样本按有声掩码 $M_a$ 与静音掩码 $M_s = 1 - M_a$ 解耦：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{active}} + w_{\text{sil}}\mathcal{L}_{\text{silent}} + w_{\text{vad}}\mathcal{L}_{\text{BCE}}(\hat{z}_{\text{pvad}}, y_{\text{pvad}})$$

其中有声段结合**尺度敏感 SDR** 与 **`FP32` 保护的 `0.3` 次幂压缩复数 STFT 损失**锁定真实幅度与高频清音相位：

$$\mathcal{L}_{\text{active}} = -10\log_{10}\!\left(\frac{\|M_a \odot y\|^2 + \epsilon}{\|M_a \odot (\hat{y} - y)\|^2 + \epsilon}\right) + w_{\text{stft}}\left(\big\||S_{\hat{y}}|^{0.3} - |S_y|^{0.3}\big\|_1 + \big\||S_{\hat{y}}|^{0.3}e^{j\angle S_{\hat{y}}} - |S_y|^{0.3}e^{j\angle S_y}\big\|_1\right)$$

静音反例段引入相对于混合输入能量的 **`-35 dB`（$\alpha_{\text{floor}} = 10^{-3.5}$）软地板**：

$$\mathcal{L}_{\text{silent}} = 10\log_{10}\!\left(\frac{\|M_s \odot \hat{y}\|^2 + \alpha_{\text{floor}}\|M_s \odot x_{\text{mix}}\|^2 + \epsilon}{\alpha_{\text{floor}}\|M_s \odot x_{\text{mix}}\|^2 + \epsilon}\right)$$

当静音段残余泄漏低于混合能量的 `-35 dB` 时梯度自然平滑衰减，从而既强力压灭 `QS` 旁人串音，又绝不诱发“为逃避 `-80 dB` 极端静音惩罚而吞掉目标说话人弱爆破音/句首气音”的门控坍缩，且在 **100% Target-Absent 全静音 Batch** 下全程零 `NaN`。

## 4. 全模块逐文件功能详解

| 模块路径 | 核心职责与关键实现 |
| :--- | :--- |
| `src/avtse_curator/config.py` | 分层 YAML 配置合并、`AVTSE_*` 环境变量覆盖与 `CuratorConfig.validate()` 物理/超参不变量启动校验。 |
| `src/avtse_curator/cli.py` | 暴露 5 个标准化命令行入口（`avtse-download-models`、`avtse-inspect-corpora`、`avtse-pilot-audit`、`avtse-curate-corpus`、`avtse-verify-e2e`），支持 `--resume` 断点续跑。 |
| `src/avtse_curator/io/tos_conformed.py` | 解析 `.members.jsonl.gz` 偏移索引，通过 `os.pread()` 免解压直读冷库 `.tar` 至项目持久工作目录 `shm_staging_dir`，完成 SHA-256 校验与 `25fps / 16kHz` 起始偏移对齐解码。 |
| `src/avtse_curator/io/avspeech_meta.py` | C 层前缀切片加速（`<0.3s` 扫完 262 万行 CSV）的官方 `(face_x, face_y)` 锚点索引、越界坐标清洗与同母视频多切片聚类。 |
| `src/avtse_curator/io/corpus_adapters.py` | 统一跨数据集适配器协议：覆盖 `AVSpeechConformedAdapter`、`DirectoryVideoCorpusAdapter`、`JSONLManifestCorpusAdapter`、`LongFormDialogCorpusAdapter`（自动关键帧 seek 滑窗切分）与 HSV 直方图硬切镜头检测。 |
| `src/avtse_curator/io/companion_corpora.py` | 免解包盘点 `/aispeech-cfs` 冷库辅助多模态语料（`CANDOR`、`RoomReader`、`UniTalk-ASD`、`Real-World-AVSE`、`AudioSet-Strong` 等）。 |
| `src/avtse_curator/visual/face_tracker.py` | 精简三模块 `InsightFace buffalo_l` GPU 推理、同帧重叠框余弦去重与锚点引导二状态 Viterbi 防串人轨迹解码。 |
| `src/avtse_curator/visual/cropper.py` | 零相位 Savitzky-Golay 上脸 5 点刚性平滑、`112×112` 全脸 RGB 仿射裁剪、遮挡帧归零与实证校准 `2d106det` 内外唇孔径 MAR 提取。 |
| `src/avtse_curator/visual/asd_sync.py` | BLAS 向量化 21 延迟（`[-400ms, +400ms]`）音画锁相度、同步香农熵门控与同框多说话人空间排他 ASD 打分。 |
| `src/avtse_curator/visual/face_lip_bridge.py` | GPU 零开销 `112×112 RGB → 88×88 AV-HuBERT Grayscale Lip` 原位派生器、`GroupNorm` 全脸运动学编码器（支持离线双向与 `causal=True` 严格因果流式）及遮挡感知置信度门控融合前端。 |
| `src/avtse_curator/audio/dsp.py` | `20 Hz` 零相位高通、Welch 抗伪采样有效带宽估计、二维中值持续伴奏谐波脊 `ENR_inst` 检测与 `20 ms` 半汉宁无咔哒声边缘窗。 |
| `src/avtse_curator/audio/onnx_models.py` | GPU/CPU 自适应 ONNX 推理封装：`Nemotron3Diarizer25Hz`（10ms 8 说话人池化至 25Hz VAD/Overlap）、`ReDimNet2PlusSV`（192-D 无反射填充动态声纹）、`BrouhahaAcousticsONNX`（`SNR` & $C_{50}$）与无冗余单窗铺满 `DNSMOSP835Scorer`。 |
| `src/avtse_curator/audio/mask_purifier.py` | `TIER_SILVER` 专用 100% 零相移实值复数谱决策导向维纳掩码轻度净化器。 |
| `src/avtse_curator/pipeline/state_machine.py` | 两阶段白金声纹自举与 `25 Hz` 8 态有限状态机（含声纹一票否决、`±120 ms` 发音预备期保护领、词内爆破音闭塞桥接与 `find_longest_state_span` 多轮纯净段隔离）。 |
| `src/avtse_curator/pipeline/quality_gates.py` | 五级单人干声准入漏斗，输出 `TIER_GOLD` / `TIER_SILVER`（强制净化前后声纹余弦 `>= 0.85`） / `REJECTED` 及精确拒收原因列表。 |
| `src/avtse_curator/pipeline/curator_worker.py` | 多语料分片提纯执行器：纯净区间精确裁剪、正样本 `.npz+.target.wav` 与纯负例 `.neg.npz` 物理隔离、原子 `.tmp` 落盘与 `.done.json` 断点续跑。 |
| `src/avtse_curator/dataset/rir_acoustics.py` | `Pyroomacoustics` 3D 同室多声源 RIR 生成器（预延迟 `<= 2.0 ms`，直达+前 `50 ms` 早期反射单位范数对齐）。 |
| `src/avtse_curator/dataset/visual_augment.py` | 对称乒乓静默回放、单帧闭嘴生理微动合成、`±3 帧` 全局音画微失步、流式掉帧追帧与正交下半脸遮挡/黑屏模拟。 |
| `src/avtse_curator/dataset/longform_mixer.py` | PyTorch `LongFormAVTSEDataset` 与 `collate_avtse_batch`：组装 `15s~45s` `SS/SQ/QS/QQ` 多轮序列，强制同说话人静默脸锁定与 `>=2` 异说话人池校验，同时输出 `112×112` 全脸与 `88×88` `AV-HuBERT` 唇部张量。 |
| `src/avtse_curator/losses/silence_aware_loss.py` | `AMP` 安全的 `SilenceAwareAVTSELoss` 与带 `160 ms` 爆破音保护保持期的 `InferenceSilenceGateAndMemoryAnchor`（施密特迟滞静音钳位 + 长静默声纹记忆冻结）。 |
| `src/avtse_curator/losses/metrics.py` | 长视频完整评测指标套件：全局有声段 `SI-SDR / SI-SDRi / SDR`、静音段 `dBFS / ESR_dB / Quiet CSR / FER`（含句尾短静音窗覆盖）及 `SQ / SS / QS / QQ` 四态分项指标。 |

## 5. 全量 YAML 配置参数逐项字典（Every Parameter Explained）

以下列出 `configs/default.yaml` 与 `configs/dev_a800_2gpus.yaml` 中每一个配置键的默认值、物理单位与调参影响：

### 5.1 `pipeline` & `hardware`（全局物理时钟与硬件并发）

| 参数路径 | 默认值 | 类型 / 单位 | 精确物理含义与约束 |
| :--- | :--- | :--- | :--- |
| `pipeline.version` | `"2.1.0"` | `str` | 管线协议版本号，写入 `.done.json` 审计回执。 |
| `pipeline.video_fps` | `25` | `int` (fps) | 全局统一视频帧率，每帧严格对应 `40.0 ms`。 |
| `pipeline.audio_sample_rate` | `16000` | `int` (Hz) | 全局统一单声道音频采样率。 |
| `pipeline.samples_per_video_frame` | `640` | `int` (samples) | 每视频帧对应的精确音频采样点数，必须满足 `audio_sample_rate == video_fps * samples_per_video_frame`。 |
| `pipeline.normalize_audio` | `false` | `bool` | **铁律必须为 `false`**：严禁对切片或滑窗独立做 RMS/峰值归一化，否则会破坏静音段零能量真值。 |
| `hardware.num_gpus` | `2` | `int` | 服务器可用 GPU 卡数（用于多卷并行分片调度参考）。 |
| `hardware.io_prefetch_workers` | `8` | `int` | I/O 预取并发工作线程数。 |
| `hardware.ort_gpu_mem_limit_gb` | `6.0` | `float` (GiB) | 单个 ONNXRuntime CUDA Session 显存池上限，防止单模型独占 80GB 显存。 |

### 5.2 `paths` & `models`（存储挂载与预训练模型路径）

| 参数路径 | 说明 |
| :--- | :--- |
| `paths.tos_conformed_root` | 只读冷库 `AVSpeech conformed` 161 卷 `.tar` 与 `.members.jsonl.gz` 根目录。 |
| `paths.avspeech_annotations_dir` | 官方 `avspeech_train.csv`（262 万行）与 `avspeech_test.csv` 所在目录。 |
| `paths.companion_multimodal_root` | `CANDOR`、`RoomReader`、`UniTalk-ASD`、`Real-World-AVSE`、`AudioSet-Strong` 所在多模态冷库根目录。 |
| `paths.shm_staging_dir` | 项目流式解码暂存工作区（默认 `/root/group-shared/voiceprint/work/avtse_engine_staging`，严禁使用内存盘或系统临时盘）。 |
| `paths.min_shm_free_mb` | 启动前 `shm_staging_dir` 所在磁盘最低剩余空间阈值（默认 `4096 MB`）。 |
| `paths.output_root` | 提纯产出的 Zstd Parquet、`.done.json` 与 `assets/` 存储根目录。 |
| `models.nemotron3_diar_onnx` | NVIDIA `Nemotron-3` 10ms 8 说话人分离/重叠检测 ONNX 模型路径。 |
| `models.redimnet2_plus_onnx` | `ReDimNet2-Plus` FP32 192 维动态长度声纹编码器 ONNX 路径。 |
| `models.brouhaha_onnx` | `Brouhaha` 6s 窗物理信噪比 `SNR` 与早期混响清晰度 $C_{50}$ 估计 ONNX 路径。 |
| `models.silero_vad_onnx` | 备用轻量级 `Silero VAD v6.3` ONNX 模型路径。 |
| `models.dnsmos_primary_onnx` / `dnsmos_p808_onnx` | 微软 ITU-T P.835（`sig_bak_ovr.onnx`）与 P.808（`model_v8.onnx`）音质评分 ONNX 路径。 |
| `models.insightface_root` | `InsightFace buffalo_l`（`det_10g.onnx` + `w600k_r50.onnx` + `2d106det.onnx`）权重根目录。 |

### 5.3 `visual`（视觉追踪、防跳变与刚性防抖裁剪）

| 参数路径 | 默认值 | 含义与调参影响 |
| :--- | :--- | :--- |
| `visual.crop_size` | `112` | 保存的全脸对齐 RGB 分辨率（`112×112`），兼容 `face_lip_bridge` 原位派生 `88×88` `AV-HuBERT` 嘴唇 ROI。 |
| `visual.mouth_roi_size` | `88` | 离线调试附加嘴唇灰度图尺寸（`88×88`）。 |
| `visual.savgol_window_frames` / `savgol_polyorder` | `9` / `2` | 零相位 Savitzky-Golay 刚性上脸防抖窗口（`9 帧 = 360 ms`）与多项式阶数；增大窗口防抖更稳，过大则会平滑快速转头。 |
| `visual.anchor_max_norm_dist` | `0.28` | 首帧候选框中心与官方 `(face_x, face_y)` 允许的最大归一化欧氏距离；调小更严格防找错人。 |
| `visual.viterbi_switch_penalty` | `0.35` | Viterbi 跨身份跳变惩罚 $\lambda_{\text{sw}}$；增大可进一步抑制同框多人交错时的轨迹串人。 |
| `visual.duplicate_box_cos_thresh` | `0.92` | 同帧重叠检测框声纹/人脸余弦去重阈值。 |
| `visual.min_valid_face_ratio` | `0.85` | 纯净训练片段要求的目标人脸最低有效在场率（低于 `85%` 不纳入正样本干声池）。 |

### 5.4 `arbitration_fsm`（25Hz 三模态联合仲裁状态机）

| 参数路径 | 默认值 | 含义与调参影响 |
| :--- | :--- | :--- |
| `platinum_min_dur_s` | `1.2` | Pass-1 白金声纹自举要求的最短极高置信度发声累计时长（秒）。 |
| `platinum_asd_min` / `platinum_other_asd_max` | `0.80` / `0.15` | 白金自举帧要求的目标 ASD 下限与同框旁人最大 ASD 上限。 |
| `platinum_vad_min` / `platinum_ovl_max` / `platinum_sync_min` | `0.75` / `0.12` / `0.65` | 白金自举帧要求的语音活动度、最大重叠上限与最低音画锁相度。 |
| `state_a_clean.{vad_min, ovl_max, asd_min, sync_min, sv_min}` | `0.55, 0.28, 0.60, 0.50, 0.52` | Pass-2 判定 `STATE_A_CLEAN`（单人纯净发声）的五维联合门控阈值。 |
| `state_a_overlap.{ovl_min, asd_min, sync_min, sv_min}` | `0.28, 0.68, 0.48, 0.48` | 判定 `STATE_A_OVERLAP`（目标说话同时存在旁人重叠，绝不进干声池）的阈值。 |
| `state_b_static.{vad_max, asd_max}` | `0.25, 0.25` | 判定环境安静且目标人闭嘴静默（`STATE_B_STATIC`）的上限。 |
| `state_b_hard.{vad_min, ovl_single_max, sv_veto_max, sync_veto_max, sv_ambig_max, mar_diff_motion_min}` | `0.45, 0.25, 0.34, 0.32, 0.44, 0.015` | **声纹否决核心参数**：当背景有人说话（`vad>=0.45`）但声纹余弦 `<0.34` 时一票否决为画外旁人语音；若此时目标唇动速度 `>=0.015` 则捕获为 `STATE_B_HARD_MOTION` 非发声唇动硬负例。 |
| `state_c_occluded.{vad_min, ovl_max, sv_min}` | `0.55, 0.25, 0.58` | 画面人脸短暂遮挡但声纹确认目标人仍在持续独白（`STATE_C_OCCLUDED`）。 |
| `guard_collar_frames` | `3` | 发音预备期与收尾期保护领（`±3 帧 = ±120 ms`），腐蚀相邻 `State B` 负样本边界转入隔离态。 |
| `min_state_a_frames` / `fill_state_a_gap_frames` | `5` / `3` | 最短有效发声段（`200 ms`）与词内爆破音短暂闭塞桥接上限（`<=120 ms` 自动闭合）。 |
| `min_state_b_frames` | `10` | 纳入静默负样本池的最短连续区间长度（`10 帧 = 400 ms`）。 |

### 5.5 `quality_gates`（五级金/银干声准入漏斗）

| 参数路径 | `tier_gold` 默认值 | `tier_silver` 默认值 | 物理含义 |
| :--- | :--- | :--- | :--- |
| `hpf_cutoff_hz` | `20.0` (全局) | `20.0` (全局) | 4 阶零相位高通截止频率（Hz），滤除次声波与麦克风直流偏置。 |
| `min_eff_bandwidth_hz` | `7200.0` | `6800.0` | 有效高频截止频率下限（拦截 `8 kHz` 窄带电话录音伪升采样至 `16 kHz`）。 |
| `max_clipping_ratio` | `0.0005` | `0.001` | 波形削顶失真（$|x| \ge 0.995$）最大允许占比。 |
| `max_bgm_enr_db` | `-22.0` | `-12.0` | 背景伴奏/非人声能量比上限（dB）；金池严卡 `<= -22 dB` 原样只读保留，银池 `-22 ~ -12 dB` 走零相移谱掩码净化。 |
| `max_overlap_ratio` | `0.0` | `0.02` | 最长纯净发声区间内允许的多说话人重叠帧占比（金池严格 `0%` 零串音）。 |
| `min_sliding_sv_cos` | `0.82` | `0.75` | 纯净区间内滑窗声纹与白金锚点的最低余弦相似度下界。 |
| `min_purified_sv_cos` | N/A (不净化) | `0.85` | **银池强制保真门控**：零相移掩码净化前后波形的 `ReDimNet2-Plus` 声纹余弦必须 `>= 0.85`。 |
| `min_brouhaha_snr_db` | `25.0` | `18.0` | `Brouhaha` 实测语音段最低物理信噪比（dB）。 |
| `min_brouhaha_c50_db` | `18.0` | `12.0` | `Brouhaha` 早期混响清晰度 $C_{50}$（dB），防止原片自带重混响再叠加合成 RIR 造成双重混响。 |
| `min_dnsmos_bak` / `sig` / `ovrl` | `4.10 / 3.50 / 3.40` | `3.80 / 3.20 / 3.20` | ITU-T P.835 三维音质门槛（核心严卡背景洁净度 `BAK`）。 |

### 5.6 `dynamic_mixing` & `loss`（15s~45s 四态在线混音与静音感知损失）

| 参数路径 | 默认值 | 含义与调参影响 |
| :--- | :--- | :--- |
| `dynamic_mixing.episode_min_s` / `episode_max_s` | `15.0` / `45.0` | 在线合成单条连续多轮训练序列的时长采样区间（秒）。 |
| `dynamic_mixing.crossfade_ms` | `20.0` | 话轮拼接处的半汉宁平滑淡入淡出时长（ms），消除拼接点频谱毛刺捷径。 |
| `dynamic_mixing.target_ratio_{ss, sq, qs, qq}` | `0.42, 0.23, 0.23, 0.12` | 四态帧长目标配比（总计 `65%` 有声正例 + `35%` 目标不说话静音反例）。 |
| `dynamic_mixing.interferer_count_probs` | `[0.75, 0.20, 0.05]` | `SS / QS` 状态下并发叠加 `1、2、3` 名不同身份干扰说话人的采样概率分布。 |
| `dynamic_mixing.sir_db_range` / `snr_db_range` | `[-10.0, 15.0]` / `[-5.0, 20.0]` | 目标对干扰人信干比 `SIR`（dB）与对环境噪声信噪比 `SNR`（dB）采样范围。 |
| `dynamic_mixing.qs_hard_lip_motion_prob` | `0.30` | `QS` 静默区间注入同说话人反序/失步非发声唇动硬负例的概率。 |
| `dynamic_mixing.av_jitter_prob` / `av_jitter_max_frames` | `0.50` / `3` | `50%` 概率施加 `[-3, +3]` 帧（`±120 ms`）全局音画微失步抖动，强化真实设备容错。 |
| `dynamic_mixing.visual_occlusion_prob` / `full_visual_dropout_prob` | `0.35` / `0.10` | 正交施加局部嘴部遮挡/短暂掉帧的概率（`35%`）及其中整段黑屏的概率（`10%`）。 |
| `dynamic_mixing.rir.{enabled, rt60_range_s, early_reflection_ms}` | `true, [0.15, 0.70], 50.0` | 开启 3D 同室多声源混响仿真，$RT_{60} \in [0.15, 0.70]\text{ s}$，真值保留直达声 + 前 `50 ms` 早期反射。 |
| `loss.stft_weight` / `stft_compress_exp` | `0.5` / `0.3` | 幂律压缩复数 STFT 损失权重与压缩指数（`0.3` 次幂均衡清辅音高频能量）。 |
| `loss.silent_weight` / `silent_soft_floor` | `0.05` / `0.00031622776` | 静音对数能量惩罚权重及 `-35 dB`（$10^{-3.5}$）混合能量软地板系数。 |
| `loss.pvad_bce_weight` / `eps` | `0.20` / `1.0e-8` | 并联 `25 Hz` 目标发声检测头 `BCE` 权重与数值稳定常数。 |

## 6. Conda 环境安装与模型权重绑定

```bash
cd /root/code/github_repos/avtse-data-engine
bash env/setup_env.sh
conda activate avtse-data-engine

# 校验 ONNX 模型池与 InsightFace buffalo_l 权重
avtse-download-models --config configs/dev_a800_2gpus.yaml
```

## 7. 跨数据集离线提纯与在线训练接入实战指南

### 7.1 四种多语料适配器提纯命令

```bash
# 1) AVSpeech 冷库 conformed 免解压直读（支持 --resume 断点幂等续跑）
mkdir -p /root/group-shared/voiceprint/work/avtse_engine_tmp
export TMPDIR=/root/group-shared/voiceprint/work/avtse_engine_tmp
avtse-curate-corpus \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type avspeech_conformed \
  --corpus-name avspeech \
  --volume-label train-00-01 \
  --device-id 0 \
  --save-assets \
  --resume \
  --out-dir /root/group-shared/voiceprint/data/multimodal/multimodal/audio-visual/derived/avtse_curated_v2/avspeech

# 2) VoxCeleb2 / VoxBlink2 / LRS3 目录树模式
avtse-curate-corpus \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type directory_tree \
  --corpus-name voxceleb2 \
  --source-path /path/to/voxceleb2/dev/mp4 \
  --device-id 0 \
  --save-assets \
  --resume

# 3) CANDOR / RoomReader 30min+ 长对话自动滑窗切分提纯模式（longform_dialog）
avtse-curate-corpus \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type longform_dialog \
  --corpus-name candor \
  --source-path /path/to/candor_videos \
  --device-id 1 \
  --save-assets \
  --resume

# 4) 任意自定义 JSONL 多模态清单（支持 window_start_sec / window_end_sec 子区间提取）
avtse-curate-corpus \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type jsonl_manifest \
  --corpus-name real_world_avse \
  --source-path manifests/real_world_avse.jsonl \
  --device-id 1 \
  --save-assets
```

### 7.2 在训练框架（如 `avtse-trainer`）中同时接入 `112×112` 全脸与 `88×88` `AV-HuBERT` 唇部双流

```python
import torch
from torch.utils.data import DataLoader
from avtse_curator.dataset import LongFormAVTSEDataset, collate_avtse_batch
from avtse_curator.losses import InferenceSilenceGateAndMemoryAnchor, SilenceAwareAVTSELoss
from avtse_curator.visual import DualStreamFaceLipFusionBridge

dataset = LongFormAVTSEDataset(
    clean_pool=clean_items,               # >= 2 个不同 speaker_group_id 的金/银池样本
    silent_face_pool=neg_face_clips,      # 来自 *.neg.npz 与正样本附属 State-B 的真实静默人脸
    noise_pool=noise_clips,
    epoch_length=10000,
)
loader = DataLoader(dataset, batch_size=4, num_workers=8, collate_fn=collate_avtse_batch)

# DualStreamFaceLipFusionBridge 在 GPU 上自动把 (B, T, 3, 112, 112) 拆分为
# (1) 88x88 AV-HuBERT 标准归一化唇部流 + (2) 112x112 GroupNorm 全脸运动学流 + (3) 遮挡可见度门控
visual_frontend = DualStreamFaceLipFusionBridge(
    lip_backbone=pretrained_avhubert_backbone,
    lip_dim=1024,
    face_dim=256,
    fused_dim=512,
    freeze_lip_backbone=True,
    causal=False,                         # 流式因果小模型设为 causal=True 即可保证零未来帧泄漏
).cuda()
criterion = SilenceAwareAVTSELoss().cuda()

for batch in loader:
    mix_wav = batch["mixture_audio"].cuda()       # (B, T_samples)
    tar_wav = batch["target_audio"].cuda()        # (B, T_samples), QS/QQ 区间严格等于 0.0
    tar_vid = batch["target_video"].cuda()        # (B, T_frames, 3, 112, 112)
    tar_pvad = batch["target_pvad"].cuda()        # (B, T_frames)
    valid_f = batch["valid_frames_25hz"].cuda()

    vis_out = visual_frontend(tar_vid, valid_frames_25hz=valid_f)
    est_wav, pred_pvad_logits = separator_backbone(mix_wav, vis_out["visual_embedding_25hz"])

    losses = criterion(
        est_wav,
        tar_wav,
        mix_wav,
        tar_pvad,
        pred_pvad_logits_25hz=pred_pvad_logits,
        valid_frames_25hz=valid_f,
    )
    losses["loss"].backward()
```

## 8. 输出资产协议与 38 列 Zstd Parquet Schema

当开启 `--save-assets` 时，`assets/` 目录下采取**严格正负物理文件隔离协议**，从根源上杜绝误加载脏音频：
- **金/银池纯净正样本（`TIER_GOLD` / `TIER_SILVER`）**：裁剪至 `100% STATE_A_CLEAN` 区间，成对保存 `<safe_key>.npz`（含 `face_rgb (T_clean, 112, 112, 3)`、`clean_span_frames`、`is_clean_target=True` 及同人 `silent_face_rgb`）与 `<safe_key>.target.wav`（`16 kHz` `PCM_16` 纯净单人干声）。
- **纯静默/非发声唇动负样本切片（`REJECTED` 但捕获到有效 `State B` 反例）**：仅保存 **`<safe_key>.neg.npz`**（含 `silent_face_rgb`、`is_clean_target=False`），**绝不生成 `.target.wav`**。

每个分卷同时原子落盘 `<shard>.curated.parquet`（38 列 Zstd 压缩台账，含 `clean_tier`、`reject_reasons_json`、`eff_bandwidth_hz`、`bgm_enr_db`、`overlap_ratio`、`min_sliding_sv_cos`、`purified_raw_sv_cos`、`brouhaha_snr_db`、`brouhaha_c50_db`、`dnsmos_{sig,bak,ovrl,p808}`、`state_ratios_json`、`spans_json` 与源媒体双 `SHA-256`）及 `<shard>.done.json` 完整性回执。

## 9. 双 A800 服务器（`dev_a800_2gpus`）测试、性能与实测基准

在 `dev_a800_2gpus`（2× NVIDIA A800-SXM4-80GB, 128 核 Xeon 8336C, 463 GiB RAM）上运行全量 `57` 项回归测试（所有临时目录与 `--basetemp` 严格置于仓库或 `/root/group-shared/` 项目目录内）：

```bash
mkdir -p /root/code/github_repos/avtse-data-engine/.tmp
export TMPDIR=/root/code/github_repos/avtse-data-engine/.tmp
ruff check src tests scripts
pytest --basetemp=/root/code/github_repos/avtse-data-engine/.pytest_tmp -v
```

关键工程优化实测收益：
- **262 万行官方 `avspeech_train.csv` 分卷锚点加载**：由全表 CSV 解析 `~7.0 s` 降至 C 切片预筛 **`< 0.30 s`**（提速 **23×**）；
- **`InsightFace buffalo_l` GPU 视觉检测**：剔除冗余 3D-68 点与年龄性别 ONNX 子网，吞吐提升 **~40%**；
- **21 延迟滑窗音画锁相**：BLAS 矩阵化替代双层循环，提速 **20×**；
- **`DNSMOS P.835` `< 9.01 s` 片段评分**：单窗精确铺满替代指数倍增拼接，消除最多 **9×** 冗余 ONNX 推理。

## 10. 已知物理与工程限制（Known Limitations）

1. **同卵双胞胎或极近似音色且无视频锚点场景**：在无 `(face_x, face_y)` 先验的野生多人同框视频中，若两人音色极度相似且同时张嘴，Pass-1 白金声纹自举依赖空间排他 ASD 区分；若整段切片无任何 `>= 1.2 s` 高置信单人独白帧，状态机会保守拒绝（`platinum_enrolled=False`），宁可丢弃绝不放行脏样本。
2. **`25 fps` 离散时间栅格对极短瞬态的分辨率上限**：视觉流采样间隔为 `40.0 ms`，虽能完整分辨音节与协同发音包络，但无法仅凭视觉分辨 `< 15 ms` 的清塞音爆破瞬态，因此训练目标必须配合音频侧高时间分辨率特征（如 `10 ms / 8 ms` STFT 帧移）联合建模。
3. **极端侧脸（偏航角 `> 75°`）的 `2d106det` 唇点退化**：当目标人完全背对或接近 `90°` 纯侧脸时，`SCRFD` 仍可能检出人脸框，但内唇点 `60 / 62` 投影重叠导致 MAR 偏小；此时系统自动依赖声纹分支与 `STATE_C_OCCLUDED` / `QUARANTINE` 保护机制避免误判为闭嘴负例。
4. **`Pyroomacoustics` 镜像源法（ISM）主要建模规则鞋盒房间**：在线合成 RIR 覆盖了丰富的 $RT_{60} \in [0.15, 0.70]\text{ s}$ 镜面反射声场，但不包含复杂曲面散射或室外风噪衍射；建议在训练后期混入真实实录噪声/房间脉冲响应进一步缩减域差。

## 11. 深度高频问答（Exhaustive FAQ）

**Q1：到底该给 AV-TSE 分离模型喂 `112×112` 全脸，还是喂 `88×88` 嘴唇？如果用全脸，预训练 `AV-HuBERT` 不就废了吗？**
答：**磁盘存 `112×112` 对齐全脸 RGB，模型前端通过 `DualStreamFaceLipFusionBridge` 在 GPU 上零开销原位拆成“全脸 + `88×88` `AV-HuBERT` 嘴唇”双流同时使用**。直接把全脸缩成 `88×88` 喂给 `AV-HuBERT` 确实会因嘴部分辨率缩小 4 倍而失效；但因为我们的 `112×112` 全脸已经过 5 点相似变换严格对齐，嘴心恒定在 `(56, 87)`，直接切片 `y=[57:112], x=[28:84]` 转灰度插值到 `88×88` 并按 `(x-0.421)/0.165` 归一化，就能 100% 满血激活预训练 `AV-HuBERT` 的唇语语义，同时由并行轻量全脸支路提供下颌运动、点头倾听负例判别与嘴部遮挡置信度门控——鱼和熊掌兼得，且无需存两份视频或重跑人脸关键点。

**Q2：为什么 `TIER_GOLD` 金池坚决不用 `VoiceFixer`、`HiFi-GAN` 或 `Sidon` 等神经降噪/声码器先洗一遍音频再当真值？**
答：因为 AV-TSE 的混合输入 $x_{\text{mix}} = s_{\text{tar}} + s_{\text{int}} + n$ 要求回归真值 $s_{\text{tar}}$ 与输入中的目标直达声保持**严格采样点级瞬时相位一致**。任何生成式声码器都会重写全频带瞬时相位并引入亚毫秒群延迟，导致模型在优化 `SI-SDR` 和复数 STFT 损失时无法通过复数掩码对齐高频相位，最终训出的模型高频齿音被严重抹平发闷（SLT 2026 REAL-TSE 已实验证实）。只有 `TIER_SILVER` 允许用 100% 保留原始相位的实值谱维纳增益做轻度稳态底噪压制，且必须过 `ReDimNet2-Plus >= 0.85` 声纹保真校验。

**Q3：为什么 `DNSMOS` 门控主卡 `BAK >= 4.10`，而把 `OVRL` 设在 `>= 3.40` 而不是 `>= 4.0`？**
答：微软官方 `DNSMOS P.835` 多项式拟合曲线在零背景噪声的专业录音棚真实现场人声上给出的 `OVRL` 普遍位于 `3.45 ~ 3.85`。如果盲目设 `OVRL >= 4.0`，超过 `90%` 的极高信噪比纯净干声会被误杀！真正表征“有无背景噪声/垫乐/串音”的解耦指标是 `BAK`（Background Cleanliness），配合 `Brouhaha SNR >= 25 dB` 与 $C_{50} \ge 18\text{ dB}$ 才是物理完备的准入组合。

**Q4：一条野生切片里如果前 2 秒是画外主持人提问、后 5 秒才是画面目标人纯净回答，会被整条丢弃还是把主持人声音混进干声？**
答：**既不会误拒整条样本，也绝不会把主持人声音混入真值**。25Hz 三模态状态机会利用声纹否决将前 2 秒标为 `STATE_B_HARD`（收入负样本池），通过 `find_longest_state_span(states, STATE_A_CLEAN)` 精确切出后 5 秒 `100% STATE_A_CLEAN` 区间独立评分并裁剪保存为 `.target.wav`，两全其美。

**Q5：被拒收（`REJECTED`）但含有黄金闭嘴/动嘴负样本的切片，会不会不小心混进正样本训练池？**
答：**物理上不可能**。`curator_worker.py` 将此类仅含负样本的资产单独命名为 **`<key>.neg.npz`（`is_clean_target=False`，且不生成 `.target.wav`）**；正样本加载器只配对读取拥有 `.target.wav` 且 `is_clean_target == True` 的资产。

**Q6：合成 `QS / QQ` 目标静音段时，如果把另一个说话人的闭嘴视频拼进来，会发生什么？你们怎么防止的？**
答：跨说话人拼脸会导致致命的**身份跳变作弊捷径**——网络只需检测“当前帧人脸身份与有声段不一致”就立刻输出静音，一旦真实推理中目标人自己闭嘴倾听（身份未变）就彻底失效！`LongFormAVTSEDataset` 严格按 `silent_by_speaker[tar_grp]` 索引**同一目标说话人**的静默片段；若该说话人暂无独立 `State B` 片段，则自动从其自身片段中挑选嘴部梯度最小的最闭合帧，施加平滑低频头姿微摆动（`±1.6 px, ±1.3°`）与传感器散粒噪声合成同人微动静默流。

**Q7：为什么在线混音 RIR 要把直达声峰值前的空气传播延迟截断到 `<= 2.0 ms`（32 采样点）？**
答：在 `3.2 m` 距离下，声波空气传播延迟约 `9.3 ms`（`150` 采样点）。如果在多轮拼接序列的不同话轮上随机卷积不同距离的未对齐 RIR，同一说话人不同话轮之间会出现跳变的相位延迟，同时偏离 25Hz 视频帧栅格。将预延迟统一约束在 `<= 2.0 ms` 并以 $\|h_{\text{early}}\|_2 = 1$ 归一化，既保留了真实房间声染色与直达混响比（DRR），又维持了毫秒级音画相位锁定。

**Q8：为什么配置和代码里反复强调 `normalize_audio: false`？**
答：因为长视频推理往往采用分块或流式处理。如果训练或推理时对每个时间窗独立做 RMS / Peak 归一化，当遇到目标人完全不说话的 `QS / QQ` 窗口时，原本已被压到 `-65 dB` 的微弱残差会被归一化强行放大 `60 dB` 变成刺耳爆音；在损失端，标准尺度不变 `SI-SDR` 也会放任输出幅度任意漂移。因此必须全程禁用独立窗口能量归一化，并在有声段采用**尺度敏感 SDR（Scale-Sensitive SDR）**。

**Q9：如果某一个训练 Mini-Batch 恰好采到了 100% 目标不说话的全静音片段（100% Target-Absent），Loss 会 `NaN` 吗？**
答：**完全不会**。`SilenceAwareAVTSELoss` 对有声与静音分支做了严格掩码解耦：当 `act_samples == 0` 时完全跳过除法与复数 STFT 有声项，仅由带 `-35 dB` 软地板的对数静音能量惩罚与 `25 Hz pVAD BCE` 产生平滑有界梯度（单元测试与 `bfloat16` 混合精度测试均已严格验证）。

**Q10：静音损失里的 `-35 dB` 软地板（`silent_soft_floor = 10^-3.5`）起什么作用？为什么不追求压到 `-100 dB`？**
答：如果无软地板直接优化 $10\log_{10}(\|\hat{y}\|^2)$ 到 `-100 dB`，当静音段与有声段边界存在毫秒级标注不确定性时，静音项梯度会压倒有声项，迫使分离器变得极度保守——把目标说话人微弱的句首清辅音、气音和词尾鼻音全部一刀切掉（Gate Collapse）。`-35 dB` 软地板令网络在训练态先把干扰人压低 `35 dB` 以上且绝不伤及弱辅音，推理态再配合施密特双阈值迟滞门（`InferenceSilenceGateAndMemoryAnchor`）将确认静默区间彻底物理钳位到数字零（`-120 dBFS`）。

**Q11：流式推理时，如果目标人说“paper / doctor”这种词中间有 `60~100 ms` 爆破音闭塞静音，迟滞静音门会把词切碎吗？**
答：不会。`InferenceSilenceGateAndMemoryAnchor` 内置了 `min_hold_frames=4`（`160 ms` 爆破音保持计时器）与 `10 ms` 余弦边缘渐变窗：即使 `pVAD` 在爆破音闭塞的 1~3 帧内短暂跌破关门阈值 `0.25`，门控仍保持平滑开启，只有持续静默超过 `160 ms` 才平滑归零。

**Q12：在长会议中目标人沉默倾听了 40 秒，期间旁人一直在讲话，说话人声纹记忆库（Speaker Memory）会被旁人声音慢慢同化漂移吗？**
答：不会。`update_anchored_speaker_memory` 实施双重冻结锁：**仅当 `pVAD >= 0.78` 且目标人脸未被遮挡（`face_visible=True`）时**才允许以 `momentum=0.92` 慢速更新动态记忆，且始终保留 `50%` 初始高置信锚点权重（$\mathbf{m}_{\text{eff}} = \text{Norm}(0.5\mathbf{m}_{\text{init}} + 0.5\mathbf{m}_t)$），长静默期更新率为 **0**，零漂移。

**Q13：处理 AVSpeech 之外没有 `(face_x, face_y)` CSV 标注的数据集（如 `VoxCeleb2`、`CANDOR`、`RoomReader`）时怎么锁定目标说话人？**
答：`viterbi_decode_target_face_track` 支持无坐标锚点自举：当 `anchor_xy_norm=None` 时，自动在前 `15` 帧中综合检测置信度与面积中心先验锁定主目标人脸建立声纹/人脸参考向量，随后依然通过完整二状态 Viterbi 全局动态规划防串人追踪整段视频；对包含镜头硬切的视频先由 `detect_hard_shot_cuts` 按镜头切分后再独立追踪。

**Q14：对于 `CANDOR` 或 `RoomReader` 这种单文件长达 30~60 分钟的对话录像，直接解码会爆内存吗？**
答：不会。使用 `--corpus-type longform_dialog`（`LongFormDialogCorpusAdapter`）时，适配器先只读探测容器时长生成重叠滑窗元数据项（默认 `15s` 窗、`12s` 步长），解码时利用 PyAV 关键帧 `container.seek()` 与 `soundfile` 采样区间直读，内存占用恒定在百兆级。

**Q15：在 `dev_a800_2gpus` 上运行大规模提纯与测试时，`TMPDIR` 与 `shm_staging_dir` 应如何配置？**
答：所有工作暂存区、审计报告与测试临时目录必须置于仓库目录或 `/root/group-shared/` 持久共享盘内（默认 `paths.shm_staging_dir: "/root/group-shared/voiceprint/work/avtse_engine_staging"`，测试使用 `--basetemp=/root/code/github_repos/avtse-data-engine/.pytest_tmp`），严禁将工作目录或产物写入系统临时盘或内存盘。

**Q16：多卡跑大规模分卷提纯时中途断电或手动停止，重跑会浪费已跑完的 GPU 工时吗？**
答：不会。加上 `--resume` 参数后，执行器会先校验目标分卷的 `<shard>.done.json` 完整性回执与原子重命名后的 `<shard>.curated.parquet`，已完结分卷毫秒级跳过，未完结的 `.parquet.tmp` 自动清理重算，100% 幂等安全。

## 12. 深度技术文档索引

- [`docs/01_PIPELINE_MISMATCH_AUDIT.md`](docs/01_PIPELINE_MISMATCH_AUDIT.md)：野生多模态数据集与传统 AVSR 预处理管线六大结构冲突深度审计
- [`docs/02_TRIMODAL_FSM_AND_CLEAN_GATES.md`](docs/02_TRIMODAL_FSM_AND_CLEAN_GATES.md)：25fps/16kHz 零漂移流式解码、三模态状态机与五级干声准入门控规范
- [`docs/03_DYNAMIC_MIXING_AND_LOSS_MATH.md`](docs/03_DYNAMIC_MIXING_AND_LOSS_MATH.md)：15s~60s 四态动态混音、同室早期反射 RIR 与静音感知损失完整数学推导
- [`docs/04_MULTI_CORPUS_AND_A800_OPS.md`](docs/04_MULTI_CORPUS_AND_A800_OPS.md)：多数据集适配器扩展矩阵与双 A800 生产分片运维手册
- [`docs/05_DEEP_RESEARCH_AND_CODE_AUDIT.md`](docs/05_DEEP_RESEARCH_AND_CODE_AUDIT.md)：2022–2026 长时 AV-TSE 数据侧深度调研综述与全代码库 17 项逐文件缺陷审计修复实录

## Author & License

- **Author**: `nanless`
- **License**: [Apache License 2.0](LICENSE)
