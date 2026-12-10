# avtse-data-engine（v2.1.0 技术白皮书与主架构文档）

**面向长视频静音抑制与锁定后遮挡抗性音视频目标说话人提取（Long-Form AV-TSE / AVSS）的多语料零漂移流式提纯、25Hz 三模态联合状态仲裁、自然混响无损准入、全脸-唇部双流桥接与四态动态声学重混引擎**

- **当前管线版本**：`2.1.0`（`pipeline.version = "2.1.0"`，分片完结回执强制写入 40 位 Git `engine_commit_hash` 与 `engine_git_dirty`）
- **Python 与核心运行时**：`Python >= 3.10` · `PyTorch >= 2.1 / 2.4+ (CUDA 12.x)` · `ONNXRuntime-GPU (CUDAExecutionProvider)` · `InsightFace (SCRFD + ArcFace + 2d106det)` · `PyAV` · `Pyroomacoustics` · `PyArrow (Zstd)`
- **回归测试基线**：`14` 个测试文件 · **`58` 项 `pytest` 单元测试与双卡 A800 冷存储集成验证**
- **作者与许可协议**：`nanless` · `Apache-2.0`

## 章节导航目录

1. [项目定位、物理契约与 `v2.1.0` 核心架构演进总览](#1-项目定位物理契约与-v210-核心架构演进总览)
2. [野生多模态语料与传统 AVSR 管线的六大结构冲突（含 `v1.0` 消声室过拒误区对比）](#2-野生多模态语料与传统-avsr-管线的六大结构冲突含-v10-消声室过拒误区对比)
3. [全链路系统架构图（纯中文 Mermaid 流程图与信号/张量流拓扑图）](#3-全链路系统架构图纯中文-mermaid-流程图与信号张量流拓扑图)
4. [核心数学原理与算法体系（12 大模块源码级推导）](#4-核心数学原理与算法体系12-大模块源码级推导)
5. [仓库完整目录树与逐文件源码详解（含全部 14 个测试文件矩阵）](#5-仓库完整目录树与逐文件源码详解含全部-14-个测试文件矩阵)
6. [全量 YAML 配置参数逐项字典（与 `configs/*.yaml` 100% 对齐）](#6-全量-yaml-配置参数逐项字典与-configsyaml-100-对齐)
7. [环境部署、模型权重绑定与 5 大 CLI 命令及审计脚本参考手册](#7-环境部署模型权重绑定与-5-大-cli-命令及审计脚本参考手册)
8. [输出资产物理隔离协议、`.done.json` 溯源契约与 48 列 Parquet 全字典](#8-输出资产物理隔离协议donejson-溯源契约与-48-列-parquet-全字典)
9. [与下游训练框架（`avtse-trainer`）的双流桥接、混响守卫与遮挡元数据对接指南](#9-与下游训练框架avtse-trainer的双流桥接混响守卫与遮挡元数据对接指南)
10. [双卡 A800 服务器（`dev_a800_2gpus`）性能基准、实测留存率演进总表与 58 项测试回归指南](#10-双卡-a800-服务器dev_a800_2gpus性能基准实测留存率演进总表与-58-项测试回归指南)
11. [已知物理与工程边界限制及 16 个 `v2.1.0` 深度技术问答（FAQ）](#11-已知物理与工程边界限制及-16-个-v210-深度技术问答faq)
12. [`docs/01` 至 `docs/06` 六篇深度专题技术白皮书导读索引](#12-docs01-至-docs06-六篇深度专题技术白皮书导读索引)

## 1. 项目定位、物理契约与 `v2.1.0` 核心架构演进总览

### 1.1 项目定位与支持语料生态

`avtse-data-engine` 是专为**长时连续视频音视频目标说话人提取与语音分离（Long-Form Audio-Visual Target Speaker Extraction, AV-TSE）**构建的工业级离线多模态数据提纯与在线动态声学重混引擎。系统通过统一的插件化只读语料适配器协议，将异构野生与对话多模态数据集纳入同一套 `25.0 fps / 16,000 Hz`（`1 帧严格对应 640 个音频采样点`）的零漂移物理时钟之下，原生支持：

- **大规模野生单/多人切片语料**：**AVSpeech**（支持 161 卷冷存储 `.tar` 归档基于字节偏移 `os.pread()` 的免解压流式直读与 262 万行官方 CSV 锚点绑定）、**VoxCeleb2**、**VoxBlink2**、**LRS2 / LRS3**、**MuAViC**、**Mandarin-AVSR**、**WildVSR**；
- **长时多方自然对话与远场评测语料**：**CANDOR**（30 分钟以上双人自然对话与真实闭嘴倾听话轮）、**RoomReader**（多方房间对话）、**MISP**、**UniTalk-ASD**、**Real-World-AVSE**、**AVCocktail**；
- **强时标非人声干扰与任意私有清单**：**AudioSet-Strong** 背景噪声池以及任意携带 `[window_start_sec, window_end_sec]` 子窗口与可选 `(face_x, face_y)` 首帧归一化坐标的自定义 `JSONL` 多模态清单。

### 1.2 长视频静音抑制与锁定后遮挡抗性的三大物理契约

真实会议、访谈、直播与智能眼镜中的长时连续视频流（`15s ~ 60s+`）与实验室 `3s` 全重叠干声基准存在本质差异。`avtse-data-engine` 全链路严格围绕以下三大物理契约构建监督信号：

1. **有声话轮高保真目标提取契约（`SQ` / `SS` 区间）**：输入连续视频流与完整混合音频 $x_{\text{mix}}(t)$，**仅当目标说话人真实发声说话时**，提取该目标说话人的唯一纯净人声（彻底剥离同框与画外竞争说话人、环境底噪及多音背景音乐 BGM）。自 `v2.1.0` 起明确声学物理口径：**目标语音真值不必须是消声室干声，带自然房间混响与早期/晚期房间反射的单人真实语音完全接受**；仅当原片为高清晰度干声（`brouhaha_c50_db >= 15.0 dB`）并叠加在线合成房间脉冲响应（RIR）时，监督真值定义为直达声加前 `50 ms` 早期反射。
2. **目标锁定后唇部遮挡持续追踪契约（Post-Lock Occlusion Resilience）**：当模型在话轮前段通过 `>= 0.32s ~ 2.0s` 无遮挡可见发声完成目标声纹与跨模态特征锁定（`t >= t_lock`）后，即便目标说话人遭遇**手掌/麦克风/水杯/口罩半遮挡（`half_occlusion`）**、**下半脸完全遮挡但双眼可见（`full_occlusion`）**、**大幅偏航转身离开画面（`turn_away`）**或**摄像头掉帧/黑屏冻帧（`visual_dropout`）**（持续跨度覆盖 `0.64–2.0s` 短时、`2.0–5.04s` 中时乃至 `5.2–10.0s` 跨句长时遮挡），监督真值依然保持目标说话人的连续语音不中断，驱动下游分离网络无缝切换至锚定声纹记忆完成提取。
3. **非发声话轮严格零输出静音抑制契约（`QS` / `QQ` 区间）**：**当目标说话人未发声说话时**——无论其处于闭嘴安静倾听、点头附和、微笑、咀嚼、抿嘴等**非发声唇部运动（Non-Vocal Lip Motion）**，且无论此时背景中存在多么高能量的旁人高声讲话或突发噪声——目标监督真值恒等于精确数字零 $y_{\text{target}}(t) \equiv 0.0$，严禁发生恒开声道串音泄漏或窗口独立归一化底噪放大。

### 1.3 `v2.1.0` 核心架构演进总览

相较早期 `v1.0` 原型，`v2.1.0` 基于双卡 NVIDIA A800 服务器（`dev_a800_2gpus`）对真实冷存储 `AVSpeech` 分片的逐样本声学与视觉根因审计，完成了从离线门控、在线混音到评测守卫的系统性重构：

- **自然房间混响完全接受，零波形篡改（`used_phase_mask_purifier = False`）**：彻底废除 `v1.0` 对 `brouhaha_c50_db` 及受混响严重惩罚的 `DNSMOS (SIG / BAK / OVRL)` 的拒收门槛（这两组指标在 `v2.1.0` 中仅作为只读声学元数据写入 Parquet 与 `.npz`），并彻底停用 `TIER_SILVER` 维纳谱掩码波形修改器——所有准入的 `TIER_GOLD` 与 `TIER_SILVER` 样本均为仅经 `20 Hz` 4 阶零相位巴特沃斯高通滤波消直流后的 **100% 原始采样波形与原始瞬时相位**。
- **混响免疫型 VAD/重叠池化、双尺度宏岛声纹与音节调制全局锁相**：修复 `10ms -> 25Hz` 重叠池化因单人房间反射引发的伪重叠误报（先按说话人槽位做 `4×10ms` 均值再取第 2 大槽位加 `3-tap` 中值滤波）；引入无静音稀释的双尺度有声宏岛声纹轨迹与 `[0.25, 9.0] Hz` 音节调制包络 `±15` 帧（`±600 ms`）全局互相关锁相；结合 SWIPE 人声基频梳状抵消多音伴奏检测器，实现四级真缺陷精准拦截。
- **防双重混响门（Double-Reverb RIR Guard）**：在线 `LongFormAVTSEDataset` 自动读取 `.npz` 持久化的 `brouhaha_c50_db`；当目标原片已含显著自然房间混响（中位 $C_{50} < 15.0\text{ dB}$）时，自动跳过合成 3D 鞋盒房间 RIR 卷积（`target_used_synthetic_rir = False`），根绝“自然重混响叠加合成重混响”的双重声学失真。
- **目标锁定后三路径唇部遮挡构造与护眼几何约束**：统一离线真实遮挡挖掘（`real_curated`）、在线合成物理遮挡物（`synthetic_occluder`，在 `full_occlusion` 与 `half_occlusion` 中严格执行 `alpha[:int(0.50*H)] = 0.0` 保护上半脸双眼区域 `100%` 清晰不模糊，使模型区分物理挡嘴与整帧黑屏）以及视觉流中断（`visual_dropout`），并按锁定后 `0.64–2.0s`、`2.0–5.04s`、`5.2–10.0s (>5s)` 三档分层采样。
- **全零静音估计 `-30.0 dB` `SI-SDR` 防虚高评测守卫**：在 `losses/metrics.py::compute_si_sdr_db` 中对全零或极低能量估计输出（`sh_energy <= max(1e-12, 1e-10 * s_energy)`）强制返回 `-30.0 dB`，彻底封堵旧式 `(0 + eps) / (0 + eps) = 0.0 dB` 在负信干比混合音频（如 `-3.5 dB`）上骗取 `+3.5 dB` 虚假正 `SI-SDRi` 增益的评测漏洞。
- **分片版本与 Git Commit Hash 强溯源契约**：每个分片完结回执 `<shard_label>.done.json` 强制写入 `pipeline_version: "2.1.0"`、40 位 `engine_commit_hash`、`engine_git_dirty` 与 `parquet_sha256`；`--resume` 续跑时自动使任何版本不匹配的旧版回执失效重算。

## 2. 野生多模态语料与传统 AVSR 管线的六大结构冲突（含 `v1.0` 消声室过拒误区对比）

主流唇读与音视频语音识别（AVSR，如 `Auto-AVSR`、`AV-HuBERT`、`MMS-LLaMA`、`Whisper-Flamingo`）的预处理数据无法直接用于长视频静音抑制型 AV-TSE；与此同时，早期 `v1.0` 数据提纯管线因盲目照搬消声室语音增强门槛，又陷入了大面积误杀真实自然混响样本的另一极端。下表系统对比三者在六大核心维度上的结构性差异：

| 审计维度 | 传统野生语料 / AVSR 预处理管线 | `v1.0` 初版消声室过拒误区 | `v2.1.0` 真实物理契约与根因修复方案 |
| :--- | :--- | :--- | :--- |
| **1. 目标身份追踪与镜头切分** | 忽略官方 `(face_x, face_y)` 首帧锚点，逐帧盲取最大框 `max(w+h)`；跨镜头硬切直接做 12 帧单向平滑（滞后 `240 ms`） | Savitzky-Golay 滤波跨越镜头硬切边界，导致切镜前后人脸框发生幽灵拖影漂移；未隔离句间呼吸停顿与首尾串音 | 首段 `<= 0.28` 锚点锁定 + Viterbi 防跳变解码 + 同框竞争脸保留；`detect_visual_cuts_and_jumps` 检出硬切后在无切镜段内做分段零相位上脸刚性防抖，并桥接安静呼吸停顿与锁定后 `STATE_C_OCCLUDED` 独白 |
| **2. 视觉视野与锁定后唇部遮挡** | 仅存 `96×96`（输入 `88×88` 灰度）局部嘴唇框，一旦说话人转身或手持麦克风挡嘴即丢弃片段 | 缺少结构化遮挡标注；合成高斯模糊遮挡边缘向眼部渗漏 2 行像素，缺少 `>5s` 长时锁定后遮挡样本 | 落盘 `112×112` 刚性对齐全脸 RGB，GPU 原位零开销派生 `88×88` `AV-HuBERT` 唇部流；构建 `real_curated` + `synthetic_occluder`（严格钳位 `alpha[:int(0.50*H)]=0` 护眼）+ `visual_dropout` 三路径分层遮挡（覆盖至 `5.2–10.0s`） |
| **3. 静音反例与非发声唇动分布** | 经 ASR 非空文本过滤，**100% 持续说话短句，0% 目标闭嘴倾听反例**，模型退化为“恒开声道”（高 `FER`） | 若跨说话人随机拼接静默人脸会制造“换脸=静音”的身份跳变捷径 | 每条 `15s–45s` 训练序列按 `SS 42% / SQ 23% / QS 23% / QQ 12%` 组装 `~35%` 目标静默区间；严格锁定**同一说话人** `State-B` 乒乓回放或最闭嘴帧生理微动，并在 `30%` `QS` 注入同人反序失步唇动硬负例 |
| **4. 房间混响口径与伴奏检测** | 仅靠单通道伪信噪比（`17 dB`）粗筛，画外插话、B-roll 配音与强背景音乐 100% 穿透混入真值 | 盲卡 `C50 >= 12/18 dB` 与 `DNSMOS BAK >= 3.80/4.10`，把 **93.67%（`74/79`）** 带真实房间反射的优质单人语音误杀；2D 中值滤波把长元音泛音误判为 BGM；帧内 max 池化把混响反射放大为伪重叠 | **自然房间混响 100% 接受，绝不因 `C50` 或 `DNSMOS` 拒收**；采用 `4×10ms` 槽位均值+中值混响免疫重叠池化与 SWIPE 基频梳状抵消多音 BGM 检测器；在线混音由 `C50 < 15.0 dB` 防双重混响门自动跳过二次 RIR 卷积 |
| **5. 波形相位完整性与分级准则** | 部分管线使用生成式声码器（`HiFi-GAN` / `VoiceFixer` / `Sidon`）重写波形充当伪真值，破坏高频瞬时相位 | 对 `TIER_SILVER` 施加维纳谱掩码修改原始波形幅度，削弱自然混响尾音并破坏输入-真值线性传递一致性 | **彻底停用一切波形净化修改（`used_phase_mask_purifier` 恒为 `False`）**；`TIER_GOLD` 与 `TIER_SILVER` 均为 `20 Hz` 零相位高通后的 **100% 原始采样波形**，仅按频宽、信噪比、同步度与在场率无损分级 |
| **6. 能量尺度、损失与评测守卫** | 句级 `RMS / LayerNorm` 独立归一化 + 尺度不变 `SI-SDR`，在零真值段除零崩溃，静音微弱残差被放大 `60 dB` | 旧式 `compute_si_sdr_db` 在全零静音输出时因 `(0+eps)/(0+eps)=0 dB` 在负信干比输入下产生虚假正 `SI-SDRi` | 全局锁死 `normalize_audio: false`；训练采用 `AMP` 安全 `FP32` 保护的 `SilenceAwareAVTSELoss`（尺度敏感 SDR + `0.3` 次幂压缩复数谱 + `-35 dB` 软地板静音惩罚）；评测对全零/极微能量输出强制返回 `-30.0 dB` 守卫下界 |

## 3. 全链路系统架构图（纯中文 Mermaid 流程图与信号/张量流拓扑图）

### 3.1 离线多语料提纯与在线四态动态重混全链路流程图

```mermaid
flowchart TD
    subgraph S1["第一阶段：离线多语料零漂移 GPU 提纯引擎 (MultiCorpusAVTSECurator)"]
        A1["只读多模态数据源<br/>AVSpeech 冷库 161 卷 .tar (os.pread 免解压直读)<br/>VoxCeleb2 / LRS3 / CANDOR / RoomReader / JSONL"] --> A2["零漂移物理时钟解码器<br/>PyAV PTS 最近邻栅格映射 (25.0 fps / 16000 Hz)<br/>容器起始偏移补偿 (1 帧 = 640 采样点, 项目持久暂存区周转)"]
        A2 --> A3["锚点锁定多人脸追踪与硬切检测<br/>InsightFace 三模块 (SCRFD + ArcFace + 2d106det)<br/>首帧锚点锁定 + Viterbi 防串人解码 + YCrCb/巴氏硬切检测"]
        A3 --> A4["分段零相位刚性防抖与真实遮挡挖掘<br/>无切镜段内 Savitzky-Golay (9 帧 2 阶) 上脸平滑<br/>112x112 全脸 RGB 裁剪 + 2d106det 唇动 MAR + 四象限遮挡分类"]
        A2 --> A5["混响免疫声学前端与双尺度声纹自举<br/>Nemotron-3 10ms 8 槽均值+中值池化至 25Hz VAD/Overlap<br/>ReDimNet2-Plus 无静音稀释有声宏岛声纹轨迹 (30f 基线 + 15f 否决)"]
        A4 --> A6["抗混响音节调制锁相与空间排他 ASD<br/>150-3800Hz 语音频带 + 0.25-9.0Hz 音节包络<br/>全局 ±15 帧 (±600ms) 互相关锁相 + 同框竞争脸抑制"]
        A5 --> A7["25Hz 三模态 8 态联合仲裁状态机 (FSM)<br/>声纹一票否决 (S_sv < 0.34) 捕获非发声唇动硬负例<br/>±3 帧 (±120ms) 发音预备保护领 + 无切镜多短语与锁定后遮挡段提取"]
        A6 --> A7
        A7 --> A8["四级真缺陷准入漏斗 (自然混响 100% 接受 / 零波形篡改)<br/>第1级信号: 静音/过短/削顶/窄带 | 第2级视觉: 硬切/低在场率<br/>第3级同步: 音画错位/静态唇配音 | 第4级纯净度: 串音/换人/SWIPE 伴奏"]
        A8 -->|"无真缺陷且满足 8 项高标"| G1["TIER_GOLD 金池正样本<br/>.npz + .target.wav (20Hz 高通 100% 原始波形)"]
        A8 -->|"无真缺陷的其余自然语音"| G2["TIER_SILVER 银池正样本<br/>.npz + .target.wav (20Hz 高通 100% 原始波形)"]
        A8 -->|"存在真缺陷但含 >=10 帧 State-B"| G3["物理隔离纯视觉负样本<br/>.neg.npz (is_clean_target=False, 绝不生成 .wav)"]
        G1 --> G4["48 列 Zstd 压缩 Parquet 台账 + .done.json 溯源回执<br/>(强制记录 pipeline_version=2.1.0 与 40 位 engine_commit_hash)"]
        G2 --> G4
        G3 --> G4
    end

    subgraph S2["第二阶段：在线 15s-45s 四态动态重混与双流视觉桥接 (LongFormAVTSEDataset)"]
        G1 --> M1["多话轮四态时间轴动态组装 (SS 42% / SQ 23% / QS 23% / QQ 12%)<br/>强制 >=2 异说话人池 + 同说话人静默脸乒乓回放/微动合成<br/>30% QS 注入同人反序失步非发声唇动 + 20ms 半汉宁接缝"]
        G2 --> M1
        G3 --> M1
        M1 --> M2["防双重混响门与有界延迟同室 RIR 声学仿真<br/>若原片中位 C50 < 15.0 dB 自动跳过合成 RIR 卷积<br/>干声卷积 3D 鞋盒同室 RIR (预延迟 <=2.0ms, 真值取直达+50ms 早反射)"]
        M2 --> M3["目标锁定后三路径分层唇部遮挡与微失步扰动<br/>t >= t_lock 后 65% 概率注入 0.64-2s / 2-5.04s / 5.2-10s 遮挡<br/>real_curated + synthetic_occluder (上半脸 0.50H 护眼) + visual_dropout"]
        M3 --> M4["GPU 零开销原位全脸-唇部双流桥接 (face_lip_bridge.py)<br/>112x112 全脸 RGB 运动学支路 + 原位切片派生 88x88 AV-HuBERT 归一化灰度唇部流<br/>上下脸空间方差可见度先验 + 动态置信度门控融合"]
        M4 --> M5["AMP 安全静音感知解耦损失与防虚高评测守卫<br/>SilenceAwareAVTSELoss (尺度敏感 SDR + 0.3 幂压缩复数 STFT + -35dB 软地板 + pVAD BCE)<br/>160ms 爆破音保持施密特静音门 + 全零输出 -30.0 dB SI-SDR 防虚高评测守卫"]
    end
```

### 3.2 信号与张量流拓扑图（纯中文盒式架构图）

```text
┌──────────────────────────────────────────────────────────────────────────────────────────────┐
│                     阶段一：离线跨语料多模态 GPU 提纯引擎（25.0 fps / 16,000 Hz）             │
│                                                                                              │
│  [只读多模态数据源]                                                                          │
│   ├─ AVSpeech 冷库 161 卷 .tar (200.9 万对) ──► os.pread() 字节直读 ──► 项目持久暂存工作区     │
│   ├─ VoxCeleb2 / VoxBlink2 / LRS3 / MuAViC  ──► DirectoryVideoCorpusAdapter 目录树流式解码    │
│   └─ CANDOR / RoomReader / 自定义 JSONL     ──► LongFormDialog (关键帧 seek 滑窗) / JSONL     │
│                                      │                                                       │
│                                      ▼  严格 PTS 时钟锁相：T 帧视频 ◄══► T × 640 采样点音频   │
│  ┌───────────────────────────────────┴────────────────────────────────────────────────────┐  │
│  │ 视觉支路：frames_rgb (T, H, W, 3) uint8                                                 │  │
│  │  1. InsightFace (det_10g + w600k_r50 + 2d106det) ──► 同帧重叠框去重 (cos >= 0.92)       │  │
│  │  2. 首段锚点锁定 (dist <= 0.28) + Viterbi 动态规划防串人 (switch_penalty = 0.35)         │  │
│  │  3. YCrCb MAD + 巴氏距离 + 框跳变硬切检测 ──► cut_before_frame (T,) bool                 │  │
│  │  4. 无切镜段内零相位 Savitzky-Golay (9帧2阶) 刚性上脸防抖 ──► face_rgb (T, 112, 112, 3) │  │
│  │  5. 实证 2d106det 内外唇孔径 mar_curve (T,) + 四象限肤色/偏航真实遮挡分类与严重度        │  │
│  └───────────────────────────────────┬────────────────────────────────────────────────────┘  │
│                                      │                                                       │
│  ┌───────────────────────────────────┼────────────────────────────────────────────────────┐  │
│  │ 声学与跨模态仲裁支路：audio_16k (T × 640,) float32（全程严禁幅度归一化）                │  │
│  │  1. Nemotron-3 (10ms, 8 槽) ──► 4×10ms 槽位均值 + 第2大槽 + 3点中值 ──► P_vad, P_ovl     │  │
│  │  2. 音节调制包络 [0.25, 9.0] Hz + ±15 帧全局互相关 + 竞争脸抑制 ──► P_sync, P_asd        │  │
│  │  3. ReDimNet2-Plus 两阶段自举 + 双尺度有声宏岛滑窗 (30f 基线 / 15f 否决) ──► S_sv (T,)   │  │
│  │  4. 25Hz 8 态仲裁 FSM (声纹否决 S_sv < 0.34 + ±3 帧保护领) + 无切镜多短语/锁定后遮挡提取 │  │
│  └───────────────────────────────────┬────────────────────────────────────────────────────┘  │
│                                      ▼                                                       │
│  [四级真缺陷准入漏斗：自然房间混响完全保留 · 绝不检验 C50/DNSMOS 门槛 · 零谱掩码波形修改]    │
│   ├─ 准入正样本 (TIER_GOLD / TIER_SILVER) ──► <key>.npz (14 键元数据) + <key>.target.wav     │
│   ├─ 被拒但含有效 State-B 静默/动嘴反例   ──► <key>.neg.npz (5 键纯视觉负例, 无 .wav 文件)   │
│   └─ 分片原子提交台账                     ──► <shard>.curated.parquet (48 列) + .done.json   │
└──────────────────────────────────────────────┬───────────────────────────────────────────────┘
                                               │
                                               ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────┐
│                阶段二：在线 15s–45s 四态动态声学重混与 GPU 原位全脸-唇部双流桥接              │
│                                                                                              │
│  [LongFormAVTSEDataset 单条多轮序列构造 (T_f 帧 = 15s~45s, T_s = T_f × 640 采样点)]          │
│   ├─ 时间轴四态配比：SS (42% 重叠) + SQ (23% 独白) + QS (23% 目标静默+强干扰) + QQ (12% 底噪)│
│   ├─ 防双重混响门：中位 brouhaha_c50_db < 15.0 dB 时跳过目标路合成 RIR，否则取直达+50ms早反射│
│   ├─ 锁定后三路径遮挡 (t >= t_lock, p=0.65)：0.64-2s / 2-5.04s / 5.2-10s 分层 (0.50H 护眼)   │
│   └─ collate_avtse_batch 批处理输出张量契约：                                                │
│        • mixture_audio             : (B, T_s)             float32 混合输入音频               │
│        • target_audio              : (B, T_s)             float32 监督真值 (QS/QQ 严格为 0)  │
│        • target_video              : (B, T_f, 3, 112, 112) float32 [0,1] 对齐全脸 RGB 流      │
│        • target_lip_avhubert       : (B, 1, T_f, 88, 88)  float32 AV-HuBERT 归一化灰度唇部流 │
│        • target_pvad / regime_25hz : (B, T_f)             float32 / int64 帧级发声与四态编码 │
│        • occlusion_{type,source,severity,elapsed_sec}_25hz : (B, T_f) 四维帧级遮挡监督张量   │
│                                      │                                                       │
│                                      ▼                                                       │
│  [DualStreamFaceLipFusionBridge + SilenceAwareAVTSELoss + -30.0 dB 全零输出评测守卫]         │
│   └─ 离线双向 / 流式因果全脸编码 + 冻结/微调 AV-HuBERT + 遮挡门控 ──► 解耦波形/复数谱/静音损失│
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

## 4. 核心数学原理与算法体系（12 大模块源码级推导）

### 4.1 `25fps / 16kHz`（`640 samples/frame`）零漂移 PTS 解码与容器偏移补偿

`io/tos_conformed.py::decode_local_pair_25fps_16k` 与 `io/corpus_adapters.py::extract_embedded_audio_to_wav` 锁定全局目标帧率 $f_v = 25\text{ fps}$（帧周期 $40.0\text{ ms}$）与单声道采样率 $f_a = 16000\text{ Hz}$，实现严格整数采样锁定：

$$N_{\text{spf}} = \frac{f_a}{f_v} = \frac{16000}{25} = 640\text{ samples/frame}$$

解码器基于每帧真实显示时间戳 $t_{\text{pts}} = \text{PTS} \cdot \text{time\_base}$ 二分最近邻映射至 `25 Hz` 均匀栅格 $\tau_k = k / 25.0$；当视频首帧与音频首帧存在合理 MP4 B 帧 CTS 起始偏移（$|t_{v,0} - t_{a,0}| \le 0.50\text{ s}$）时，精确补偿 $\Delta n = \text{round}((t_{v,0} - t_{a,0}) \cdot f_a)$ 个采样点，并统一截取为 $L_{\text{audio}} = T_{\text{frames}} \times 640$（全程 `normalize_audio = False`）。

### 4.2 锚点锁定 Viterbi 防串人追踪、多特征硬切检测与分段零相位刚性防抖

1. **精简三子网人脸检测与余弦去重**（`visual/face_tracker.py`）：显式指定 `allowed_modules=["detection", "recognition", "landmark_2d_106"]`（跳过冗余 3D-68 点与年龄性别 ONNX 模型，吞吐提升 `~40%`），同帧重叠框满足 $\text{IoU} \ge 0.45$ 或 $(\text{IoU} \ge 0.20 \land \cos \ge 0.92)$ 自动合并。
2. **首段锚点约束二状态 Viterbi 动态规划**：在前 `25` 帧内匹配距离 `(face_x, face_y)` `<= 0.28` 的目标框建立身份原型 $\mathbf{p}$，随后在 `{0..M_t-1 候选框, M_t 缺失态}` 上最大化发射得分与帧间转移得分（对 $\text{IoU} < 0.15 \land \cos < 0.65$ 的身份突变施加惩罚 $\lambda_{\text{sw}} = 0.35$），同时完整保留同框竞争人脸 `competitor_detections`。
3. **镜头硬切检测与分段零相位 Savitzky-Golay 防抖**（`detect_visual_cuts_and_jumps` & `cropper.py`）：联合 `64×64` `YCrCb` 加权 `MAD`、16-bin 巴氏直方图距离、框中心跳变、面积突变比与相邻身份余弦骤降检出帧前硬切 `cut_before_frame[t]`；仅在**无切镜连续可见子段内**对上脸刚性 5 点施加 `9` 帧 2 阶双向零相位 Savitzky-Golay 平滑，严禁跨切镜涂抹、严禁平滑嘴唇内缘点，缺失帧严格置零黑屏。

### 4.3 `2d106det` 实证唇动孔径与 `112×112 -> 88×88` 原位双流几何证明

- **实证校准 `2d106det` 唇动孔径（MAR）**：经冷库真实人脸逐点坐标核验，左/右外嘴角为索引 `52 / 61`，上/下内唇中点为 `62 / 60`，上/下外唇中点为 `71 / 53`（索引 `66` 为左上唇侧点，不可用于垂直孔径计算）：

$$\text{MAR}_t = \frac{\|\mathbf{p}_{t,60} - \mathbf{p}_{t,62}\|_2 + 0.30\,\|\mathbf{p}_{t,53} - \mathbf{p}_{t,71}\|_2}{\|\mathbf{p}_{t,61} - \mathbf{p}_{t,52}\|_2 + \epsilon}$$

- **`112×112` 全脸原位切片派生 `88×88` `AV-HuBERT` 标准唇部流**（`visual/face_lip_bridge.py`）：在 `CANONICAL_112_KPS5` 坐标系中，双嘴角不动点为 $(41.55, 87.37)$ 与 $(70.73, 87.20)$。直接原位切片 `y=[57:112], x=[28:84]`（高 `55 px`、宽 `56 px`）转 BT.601 灰度双线性重采样至 `88×88`（确保 `int(...)` 静态尺寸兼容 ONNX 图追踪），并按 `(x - 0.421) / 0.165` 标准化（纯黑缺失帧保持精确 `0.0`）。

### 4.4 混响免疫型槽位均值重叠池化与双尺度有声宏岛声纹轨迹

1. **混响免疫型 `Nemotron-3` `10ms -> 25Hz` 池化**（`audio/onnx_models.py`）：先在每个 `40 ms` 视频帧内部的 `4` 个 `10 ms` 步上**按固定说话人槽位取均值** $\bar{p}_{t,s} = \frac{1}{4}\sum_{r=0}^3 p_{4t+r, s}$，再排序取最大槽位为 $P_{\text{vad}}(t)$、**第 2 大槽位经 `3-tap`（`120 ms`）中值滤波**为 $P_{\text{ovl}}(t)$，将单人自然混响在相邻槽位产生的 `10 ms` 瞬时散射尖峰衰减 **4 倍**，同时对真实双人串音零衰减。
2. **双尺度无静音稀释有声宏岛声纹一致性**（`pipeline/state_machine.py`）：先提取高置信同步单人帧自举 `192` 维 `ReDimNet2-Plus` 白金锚点 $\bar{\mathbf{v}}_{\text{plat}}$；随后仅在有声帧（桥接 `<= 1.0 s` 自然呼吸停顿构成有声宏岛）内通过 **`30` 帧（`1.2 s`）基线窗 + `15` 帧（`0.6 s`）短窗跨人否决**评估 `min_clean_sliding_sv`，彻底消除静音呼吸段对声纹余弦的稀释假死与句末气音跌落误报。

### 4.5 占空比不变音节调制包络与全局 `±600 ms` 音唇锁相仲裁

`visual/asd_sync.py` 提取 `[150, 3800] Hz` 语音频带半波起始增强包络并带通滤波至 `[0.25, 9.0] Hz` 音节开合频段（以 `P90` 峰值与调制深度锚定，彻底解决旧版 `P15` 在满语速演讲下坍缩的问题），与未整流口型孔径信号 $\text{MAR}(t) + O_{\text{dark}}(t)$ 在全局 `[-15, +15]` 帧（`±600 ms`）延迟范围内计算互相关峰值位置 `global_av_lag_frames` 与零延迟显著度，精准分离**微幅同步唇动真样本**、**音画错位（`av_desync`）**与**静态唇画外配音（`static_lip_voiceover`）**，并结合同框竞争脸空间排他软竞争计算 $P_{\text{asd}}(t)$。

### 4.6 25Hz 8 态联合仲裁状态机、声纹一票否决与锁定后真实遮挡独白提取

`run_trimodal_25hz_fsm` 将每帧路由为 8 态之一：核心正例态 `STATE_A_CLEAN`（五维与门通过）与锁定后短暂遮挡独白态 `STATE_C_OCCLUDED`（画面暂失但 `S_sv >= 0.58` 且无重叠）；核心负例态包括 `STATE_B_STATIC` 以及**声纹一票否决（$P_{\text{vad}} \ge 0.45$ 但 $S_{\text{sv}} < 0.34$）**捕获的画外有人说话而目标人动嘴硬负例 `STATE_B_HARD_MOTION`。所有发声边界向两侧膨胀 `±3` 帧（`±120 ms`）发音预备期保护领腐蚀相邻 `State B` 为 `STATE_QUARANTINE`。随后 `extract_best_cutfree_clean_segment` 在无镜头硬切区间内桥接同人安静呼吸停顿、修剪首尾串音泄漏，并完整保留目标可见锁定后持续 `>= 0.8s` 的 `STATE_C_OCCLUDED` 转身/挡嘴自然独白段。

### 4.7 SWIPE 基频梳状抵消伴奏检测与四级真缺陷无损门控漏斗

1. **SWIPE 人声基频梳状抵消多音伴奏检测**（`audio/dsp.py::estimate_bgm_accompaniment_enr_db`）：先追踪有声帧主说话人基频 $f_0(t) \in [85, 341)\text{ Hz}$ 并在功率谱上精确挖除 $k f_0(t)$ 整数倍人声谐波梳齿，仅对残余非人声持续水平谐波脊积分计算伴奏能量比 `bgm_enr_db`，彻底根治长元音泛音与房间驻波被误判为背景音乐的问题。
2. **四级真缺陷门控与无损金/银分级**（`pipeline/quality_gates.py`）：**绝不因 `brouhaha_c50_db` 或 `DNSMOS` 拒收样本，绝不运行谱掩码波形净化器（`used_phase_mask_purifier = False`）**。严格按以下四级拦截真缺陷：

| 门控层级 (`failed_stage`) | 规范拒收标签 (`reject_reasons`) | `configs/default.yaml` 精确触发判定条件 |
| :--- | :--- | :--- |
| **`stage1_signal`（信号物理层）** | `silent_or_short_speech`<br/>`audio_clipping`<br/>`narrowband_audio` | • 原始 VAD 活跃语音 `< 1.20 s` 或有声 RMS `< -48.0 dBFS`<br/>• 削顶占比 `clipping_ratio > 0.0020`（`0.20%`）<br/>• 有效高频带宽 `eff_bandwidth_hz < 6400.0 Hz`（拦截 `<8kHz` 电话窄带伪升采样） |
| **`stage2_visual`（视觉连续层）** | `cut_error`<br/>`low_face_presence` | • 提取段内含镜头硬切 `span_has_cut == True` 或全片被碎切无 `>= 1.20 s` 单镜<br/>• 扣除合法遮挡独白后人脸在场率 `< 0.85`，或首帧锚点未匹配 / 距离 `> 0.28` |
| **`stage3_av_sync`（音唇同步层）** | `static_lip_voiceover`<br/>`av_desync` | • 静态人脸肖像或 B-roll 画外配音 `static_lip_voiceover == True`<br/>• 全局互相关检出音画失步，或 `av_sync_mean < 0.42` / `asd_target_mean < 0.42` |
| **`stage4_purity`（单人纯净层）** | `boundary_error` / `crosstalk_overlap`<br/>`speaker_switch`<br/>`severe_background_interference`<br/>`insufficient_clean_span` | • 起止边界串音未净（`> 0.38`）、段内重叠率 `> 0.05` 或竞争脸均值 `> 0.35`<br/>• 双尺度有声滑窗最低声纹余弦 `min_sliding_sv_cos < 0.42`<br/>• SWIPE 伴奏比 `bgm_enr_db > -14.0 dB` 或 `brouhaha_snr_db < 5.0 dB`<br/>• 最终纯净目标发声时长 `active_speech_sec < 1.20 s` |

通过全部四级门控的样本均 `100%` 保留 `20 Hz` 零相位高通后的原始波形，若同时满足 8 项高标（`eff_bw >= 7000 Hz`、`clip <= 0.0005`、`bgm_enr <= -18.0 dB`、`overlap == 0.0`、`min_sv >= 0.52`、`face_ratio >= 0.95`、`av_sync >= 0.55`、`snr >= 16.0 dB`）标为 **`TIER_GOLD`**，其余无真缺陷自然样本标为 **`TIER_SILVER`**。

### 4.8 在线四态组装、防双重混响 RIR、三路径锁定后遮挡与 `-30 dB` 评测守卫

- **防双重混响同室 RIR**（`dataset/longform_mixer.py` & `rir_acoustics.py`）：当目标话轮中位 `brouhaha_c50_db < 15.0 dB` 时跳过目标路合成 RIR 二次卷积；当 `C50 >= 15.0 dB` 时生成预延迟 `<= 2.0 ms`（32 采样点）的同室 3D 鞋盒 RIR，以早期 `50 ms` 响应范数 $\|h_{\text{early}}\|_2$ 同步归一化完整响应与早期响应，并施加 `10 ms` 升余弦活跃包络消除截尾咔哒声。
- **锁定后三路径分层遮挡**（`dataset/visual_augment.py`）：保障 `t < t_lock` 可见发声锁定窗后，以 `0.65` 概率按 `0.64–2.0s / 2.0–5.04s / 5.2–10.0s` 分层注入遮挡，其中合成物理遮挡严格钳位 `alpha[:int(0.50*H)] = 0.0` 保护双眼零渗漏。
- **`SilenceAwareAVTSELoss` 与 `-30.0 dB` 全零静音评测守卫**（`losses/`）：有声段采用尺度敏感 SDR + `FP32` 保护 `0.3` 次幂压缩复数 STFT 损失，静音段采用相对于混合功率 `-35 dB`（$10^{-3.5}$）软地板的对数能量惩罚；`losses/metrics.py::compute_si_sdr_db` 对全零或极微能量输出（`sh_energy <= max(1e-12, 1e-10 * s_energy)`）强制返回 **`-30.0 dB`**，彻底杜绝全零静音模型骗取正 `SI-SDRi`。

## 5. 仓库完整目录树与逐文件源码详解（含全部 14 个测试文件矩阵）

```text
avtse-data-engine/
├── pyproject.toml                                         # 包定义与 5 个 CLI 命令行入口声明
├── README.md                                              # 主架构技术白皮书（本文档）
├── configs/
│   ├── default.yaml                                       # v2.1.0 全局默认参数（自然混响准入、四级门控、混音与损失）
│   └── dev_a800_2gpus.yaml                                # 双卡 A800 服务器生产路径与并发配置
├── docs/
│   ├── 01_PIPELINE_MISMATCH_AUDIT.md                      # 野生语料污染、AVSR 失配与消声室过拒双重陷阱审计
│   ├── 02_TRIMODAL_FSM_AND_CLEAN_GATES.md                 # 零漂移解码、分段防抖、三模态状态机与四级真缺陷门控规范
│   ├── 03_DYNAMIC_MIXING_AND_LOSS_MATH.md                 # 四态动态重混、防双混响 RIR、三路径遮挡与损失/评测数学规范
│   ├── 04_MULTI_CORPUS_AND_A800_OPS.md                    # 跨语料四适配器、资产 Schema、版本溯源与双卡 A800 运维手册
│   ├── 05_DEEP_RESEARCH_AND_CODE_AUDIT.md                 # 2022–2026 数据侧前沿综述与全库 21 项代码缺陷修复台账
│   └── 06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md # v2.1 五大根因修复、7 组受控探针、300 条留存审计与 58 项单测清单
├── outputs/audits/
│   ├── v2_retention_audit_report.json                     # 300 条真实冷库样本逐级漏斗与好坏探针持久审计报告
│   └── v2p1_clean_commit_verify.json                      # v2.1.0 洁净提交 30 条小样本冒烟与 commit hash 回执核验记录
├── scripts/
│   ├── download_models.py                                 # 模型权重核验与 InsightFace 拉取脚本封装
│   ├── inspect_companion_corpora.py                       # 冷库辅助多模态语料盘点脚本封装
│   ├── run_pilot_audit.py                                 # 小规模试跑审计脚本封装
│   ├── run_corpus_curation.py                             # 生产级多语料分片提纯脚本封装
│   ├── run_v2_retention_and_good_bad_audit.py             # 受控好坏样本探针与 300 条真实分片留存率持久审计执行脚本
│   └── verify_e2e_training_step.py                        # 在线混音 + 损失前反向传播端到端冒烟验证脚本
├── src/avtse_curator/
│   ├── config.py                                          # 分层 YAML 加载、环境变量覆盖与 CuratorConfig.validate() 不变量校验
│   ├── cli.py                                             # 5 个标准化 CLI 入口实现
│   ├── io/
│   │   ├── tos_conformed.py                               # 冷库 .tar os.pread 直读、项目暂存周转与 25fps/16kHz 零漂移解码
│   │   ├── avspeech_meta.py                               # C 层前缀加速（23x）262 万行 CSV 锚点解析与坐标越界清洗
│   │   ├── corpus_adapters.py                             # 四大跨语料适配器、关键帧 seek 子窗解码与直方图硬切检测
│   │   └── companion_corpora.py                           # 多模态冷库语料免解包容量与角色盘点器
│   ├── visual/
│   │   ├── face_tracker.py                                # 精简三模块 InsightFace、锚点 Viterbi 防串人追踪与多特征硬切检测
│   │   ├── cropper.py                                     # 无切镜分段零相位 Savitzky-Golay 防抖、112x112 裁剪、MAR 与真实遮挡分类
│   │   ├── asd_sync.py                                    # 音节调制包络、全局 ±15 帧锁相与多说话人空间排他 ASD
│   │   └── face_lip_bridge.py                             # GPU 零开销 112x112->88x88 原位唇部派生、GroupNorm 因果/双向全脸编码融合
│   ├── audio/
│   │   ├── dsp.py                                         # 20Hz 零相位高通、有效频宽、SWIPE 基频梳状抵消 BGM 检测与半汉宁窗
│   │   ├── onnx_models.py                                 # Nemotron-3 混响免疫池化、ReDimNet2-Plus、Brouhaha 与单窗 DNSMOS 封装
│   │   └── mask_purifier.py                               # 历史保留零相移维纳谱掩码工具模块（v2.1.0 准入门控已彻底停用）
│   ├── pipeline/
│   │   ├── state_machine.py                               # 双尺度宏岛声纹轨迹、25Hz 8 态仲裁 FSM 与无切镜多短语/锁定后遮挡提取
│   │   ├── quality_gates.py                               # 自然混响无损保留四级真缺陷门控与 TIER_GOLD / TIER_SILVER 分级
│   │   └── curator_worker.py                              # GPU 分片执行器、正负资产物理隔离、48 列 Parquet 与 .done.json 提交溯源
│   ├── dataset/
│   │   ├── rir_acoustics.py                               # 有界预延迟（<=2.0ms）同室 3D 鞋盒 RIR 与早期 50ms 单位范数切分
│   │   ├── visual_augment.py                              # 对称乒乓回放、闭嘴微动合成、微失步抖动与三路径护眼唇部遮挡
│   │   └── longform_mixer.py                              # LongFormAVTSEDataset 四态长序列组装、C50<15dB 防双混响门与批整理
│   └── losses/
│       ├── silence_aware_loss.py                          # FP32 AMP 安全 SilenceAwareAVTSELoss 与 160ms 爆破音保持施密特静音门
│       └── metrics.py                                     # 长视频四态评测指标与全零静音估计 -30.0 dB SI-SDR 防虚高守卫
└── tests/                                                 # 14 个回归测试模块（共 58 项 pytest 单元测试）
```

### 全部 14 个测试模块职责与用例数矩阵（总计 `58` 项）

| 测试文件名 | 用例数 | 核心验证职责与防回归红线 |
| :--- | ---: | :--- |
| `tests/test_config_and_io_boundaries.py` | `6` | 配置物理不变量校验、通用非 AVSpeech 文件名解析、CSV 前缀加速与子窗口关键帧 `seek` 解码 |
| `tests/test_visual_and_adapters.py` | `7` | 重叠框去重、`2d106det` 106 点实证唇部坐标拓扑、锚点 Viterbi 抗大框篡位、Savitzky-Golay 防抖与 JSONL 切镜 |
| `tests/test_face_lip_bridge.py` | `4` | `112×112 -> 88×88` 原位唇部几何映射、黑屏零偏置保护、双流桥接前反向梯度及 `causal=True` 严格零未来泄漏 |
| `tests/test_dsp_and_gates.py` | `7` | `20 Hz` 零相位高通、`16k` vs `8k` 伪升采样频宽鉴别、半汉宁端点归零、持续伴奏拦截与四级门控分级 |
| `tests/test_trimodal_fsm.py` | `3` | 声纹一票否决捕获非发声唇动硬负例、`±120 ms` 保护领、轮流对话隔离主持人串音与空/异常输入边界 |
| `tests/test_fix1_vad_sv_trajectory.py` | `3` | 单人混响 `10 ms` 伪尖峰抑制 vs 真实双人串音检出、多短语停顿无稀释声纹注册、零间隔/停顿换人否决 |
| `tests/test_fix2_asd_av_sync.py` | `4` | `95%` 满占空比带混响语音高同步零误拒、`+320 ms` 音画错位检出、静态唇 B-roll 配音拦截、呼吸停顿同步保持 |
| `tests/test_fix3_cuts_trimming_and_real_occlusion.py` | `3` | 镜头跳切检出与分段防抖零拖影、首尾串音修剪与呼吸停顿桥接、锁定后转身/挡嘴持续独白保留与事件标注 |
| `tests/test_fix4_natural_reverb_quality_gates.py` | `2` | 带自然房间混响与长元音泛音样本无损准入（零波形修改）、四类真缺陷规范标签精确拒收 |
| `tests/test_fix5_occlusion_and_rir_guard.py` | `2` | 三路径遮挡上半脸 `[0:0.50H]` 护眼零渗漏与 `>5s` 跨度追踪、`C50 < 15.0 dB` 防双重混响 RIR 守卫与数据集分层采样 |
| `tests/test_pipeline_version_and_done_commit_hash.py` | `2` | `pipeline.version == "2.1.0"` 与 `.done.json` 40 位 `engine_commit_hash` 记录、原始 VAD 防掩盖音画错位标签 |
| `tests/test_longform_mixer_and_rir.py` | `6` | 乒乓循环消除零帧差捷径、预延迟 `<= 2.0 ms` RIR、单说话人池防自混拒斥、同说话人静默脸锁定与静音段零真值 |
| `tests/test_silence_aware_loss_and_metrics.py` | `6` | 100% 全静音 Batch 零 `NaN`、`bfloat16` 零点梯度有限、`160 ms` 爆破音保持、四态尾窗 `FER` 及**全零输出 `-30 dB` `SI-SDR` 守卫** |
| `tests/test_cold_storage_integration_a800.py` | `3` | `dev_a800_2gpus` 冷库 `.tar` `os.pread` 零漂移解码、262 万行 CSV `<0.3s` 加载、真实 GPU 端到端提纯与 `.neg.npz` 隔离 |

## 6. 全量 YAML 配置参数逐项字典（与 `configs/*.yaml` 100% 对齐）

以下完整列出 `configs/default.yaml` 与 `configs/dev_a800_2gpus.yaml` 中的每一个真实配置键：

### 6.1 `pipeline`、`hardware`、`paths` 与 `models`

| 参数路径 | `default.yaml` 默认值（`dev_a800_2gpus.yaml` 覆盖项已标注） | 精确物理含义与硬性约束 |
| :--- | :--- | :--- |
| `pipeline.version` | `"2.1.0"` | 管线协议版本号，写入 `.done.json`，版本不一致自动触发续跑重算 |
| `pipeline.video_fps` | `25` | 全局统一视频帧率（`40.0 ms/帧`） |
| `pipeline.audio_sample_rate` | `16000` | 全局统一单声道音频采样率（Hz） |
| `pipeline.samples_per_video_frame` | `640` | 每视频帧精确采样点数，强制校验 `16000 == 25 * 640` |
| `pipeline.normalize_audio` | `false` | **必须为 `false`**（设为 `true` 启动即报错），严禁局部独立幅度归一化 |
| `hardware.num_gpus` | `2`（`dev_a800_2gpus.yaml`） | 服务器可用 GPU 数量 |
| `hardware.io_prefetch_workers` | `8`（`dev_a800_2gpus.yaml`） | I/O 并发预取线程数 |
| `hardware.ort_gpu_mem_limit_gb` | `6.0`（`dev_a800_2gpus.yaml`） | 单个 ONNXRuntime CUDA Session 显存池上限（GiB） |
| `paths.tos_conformed_root` | `"/aispeech-cfs/.../avspeech_scaled_v1/conformed"` | 只读冷库 161 卷 `.tar` 与 `.members.jsonl.gz` 根目录 |
| `paths.avspeech_annotations_dir` | `"/root/group-shared/voiceprint/data/multimodal/avspeech/annotations"` | 官方 `avspeech_{train,test}.csv` 目录 |
| `paths.companion_multimodal_root` | `"/aispeech-cfs/voiceprint/data/multimodal"` | 多模态辅助冷库根目录 |
| `paths.shm_staging_dir` | `"/root/group-shared/voiceprint/work/avtse_engine_staging"` | 项目持久流式解码暂存区（严禁指向系统临时目录或内存盘） |
| `paths.min_shm_free_mb` | `4096` | 启动前暂存区所在磁盘最低可用空间门槛（MiB） |
| `paths.output_root` | `"./outputs/avtse_curated_v2"`（服务器覆盖至 `/root/group-shared/.../avtse_curated_v2`） | 提纯台账与资产输出根目录 |
| `models.nemotron3_diar_onnx` | `".../nemotron-3-diarization-onnx/onnx/model.onnx"` | `Nemotron-3` 10ms 8 说话人分离/重叠检测 ONNX 模型 |
| `models.redimnet2_plus_onnx` | `".../redimnet2-plus-onnx/speaker/redimnet2_plus_fp32.onnx"` | `ReDimNet2-Plus` 192 维声纹编码器 ONNX 模型 |
| `models.brouhaha_onnx` | `".../tier_a_2026/brouhaha.onnx"` | `Brouhaha` 语音段物理 `SNR` 与清晰度 $C_{50}$ 估计 ONNX 模型 |
| `models.silero_vad_onnx` | `".../tier_a_2026/silero_vad_v6.3.onnx"` | 可选备用 `Silero VAD v6.3` ONNX 模型 |
| `models.dnsmos_primary_onnx` / `dnsmos_p808_onnx` | `".../DNSMOS/sig_bak_ovr.onnx"` / `".../model_v8.onnx"` | ITU-T P.835 与 P.808 音质打分 ONNX 模型（仅作元数据记录，不作拒收门槛） |
| `models.insightface_root` / `talknet_asd_ckpt` | `".../avtse_engine/insightface"` / `".../pretrain_AVA.model"` | `InsightFace buffalo_l` 根目录与可选 ASD 参考权重路径 |

### 6.2 `visual` 与 `arbitration_fsm`

| 参数路径 | 默认值 | 精确物理含义与调参影响 |
| :--- | :--- | :--- |
| `visual.crop_size` / `mouth_roi_size` | `112` / `88` | 落盘对齐全脸 RGB 尺寸（`112×112`）与内部辅助唇部灰度 ROI 尺寸（`88×88`） |
| `visual.savgol_window_frames` / `savgol_polyorder` | `9` / `2` | 无切镜可见段内零相位 Savitzky-Golay 上脸刚性平滑窗长（`360 ms`）与多项式阶数 |
| `visual.anchor_max_norm_dist` | `0.28` | 首段候选人脸中心距官方 `(face_x, face_y)` 最大允许归一化欧氏距离 |
| `visual.viterbi_switch_penalty` | `0.35` | Viterbi 跨身份跳变惩罚 $\lambda_{\text{sw}}$ |
| `visual.duplicate_box_cos_thresh` | `0.92` | 同帧重叠检测框身份余弦去重阈值 |
| `visual.min_valid_face_ratio` | `0.85` | 目标人脸有效在场率参考下限 |
| `arbitration_fsm.platinum_min_dur_s` | `1.2` | Pass-1 白金声纹自举要求的最短累计高置信时长（秒） |
| `arbitration_fsm.platinum_{asd_min, other_asd_max, vad_min, ovl_max, sync_min}` | `0.65, 0.20, 0.65, 0.18, 0.52` | Pass-1 白金声纹自举帧五维筛选门限 |
| `arbitration_fsm.state_a_clean.{vad_min, ovl_max, asd_min, sync_min, sv_min}` | `0.55, 0.28, 0.48, 0.44, 0.46` | Pass-2 判定 `STATE_A_CLEAN` 单人纯净发声帧的五维门限 |
| `arbitration_fsm.state_a_overlap.{ovl_min, asd_min, sync_min, sv_min}` | `0.28, 0.68, 0.48, 0.48` | 判定 `STATE_A_OVERLAP` 目标发声伴随旁人重叠的门限 |
| `arbitration_fsm.state_b_static.{vad_max, asd_max}` | `0.25, 0.25` | 判定 `STATE_B_STATIC` 环境安静且目标静默的上限 |
| `arbitration_fsm.state_b_hard.{vad_min, ovl_single_max, sv_veto_max, sync_veto_max, sv_ambig_max, mar_diff_motion_min}` | `0.45, 0.25, 0.34, 0.32, 0.44, 0.015` | 声纹一票否决（`<0.34`）与同步否决参数，按唇动能量 `>=0.015` 拆分为 `STATE_B_HARD_MOTION` 硬负例与 `STILL` |
| `arbitration_fsm.state_c_occluded.{vad_min, ovl_max, sv_min}` | `0.55, 0.25, 0.58` | 目标锁定后短暂转身/挡嘴但声纹确认持续独白（`STATE_C_OCCLUDED`）门限 |
| `arbitration_fsm.{guard_collar_frames, min_state_a_frames, fill_state_a_gap_frames, min_state_b_frames}` | `3, 5, 3, 10` | `±120 ms` 发音保护领、`200 ms` 最短发声段、`<=120 ms` 爆破音闭塞桥接与 `400 ms` 最短负例段 |

### 6.3 `quality_gates`、`dynamic_mixing` 与 `loss`

| 参数路径 | 默认值 | 精确物理含义与调参影响 |
| :--- | :--- | :--- |
| `quality_gates.hpf_cutoff_hz` | `20.0` | 4 阶零相位高通截止频率（Hz），滤除次声波与直流偏置 |
| `quality_gates.stage1_signal.{min_active_speech_sec, min_active_rms_dbfs, max_clipping_ratio, min_eff_bandwidth_hz}` | `1.20, -48.0, 0.0020, 6400.0` | 第 1 级物理信号门控：最短有效语音时长、最低音量、最大削顶率与最低有效频宽 |
| `quality_gates.stage2_visual.{min_face_presence_ratio, anchor_max_norm_dist}` | `0.85, 0.28` | 第 2 级视觉门控：扣除遮挡独白后的最低人脸在场率与最大锚点偏差 |
| `quality_gates.stage3_av_sync.{min_av_sync_mean, min_asd_target_mean}` | `0.42, 0.42` | 第 3 级音唇同步门控：最低平均同步度与目标 ASD 得分 |
| `quality_gates.stage4_purity.{max_overlap_ratio, max_boundary_overlap, max_competitor_asd_mean, min_sliding_sv_cos, max_bgm_enr_db, min_hard_snr_db}` | `0.05, 0.38, 0.35, 0.42, -14.0, 5.0` | 第 4 级单人纯净度门控：重叠率、起止边界重叠、竞争脸 ASD、滑窗声纹下界、SWIPE 伴奏上限与极端低信噪比下限 |
| `quality_gates.tier_gold.{min_eff_bandwidth_hz, max_clipping_ratio, max_bgm_enr_db, max_overlap_ratio, min_sliding_sv_cos, min_face_presence_ratio, min_av_sync_mean, min_brouhaha_snr_db}` | `7000.0, 0.0005, -18.0, 0.0, 0.52, 0.95, 0.55, 16.0` | 准入样本晋升 `TIER_GOLD` 的 8 项无损高标条件（未达高标但无真缺陷者归入 `TIER_SILVER`） |
| `dynamic_mixing.{episode_min_s, episode_max_s, crossfade_ms}` | `15.0, 45.0, 20.0` | 在线合成单条长序列时长采样范围（秒）与话轮拼接半汉宁淡入淡出时长（ms） |
| `dynamic_mixing.target_ratio_{ss, sq, qs, qq}` | `0.42, 0.23, 0.23, 0.12` | 四象限时间轴目标配比（`65%` 有声 + `35%` 目标静默反例） |
| `dynamic_mixing.{interferer_count_probs, sir_db_range, snr_db_range}` | `[0.75, 0.20, 0.05], [-10.0, 15.0], [-5.0, 20.0]` | `1/2/3` 名异说话人干扰概率、信干比（dB）与信噪比（dB）均匀采样区间 |
| `dynamic_mixing.{qs_hard_lip_motion_prob, av_jitter_prob, av_jitter_max_frames}` | `0.30, 0.50, 3` | `QS` 非发声唇动硬负例概率（`30%`）与 `±3` 帧（`±120 ms`）全局音画微失步概率 |
| `dynamic_mixing.{post_lock_occlusion_prob, visual_occlusion_prob, full_visual_dropout_prob}` | `0.65, 0.35, 0.10` | **锁定后三路径分层遮挡触发概率（`65%`）**及常规遮挡/黑屏参数 |
| `dynamic_mixing.rir.{enabled, rt60_range_s, early_reflection_ms, natural_reverb_c50_guard_db}` | `true, [0.15, 0.70], 50.0, 15.0` | 3D 同室 RIR 开关、$RT_{60}$ 范围、早期反射真值窗（`50 ms`）与**防双重混响 $C_{50}$ 守卫门限（`15.0 dB`）** |
| `loss.{stft_weight, stft_compress_exp, silent_weight, silent_soft_floor, pvad_bce_weight, eps}` | `0.5, 0.3, 0.05, 0.00031622776, 0.20, 1.0e-8` | `SilenceAwareAVTSELoss` 复数谱权重、幂指数、静音权重、`-35 dB` 软地板与 `pVAD` BCE 权重 |

## 7. 环境部署、模型权重绑定与 5 大 CLI 命令及审计脚本参考手册

### 7.1 环境激活与模型权重核验

所有临时目录、流式暂存区与测试目录严格绑定在代码仓或 `/root/group-shared/` 项目持久目录内：

```bash
cd /root/code/github_repos/avtse-data-engine
source /root/miniforge3/bin/activate avtse-data-engine
mkdir -p /root/code/github_repos/avtse-data-engine/.tmp /root/group-shared/voiceprint/work/avtse_engine_staging
export TMPDIR=/root/code/github_repos/avtse-data-engine/.tmp

pip install -e . --no-deps --no-build-isolation
avtse-download-models --config configs/dev_a800_2gpus.yaml
```

### 7.2 5 大标准化 CLI 命令与审计脚本全参数参考

1. **`avtse-download-models`**：核验 6 项 ONNX 模型文件完整性，加 `--fetch-insightface` 可自动拉取并初始化 `InsightFace buffalo_l` 三子网。
2. **`avtse-inspect-corpora [--config YAML] [--out-json PATH]`**：免解包扫描多模态冷库各语料（`CANDOR`、`RoomReader`、`UniTalk-ASD`、`Real-World-AVSE`、`AudioSet-Strong`）归档数、字节容量与角色定义。
3. **`avtse-curate-corpus`（同构试跑入口 `avtse-pilot-audit`）**：
   - 支持参数：`--config`、`--corpus-type {avspeech_conformed,directory_tree,longform_dialog,jsonl_manifest}`、`--corpus-name`、`--source-path`、`--volume-label`、`--max-clips`、`--device-id`、`--out-dir`（必填）、`--save-assets`、`--resume`。

```bash
# 双卡并行提纯 AVSpeech 严格说话人隔离的训练卷与测试卷（支持 --resume 幂等断点续跑）
export TMPDIR=/root/code/github_repos/avtse-data-engine/.tmp
OUT_DIR=/root/group-shared/voiceprint/data/multimodal/multimodal/audio-visual/derived/avtse_curated_v2

avtse-curate-corpus --config configs/dev_a800_2gpus.yaml --corpus-type avspeech_conformed \
  --corpus-name avspeech --volume-label train-00-01 --device-id 0 --save-assets --resume \
  --out-dir ${OUT_DIR}/avspeech_train &

avtse-curate-corpus --config configs/dev_a800_2gpus.yaml --corpus-type avspeech_conformed \
  --corpus-name avspeech --volume-label test-00-07 --device-id 1 --save-assets --resume \
  --out-dir ${OUT_DIR}/avspeech_test &
wait
```

4. **`avtse-verify-e2e [--assets-dir DIR] [--episode-sec 16.0] [--batch-size 2]`**：端到端加载真实提纯资产组装四态序列，验证双流切片、`SilenceAwareAVTSELoss` 前反向梯度有限性、施密特迟滞门与四态评测输出。
5. **`python scripts/run_v2_retention_and_good_bad_audit.py`**：在冷库真实样本上运行受控好坏探针与 300 条分片留存审计，持久写入 `/root/group-shared/voiceprint/exp/avtse_data_engine/audits/v2_retention_audit_report.json` 与仓库 `outputs/audits/`。

## 8. 输出资产物理隔离协议、`.done.json` 溯源契约与 48 列 Parquet 全字典

### 8.1 正负资产物理文件隔离协议（根绝脏音频混入训练池）

- **金/银池纯净正样本（`TIER_GOLD` / `TIER_SILVER`）**：严格裁剪至无切镜纯净段 `[clean_f0 : clean_f1]`，成对落盘 `<safe_name>.target.wav`（`16 kHz` `PCM_16`）与 `<safe_name>.npz`（包含 **14 个精确键值**：`is_clean_target=True`、`group_id`、`face_rgb (T_c,112,112,3)`、`silent_face_rgb (T_b,112,112,3)`、`frame_states`、`full_frame_states`、`target_present`、`mar_curve`、`occlusion_type_25hz`、`occlusion_severity_25hz`、`brouhaha_c50_db`、`brouhaha_snr_db`、`clean_tier`、`voiceprint (192,)`）。
- **被拒收但含有效 `State-B` 静默/动嘴反例切片（`REJECTED` 且 `neg_b_frames >= 10`）**：单独落盘为 **`<safe_name>.neg.npz`**（包含 **5 个键值**：`is_clean_target=False`、`group_id`、`silent_face_rgb`、`frame_states`、`voiceprint`），**绝不生成 `.target.wav`**。

### 8.2 `<shard_label>.done.json` 版本与 Git 提交溯源契约

每个分片原子重命名生成 `<shard_label>.curated.parquet` 后，同步写入 `<shard_label>.done.json`，包含 `pipeline_version`（`"2.1.0"`）、`engine_commit_hash`（40 位 Git SHA-1）、`engine_git_dirty`（生产分片要求 `false`）、`attempted_clips`、`processed_ok`、`tier_counts`、`usable_negative_span_clips`、`hard_lip_motion_negative_clips` 与 `parquet_sha256`。

### 8.3 `<shard_label>.curated.parquet` 全部 48 列字段逐项字典（与 `curator_worker.py` 严格一致）

| 列序号 | 列名 | 类型 | 物理含义与用途 |
| ---: | :--- | :--- | :--- |
| 1–7 | `corpus`, `clip_key`, `group_id`, `start_sec`, `end_sec`, `duration_s`, `num_frames_25hz` | `str / float / int` | 语料标识、样本唯一键、说话人聚类组 ID、源时间戳、原始总秒数与 `25 Hz` 总帧数 |
| 8–12 | `clean_span_start_frame`, `clean_span_end_frame`, `clean_span_sec`, `active_speech_sec`, `occluded_speech_sec` | `int / float` | 提取出的最佳无切镜区间起止帧、区间跨度秒数、目标净发声秒数及锁定后遮挡发声秒数 |
| 13–17 | `num_merged_phrases`, `num_clip_cuts`, `global_av_lag_frames`, `failed_stage`, `occlusion_events_json` | `int / str` | 桥接呼吸停顿合并短语数、硬切次数、全局音画延迟帧数、首败门控阶段及结构化遮挡事件 JSON |
| 18–23 | `anchor_found`, `anchor_norm_dist`, `face_detector_backend`, `valid_face_ratio`, `max_competitor_faces`, `platinum_enrolled` | `bool / float / int / str` | 外部锚点提供标志、首段匹配距离、检测后端、全片人脸有效占比、同框最大竞争脸数与白金声纹注册标志 |
| 24–26 | `clean_tier`, `used_phase_mask_purifier`, `reject_reasons_json` | `str / bool` | 准入等级（`TIER_GOLD`/`TIER_SILVER`/`REJECTED`）、净化器标志（`v2.1.0` 恒为 `False`）与拒收标签列表 |
| 27–32 | `has_usable_negative_span`, `has_hard_lip_motion_negative`, `state_a_clean_sec`, `state_b_negative_sec`, `state_ratios_json`, `spans_json` | `bool / float / str` | 可用 `State-B` 负例标志、非发声唇动硬负例标志、正负累计秒数、8 态占比 JSON 与连续状态区间 JSON |
| 33–40 | `eff_bandwidth_hz`, `clipping_ratio`, `bgm_enr_db`, `overlap_ratio`, `min_sliding_sv_cos`, `purified_raw_sv_cos`, `brouhaha_snr_db`, `brouhaha_c50_db` | `float / null` | 有效频宽、削顶率、SWIPE 伴奏能量比、段内重叠率、滑窗最低声纹余弦、保真余弦、物理 `SNR` 与清晰度 $C_{50}$（供在线防双混响门读取） |
| 41–44 | `dnsmos_sig`, `dnsmos_bak`, `dnsmos_ovrl`, `dnsmos_p808` | `float` | ITU-T P.835 三维音质与 P.808 评分（仅作声学分布统计，绝不作拒收门槛） |
| 45–48 | `mp4_sha256`, `wav_sha256`, `asset_pack`, `elapsed_ms` | `str / float` | 源音视频双 SHA-256 校验和、关联资产文件名（`.npz` 或 `.neg.npz`）与单条 GPU 提纯耗时（ms） |

## 9. 与下游训练框架（`avtse-trainer`）的双流桥接、混响守卫与遮挡元数据对接指南

```python
import torch
from torch.utils.data import DataLoader
from avtse_curator.dataset import LongFormAVTSEDataset, collate_avtse_batch
from avtse_curator.losses import SilenceAwareAVTSELoss
from avtse_curator.visual import DualStreamFaceLipFusionBridge

# clean_items 须携带从 .npz 读取的 brouhaha_c50_db 与 real_occlusion_{type,severity}_25hz
dataset = LongFormAVTSEDataset(
    clean_pool=clean_items,                  # 至少包含 >= 2 个独立 speaker_group_id
    silent_face_by_speaker=silent_by_spk,    # 严格按 speaker_group_id 索引同说话人静默脸
    epoch_length=1000,
)
loader = DataLoader(dataset, batch_size=4, num_workers=4, collate_fn=collate_avtse_batch)

bridge = DualStreamFaceLipFusionBridge(
    lip_backbone=avhubert_backbone,
    lip_dim=1024,
    face_dim=256,
    fused_dim=384,
    freeze_lip_backbone=True,
    causal=False,                            # 流式因果模型设为 causal=True 即可严格零未来帧泄漏
).cuda()
criterion = SilenceAwareAVTSELoss().cuda()

for batch in loader:
    mix_wav = batch["mixture_audio"].cuda()              # (B, T_s)
    tar_wav = batch["target_audio"].cuda()               # (B, T_s), QS/QQ 区间严格恒为 0.0
    tar_vid = batch["target_video"].cuda()               # (B, T_f, 3, 112, 112)
    occ_sev = batch["occlusion_severity_25hz"].cuda()    # (B, T_f) 锁定后帧级遮挡严重度 [0, 1]
    tar_pvad = batch["target_pvad"].cuda()               # (B, T_f)
    valid_f = batch["valid_frames_25hz"].cuda()

    vis_out = bridge(tar_vid, valid_frames_25hz=valid_f)
    est_wav, pvad_logits = separator_net(mix_wav, vis_out["visual_embedding_25hz"])
    losses = criterion(est_wav, tar_wav, mix_wav, tar_pvad, pred_pvad_logits_25hz=pvad_logits, valid_frames_25hz=valid_f)
    losses["loss"].backward()
```

## 10. 双卡 A800 服务器（`dev_a800_2gpus`）性能基准、实测留存率演进总表与 58 项测试回归指南

### 10.1 冷存储真实 `AVSpeech` 历次实测留存率演进总表（100% 服务器 `.done.json` 实测核验）

| 演进批次与版本 | 引擎 Commit Hash | 评测冷库分片范围 | 尝试样本数 | `TIER_GOLD` | `TIER_SILVER` | 准入总数 | **真实实测留存率** | 可用 `State-B` 负例切片 | 关键诊断说明 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`v1.0.0` 初版（未修复）** | `b54faf5` (pre-fix) | `train-00-01_n200`, `train-02-03_n200`, `test-00-07_n200` | `600` | `0` | `0` | `0` | **`0.00%`** | `172` | 混响伪重叠、`P15` 坍缩、长元音误判 BGM 与 `C50/BAK` 级联过拒 |
| **`v1.0.0-patched` 中间态** | 未记录该字段 | `train_v2_{00..08}` (`750`) + `test_v2_{00,08}` (`250`) | `1,000` | `21` (`2.10%`) | `184` (`18.40%`) | `205` | **`20.50%`** | `171` | `train 153/750 = 20.40%` (`15G+138S`)，`test 52/250 = 20.80%` (`6G+46S`) |
| **`v2.0.0` 五项根因修复 300 条全量审计** | `b54faf5` + 5 fixes | `avspeech_train-00-01_n200` (`200`) + `avspeech_test-00-07_n100` (`100`) | `300` | `62` (`20.67%`) | `17` (`5.67%`) | `79` | **`26.33%`** | `196` | `train 46/200 = 23.00%` (`35G+11S`)，`test 33/100 = 33.00%` (`27G+6S`)；**`74/79` 准入样本 `DNSMOS BAK < 3.80`** |
| **`v2.1.0` 洁净提交小样本冒烟复核** | `45ce1e48b6367ea8a8046cec3e566c85df6328c9` (`dirty=false`) | `avspeech_train-00-01_n20_v2p1` (`20`) + `avspeech_test-00-07_n10_v2p1` (`10`) | `30` | `10` (`33.33%`) | `2` (`6.67%`) | `12` | **`40.00%`** | `21` | `train 8/20 = 40.00%`，`test 4/10 = 40.00%`（**注：仅基于 30 条小样本冒烟验证，统计意义有限，大样本基准以 300 条 `26.33%` 为准**） |

### 10.2 全量 `58` 项回归测试标准执行命令

```bash
cd /root/code/github_repos/avtse-data-engine
mkdir -p /root/code/github_repos/avtse-data-engine/.tmp
export TMPDIR=/root/code/github_repos/avtse-data-engine/.tmp
ruff check src tests scripts
pytest --basetemp=/root/code/github_repos/avtse-data-engine/.pytest_tmp -v
```

## 11. 已知物理与工程边界限制及 16 个 `v2.1.0` 深度技术问答（FAQ）

### 11.1 已知边界限制
1. **无首帧锚点且双人音色极近似同框同时开口场景**：若无外部 `(face_x, face_y)` 且整段无 `>= 1.2s` 单人高同步独白帧，Pass-1 白金声纹保守返回 `platinum_enrolled=False`，宁可拒收绝不放行串人脏样本。
2. **`25 fps` 视觉帧率对亚帧瞬态的物理上限**：`40 ms` 视觉采样无法独立分辨 `< 15 ms` 清塞音爆破脉冲，需由下游分离器配合 `10 ms` STFT 帧移联合建模。
3. **冷启动全遮挡不予盲锁**：目标锁定后遮挡抗性严格建立在“前段存在可见发声锁定期 `t < t_lock`”前提下；若目标说话人从第 0 帧起全程背对镜头从未露脸，离线提纯会按 `low_face_presence` 正常拒收。
4. **合成 RIR 几何近似**：`Pyroomacoustics` 鞋盒镜像源主要覆盖室内规则墙面反射，而 `v2.1.0` 原生保留的野生真实房间混响样本正好弥补了复杂真实建筑声场的分布多样性。

### 11.2 16 个 `v2.1.0` 深度技术问答（FAQ）

**Q1：为什么 `v2.1.0` 彻底取消了 `Brouhaha C50` 与 `DNSMOS BAK/OVRL` 的拒收门槛，还停用了 `TIER_SILVER` 维纳谱掩码净化器？**
答：实测 `300` 条冷库样本与受控 `RT60 = 0.60 s` 房间混响探针证明，只要真实单人语音带有自然房间反射，`DNSMOS BAK` 就会从 `4.186` 暴跌至 `1.356`（`300` 条批次中 `74/79 = 93.67%` 的纯净单人样本 `BAK < 3.80`）。真实远场/会议评测中的目标语音天然带房间反射；强卡 `C50/DNSMOS` 会误杀九成以上真实声学样本，而用维纳掩码改波形则会剥离自然混响尾音并引入音乐噪声。因此 `v2.1.0` 对准入样本 100% 保留 `20 Hz` 高通后的原始波形（`used_phase_mask_purifier=False`），只拦切镜、静音/窄带/削顶、音画错位/配音、多人串音/强 BGM 四类真缺陷。

**Q2：既然离线保留了带自然混响的原片，在线动态混音时再加合成 RIR 不会造成“双重混响”吗？**
答：不会。`.npz` 中完整记录了原片的 `brouhaha_c50_db`；`LongFormAVTSEDataset` 内置了 **`natural_reverb_c50_guard_db = 15.0 dB` 防双重混响门**——一旦检测到目标话轮中位 `C50 < 15.0 dB`，自动跳过目标轨迹的合成 RIR 卷积（`target_used_synthetic_rir = False`），仅对 `C50 >= 15.0 dB` 的干声样本施加合成 3D 同室 RIR。

**Q3：为什么在 `full_occlusion`（手掌/麦克风/水杯全遮嘴）合成中，必须强制执行 `alpha[:int(0.50*H)] = 0.0` 保护上半脸眼部区域？**
答：真实手持麦克风或手掌挡嘴时，说话人上半脸双眼与额头（`[0 : 50%H]`）依然清晰可见，整帧亮度并非全黑。如果把整张脸涂黑或让高斯模糊边缘渗入眼部，一是不符合真实物理几何，二是模型容易偷懒用全帧均值亮度检测遮挡。严格钳位 `alpha[:int(0.50*H)] = 0.0` 迫使下游 `lip_rel_head` 真正学习上下半脸纹理可见度对比。

**Q4：磁盘只存 `112×112` 全脸 RGB，下游使用预训练 `AV-HuBERT`（要求 `88×88` 灰度嘴唇）会不会分辨率坍缩？**
答：不会。`112×112` 全脸已按 `CANONICAL_112_KPS5` 严格对齐，嘴心固定在 `(56.14, 87.28)`。`face_lip_bridge.py` 在 GPU 上直接原位切片 `y=[57:112], x=[28:84]` 双线性重采样至 `88×88` 灰度并按 `(x-0.421)/0.165` 标准化，与官方 `dlib` 唇部裁剪尺度完全一致，同时并行保留全脸运动与遮挡上下文。

**Q5：为什么 `Nemotron-3` 从 `10 ms` 池化到 `25 Hz`（`40 ms`）时要先按说话人槽位取均值，再取第 2 大槽位做中值滤波？**
答：单人语音在带混响房间内的晚期反射偶发会在单个 `10 ms` 步上向第 2 个说话人槽位产生瞬时散射毛刺。旧版“先取第 2 大再对 4 步取 `max`”会把 `10 ms` 毛刺放大 4 倍造成伪重叠误拒；改为“先按槽位做 `4×10ms` 均值再取第 2 大 + 3 点中值滤波”后，孤立混响毛刺衰减 4 倍，而真实 `>= 120 ms` 双人串音丝毫不减。

**Q6：为什么长元音发声在旧版会被误判为背景音乐（BGM），`v2.1.0` 如何根治？**
答：人声长元音的基频与整数倍泛音在时频图上同样呈现持续水平脊。`v2.1.0` 在 `dsp.py` 中实现了 SWIPE 基频追踪与人声谐波梳状抵消，先挖除主说话人 $k f_0(t)$ 全套泛音脊，再测量残余多音和弦伴奏能量，长元音不再误报。

**Q7：一条野生切片如果前 2 秒是画外记者提问、后 5 秒是画面目标人回答且中间有一次 `0.5 s` 呼吸停顿，会被怎么处理？**
答：前 2 秒因声纹否决（`S_sv < 0.34`）被标为 `STATE_B_HARD` 收入负例池；后 5 秒内的安静呼吸停顿由 `extract_best_cutfree_clean_segment` 无损桥接合并为完整无切镜纯净段 `[clean_f0:clean_f1]` 单独评分并导出 `.target.wav`。

**Q8：被拒收（`REJECTED`）切片提取出的静默人脸会不会误混入正样本干声池？**
答：物理上不可能。被拒切片仅生成 `<safe_name>.neg.npz`（`is_clean_target=False`，不生成 `.target.wav`），正样本加载器严格要求配对 `.target.wav` 且 `is_clean_target == True`。

**Q9：合成 `QS / QQ` 目标静音段时，为什么严禁跨说话人随机拼脸或静态复制单帧？**
答：跨说话人拼脸会让模型学到“换脸=静音”的身份跳变捷径；静态复制单帧（$\Delta V_t \equiv 0$）会让 3D 卷积首层把零帧差当作静音开关。本引擎严格锁定同说话人 `State-B` 对称乒乓回放或最闭嘴单帧低频生理微动合成，确保身份不变且 $\Delta V_t \neq 0$。

**Q10：为什么 `compute_si_sdr_db` 必须对全零静音输出强制返回 `-30.0 dB`？**
答：当混合音频信干比为负（例如混合信号相对目标语音的 `SI-SDR` 为 `-2.35 dB`）时，如果模型坍缩为输出全零数组 `zeros`，旧式公式 `10 * log10((0 + eps) / (0 + eps))` 会算出 `0.0 dB`，从而得到 `0.0 - (-2.35) = +2.35 dB` 的荒谬正 `SI-SDRi`！强制全零/极微能量输出返回 `-30.0 dB` 后，全零输出将被严厉扣至 `-27.65 dB` `SI-SDRi`，彻底杜绝静音坍缩模型骗分。

**Q11：为什么全局配置死锁 `normalize_audio: false`？**
答：滑窗独立 RMS/峰值归一化会把 `QS / QQ` 静音窗内 `-65 dBFS` 的微弱残差强行放大 `60 dB` 成刺耳爆音，因此全链路严禁独立窗口归一化。

**Q12：100% 目标不说话的全静音 Mini-Batch 在 `bfloat16` 混合精度下会触发 `NaN` 梯度吗？**
答：不会。`SilenceAwareAVTSELoss` 在 `act_samples == 0` 时完全跳过有声除法与 STFT 分支，且压缩复数 STFT 显式退出 `autocast` 在 `FP32` 下将幅度钳位 `>= 1e-5` 计算。

**Q13：静音损失中的 `-35 dB` 软地板（`10^-3.5`）起什么作用？**
答：当静音残差功率已被压低至当前混合输入功率的 `-35 dB` 以下时平滑衰减梯度，防止过度静音惩罚压垮有声弱辅音，推理期再由施密特迟滞门物理归零。

**Q14：词内爆破音（如 `"paper / doctor"` 中间 `80 ms` 闭塞期）会被推理迟滞静音门切碎吗？**
答：不会。`InferenceSilenceGateAndMemoryAnchor` 设有 `min_hold_frames=4`（`160 ms`）保持计时器，短于保持期的闭塞凹陷保持平滑导通。

**Q15：在 `dev_a800_2gpus` 上运行提纯或测试时，工作暂存区与临时目录有什么强制红线？**
答：**严禁将任何工作产物、流式暂存区（`shm_staging_dir`）、审计报告、`TMPDIR` 或 `pytest --basetemp` 指向系统临时目录或内存盘**。所有路径必须位于仓库目录（如 `.tmp`、`.pytest_tmp`、`outputs/`）或 `/root/group-shared/` 项目持久盘下。

**Q16：`--resume` 断点续跑时，如何防止旧版本（如 `v1.0`）留下的脏分片被误跳过？**
答：`run_adapter_curation` 在续跑检查时同时核对 `<shard>.done.json` 中的 `pipeline_version == "2.1.0"` 与 `parquet_sha256` 实时文件哈希；任何旧版或半截损坏分片均会自动重算覆盖。

## 12. `docs/01` 至 `docs/06` 六篇深度专题技术白皮书导读索引

1. **[`docs/01_PIPELINE_MISMATCH_AUDIT.md`](docs/01_PIPELINE_MISMATCH_AUDIT.md)**：野生多模态语料底层污染、传统 AVSR 六大反向改造、声码器相位重写上限推导与 `v1.0` 消声室过拒误区深度审计
2. **[`docs/02_TRIMODAL_FSM_AND_CLEAN_GATES.md`](docs/02_TRIMODAL_FSM_AND_CLEAN_GATES.md)**：`25fps/16kHz` 零漂移 PTS 解码、镜头硬切分段防抖、混响免疫三模态 25Hz 状态机与 `v2.1.0` 四级真缺陷门控规范
3. **[`docs/03_DYNAMIC_MIXING_AND_LOSS_MATH.md`](docs/03_DYNAMIC_MIXING_AND_LOSS_MATH.md)**：`15s~60s` 四态动态声学重混、`C50 < 15 dB` 防双重混响 RIR、三路径护眼锁定后遮挡、`SilenceAwareAVTSELoss` 与 `-30 dB` 评测守卫数学规范
4. **[`docs/04_MULTI_CORPUS_AND_A800_OPS.md`](docs/04_MULTI_CORPUS_AND_A800_OPS.md)**：跨语料四适配器架构、正负物理隔离资产 Schema、48 列 Parquet 与 `.done.json` 溯源契约及双卡 A800 生产运维手册
5. **[`docs/05_DEEP_RESEARCH_AND_CODE_AUDIT.md`](docs/05_DEEP_RESEARCH_AND_CODE_AUDIT.md)**：2022–2026 长时 AV-TSE 数据侧文献调研综述与全代码库 21 项逐文件缺陷发现及修复全台账
6. **[`docs/06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md`](docs/06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md)**：`v2.1.0` 五大根因修复数学细节、7 组真实冷库样本受控探针、300 条分片逐级留存审计与 14 文件 58 项回归单测全清单
