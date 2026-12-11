# 2026-12 研究与文档审计报告（AV-TSE 数据引擎）

> 审计日期：2026-12-11  
> 审计范围：`docs/archive/literature_review_2022_2026.md`、`docs/05_DEEP_RESEARCH_AND_CODE_AUDIT.md`、`docs/reference/*`、`docs/cookbook/*`、`README.md`、`src/avtse_curator/omni/*`、`src/avtse_curator/cli.py`，以及 `outputs/audits/`、`outputs/demo_production_v2p3/` 中的归档证据。  
> 结论：**P0 2 项、P1 8 项、P2 11 项**。P0 是会直接误导技术选型或对外引用的错误；P1 是证据不足或文档与代码/资产不一致；P2 是标注、口径和可复现性问题。

---

## 一、审计方法与证据分级

逐条把文档里的 2026 论文/模型主张拆成三类核对：

1. **一手材料**：arXiv 正文、官方模型卡、官方博客、官方排行榜、IEEE/ECCV/NeurIPS 页面。
2. **厂商自报**：模型卡或技术报告里的 Table，未经过独立复现。
3. **二手材料**：媒体、博客、聚合站；只能作为线索，不能作为结论。

本报告用以下标记：

- **A**：一手材料可直接核对，数字/结论与文档一致。
- **B**：厂商自报，材料存在，但不应写成“独立验证”。
- **C**：只有二手来源，或缺少可核对的一手数字。
- **D**：与一手材料相反，或文档数字在一手材料中找不到。

---

## 二、P0：必须先修正的错误

### P0-1 `Fu et al.` 的结论被反向引用

- **位置**：`docs/archive/literature_review_2022_2026.md:11`
- **原文**：
  > `Fu et al. (Mar 2026)` 证明传统的 **50 ms 矩形硬截断早期反射同时损害听感与 ASR**；对于含自然混响的野生视频 AV-TSE，最物理自洽的范式是 **`preserve_full`**。
- **一手材料**：Szu-Wei Fu et al., *Rethinking Training Targets, Architectures and Data Quality for Universal Speech Enhancement*, arXiv:2603.02641v4。
- **论文实际结论**：
  - 传统去混响目标使用“包含早期反射（≤50 ms）的语音”作为训练目标；
  - 作者发现 **保留早期反射会同时降低感知质量和下游 ASR**；
  - 把早期反射窗从 50 ms 逐步降到 0 ms（时移消声目标）反而持续提升指标；
  - 论文讨论的是 **去混响/语音增强的训练目标**，不是 AV-TSE 的 `preserve_full`。
- **判定**：**D（方向相反）**。文档把“保留 50 ms 早期反射有害”写成了“50 ms 硬截断有害”，并进一步用它证明 `preserve_full`，与论文结论相反。
- **建议修正**：
  > `Fu et al. (2026)` 发现：以包含早期反射（≤50 ms）的语音作为去混响训练目标，会同时降低听感与 ASR；把早期反射窗从 50 ms 降到 0 ms（时移消声目标）反而提升指标。该结论支持“去混响任务应慎用早期反射目标”，不直接支持 AV-TSE 的 `preserve_full`；`preserve_full` 应作为本项目的工程选择单独论证。
- **影响**：这是整篇综述的第一条“学术共识”，会被用来否定 `dereverb_50ms` 消融和评测口径，属于技术路线级错误。

### P0-2 `AV-SpeakerBench 75.1%` 找不到一手来源

- **位置**：`docs/archive/literature_review_2022_2026.md:33`
- **原文**：
  > `Gemini 3.1 Pro / 3.8 Flash / Gemini 4 Hydrogen & Neon`（2026）：视觉推理与说话人归因天花板（`AV-SpeakerBench 75.1%`）。
- **一手材料**：
  - AV-SpeakerBench 官方项目页/排行榜：<https://plnguyen2908.github.io/AV-SpeakerBench-project-page>
  - 论文：*See, Hear, and Understand: Benchmarking Audiovisual Human Speech Understanding in Multimodal Large Language Models*, arXiv:2512.02231。
  - 官方榜单可核对分数：**Gemini 3 Pro (Thinking) 77.62**；**Gemini 2.5 Pro (Thinking) 73.04**；Gemini 2.5 Flash (Thinking) 67.84；人类 93.74。
  - 榜单中没有 `75.1`，也没有 Gemini 3.1 Pro / 3.8 Flash / Gemini 4 的 AV-SpeakerBench 条目。
- **判定**：**D（数字无来源）**。`75.1` 可能是别的 benchmark、别的采样设置或转述错误，但当前无法归因。
- **建议修正**：
  - 删除 `75.1`；
  - 若必须引用，写成“Gemini 3 Pro (Thinking) 77.62，Gemini 2.5 Pro (Thinking) 73.04（AV-SpeakerBench 官方榜单，2026-12 访问）”；
  - 若要写 Gemini 3.1/3.8/4，明确标注“官方榜单未收录/未找到可核对分数”，不要给合并分数。
- **影响**：这会直接改变“云端黄金测试集投票器”的模型排序；而且 `Qwen3.8-Omni-Flash` 的厂商表里 AVSpeaker 为 77.2，与 `75.1` 也不构成一致的排序关系。

---

## 三、P1：证据不足或文档与代码/资产不一致

### P1-1 REAL-TSE 指标集写错，`UTMOSv2` 不是该挑战赛指标

- **位置**：`docs/archive/literature_review_2022_2026.md:10`
- **原文**：
  > 评测必须切换至 `DNSMOS-P808` + `UTMOSv2` + `ASR WER` + 声纹相似度。
- **一手材料**：SLT 2026 REAL-TSE Challenge, arXiv:2607.15198v2。
- **论文实际指标**：
  - **TER**（Token Error Rate，ASR 可懂度）；
  - **SpkSim**（WeSpeaker ResNet-34 声纹相似度）；
  - **DNSMOS-P808**（官方感知质量指标）；
  - **Target-Speaker Activity F1**。
  - 论文没有使用 `UTMOSv2`；OVRL 只作为参考分。
  - `LCC +0.003` 是 **Track 1** 的 OVRL 相关性；Overall 是 **+0.165**，不是“整体近乎为零”。
- **判定**：**D（指标集错误）+ C（相关系数缺范围）**。
- **建议修正**：
  > REAL-TSE 官方指标为 TER、SpkSim、DNSMOS-P808、target-speaker activity F1；OVRL 仅参考。Track 1 的 OVRL 与人类 MOS 的 LCC 为 +0.003，Overall 为 +0.165，不能概括为“整体相关性为零”。

### P1-2 `10%–35% Full-Utterance TA` 不是文献共识，且与项目默认值不一致

- **位置**：`docs/archive/literature_review_2022_2026.md:13`
- **原文**：
  > 训练需显式覆盖 `10%–35%` 整段 0% 目标发声样本（`Full-Utterance TA`）。
- **一手材料**：
  - ActiveExtract（ICASSP 2024）确实评测 target-absent clips，但没有规定 10%–35% 的采样比例；
  - USEF-TP（Computer Speech & Language 2025）做联合 TSE + PVAD，也没有规定该比例；
  - 项目实际默认：`configs/default.yaml:137` 的 `full_ta_episode_prob: 0.10`（10% 全段 TA）；
  - `docs/getting-started/01_what_is_this.md:68` 的“~35%”是 **段内静默预算**，不是全段 TA 比例。
- **判定**：**C（把项目设计写成文献共识）+ 内部口径混用**。
- **建议修正**：
  > ActiveExtract/USEF-TP 证明了 target-absent 与 PVAD 的建模价值，但未规定 10%–35% 的全段 TA 比例。本项目采用 `full_ta_episode_prob=0.10` 的全段 TA，并在普通片段内保留约 35% 的段内静默/倾听区间；两者不是同一个指标。

### P1-3 `Audio-Visual Flamingo` 的 9B 与“时间戳推理链”张冠李戴

- **位置**：`docs/archive/literature_review_2022_2026.md:28`
- **原文**：
  > `NVIDIA Audio-Visual Flamingo (7B/9B)`（带时间戳推理链）。
- **一手材料**：
  - `nvidia/nemotron-labs-audio-visual-flamingo-hf` 模型卡：**7B**（Qwen2.5-7B-family backbone），最终 checkpoint 2026-06-29，NVIDIA OneWay **非商业**许可；
  - 时间戳链（Temporal Audio Chain-of-Thought）是 **Audio Flamingo Next**（音频模型）的能力，不是 AVF 的；
  - AVF 使用 CRTE（continuous relative time encoding）做时序融合，但没有“时间戳推理链”这一说法。
- **判定**：**D（9B 不存在；能力张冠李戴）**。
- **建议修正**：
  > `NVIDIA Audio-Visual Flamingo (7B)`：Qwen2.5-7B backbone，支持音视频联合理解；时间戳链属于 `Audio Flamingo Next`，不是 AVF。另注意 AVF 为非商业许可。

### P1-4 文档把“本地 WeMM-Video-9B”写成第一主力，但权重不在本机

- **位置**：
  - `docs/archive/literature_review_2022_2026.md:26`
  - `docs/cookbook/02_build_eval_benchmark.md:92`
  - `docs/cookbook/05_troubleshooting_faq.md:42,45`
  - `docs/reference/architecture_and_codebase.md:62,77`
  - `docs/reference/cli_and_api_reference.md:20`
  - `README.md:82`
- **原文**：多处写“本地 `WeMM-Video-9B`”“本地 vLLM WeMM”“本地 2×A800 WeMM”。
- **资产核对**：
  - 在 `/root/group-shared/voiceprint/models`、`/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights`、`/root/.cache/huggingface/hub` 中未找到 `WeMM-Video-9B` 权重目录；
  - 本机实际已有：`Qwen3-Omni-30B-A3B-Instruct`（`du -shL` 66G）、`Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`（62G）、`MiniCPM-o-4_5`（19G）、`audio-flamingo-next-hf`（16G）。
- **判定**：**D（资产声明与磁盘不一致）**。
- **建议修正**：
  - 要么先下载/验证 WeMM 权重，再写“本地第一主力”；
  - 要么把本地默认改为 `Qwen3-Omni-30B-A3B-Instruct` 或 `Nemotron-3-Nano-Omni`，WeMM 标为“可选/待下载”；
  - 所有 cookbook/README 的示例命令同步修改。

### P1-5 `avtse-omni-audit` 不能原生吃视频，也不支持 Gemini Decisions API

- **位置**：
  - `docs/reference/cli_and_api_reference.md:20`
  - `docs/archive/literature_review_2022_2026.md:32`
  - `src/avtse_curator/omni/client.py:31-33, 95-99`
  - `src/avtse_curator/cli.py:528, 553`
- **文档暗示**：本地/云端 Omni “原生吃视频+音频”；Gemini Decision 1 可单次 Prefill 判 1,000 题。
- **代码实际**：
  - `OmniModelEndpoint` 默认 `media_mode="frames_plus_audio"`、`sample_fps=2.0`、`max_frames=24`；
  - 发送的是 **2 fps 抽帧 JPEG + 16 kHz WAV**，不是原生视频；
  - `media_mode="video_url"` 需要 `mp4_path`，但 CLI 构造的 `items` 没有 `mp4_path`，因此该模式经 CLI 必然报错；
  - CLI 没有暴露 `--media-mode`、`--sample-fps`、`--max-frames`；
  - 客户端只实现 `/chat/completions`，没有 Gemini Decisions API 的 closed-set 评分端点。
- **判定**：**D（能力声明超出实现）**。
- **建议修正**：
  - 文档改写为“默认 2 fps 抽帧 + 全音频；原生视频需自行扩展”；
  - 若要支持原生视频，补 `--media-mode`、`--sample-fps`、`--max-frames`，并把 `mp4_path` 传入 `items`；
  - Gemini Decision 1 另写独立客户端，或明确“当前未接入”。

### P1-6 `1.88 s/clip` 与 `13.7×` 与逐条分布不一致

- **位置**：
  - `docs/archive/v1_to_v2p1_evolution_and_retention_audit.md:15`
  - `docs/reference/a800_production_ops.md:36`
- **原文**：v2.2.0 为 `1.88 s/clip`、`13.7×`。
- **归档证据**：`outputs/v2p2_audit_run/*.curated.parquet` 的 `elapsed_ms` 逐条字段
  - 60 条（train 40 + test 20）；
  - 合计 **1407.68 ms（中位）**、**2100.34 ms（均值）**；去掉每个 shard 首条 warmup 后均值 **1575.54 ms**；
  - 首条分别为 **17,929.61 ms / 16,709.49 ms**（模型加载），随后多在 0.75–2.8 s；
  - `outputs/audits/v2p2_retention_audit_report.json` 的聚合 136.22 s / 60 = 2.27 s/clip（含启动开销），顶层 131.01 s / 60 = 2.18 s/clip；
  - `1.88 s` 落在中位 1.41 s 与均值 2.10 s 之间，但不是中位/均值/warmup 后均值的任一标准统计量；
  - `outputs/v2p2_audit_run/*.done.json` 显示 `engine_commit_hash=4065a33...`、`engine_git_dirty=true`，不是洁净提交。
- **判定**：**C（数字与逐条分布不一致）**。
- **建议修正**：
  - 改成“中位 `1.41 s/clip`（`18.3×`）；均值 `2.10 s/clip`（`12.3×`）；warmup 后均值 `1.58 s/clip`（`16.4×`）”；
  - 若保留 `1.88`，必须说明它是哪一种 trimmed/加权统计量，并给出可复算脚本；
  - 同时标注 v2.2 审计是 dirty tree，需在洁净提交上重跑后对外引用。

### P1-7 `Qwen3-ForcedAligner` 是 80 ms，不是 32 ms

- **位置**：`docs/archive/literature_review_2022_2026.md:38`
- **原文**：
  > `Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B`（32ms 词对齐）
- **一手材料**：Qwen3-ASR Technical Report, arXiv:2601.21337；Qwen3-ForcedAligner-0.6B 使用 **80 ms** 帧时长离散化（5000 类 × 80 ms），不是 32 ms。
- **判定**：**D（数字错误）**。
- **建议修正**：改为“80 ms 词级时间戳分辨率”；若需要 32 ms 精度，需另接 MFA/其他对齐器。

### P1-8 `SAM-Audio`、`SyncNet`、`BiSeNet` 资产声明未全部落地

- **位置**：`docs/reference/a800_production_ops.md:27`
- **原文**：
  > `facebook/sam-audio-large`（13.8G）、`facebook/sam-audio-judge`（11.4G）……`stable_syncnet16.onnx`（1.5G）、`BiSeNet face-parsing`（`79999_iter.pth`）……本机已下载。
- **资产核对**：
  - `/root/group-shared/voiceprint/models/a800_2gpus/code/github_repos/sam-audio/` 只有代码仓与 `.checkpoints/imagebind_huge.pth`；
  - 未找到 `sam-audio-large` / `sam-audio-judge` 的 safetensors；
  - 在 `/root/group-shared/voiceprint` 7 层内未找到 `*syncnet*` 或 `*79999_iter*`；若在更深路径，需补绝对路径；
  - `pe-a-frame-large`、`AV-HuBERT` 代码仓、`Nemotron-3 Diarization` ONNX（含 380M external data）存在。
- **判定**：**D（资产声明与磁盘不一致）**。
- **建议修正**：若权重已迁移到别的路径，补绝对路径；否则改为“待下载/可选”，不要把 SAJ / SyncNet / BiSeNet 写成现成能力。

---

## 四、P2：标注、口径与可复现性问题

### P2-1 厂商自报数字没有标注

- `docs/archive/literature_review_2022_2026.md:26`：WeMM 的 `Daily-Omni 83.6`、`WorldSense 63.4`、`AV-SpeakerBench 71.1`、`SVHalluc 86.8` 均来自 WeMM 技术报告 Table，属厂商自报；文档未标“vendor-reported”。
- `docs/archive/literature_review_2022_2026.md:31`：Qwen3.8 的 `Daily-Omni 85.10` 与“中英文声学事件极强”属厂商自报。
- `docs/archive/literature_review_2022_2026.md:28`：Nemotron 的“3×–9× 吞吐”“5 小时会议”需要标来源；官方博客只给出“最高 9×”和 256K context。
- `docs/archive/literature_review_2022_2026.md:32`：Gemini Decision 1 的“10 秒视频 ~$0.00035”是按 `$0.10/1M input` 和假设 token 数估算，不是官方报价。
- `docs/archive/literature_review_2022_2026.md:37`：SAM 3.1 的“4 GB FP16”来自二手评测；Meta 官方只确认 16 objects/32 FPS/128 objects ~7×。
- `docs/archive/literature_review_2022_2026.md:38`：Nemotron-3 Diarization 的 `14.72% DER` 是 NVIDIA 博客 + VoiceArena **initial** 榜单，官方明确“results may change”；“世界第一”应加“initial/厂商自报”。

### P2-2 数据资产数量口径不一致

- `docs/reference/a800_production_ops.md:23`：`OpenSLR28 RIRS_NOISES` 写“325 条带 room_id 实测 RIR”；实际 `real_rirs_isotropic_noises` 下有 **417 个 wav**。可能 325 是 real RIR、其余是 isotropic noise，应写清子目录。
- `docs/reference/a800_production_ops.md:20`：`Chinese-Lips / Mandarin-AVSR (134G)` 与 `Chinese-LiPS` 单独 **23G** 不一致；134G 应是多个目录合计，需注明。
- `docs/reference/a800_production_ops.md:21`：`RoomReader (160G, 30 场)` 与实测 **149G、322 个 mp4** 不一致；322 很可能是 clip 数，30 是 session 数，需写清。

### P2-3 `114` 的口径与视频文案不一致

- `outputs/demo_production_v2p3/dedup_manifest.json`：`total_records=114`、`num_clusters=55`、`train_eval_cluster_overlap=0`，这 114 是 AVSpeech 的正样本。
- `outputs/demo_production_v2p3/demo/demo_summary.json` 另有 `candor_admitted=69`、`chinese_lips_admitted=11`。
- `scripts/build_weekly_report_video.py` 的 intro 写“114 真实提纯片段”，但同一行又写“CANDOR + Chinese-LiPS + AVSpeech”，容易被理解为总数 114。建议改成“114 AVSpeech + 69 CANDOR + 11 Chinese-LiPS”。

### P2-4 视频/基准产物的 build hash 早于当前 HEAD

- `outputs/demo_production_v2p3/demo/demo_summary.json`：`commit_hash=3598193...`、`engine_git_dirty=true`。
- `outputs/demo_production_v2p3/demo_benchmark/benchmark_card.json`：同一 commit，dirty。
- 当前 HEAD 为 `ac8d3f7`；`0e93343`（docs/config）和 `ac8d3f7`（portal builder）在 demo 构建之后。
- 不影响已生成媒体的同步/内容，但“当前版本可复现”不成立；建议重建或明确标注“artifact built at 3598193”。

### P2-5 “自然语言画像/写回”只有 JSON，没有 Parquet 写回

- `docs/concepts/02_how_curation_works.md:29` 写“联合音视频终审与自然语言画像”。
- `src/avtse_curator/omni/judge.py:189-192` 只把报告写到 `--out-json`；`scene_summary_zh` 是 JSON 字段，没有写回 curated Parquet。
- 若产品预期是“审核后更新数据集元数据”，当前未实现；建议文档改为“输出 JSON 审核报告”，或补 Parquet merge。

### P2-6 Treble 引用过度概括

- `docs/archive/literature_review_2022_2026.md:16-17` 把 `Treble IWAENC 2026` 与 `MB-RIRs` 并列，写成“实测 RIR 替代纯单频带鞋盒 ISM”。
- Treble 论文（arXiv:2608.20971）是“用高保真房间声学模拟训练 DeepFilterNet”，不是“实测 RIR 替代单频带”；多频带吸收系数主要是 MB-RIRs（WASPAA 2025）的贡献。
- 建议拆开：MB-RIRs 支持多频带；Treble 支持高保真混合模拟；实测 RIR 是第三条证据。

### P2-7 非商业许可未在选型矩阵中标注

- `docs/archive/literature_review_2022_2026.md:3` 说“不因协议排除”，但 `Audio-Visual Flamingo` 是 NVIDIA OneWay **非商业**许可。
- 作为研究选型可以保留，但生产部署矩阵应加“license”列，避免把非商业权重写进可商用流水线。

### P2-8 `docs/05` 的“300 条准入的 79 条”措辞歧义

- `docs/05_DEEP_RESEARCH_AND_CODE_AUDIT.md:16`：
  > `300` 条准入的 `79` 条纯净单人样本
- 实际是“300 条中准入 79 条”，不是“300 条都准入”。建议改为“300 条中准入 79 条”。

### P2-9 `docs/06` 的 58 项单测是历史快照

- `docs/06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md:3` 写“14 个测试文件共 58 个单元测试函数”。
- 当前 `pytest --collect-only` 为 **87** 项；该文档是 v2.1.0 历史审计，建议在标题/开头加“历史快照，当前为 87 项”，避免读者误以为仓库只有 58 项。

### P2-10 `client.py` 的“支持所有 Omni”声明过宽

- `src/avtse_curator/omni/client.py:4-9` 列出 `MiniCPM-o-4.5`、`video-SALMONN-2-Pro`、Gemini 4 等。
- 客户端只实现通用 OpenAI `image_url` + `input_audio` 负载；不同厂商对视频/音频字段、采样率、最大帧数的要求不同，未逐一验证。
- 建议改为“OpenAI-compatible endpoints; model-specific adapters may be required”，并给出已验证模型清单。

### P2-11 `20.8 ms` 早退与 `1,130×` 未在归档报告中找到

- `docs/reference/a800_production_ops.md:36` 写“纯静音废片早退 20.8 ms（1,130×）”。
- `outputs/audits/` 下没有对应的逐条早退日志；`v2p2` 报告只有聚合耗时。
- 建议补一份早退 microbenchmark 日志，或标注“单次实测，未归档”。

---

## 五、已核实正确的部分

以下主张有一手材料或本机证据支持，可以保留（但仍建议标注 A/B）：

| 主张 | 证据 | 判定 |
| :--- | :--- | :--- |
| WeMM-Video-9B 的 83.6/63.4/71.1/86.8 | arXiv:2611.26409 Table；HF 模型卡 20.98 GB | **B（厂商自报）** |
| WeMM 9B BF16 约 21 GB | HF safetensors `totalFileSize=20,977,491,031` | **A** |
| Gemini 4 Hydrogen/Neon/Carbon 存在 | Google 2026-11 官方月报；11-10/12/18 发布 | **A** |
| Gemini 3.1 Pro / 3.8 Flash 存在 | 2026-02-19 / 2026-09-02 发布 | **A** |
| Gemini Decision 1 单次 1,000 题、$0.10/1M input、输出免费 | Google 2026-11-11 发布；多家一手转述 | **A** |
| Qwen3.8-Omni-Flash 1M context、$0.15/$0.47、DailyOmni 85.1 | 官方发布/技术报告 arXiv:2609.25611 | **A/B** |
| Nemotron 3 Nano Omni 2026-04-28、30B-A3B、最高 9× | NVIDIA 官方博客/模型卡 | **B** |
| MiniCPM-o 4.5 9B、10 fps、2026-02 | arXiv:2604.27393 | **A** |
| video-SALMONN 2 Pro 4B/8B/32B、2026-09-03 | 官方 GitHub/HF | **A** |
| HumanOmni-Speaker 25 fps、6 tokens/frame、0.8% SL miss | arXiv:2603.21664；ECCV 2026 | **A** |
| C3ASD ECCV 2026、1.02M、抗遮挡/噪声 | arXiv:2607.03018；ECCV 页面 | **A** |
| ROAM-ASD 2026-09、96.5 AVA、98.8 WASD | arXiv:2609.26648 | **A** |
| MB-RIRs WASPAA 2025、+0.51 dB SDR、+8.9 MUSHRA | arXiv:2507.09750 | **A** |
| Treble IWAENC 2026 用高保真模拟提升 DeepFilterNet | arXiv:2608.20971 | **A** |
| RealSSA/Falcon 2026、500K 参数、20.2× 计算、11.1× 延迟 | arXiv:2610.32749；NeurIPS 2026 | **A** |
| TS-VAP 2026、25 Hz、2 s 预测 | arXiv:2609.30774 | **A** |
| MeMo IEEE TASLP 2026 | arXiv:2507.15294；IEEE TASLP 收录页 | **A** |
| C2AV-TSE IEEE JSTSP 2025 | 作者主页/期刊页 | **A** |
| SAM 3.1 32 FPS、16 objects、128 objects ~7× | Meta 官方发布 | **A** |
| Nemotron-3 Diarization 14.72% DER | NVIDIA 博客 + VoiceArena initial 榜单 | **B（initial）** |
| Qwen3-ForcedAligner 80 ms | arXiv:2601.21337 | **A（但文档写 32 ms，见 P1-7）** |

本机证据：

- `pytest --collect-only` 收集 **87** 项测试；2026-12-11 实跑 **87 项全部通过（exit 0）**。`scripts/build_weekly_report_video.py` 生成视频为 **43.222 s、1280×720、25 fps、H.264/AAC、4,042,375 B**。
- `outputs/demo_production_v2p3/demo/demo_summary.json`：4/4 条 MP4 的 `lag_ms=0.0`，`moov_first=true`。
- `outputs/demo_production_v2p3/demo_benchmark/benchmark_card.json`：13 条 episode、6 个 bucket、manifest SHA-256 存在。
- `outputs/demo_production_v2p3/dedup_manifest.json`：114 条 AVSpeech 正样本、55 个 cluster、train/eval 重合 0。
- 本机数据：CANDOR 166 个 zip（887G）、AVSpeech 161 个 tar、WHAM 28,000 个 wav、OpenSLR28 417 个 wav、RoomReader 322 个 mp4（149G）。
- `http://127.0.0.1:18898/` 与 weekly MP4 均返回 200。

---

## 六、建议修正顺序

1. **先修 P0-1 / P0-2**：这两条会改变技术路线和模型排序，必须最先改。
2. **再修 P1-1 / P1-2 / P1-7**：指标、TA 口径、对齐精度都是可被审稿人/合作方直接抓住的硬数字。
3. **再修 P1-4 / P1-5 / P1-8**：把“本地 WeMM”“原生视频”“SAM-Audio 现成”改成与磁盘/代码一致；要么补资产，要么改文案。
4. **最后修 P1-6 与 P2**：补逐条耗时、重跑洁净提交、统一 114/55 口径、标注 vendor-reported、补 license 列。
5. 修完后跑 `pytest`、`ruff`，并重建 weekly video，确保视频里的 `build` hash 与 HEAD 一致。

---

## 七、证据索引

### 外部一手材料

- REAL-TSE: <https://arxiv.org/abs/2607.15198>
- Fu et al.: <https://arxiv.org/abs/2603.02641>
- WeMM-Video: <https://arxiv.org/abs/2611.26409>；<https://huggingface.co/tencent/WeMM-Video-9B>
- AV-SpeakerBench: <https://plnguyen2908.github.io/AV-SpeakerBench-project-page>；<https://arxiv.org/abs/2512.02231>
- Qwen3.8-Omni: <https://arxiv.org/abs/2609.25611>
- HumanOmni-Speaker: <https://arxiv.org/abs/2603.21664>；<https://eccv.ecva.net/virtual/2026/poster/4632>
- C3ASD: <https://arxiv.org/abs/2607.03018>
- ROAM-ASD: <https://arxiv.org/abs/2609.26648>
- MB-RIRs: <https://arxiv.org/abs/2507.09750>
- Treble: <https://arxiv.org/abs/2608.20971>
- RealSSA/Falcon: <https://arxiv.org/abs/2610.32749>
- TS-VAP: <https://arxiv.org/abs/2609.30774>
- MeMo: <https://arxiv.org/abs/2507.15294>
- Qwen3-ForcedAligner: <https://arxiv.org/abs/2601.21337>
- Audio-Visual Flamingo: <https://huggingface.co/nvidia/nemotron-labs-audio-visual-flamingo-hf>
- Nemotron-3 Diarization: <https://huggingface.co/blog/nvidia/nemotron-diarization>
- MiniCPM-o 4.5: <https://arxiv.org/abs/2604.27393>
- video-SALMONN 2 Pro: <https://github.com/bytedance/video-SALMONN-2>
- ActiveExtract: <https://activeextract.github.io>
- USEF-TP: <https://arxiv.org/abs/2501.03612>
- Real-2mix: <https://arxiv.org/abs/2608.03964>

### 内部证据

- `outputs/audits/v2p2_retention_audit_report.json`
- `outputs/v2p2_audit_run/train/avspeech_train-00-01_n40.done.json`
- `outputs/v2p2_audit_run/test/avspeech_test-00-07_n20.done.json`
- `outputs/demo_production_v2p3/demo/demo_summary.json`
- `outputs/demo_production_v2p3/demo_benchmark/benchmark_card.json`
- `outputs/demo_production_v2p3/dedup_manifest.json`
- `configs/default.yaml:137`
- `docs/getting-started/01_what_is_this.md:68`
- `src/avtse_curator/cli.py:472-570`
- `src/avtse_curator/omni/client.py:24-120`
- `src/avtse_curator/omni/judge.py:189-192`

---

## 八、修复状态（2026-12-11 收敛记录）

| 审计项 | 状态 | 提交/证据 |
| :--- | :--- | :--- |
| P0-1 Fu et al. 方向 | **已修** | `3ffa8a2`；`docs/archive/literature_review_2022_2026.md` |
| P0-2 AV-SpeakerBench 75.1 | **已修** | `3ffa8a2`；改为官方 Gemini 3 Pro 77.62 / Gemini 2.5 Pro 73.04 |
| P1-1 REAL-TSE 指标 | **已修** | `3ffa8a2`；TER/SpkSim/P808/F1，删除 UTMOSv2 |
| P1-2 10%–35% TA | **已修** | `2dd458d`；改为 10% 全段 TA + 段内 ~35% 静默 |
| P1-3 AVF 9B/时间戳链 | **已修** | `2dd458d`；AVF 7B；时间戳链归 Audio Flamingo Next |
| P1-4 本地 WeMM | **已修文档 + 已下载 + server** | `c393439` + 权重 20.98GB；5 个 shard SHA OK；Transformers smoke 与 OpenAI-compatible server 均通过（20.98GB 显存）；vLLM 待部署 |
| P1-5 Omni 原生视频/Decisions | **已修代码 + 端到端** | `c393439`；新增 `--media-mode`/`--sample-fps`/`--max-frames`；frames+audio 与 video_url 均经本地 WeMM server 跑通 |
| P1-6 1.88s/13.7× | **已修数字** | `2dd458d`；逐条 `elapsed_ms` 中位 1.41s、均值 2.10s |
| P1-7 ForcedAligner 32ms | **已修** | `2dd458d`；改为 80ms |
| P1-8 SAM-Audio/SyncNet/BiSeNet | **已修文档 + 已下载 + ONNX + 双接入** | `c393439`；SAM large 14.86G / judge 6.14G；BiSeNet 接入 `visual.lip_occlusion_onnx`；StableSyncNet 接入 `visual.stable_syncnet_onnx`（默认关闭，256p 校准待做） |
| P2-1 厂商自报标注 | **已修** | `2dd458d`；WeMM/Qwen3.8/Nemotron/SAM 3.1/Nemotron-Diar 等加标签 |
| P2-2 数据数量口径 | **已修** | `2dd458d`；OpenSLR28/Chinese-LiPS/RoomReader 口径 |
| P2-3 114 口径 | **已修** | `052e90f`；周报改为 AVSpeech 114 + CANDOR 69 + Chinese-LiPS 11 |
| P2-4 build hash | **已修** | `052e90f`；周报/portal 重建为 `052e90f`，benchmark 仍为冻结的 `3598193` |
| P2-5 JSON 画像/写回 | **已澄清** | `c393439`；文档改为“输出 JSON 语义画像”，未声称 Parquet 写回 |
| P2-6 Treble 引用 | **已修** | `2dd458d`；MB-RIRs 与 Treble 贡献拆开 |
| P2-7 AVF 非商业许可 | **已修** | `2dd458d`；选型表标注非商业许可 |
| P2-8 docs/05 措辞 | **已修** | `2dd458d`；改为“300 条中准入 79 条” |
| P2-9 docs/06 历史测试数 | **已修** | `2dd458d`；标注 v2.1 历史快照，当前 87 项 |
| P2-10 client 支持范围 | **已修** | `c393439`；改为 OpenAI-compatible，模型特定字段需适配 |
| P2-11 20.8ms 早退 | **已标注** | `2dd458d`；注明单次实测、逐条日志未归档 |

### 复验结果

- `pytest`：**87 passed（exit 0）**。
- `ruff check src scripts tests`：**All checks passed**。
- 周报视频：**43.222 s、1280×720、25 fps、H.264/AAC、4,042,375 B、0.00 ms**。
- Demo portal：4/4 MP4 `lag_ms=0.0`；4 个 HTML 的本地引用 0 缺失；`http://127.0.0.1:18898/` 与 weekly MP4 均 200。
- 剩余非阻塞项：`20.8 ms` 早退仍无逐条归档；`avtse-omni-audit` 仍只输出 JSON（未做 Parquet 写回）；benchmark 数据冻结在 `3598193`，周报/portal 代码为 `052e90f`。

---

## 九、缺失权重补下与核验（2026-12-11）

| 资产 | 来源 | 结果 |
| :--- | :--- | :--- |
| `WeMM-Video-9B` 5 shards | GitCode `tencent_hunyuan/WeMM-Video-9B` LFS | 20.98GB；5 个 shard SHA256 全部 OK；仅 `README.md` 因镜像文本差异未通过 |
| `SAM-Audio large` | ModelScope `facebook/sam-audio-large`（Meta 官方组织镜像） | 14.86GB；`checkpoint.pt` 大小 14,861,356,211 B |
| `SAM-Audio judge` | ModelScope `facebook/sam-audio-judge` | 6.14GB；`model.safetensors` 大小 6,135,257,784 B |
| `FireRedVAD` | HF `FireRedTeam/FireRedVAD` | VAD / Stream-VAD / AED 三套权重 |
| `BiSeNet` | HF `ManyOtherFunctions/face-parse-bisent` | `.pth` SHA256 `468e13...` OK；已导出 `bisenet_face_parsing.onnx`，ORT 跑通 |
| `StableSyncNet` | HF `ByteDance/LatentSync-1.6` | 官方 `.pt` 1.61GB，SHA256 匹配；已导出 `stable_syncnet16.onnx`，ORT 跑通 |

核验脚本：`scripts/audit_model_assets.py`。完整路径与许可见 `docs/reference/model_asset_manifest.md`，下载来源见 `docs/archive/model_download_2026_12.md`。

---

## 十、WeMM OpenAI-compatible server 端到端验证（2026-12-11）

- 新增 `scripts/wemm_openai_server.py` + `scripts/run_wemm_server.sh`；持久 runtime 为 `.../wemm_runtime`（Transformers 5.2 / HF Hub 1.3 / torchcodec 0.10 / FFmpeg 8）。
- 服务端点：`http://127.0.0.1:8010/v1/chat/completions`；`/health` 与 `/v1/models` 正常。
- 峰值 CUDA：**20.98GB**；文本请求约 2.8s。
- `avtse-omni-audit --media-mode frames_plus_audio`：1 条 BORDERLINE，`admit_as_clean_target=true`、`confidence=0.95`、`raw_error=null`。
- `avtse-omni-audit --media-mode video_url`：同一条，`admit_as_clean_target=true`、`confidence=0.95`、`raw_error=null`。
- **13 条 Track A 分桶校准**：13/13 返回合法 JSON、`raw_error=null`；A1 3/3、A3 3/3、A4 2/2、A6 1/1 接受；A2 目标缺席 2/2、A5 假动嘴 2/2 拒绝；单进程约 108s。首轮 A2 曾被误收，加入“目标身份一致性/目标缺席必须拒绝”规则后修复。
- 限制：单进程 `MODEL_LOCK`、最多 8 帧、仅 base64 data URI、不支持 streaming/tools/并发批处理；生产并发仍建议 patched vLLM。
- 运行说明与限制见 `docs/reference/wemm_runtime.md`。

---

## 十一、FireRedVAD AED smoke（2026-12-11）

- 隔离 runtime：`/root/group-shared/voiceprint/models/a800_2gpus/code/fireredvad_runtime/pydeps`（`fireredvad==0.0.2` + kaldiio/kaldi-native-fbank/textgrid）。
- `FireRedVADAEDWrapper` 已支持自动识别 `.../FireRedVAD/AED` 子目录。
- A1 常规对话：speech 0.9204 / singing 0.0035 / music 0.0217。
- A5 假动嘴硬负例：speech 0.8945 / singing 0.0033 / music 0.0221。
- 当前为 advisory，不写回 Parquet、不进 `stage4_purity`；需 20–50 条 BGM/歌唱片段校准后再考虑硬门控。
- 运行说明见 `docs/reference/audio_events_runtime.md`。
