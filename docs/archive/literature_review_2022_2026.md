# 2022–2026 前沿文献与 2026 多模态 Omni 大模型调研综述（归档）

> **归档说明**：本文汇总截至 **2026 年 12 月** 的 AV-TSE 前沿论文、挑战赛共识与全球最新开源/闭源原生音视频 Omni 大模型选型评估（所有开源模型按纯技术实力、吞吐与 `2×A800` 硬件适配评估，不因协议排除）。原始早期综述保留于 [`docs/05_DEEP_RESEARCH_AND_CODE_AUDIT.md`](../05_DEEP_RESEARCH_AND_CODE_AUDIT.md)。

---

## 一、2024–2026 长视频 AV-TSE 五大核心学术共识

1. **真实自然混响与真值口径（`SLT 2026 REAL-TSE`, `ISCSLP 2026 Real-World AVSE`, `Fu et al. Mar 2026`, `RealSSA/Falcon Oct 2026`）**：
   - `SLT 2026 REAL-TSE` 实证 `DNSMOS-OVRL` 与人类 MOS 的相关性在 Track 1 仅 `LCC +0.003`（Overall `+0.165`），官方感知指标因此改用 **`DNSMOS-P808`**；完整评测口径为 **`TER` + `SpkSim` + `DNSMOS-P808` + `Target-Speaker Activity F1`**（不使用 `UTMOSv2`）。
   - `Fu et al. (2026)` 发现：以包含早期反射（≤50 ms）的语音作为去混响训练目标，会同时降低听感与 ASR；把早期反射窗从 50 ms 降到 0 ms（时移消声目标）反而提升指标。该结论支持“去混响任务应慎用早期反射目标”，不直接支持 AV-TSE 的 `preserve_full`；本项目的 **`preserve_full`** 是独立工程选择（Separation-First：分离与去混响解耦），需单独论证。
2. **目标缺席（TA）与真实对话时间轴（`ActiveExtract ICASSP 2024`, `USEF-TP CSL 2025`, `TS-VAP 2026`）**：
   - 训练需显式覆盖 `10%–35%` 整段 0% 目标发声样本（`Full-Utterance TA`）以及真实自然对话（`CANDOR` / `RoomReader` / `MISP`）中的闭嘴倾听、点头微笑与短促反馈。
3. **锁定后长时遮挡抗性与注意力动量（`C2AV-TSE IEEE JSTSP 2025`, `MeMo IEEE TASLP 2026`, `ISCSLP 2026 Track 2`）**：
   - 仅用纯色矩形合成遮挡存在严重域差距；必须结合真实遮挡片段挖掘、真实前景 RGBA 抠图（按物体类别分 train/test）与全谱系视觉退化（模糊/低分/压缩/暗光/冻帧/微失步），并验证 `0–2s / 2–5s / >5s` 衰减曲线。
4. **实测 RIR 替代纯单频带鞋盒 ISM（`MB-RIRs WASPAA 2025`, `Treble IWAENC 2026`）**：
   - 单频带鞋盒模型高频回音失真严重；使用实测多位置同室 RIR（如 `OpenSLR28`、`BUT ReverbDB`、`Arni RIR`）+ 多频带模拟 RIR 混合采样且房间级隔离 `train/val/test` 是工业标准。
5. **双向防视觉旁路评测（`Real-2mix 2026`）**：
   - 单向评测无法发现“不看视频、偷懒输出大声说话人”的视觉旁路模型，必须在真实双人混合上对 A/B 双向评测并强制 `both_strict_pass`。

---

## 二、2026 年 12 月最新最强原生音视频 Omni 大模型与专精基础模型选型矩阵

### 1. 开源原生音视频 Omni（`2×A800 80GB` 私有化部署主力）
- **🥇 `Tencent WeMM-Video-9B / 35B-A3B`（2026-11, `arXiv:2611.26409`）**：砍掉冗余 TTS 专攻音视频理解与 Thinking 推理；`9B` BF16 仅占 **21 GB**（单卡可并发 2–3 路），`Daily-Omni 83.6%`、`WorldSense 63.4%`、**`AV-SpeakerBench 71.1%`**、**`SVHalluc 86.8%`**（比旧代 `Qwen3-Omni-30B` 高 +21 分），为 `2×A800` 本地灰区裁判第一主力。
- **🥈 `HumanOmni-Speaker (3B)`（ECCV 2026）**：原生 **25 fps** Visual Delta Encoder（6 tokens/帧），不丢唇动微表情，专攻非发声假唇动（微笑/咀嚼）与多人归属（定位漏检仅 `0.8%`）。
- **🥉 高吞吐 / 超长 / 现成备选**：`NVIDIA Nemotron 3 Nano Omni 30B-A3B`（2026-04，主线 vLLM 3×–9× 吞吐、支持 5 小时超长会议）、`MiniCPM-o 4.5 (9B)`（最高 10 fps）、`video-SALMONN 2 Pro (8B/32B)`（低幻觉全样本描述）、`NVIDIA Audio-Visual Flamingo (7B/9B)`（带时间戳推理链）、以及本机硬盘已下载的 **`Qwen3-Omni-30B-A3B-Instruct` (66G)**（过渡期零下载即刻可用）。

### 2. 云端超高性价比旗舰（仅用于黄金测试集双盲复核或低成本初筛）
- **`Qwen3.8-Omni-Flash`（2026-09）**：1M 上下文，Daily-Omni **85.10%**，中英文声学事件极强，单价仅 ~$0.15/$0.47 per 1M tokens（10 秒视频约 0.5 分钱人民币）；
- **`Gemini Decision 1`（2026-11）**：原生吃视频+音频、0 输出 token、单次 Prefill 并行判多达 1,000 道质检题输出校准概率（10 秒视频仅 ~$0.00035）；
- **`Gemini 3.1 Pro / 3.8 Flash / Gemini 4 Hydrogen & Neon`（2026）**：视觉推理与说话人归因强项；AV-SpeakerBench 官方榜单可核对分数为 **Gemini 3 Pro (Thinking) 77.62%**、**Gemini 2.5 Pro (Thinking) 73.04%**（Gemini 3.1/3.8/4 未在官方榜单找到可核对分数）。与 `WeMM-Video-9B` / `Qwen3.8-Omni-Flash` 组成双盲黄金测试集投票器时，必须使用同一官方榜单口径，不得把不同 benchmark 的分数合并。

### 3. 2025–2026 专精音视频基础模型（替换手工启发式 + 评测）
- **ASD**：`C³ASD`（ECCV 2026, 1.02M 抗遮挡抗噪）/`ROAM-ASD`（2026-09/10）/`LoCoNet+LASER` + 本机已有 `stable_syncnet16.onnx`；
- **真实遮挡分割与素材建库**：本机已有 `BiSeNet` 人脸解析 + `Meta SAM 3.1 Object Multiplex`（2026-03，仅 4 GB FP16，32 fps 文本提示自动追踪 `hand/microphone/cup/mask`）；
- **VAD / 日志 / 伴奏 / 无参考评测**：本机已有 `Nemotron-3 Diarization`（2026 Voice Arena 世界第一 14.72% DER）、本机已有 `FireRedVAD`（Speech/Singing/Music AED）、本机已有 `Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B`（32ms 词对齐）、以及本机已有 **`Meta SAM-Audio` + `SAM-Audio Judge (SAJ)`**（仅作只读残差探针与真实测试集无参考感知打分，**严禁覆写训练真值 `.target.wav`**！）。
