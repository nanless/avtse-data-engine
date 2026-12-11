# 全代码库深度缺陷审计修复台账（#01 ~ #35 归档）

> **归档说明**：第一阶段 #01~#21 详细记录保留于 [`docs/05_DEEP_RESEARCH_AND_CODE_AUDIT.md`](../05_DEEP_RESEARCH_AND_CODE_AUDIT.md)。本归档增补 `v2.2.0`（Phase 0–3）实证发现并根治的 **14 项核心工程与物理缺陷（#22~#35）**。

| 编号 | 严重度 | 涉及模块 | 缺陷根因 | `v2.2.0` 根治方案 |
|---:|:---:|---|---|---|
| **#22** | P0 | `audio/onnx_models.py` | 动态 `(B, L)` 触发 cuDNN 9.10 `HEURISTIC` 5.6s/次全网重搜索，占整条耗时 87.9% | `ReDimNet2` 固定双 Bucket Session `(16,19200)/(16,9600)` + `Nemotron-3` Mel 分桶补零 + `ArcFace/2d106` 固定 `b=32`，单路中位 **1.41 s/clip**（约 **18.3×**；均值 2.10 s/clip，约 **12.3×**） |
| **#23** | P0 | `pipeline/quality_gates.py`, `curator_worker.py` | `seg.is_valid=False (silent_or_short_speech)` 漏拦导致 7.7% 已存正样本音频全长但视频截断错位 | 拦截一切非空 `segment_reject_code` + 落盘前音画长度/起止帧强断言 |
| **#24** | P0 | `dataset/longform_mixer.py`, `rir_acoustics.py` | 自然低 C50 样本保留全混响、但 >85% 干声+RIR 样本强切 50ms 去混响，且干扰人不同房 | 默认 `reverb_target_policy="preserve_full"` + 停口 `reverb_tail_collar_25hz` + 干扰 C50/RT60 同房一致门控 |
| **#25** | P0 | `visual/cropper.py` | “双颊”坐标 `0.30H..0.48H` 实框双眼/眉毛/眼镜导致 44% 假遮挡；2D 偏航阈值 `0.64` 几何不可达 | 改采额头+外中颊中位数肤色并采用带符号水平眼轴偏航比；移除不稳定 3 点重仿射 |
| **#26** | P0 | `io/corpus_adapters.py`, `tos_conformed.py` | 内嵌音轨抽离与解码器双重 A/V 偏移；长对话滑窗丢弃末尾最多 15s 且重复全量解音轨；`detect_hard_shot_cuts` L2 归一化 Bug | 单点对齐参数 + 子窗寻道抽音 + 尾部窗口覆盖 + `cv2.NORM_L1` |
| **#27** | P0 | `pipeline/curator_worker.py`, `quality_gates.py`, `onnx_models.py` | Parquet 无固定 Schema 合并冲突；`brouhaha_snr=None` 进金池；Brouhaha `reflect` 填出前向回声；资产非原子写 | 固定 48 列 `CURATED_PARQUET_SCHEMA`；禁 None 进金池；改零填充；`.tmp` 原子替换 + 强化 `--resume` |
| **#28** | P0 | `dataset/longform_mixer.py`, `visual_augment.py` | 6 项混音僵尸配置；跨 Epoch 种子复用；`DROPOUT` 错标 `half_occlusion`；失步未平移遮挡标签；`K=2` 乒乓重复帧 | 接通四态预算+全静音样本；新增 `set_epoch`；规范 `OCCLUSION_BLACKOUT/FREEZE`；同步移位标签；修复 `K=2` |
| **#29** | P0 | `losses/silence_aware_loss.py`, `metrics.py` | STFT 零填充稀释 10–20×；`loss_silent` 漏分母呈大负数；`for b` 触发 `3B` 次 CUDA 同步；记忆门缺 50% 锚点 | 全张量向量化 + STFT 帧域掩码 + 补齐归一化分母 + 50% 锚点 & 重叠/遮挡冻结 + 遮挡分桶与 `valid_frames` 截断 |
| **#30** | P1 | `io/tos_conformed.py`, `pipeline/curator_worker.py` | 冷库 `.tar` 写 CFS 临时盘拖慢 I/O；垃圾静音片仍跑全视觉；无多卡调度器 | 零落盘内存 `BytesIO` 解码 + Stage-0 `20ms` 音频早退 + 异步预取 + `avtse-curate-fleet` 多卡 `spawn` 调度 |
| **#31** | P1 | `io/dialog_corpora.py`, `io/companion_corpora.py` | CANDOR/RoomReader 未保留跨场次说话人 ID；浅扫误报容量为 0 | 专用 `CANDORZipDialogAdapter` / `RoomReaderDialogAdapter` + 递归盘点 |
| **#32** | P1 | `dataset/rir_bank.py`, `noise_bank.py` | 纯单频带鞋盒 RIR + 合成粉红噪声 | 接入房间隔离 `OpenSLR28` 实测 RIR (`HybridRIRBank`) 与三层真实噪声/BGM (`ThreeLayerNoiseBank`) |
| **#33** | P1 | `pipeline/speaker_dedup.py` | 缺少跨视频/跨语料说话人防泄漏 | `Stage-1.5` 双模态声纹+人脸图聚类 + Test-First 零泄漏隔离 |
| **#34** | P1 | `benchmark/`, `cli.py` | 缺少固化可复现测试集产线；`cli.py` 漏读 `.npz` 的 C50/遮挡 | 落地 Track A 6 桶固化基准（`PCM_24` 消除 `libsndfile` FLOAT `PEAK` 时间戳非确定性）+ Track B 双向防视觉旁路 + 公开 `load_curated_asset_pool()` |
| **#35** | P1 | `omni/`, `viz/`, `docs/` | 缺少 2026 Omni 灰区裁判与双盲审计；缺少可视化试听工具；文档对小白极不友好 | 上线 `avtse-omni-audit`、`avtse-inspect-html`、4 层小白文档与 `tests/test_docs_sync.py` |
