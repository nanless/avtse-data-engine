# 系统架构、完整目录树与测试基线（开发者参考）

> 本文为 `avtse-data-engine v2.2.0` 的工程结构与回归测试单一事实来源（SSOT）。新手请先阅读 [5 分钟小白入门](../getting-started/01_what_is_this.md)。

---

## 一、仓库完整源码目录树（`v2.2.0`）

```text
avtse-data-engine/
├── pyproject.toml                             # 包元数据与 10 个 CLI 命令入口
├── README.md                                  # 3 分钟小白友好门厅
├── configs/
│   ├── default.yaml                           # v2.2.0 全局默认配置（含 hardware、自然混响 preserve_full、早退与批处理）
│   └── dev_a800_2gpus.yaml                    # 双卡 A800 生产路径覆盖
├── docs/                                      # 4 层文档体系（getting-started / cookbook / concepts / reference / archive）
├── outputs/audits/                            # 持久化真实冷库留存审计 JSON 报告（v2.0 / v2.1 / v2.2）
├── scripts/                                   # 8 个独立运行封装脚本（含多卡调度、HTML 试听、v2.2 留存审计）
├── src/avtse_curator/
│   ├── config.py                              # 4 层 YAML/Env/CLI 配置加载与物理不变量校验
│   ├── cli.py                                 # 10 个标准化 CLI 命令入口实现
│   ├── io/
│   │   ├── tos_conformed.py                   # .tar os.pread 零落盘内存 BytesIO 直读与 25fps/16kHz 零漂移解码
│   │   ├── avspeech_meta.py                   # 23x 前缀加速 262 万行 CSV 锚点解析
│   │   ├── corpus_adapters.py                 # AVSpeech / DirectoryTree / LongFormDialog(含尾窗覆盖) / JSONL 适配器
│   │   ├── dialog_corpora.py                  # CANDORZipDialogAdapter（免解压直读）& RoomReaderDialogAdapter（保留导师 ID）
│   │   └── companion_corpora.py               # 递归只读多模态语料盘点器
│   ├── visual/
│   │   ├── face_tracker.py                    # 批处理 InsightFace（ArcFace b=32 / 目标专享 2d106 b=32 / strided SCRFD）+ Viterbi + 切镜
│   │   ├── cropper.py                         # 无切镜分段零相位防抖、112x112 裁剪、MAR 与额头/中颊肤色遮挡/眼轴偏航
│   │   ├── asd_sync.py                        # 抗混响音节调制包络、±15 帧全局锁相与空间排他 ASD
│   │   ├── neural_asd.py                      # 插件化神经 ASD（C3ASD/LoCoNet/Light-ASD）& StableSyncNet 融合接口
│   │   ├── occlusion_models.py                # BiSeNet 19 类人脸语义分割遮挡检测 & 6DRepNet/WHENet 3D 偏航接口
│   │   └── face_lip_bridge.py                 # GPU 零开销 112x112->88x88 AV-HuBERT 唇部派生与因果/双向双流融合桥
│   ├── audio/
│   │   ├── dsp.py                             # 20Hz 零相位高通、有效频宽、向量化 speech_mask 感知 SWIPE 伴奏检测与半汉宁窗
│   │   ├── onnx_models.py                     # 固定形状 CUDA 桶 ReDimNet2（190x 修复）、Mel 分桶 Nemotron-3、零填充 Brouhaha、DNSMOS
│   │   ├── event_models.py                    # FireRedVAD (Speech/Singing/Music AED) 与只读分离残差探针
│   │   └── mask_purifier.py                   # 历史保留零相移维纳模块（v2.x 主流程彻底停用）
│   ├── pipeline/
│   │   ├── state_machine.py                   # 双尺度宏岛声纹轨迹、25Hz 8 态 FSM 与无切镜多短语/锁定后遮挡提取
│   │   ├── quality_gates.py                   # 四级真缺陷无损门控（自然混响保留）+ 可选 BORDERLINE_REVIEW 灰区路由
│   │   ├── curator_worker.py                  # Stage-0 音频快退、多线程预取、固定 48 列 Parquet Schema、原子写资产与强化续跑
│   │   ├── fleet_runner.py                    # 多卡 spawn 隔离并发分片调度器（avtse-curate-fleet）
│   │   └── speaker_dedup.py                   # Stage-1.5 双模态声纹+人脸图聚类与 Test-First 零泄漏隔离
│   ├── dataset/
│   │   ├── rir_acoustics.py                   # 3D 鞋盒同室 RIR、unit full/early 归一化与 C50->RT60 反推
│   │   ├── rir_bank.py                        # 房间隔离 OpenSLR28 实测 RIR 库（RealMeasuredRIRBank）与 HybridRIRBank
│   │   ├── noise_bank.py                      # 声学门控三层真实自然噪声（WHAM!/CHiME-4/DEMAND/QUT/自录白名单 + MUSAN 纯器乐），同室空间化
│   │   ├── visual_augment.py                  # 对称乒乓（修 K=2）、闭嘴微动、同步标签移位与规范遮挡事件（含 blackout/freeze）
│   │   ├── visual_degradation.py              # 真实视频退化（JPEG/低分/暗光/模糊/微抖）& RGBA 透明抠图遮挡库
│   │   └── longform_mixer.py                  # LongFormAVTSEDataset（四态预算+preserve_full+过渡领+set_epoch）& load_curated_asset_pool
│   ├── losses/
│   │   ├── silence_aware_loss.py              # 全向量化非稀释 STFT + 归一化 -35dB 静音软地板 + 50% 锚点声纹记忆门
│   │   └── metrics.py                         # 全零输出 -30dB SI-SDR 守卫、valid_frames 截断、四态与遮挡分桶指标
│   ├── benchmark/
│   │   ├── frozen_builder.py                  # Track A 6 大分桶比特可复现固化测试集构建器（PCM_24 + SHA-256）
│   │   ├── real_world.py                      # Track B 真实测试集发现、双向防视觉旁路与无参考 5 维评测
│   │   └── evaluator.py                       # 统一基准分桶评测与评分卡导出器
│   ├── omni/
│   │   ├── prompts.py                         # 2026 Omni 音视频质检结构化 JSON Prompt 与 <think> 鲁棒解析
│   │   ├── client.py                          # 统一 OpenAI 兼容多模态客户端（本地 vLLM Qwen3-Omni，WeMM 可选；云端 Qwen3.8/Gemini）
│   │   └── judge.py                           # OmniBorderlineJudge 灰区裁判 & OmniDualBlindBenchmarkAuditor 双盲投票器
│   └── viz/
│       └── html_inspector.py                  # 零 CDN 交互式离线 HTML 数据体检与 Web Audio 1/2 键热切换试听器
└── tests/                                     # 18 个回归测试文件（全量 75+ 项 pytest，含文档同步守卫）
```

---

## 二、全链路信号与张量流拓扑

```text
[离线提纯] 原始视频/音频 ──► Stage-0 20ms 音频早退 ──► 批处理 InsightFace (b=32) + Viterbi + 切镜检测
   ──► 112×112 裁剪 + 真实遮挡 ──► ASD/Sync ──► 固定桶 ReDimNet2 ──► 25Hz FSM ──► 4 级无损门控
   ├── 正样本 (GOLD/SILVER) ──► .target.wav (20Hz HPF 原波) + .npz (全脸/C50/遮挡/声纹/人脸原型/框)
   ├── 灰区 (BORDERLINE_REVIEW) ──► avtse-omni-audit (Qwen3-Omni-30B / Qwen3.8-Omni-Flash 终审；WeMM 可选)
   ├── 负样本 (State-B >=10f) ──► .neg.npz (纯视觉无音频)
   └── Stage-1.5 双模态聚类 ──► global_speaker_cluster_id (train ∩ eval == ∅)

[在线训练 / 固化基准] load_curated_asset_pool() + HybridRIRBank + ThreeLayerNoiseBank
   ──► LongFormAVTSEDataset (四态预算 + preserve_full 统一混响 + 停口余音领 + 锁定后三路径遮挡)
   ──► collate_avtse_batch (14 键张量) ──► DualStreamFaceLipFusionBridge
   ──► SilenceAwareAVTSELoss (FP32 向量化) / avtse-build-benchmark & avtse-eval-benchmark
```

---

## 三、测试套件回归矩阵

| 测试文件 | 核心防回归职责 |
| :--- | :--- |
| `tests/test_config_and_io_boundaries.py` | 物理时钟不变量、CSV 加速与越界清洗、子窗 seek 解码、适配器工厂 |
| `tests/test_visual_and_adapters.py` | 重叠框去重、2d106det 坐标拓扑、Viterbi 防篡位、JSONL 切镜 |
| `tests/test_face_lip_bridge.py` | 112→88 几何映射、黑屏零偏置、严格因果 `causal=True` 零未来泄漏 |
| `tests/test_dsp_and_gates.py` | 20Hz HPF、宽带/窄带鉴别、半汉宁窗、SWIPE BGM 与四级门控 |
| `tests/test_trimodal_fsm.py` | 声纹一票否决硬负例、±120ms 保护领、对话隔离串音 |
| `tests/test_fix1_vad_sv_trajectory.py` ~ `test_fix5_occlusion_and_rir_guard.py` | Fix 1~5 专项红线（混响池化、满占空比同步、分段防抖、自然混响无损、护眼与 C50 守卫） |
| `tests/test_pipeline_version_and_done_commit_hash.py` | `2.2.0` 版本号与 40 位 commit hash、旧版 `.done.json` 自动失效 |
| `tests/test_longform_mixer_and_rir.py` | 乒乓防静帧、有界 RIR、单说话人拒斥、同人静默锁、静音零真值 |
| `tests/test_silence_aware_loss_and_metrics.py` | 全静音 Batch、bf16 零点有限梯度、160ms 爆破音保持、`-30 dB` 全零守卫 |
| `tests/test_phase0_fixes.py` | 无效段拒收、眼镜/双眼不误报遮挡、长对话尾窗、L1 切镜、`preserve_full` 混响与跨 Epoch 刷新、固定 Parquet Schema |
| `tests/test_phase1_scale_assets_dedup_viz.py` | 内存 BytesIO 解码、CANDOR/RoomReader 适配器、房间隔离 RIR、三层噪声、双模态说话人防泄漏、离线 HTML 报告 |
| `tests/test_phase2_and_phase3_benchmark_models_omni.py` | Track A 比特可复现基准、双向防视觉旁路、无参考评测、RGBA 护眼抠图、4 级灰区、Omni 裁判与双盲审计 |
| `tests/test_cold_storage_integration_a800.py` | `dev_a800_2gpus` 冷库 `.tar` 真实 GPU 端到端提纯、隔离与续跑 |
| `tests/test_docs_sync.py` | 自动化守卫：YAML 键 100% 同步、10 个 CLI 同步、48 列 Schema 同步、版本号一致、文档零死链 |
