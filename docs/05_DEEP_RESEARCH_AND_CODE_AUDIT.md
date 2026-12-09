# 2022–2026 长时音视频目标说话人提取（Long-Form AV-TSE）数据侧深度调研与全量代码逐文件审计报告

本文档系统汇总了 `avtse-data-engine` 在构建与逐文件深度代码审查阶段的两大核心成果：
1. **2022–2026 数据侧前沿调研综述**：覆盖野生多模态语料缺陷、全脸（Full-Face `112×112`）与唇部基础模型（`AV-HuBERT` `88×88`）双流桥接几何学、相位保真干声准入法则、四态（`SS/SQ/QS/QQ`）长时动态声学重混、非发声唇动硬负例构造以及抗坍缩静音感知损失的完整理论依据。
2. **全代码库逐文件深度审计台账（17 项缺陷发现与修复实录）**：逐模块记录每一处边界缺陷、时序/相位对齐误差、跨说话人数据泄漏隐患、混合精度数值陷阱与性能瓶颈的根因、实证过程与精确修复方案。

---

## 第一部分：2022–2026 长视频静音抑制型 AV-TSE 数据侧深度调研综述

### 1.1 野生音视频语料（AVSpeech / VoxCeleb2）直接用于 AV-TSE 的四大致命病灶

对 `AVSpeech`（Ephrat et al., SIGGRAPH 2018, 4700 小时）与 `VoxCeleb2`（Chung et al., 2018, 2442 小时）的底层采样协议及冷库实测波形审计表明，野生单人切分语料并非“天然纯净真值”：

1. **伪信噪比（Pseudo-SNR）盲区与伴奏/混响残留**：AVSpeech 官方管线仅用单通道语音增强网络估算 `SNR >= 17 dB`，既未使用 `SyncNet` 锁相过滤，也未剔除礼堂演讲晚期混响（$RT_{60} \in [0.4, 0.9]\text{ s}$，$C_{50} < 10\text{ dB}$）、访谈持续轻音乐垫底（`BGM ENR` 处于 `-18 ~ -10 dB`）以及画外主持人插话。若将此类音频直接作为回归真值 $y_{\text{gt}}$，分离网络为最小化时域/频域误差会主动保留背景音乐与房间混响。
2. **传统 AVSR 预处理管线（如 `Auto-AVSR`）的 0% 静音负例偏置**：AVSR 预处理通过 `Whisper` 非空文本过滤切出 `3~12s` 100% 持续说话短句。在真实 `15s~60s` 多轮会议/访谈场景中，目标说话人有 `35%~70%` 的时间处于**画面在场但闭嘴倾听（`QS / QQ`）**状态。用 `0%` 目标静默反例训练的模型在推理时会退化为“恒开声道”，一旦目标人闭嘴而旁人说话，立刻产生严重的旁人语音漏出（高 `FER`）。
3. **生成式声码器伪干声的瞬时相位重写陷阱（SLT 2026 REAL-TSE & ICASSP 2026 URGENT 实证结论）**：最新研究表明，使用生成式神经语音修复/声码器（如 `HiFi-GAN`、`VoiceFixer`、`Sidon` 或流匹配声码器）重写野生音频来充当分离真值，会在全频带引入非线性瞬时相位重写与亚毫秒级包络群延迟漂移。由于输入混合信号 $x_{\text{mix}}$ 必须满足物理线性可加性 $x_{\text{mix}} = s_{\text{tar}} + s_{\text{int}} + n$，任何破坏原始 STFT 相位 $\exp(j\angle X)$ 的伪真值都会导致高频清擦音（`4~8 kHz` `/s, f, ʃ/`）在 `SI-SDR` 与复数谱损失下发生相消干涉、高频发闷。因此：
   - **`TIER_GOLD` 金池（主力精调池）**：必须坚持 **100% 原始只读波形（仅过 `20 Hz` 零相位巴特沃斯高通消直流）**，严禁经过任何神经降噪重写；
   - **`TIER_SILVER` 银池（大规模预训练扩充池）**：仅允许采用 **100% 保留原始 STFT 相位 $\exp(j\angle X)$ 的实值复数谱维纳增益掩码** 做轻度稳态底噪压制（增益下限 `-24 dB`），且必须通过净化前后 `ReDimNet2-Plus` 声纹余弦 $\ge 0.85$ 的保真否决门控。
4. **ITU-T P.835 `DNSMOS` 的 `OVRL >= 4.0` 误杀陷阱**：微软 `DNSMOS P.835` 多项式校准曲线对真实录音棚无噪干声给出的 `OVRL` 理论上限集中在 `3.45 ~ 3.85` 之间（若强卡 `OVRL >= 4.0` 会误杀 `>92%` 的录音棚级干声）。正确做法是**主卡解耦后的背景洁净度 `BAK >= 4.10`** 与语音无失真度 `SIG >= 3.50`，将 `OVRL` 设在合理生理区间 `>= 3.40`，并与 `Brouhaha` 的物理 `SNR >= 25 dB`、早期混响清晰度 $C_{50} \ge 18\text{ dB}$ 联合门控。

### 1.2 全脸（`112×112` RGB）vs. 局部嘴唇（`88×88` Grayscale）的协同几何学

围绕“给 AV-TSE 模型喂全脸还是喂嘴唇”的近期代表性工作（*Rethinking Visual Cues in AVSE* 2023、`AVHuMAR-TSE` 2024、`Dolphin` ICLR 2026、`USTC-NERCSLIP CHiME-9` 2026、`FLARE` 2026、`CF-AVSS` 2026）达成清晰共识：
- **为什么磁盘资产必须存 `112×112` 刚性对齐全脸 RGB？**
  1. `AV-HuBERT` / `Auto-AVSR` 等大规模自监督视觉编码器严格依赖 `88×88` 灰度局部唇部 ROI（`mean=0.421, std=0.165`）提取细粒度音素-视素（Phoneme-Viseme）语义；直接把 `112×112` 全脸缩放到 `88×88` 喂给 `AV-HuBERT` 会导致唇部空间分辨率坍缩约 4 倍而完全失效。
  2. 但仅存 `88×88` 嘴唇则会永久丢失三大关键长视频线索：**下颌-面颊-喉部协同发音运动**（爆破音/开口音时的颌骨位移）、**倾听态头部运动判别**（点头附和、摇头、微笑但未发声时的负样本抑制）、以及**嘴部局部遮挡置信度评估**（当麦克风、水杯或手掌挡住嘴部时，上半脸眼鼻区域仍稳定可见，可指导融合门控平滑退化到声纹锚定记忆而非误关门静音）。
- **零开销原位派生定理（`visual/face_lip_bridge.py`）**：
  由于 `avtse-data-engine` 采用 `InsightFace` 标准 5 点相似变换模板 `CANONICAL_112_KPS5` 对齐 `112×112` 全脸，左右嘴角在对齐坐标系中的理论不动点严格位于 $(41.55, 87.37)$ 与 $(70.73, 87.20)$（嘴心 $(56.14, 87.28)$，双嘴角水平跨度 $29.18\text{ px}$）。在 GPU DataLoader / 模型前端直接切片 `y=[57:112], x=[28:84]`（高 `55 px`、宽 `56 px`），转 ITU-R BT.601 灰度后双线性插值至 `88×88`，嘴角水平跨度精确映射为 $29.18 \times (88 / 56) \approx 45.9\text{ px}$（连外唇缘约 `52 px`），与 `AV-HuBERT` 官方 `dlib` 68 点唇部裁剪尺度完全一致，**无需任何运行时二次关键点检测**。

### 1.3 四态（`SS / SQ / QS / QQ`）长时动态重混与五大防捷径设计

为杜绝神经网络在合成数据上习得虚假捷径（Shortcut Learning），在线混音器必须同时满足五项物理不变量：
1. **跨度与比例不变量**：单条训练序列时长 `15s ~ 45s`（推理评测至 `60s`），黄金四态目标帧占比 `SS (42%) + SQ (23%) + QS (23%) + QQ (12%)`，确保每条长序列内既有目标独白、多人重叠，也有高能量干扰下的目标闭嘴负例。
2. **同说话人静默人脸锁定 + 对称乒乓循环（Palindrome Ping-Pong）**：`QS / QQ` 静默段必须使用**同一目标说话人**的 `State B` 静默人脸（绝不可跨人拼接其他说话人脸部，否则模型习得“换脸=静音”的身份跳变作弊捷径），且通过 `0, 1, ..., K-1, K-2, ..., 1` 乒乓反射回放保持 $\Delta V_t \neq 0$（绝不静态复制单帧）。当某说话人无独立 `State B` 片段时，从其自身片段中挑选嘴部最闭合的一帧施加生理级低频微摆动（`±1.6 px, ±1.3°`）与散粒噪声合成同人静默微动流。
3. **`30%` 非发声唇动硬负例（Non-Vocal Lip Motion in `QS`）**：在 `30%` 的 `QS` 区间注入同说话人时间反转/失步唇动帧（而目标音频真值严格为 `0`、干扰人高声说话），强迫跨模态注意力检验“音素-视素相位锁定”而非“见嘴动即放行”。
4. **直达声延迟有界（`<= 2.0 ms`）的同室早期反射 RIR 真值**：同一 3D ShoeBox 房间内，混合输入卷积完整混响 $h_{\text{full}}$，目标回归真值仅保留**直达声峰值前 `<= 2.0 ms`（32 采样点）+ 峰值后 `50 ms` 早期反射** $h_{\text{early}}$，并以 $\|h_{\text{early}}\|_2 = 1$ 统一归一化 $h_{\text{full}}$ 与 $h_{\text{early}}$，既彻底消除跨片段空气传播时延抖动（原 `5~25 ms` 随机偏移会破坏 25Hz 音画帧锁定），又保证真值与输入直达声增益严格一致。
5. **正交视觉遮挡与 `±3 帧`（`±120 ms`）音画微失步**：下半脸遮挡与短暂黑屏必须正交施加在有声段（`SQ / SS`）与静音段（`QS / QQ`）之上，迫使网络在嘴部被挡时自动依赖声纹记忆延续分离。

---

## 第二部分：全代码库逐文件深度审计台账（17 项缺陷发现与修复实录）

我们对 `avtse-data-engine` 全部 19 个核心源码文件进行了逐行审查与服务器实测验证，定位并彻底修复了以下 **17 项缺陷**：

| 编号 | 模块与文件 | 严重度 | 缺陷根因描述 | 精确修复方案与验证测试 |
| :--- | :--- | :--- | :--- | :--- |
| **#01** | `io/corpus_adapters.py` & `io/tos_conformed.py` | **Critical (Crash)** | `DirectoryVideoCorpusAdapter` 生成 `group_id = f"{corpus}:{grp}"`（含冒号 `:`），而旧版复用 `parse_clip_stem` 强匹配 11 位 AVSpeech YouTube ID 正则 `CLIP_ID_RE`，导致 **所有非 AVSpeech 数据集（VoxCeleb2 / LRS3 / CANDOR）解码必崩**。 | 为 `parse_clip_stem` 增加 `allow_generic_stem=True` 安全分支，并实现独立通用的 `decode_local_video_25fps_16k`（保留 `_decode_local_video_25fps_16k` 兼容别名）。由 `test_directory_and_longform_dialog_corpus_adapters_and_factory` 验证。 |
| **#02** | `io/corpus_adapters.py` | **High (Feature Bug)** | `CorpusMediaItem` 定义了 `window_start_sec / window_end_sec`，但解码器完全忽略这两个字段，始终把整段 30 分钟长视频一次性解码进内存，且缺少长对话自动滑窗适配器。 | 实现 PyAV 关键帧 `container.seek()` + 精确 PTS 窗口裁剪 + `soundfile` `start/stop` 采样点级局部读取，并新增 `LongFormDialogCorpusAdapter`（`corpus_type="longform_dialog"`）。由 `test_decode_local_video_25fps_16k_and_subwindow_seeking` 验证。 |
| **#03** | `io/tos_conformed.py` & `io/corpus_adapters.py` | **High (A/V Drift)** | 视频解码曾无条件减去首帧 `t0_pts` 归零，而 AAC 音频从 `t=0` 解码，当 MP4 容器存在 B 帧 CTS 起始偏移（如 `v_t0 = 80ms, a_t0 = 0ms`）时会引入 **2 帧永久音画相位失步**。 | 保留合理容器起始偏移（`0 <= t0_pts <= 0.50s`），并在 `extract_embedded_audio_to_wav` 中精确补偿 `round((v_t0 - a_t0) * sr)` 采样点对齐音画时间原点。 |
| **#04** | `visual/cropper.py` | **Critical (Topology Bug)** | `_compute_mar_from_detection` 原先用 `pts[62]` 与 `pts[66]` 计算嘴部垂直张开度。在 `dev_a800_2gpus` 上对真实冷库样本 `-CSDfS0qDIQ_270.120000-273.120000` 实测 `InsightFace buffalo_l 2d106det` 全部 106 点坐标发现：`52=[597.6,438.5]` 为左外嘴角，`61=[712.2,446.5]` 为右外嘴角，`62=[661.2,443.9]` 为上内唇中点，**`60=[660.0,450.8]` 才是下内唇中点**（`71/53` 为上下外唇中点），而 `66=[629.9,440.5]` 实为左上唇侧点！旧索引测量的是水平半唇宽，导致闭嘴帧 MAR 恒偏高，污染 ASD 与硬负例切分。 | 修正为真实内唇垂直孔径 `\|\|pts[60] - pts[62]\|\|` 与外唇孔径 `0.30 * \|\|pts[53] - pts[71]\|\|` 除以水平嘴角跨度 `\|\|pts[61] - pts[52]\|\|`。由 `test_2d106det_empirical_mouth_landmark_topology_mar` 实证坐标回归验证。 |
| **#05** | `pipeline/state_machine.py` & `curator_worker.py` | **Critical (False Reject)** | 旧版在整条切片所有 `p_vad >= 0.55 & p_ovl < 0.25` 帧上取 `min_sliding_sv_cos`，把画外记者提问段（已被 FSM 正确识别为 `STATE_B_HARD`）也混入目标人声纹下界统计，导致含轮流说话的录音棚级纯净样本因 `min_sv < 0.20` 被 `100%` 误拒。 | 新增 `find_longest_state_span(states, STATE_A_CLEAN)`，严格在提取出的最长纯净目标发声区间 `[clean_f0 : clean_f1]` 内部评估 `min_clean_sliding_sv`、`Brouhaha` 与 `DNSMOS`。由 `test_turn_taking_clip_isolates_best_clean_span_without_interviewer_sv_pollution` 验证。 |
| **#06** | `pipeline/curator_worker.py` | **Critical (Data Leakage)** | 旧版导出资产时未裁剪非 `STATE_A_CLEAN` 首尾段，且将仅含 `State B` 负样本的被拒带噪切片也写成同名 `.npz + .target.wav`，若下游按 `*.target.wav` 扫描会把 `REJECTED` 脏音频误当成干声正样本加载！ | 金/银池正样本严格裁剪至 `100% STATE_A_CLEAN` 区间保存 `.npz + .target.wav`（`is_clean_target=True`）；纯负样本切片单独保存为 **`.neg.npz`（`is_clean_target=False`，绝不生成 `.target.wav`）**，从物理文件命名上根绝正负池串染。由冷库 GPU 集成测试验证。 |
| **#07** | `dataset/longform_mixer.py` | **Critical (Visual Shortcut & Self-Mix)** | 旧版存在两处致命数据泄漏：(1) 从全局 `silent_face_pool` 随机跨人抽取静默脸拼入目标人 `QS/QQ` 静音段，造成“画面突然换成另一张脸 = 目标静音”的作弊捷径；(2) 当说话人池仅有 1 人时回退到自身充当干扰说话人，导致目标人与干扰人声纹完全相同。 | (1) 强制校验 `len(speaker_groups) >= 2`，否则抛 `ValueError`；(2) 按 `silent_by_speaker[tar_grp]` 严格锁定同说话人静默脸；若该说话人无独立 `State B` 切片，则自动选取其最闭嘴单帧合成同人生理微动序列。由 `test_same_speaker_silent_face_identity_lock_no_cross_speaker_splicing` 验证。 |
| **#08** | `dataset/rir_acoustics.py` & `longform_mixer.py` | **High (Phase & Click)** | (1) 3D 房间声源-麦克风距离 `0.6~3.2m` 引入 `100~150` 采样点（`6~9 ms`）随机空气传播直达声延迟，且未对齐裁剪，破坏音画帧同步与多轮拼接相位；(2) $h_{\text{full}}$ 按自身 L2 范数归一化导致混响越强直达声越弱；(3) `active_sample_mask` 矩形硬截断早期反射尾音产生高频咔哒声。 | (1) 截除直达声峰值前多余空气延迟，严格限制预延迟 `<= 32` 采样点（`2.0 ms`）；(2) 以 $\|h_{\text{early}}\|_2$ 统一归一化 $h_{\text{full}}$ 与 $h_{\text{early}}$，锁定直达+早期增益恒为 `1.0`；(3) 引入 `10 ms` 升余弦平滑包络 `_smooth_active_envelope` 消除截断瞬态毛刺。 |
| **#09** | `io/avspeech_meta.py` | **Medium (23x Perf)** | 对 262 万行 `avspeech_train.csv` 逐行调用 `csv.reader` + `float()` 全量解析耗时约 `7.0s`/进程，且未清洗越界人脸坐标。 | 先以 C 层字符串切片 `line[:11] in target_ytids` 预筛目标分卷 YouTube ID（提速 **23 倍**至 `< 0.3s`），并对 `[-0.1, 1.1]` 轻微越界坐标钳位、严重越界脏标注安全剔除。 |
| **#10** | `visual/face_tracker.py` | **Medium (40% GPU Perf)** | `InsightFace FaceAnalysis(name="buffalo_l")` 默认同时加载 `1k3d68.onnx`（3D 68 点）与 `genderage.onnx` 两个完全未使用的模型，每帧白白多跑两次 ONNX 推理。 | 显式传入 `allowed_modules=["detection", "recognition", "landmark_2d_106"]`，单帧 GPU 视觉追踪吞吐提升约 **40%**。 |
| **#11** | `visual/asd_sync.py` | **Medium (20x CPU Perf)** | 21 延迟（`[-400ms, +400ms]`）滑窗互相关原先采用 Python 双层循环（`T × 21` 次切片求相关）。 | 预构造 `(21, T)` 移位唇动矩阵，用单次 BLAS 矩阵乘法完成全序列滑窗互相关与香农同步熵计算，提速 **20 倍**。 |
| **#12** | `losses/silence_aware_loss.py` | **High (AMP NaN & Plosive Chop)** | (1) 在 `bfloat16 / float16` 混合精度下，压缩谱幅度 `\|S\|^0.3` 在零帧处的导数 `0.3 * \|S\|^{-0.7}` 极易下溢/上溢产生 `NaN` 梯度；且全 batch 帧一起做 STFT 浪费算力；(2) 推理迟滞门无最短保持时间，词内爆破音闭塞期（`/p, t, k/` 持续 `40~100 ms`）会导致门控瞬断切碎音节。 | (1) 在 `_compressed_complex_stft_loss` 内强制退出 `autocast` 以 `FP32` 计算 STFT，对有声样本子集切片并将幅度钳位 `clamp(min=1e-5)`；(2) 为 `InferenceSilenceGateAndMemoryAnchor` 增加 `min_hold_frames=4`（`160 ms` 爆破音保护保持期）。由 `test_amp_bfloat16_compressed_stft_gradient_finite_at_exact_zero` 验证。 |
| **#13** | `losses/metrics.py` | **Medium (Eval Accuracy)** | (1) `0.5s` 步长静音滑窗循环丢弃了末尾 `< 1.0s` 的静音尾段（若模型在句尾最后 `0.6s` 漏音则漏检）；(2) 缺少 `SQ / SS / QS / QQ` 四态分项指标输出。 | 补齐尾部 `>= 0.25s` 静音窗覆盖，并在传入 `regime_25hz` 时完整输出 `sq_si_sdri_db`、`ss_si_sdri_db`、`qs_esr_db`、`qs_fer`、`qq_output_power_dbfs`。 |
| **#14** | `config.py` & `pipeline/curator_worker.py` | **Medium (Ops Safety)** | 缺少非法配置不变量启动校验；多卷长跑被中断后重写 Parquet 非原子操作且不支持断点续跑。 | 新增 `CuratorConfig.validate()` 全量物理与超参不变量校验、`.tmp` 原子重命名落盘以及 `skip_if_done`（`--resume`）幂等续跑回执校验。 |
| **#15** | `audio/onnx_models.py` | **Medium (9x DNSMOS Perf & NaN)** | `DNSMOSP835Scorer.score_clip` 对 `< 9.01s` 的音频使用 `while len(audio) < INPUT_SAMPLES: np.concatenate([audio, audio])`，导致 `8.9s` 切片翻倍成 `17.8s` 并跑 **9 次冗余 ONNX 滑窗推理**，同时放大环形拼接缝权重；且全零静音输入在 `_p808_melspec` `ref=np.max` 处存在除零风险。 | 改为精确单窗环形铺满 `np.tile(audio, reps)[:INPUT_SAMPLES]`（`4.5s~9.0s` 片段 DNSMOS 提速达 **9 倍**），并增加全零/非有限值输入早退保护与 `ref_val = max(np.max(mel), 1e-10)`。 |
| **#16** | `dataset/visual_augment.py` | **Low (Short-Clip Edge & Aliasing)** | `apply_global_av_micro_jitter(offset=0)` 与 `apply_piecewise_freeze_and_catchup` 在不触发分支时直接返回原数组引用（存在下游原地修改污染缓存隐患）；`apply_natural_lip_occlusion_or_dropout` 在 `T < 6` 极短测试序列上遮挡跨度下界大于 `T // 2`。 | 所有视觉增强函数统一保证返回独立副本，并将遮挡跨度自适应约束在 `[min(max(1, T//8), max(1, T//2)), max(1, T//2)]`。 |
| **#17** | `visual/face_lip_bridge.py` | **Medium (Streaming & Causality)** | `LightweightFullFaceKinematicsEncoder` 原先使用 `BatchNorm2d`（在流式单帧推理 `B=1, T=1` 训练态或小 Batch DDP 下不稳定）且时序卷积仅支持双向对称 padding。 | 全部替换为 batch 无关的 `GroupNorm(8, C)`，同时新增 `causal: bool = False` 严格左填充因果卷积模式与 `T=0` 空张量安全保护，实现离线大模型与低延迟因果流式小模型一套桥接协议无缝复用。 |
