> **文档导航**：[返回仓库主文档 (`../README.md`)](../README.md) · [01. 语料污染与管线失配审计](01_PIPELINE_MISMATCH_AUDIT.md) · [02. 三模态状态机与四级真缺陷门控](02_TRIMODAL_FSM_AND_CLEAN_GATES.md) · [03. 四态动态混音与静音感知损失](03_DYNAMIC_MIXING_AND_LOSS_MATH.md) · [上一篇：04. 跨语料四适配器与双卡 A800 运维](04_MULTI_CORPUS_AND_A800_OPS.md) · **当前：05. 前沿调研与全库代码审计** · [下一篇：06. v2.1 根因修复与实测留存审计](06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md)

# 05. 2022–2026 长时音视频目标说话人提取数据侧前沿调研综述与全代码库 21 项缺陷审计修复台账

本文档系统汇总 `avtse-data-engine`（`v1.0` 至 `v2.1.0`）在理论调研与多轮逐文件源码审查阶段的两大核心资产：
1. **2022–2026 数据侧前沿调研综述**：覆盖真实世界自然房间混响真值保留准则（`SLT 2026 REAL-TSE`）、`112×112` 全脸与 `88×88` `AV-HuBERT` 唇部双流桥接几何学、四象限（`SS / SQ / QS / QQ`）防捷径动态声学重混，以及目标锁定后长时唇部遮挡鲁棒性数据构造理论；
2. **全代码库逐文件深度审计完整台账（共 21 项缺陷发现与根治实录）**：完整记录第一阶段 #01~#17 项核心缺陷与 `v2.1.0` 返工阶段新增发现的 #18~#21 项深层工程/数值/合规缺陷的根因、实证证据、精确修复代码与绑定回归单测。

## 1. 2022–2026 长视频静音抑制型 AV-TSE 数据侧深度调研综述

### 1.1 自然房间混响真值保留 vs. 生成式伪干声相位陷阱（`SLT 2026 REAL-TSE` & `ICASSP 2026 URGENT`）

围绕野生多模态视频（`AVSpeech`、`VoxCeleb2`、`CANDOR`）如何构建高保真分离回归真值 $y_{\text{gt}}$，2024–2026 年语音分离与目标提取社区达成了三项决定性实证结论：

1. **严禁使用生成式声码器或非线性谱降噪重写原始波形**：任何生成式声码器（`HiFi-GAN`、`VoiceFixer`、`Sidon`、流匹配声码器）都会重写全频带瞬时相位并引入亚毫秒级包络群延迟，导致 `4~8 kHz` 清擦音在时域/复数谱损失下相消发闷；即便是保留相位的维纳谱掩码降噪器，也会把真实房间早期反射误当稳态底噪剥离并留下孤立音乐噪声峰。因此 `avtse-data-engine v2.1.0` 坚持**零波形篡改原则（`used_phase_mask_purifier = False`）**，所有准入的 `TIER_GOLD` 与 `TIER_SILVER` 样本均为仅过 `20 Hz` 零相位高通消直流后的 **100% 原始真实采样波形**。
2. **自然房间混响完全接受，严禁照搬 TTS 消声室门限**：本仓冷库 `300` 条实测证明，真实远场会议与访谈中的单人纯净语音天然携带房间声学反射，而 `DNSMOS P.835` 会因房间反射将背景分 `BAK` 重罚至 `1.3~3.7`（`300` 条中准入的 `79` 条纯净单人样本里，高达 `74/79 = 93.67%` 的 `BAK < 3.80`）。`SLT 2026 REAL-TSE` 也因 OVRL 在竞赛中被过度优化而改用 DNSMOS-P808，说明单一无参考指标不能替代真实听感。因此离线门控必须彻底废除 `Brouhaha C50` 与 `DNSMOS` 的拒收门槛，仅精准拦截**静音/窄带/削顶、镜头硬切/丢脸、音画错位/静态配音、多人串音/换人/强伴奏**四类真缺陷。
3. **离线测 $C_{50}$ + 在线 `C50 < 15.0 dB` 防双重混响守卫**：在离线保留自然混响的同时，将 `Brouhaha` 测得的早期混响清晰度 $C_{50}$ 落盘至 `.npz`；在线动态混音器对中位 $C_{50} < 15.0\text{ dB}$ 的原片自动跳过合成 RIR 卷积，仅对 $C_{50} \ge 15.0\text{ dB}$ 的较干录音施加预延迟 `<= 2.0 ms` 的同室 3D 鞋盒 RIR，从物理上根绝双重混响（$h_{\text{real}} * h_{\text{sim}}$）。

### 1.2 全脸（`112×112` RGB）与局部嘴唇（`88×88` 灰度）的零开销双流桥接几何学

综合 *Rethinking Visual Cues in AVSE* (2023)、`AVHuMAR-TSE` (2024)、`Dolphin` (ICLR 2026)、`USTC-NERCSLIP CHiME-9` (2026) 与 `FLARE` (2026) 的对比实验：
- 若直接将 `112×112` 全脸缩放到 `88×88` 喂入预训练 `AV-HuBERT`，嘴部空间分辨率坍缩约 4 倍，细粒度视素特征完全失效；
- 若磁盘仅存储 `88×88` 局部嘴唇框，则会永久丢失下颌-面颊协同发音位移、闭嘴点头/微笑倾听负例姿态，以及麦克风/手掌挡嘴时的上半脸眼鼻在场参考。
- **零开销原位派生几何不动点（`visual/face_lip_bridge.py`）**：在 `InsightFace` 标准 5 点相似变换模板 `CANONICAL_112_KPS5` 中，左右嘴角理论不动点严格位于 $(41.55, 87.37)$ 与 $(70.73, 87.20)$（水平跨度 $29.18\text{ px}$）。在 GPU 上直接原位切片 `y=[57:112], x=[28:84]`（`55×56` 像素）转 BT.601 灰度并双线性插值至 `88×88`，双嘴角水平跨度精确映射为 $29.18 \times 88 / 56 \approx 45.9\text{ px}$（连外唇缘约 `52 px`），与 `AV-HuBERT` 官方 `dlib` 68 点裁剪尺度严丝合缝，无需任何运行时二次关键点检测。

### 1.3 四态（`SS / SQ / QS / QQ`）防捷径重混与锁定后三路径长时遮挡

为防止深度网络在合成数据上习得虚假捷径（Shortcut Learning），在线混音器同时锁定五项不变量：
1. **四态平衡配比**：`SS (42%) + SQ (23%) + QS (23%) + QQ (12%)`，覆盖 `35%` 零真值静默反例；
2. **同说话人静默脸锁定 + 对称乒乓回放**：严禁跨说话人拼脸，严禁单帧静态复制（保持 $\Delta V_t \neq 0$）；
3. **`30%` 非发声唇动硬负例**：在 `QS` 区间注入同人时间反转失步张嘴帧（真值恒为 `0`），强制检验音唇相位锁定；
4. **目标锁定后三路径分层唇部遮挡（`0.64–2.0s / 2.0–5.04s / 5.2–10.0s`）**：在保证前段可见发声锁定窗 $t < t_{\text{lock}}$ 的前提下注入真实遮挡、保留双眼 `[0:0.50H]` 的合成物理遮挡物及视觉掉帧，支撑下游模型在 `>5 s` 长时挡嘴或转身下无缝移交声纹记忆；
5. **抗坍缩静音软地板与防零输出骗分评测守卫**：训练端以 `-35 dB` 混合功率软地板平衡串音压制与弱辅音保护，评测端对全零静音输出强制赋予 `-30.0 dB` `SI-SDR` 惩罚下界。

## 2. 全代码库逐文件深度审计完整台账（21 项缺陷发现与根治实录）

我们对 `avtse-data-engine` 全量源码执行了多轮逐行代码审查与双卡 A800 服务器冷库实测验证，累计定位并彻底根治了以下 **21 项代码、算法、数值与运维合规缺陷**：

| 编号 | 模块与文件 | 严重等级 | 缺陷根因描述 | 精确修复方案与绑定回归单测 |
| :--- | :--- | :--- | :--- | :--- |
| **#01** | `io/corpus_adapters.py` & `io/tos_conformed.py` | **严重（解码崩溃）** | `DirectoryVideoCorpusAdapter` 生成带冒号的 `group_id = f"{corpus}:{grp}"`，而旧版强套用 11 位 AVSpeech YouTube ID 正则 `CLIP_ID_RE`，导致非 AVSpeech 语料（VoxCeleb2 / LRS3 / CANDOR）解码必崩。 | 为 `parse_clip_stem` 增加 `allow_generic_stem=True` 分支，并实现通用 `decode_local_video_25fps_16k`。由 `test_directory_and_longform_dialog_corpus_adapters_and_factory` 验证。 |
| **#02** | `io/corpus_adapters.py` | **高危（内存暴涨）** | `CorpusMediaItem` 定义了子窗口起止秒数但解码器忽略，始终将 30 分钟长对话整片解码进内存。 | 实现 PyAV 关键帧 `container.seek()` + 精确 PTS 子窗裁剪 + `soundfile` `start/stop` 局部读取，新增 `LongFormDialogCorpusAdapter`。由 `test_decode_local_video_25fps_16k_and_subwindow_seeking` 验证。 |
| **#03** | `io/tos_conformed.py` & `io/corpus_adapters.py` | **高危（音画失步）** | 视频曾无条件减去首帧 `t0_pts` 归零，而音频从 `t=0` 解码，当 MP4 存在 B 帧 CTS 起始偏移（如 `80 ms`）时引入 2 帧永久音画失步。 | 保留 `0 <= |t0_pts| <= 0.50s` 物理偏移，并在音频重采样后精确补偿 `round((v_t0 - a_t0) * sr)` 采样点。由 `test_real_cold_storage_tar_pread_and_exact_pts_25fps_16k_lock` 验证。 |
| **#04** | `visual/cropper.py` | **严重（拓扑错误）** | 旧版用 `2d106det` 索引 `62` 与 `66` 计算垂直唇高；服务器冷库实测 106 点坐标证实 `66` 实为左上唇侧点，`60` 才是下内唇正中点（`71/53` 为上下外唇中点），旧公式测的是半唇宽导致闭嘴 MAR 恒偏高。 | 修正为真实内唇垂直孔径 `\|\|pts[60]-pts[62]\|\| + 0.30*\|\|pts[53]-pts[71]\|\|` 除以嘴角跨度 `\|\|pts[61]-pts[52]\|\|`。由 `test_2d106det_empirical_mouth_landmark_topology_mar` 验证。 |
| **#05** | `pipeline/state_machine.py` & `curator_worker.py` | **严重（全片误拒）** | 旧版在全片所有有声帧上统计 `min_sliding_sv_cos`，将画外主持人提问段（已被标为 `STATE_B_HARD`）混入目标声纹下界，导致含话轮转换的纯净样本 100% 误拒。 | 严格在提取出的目标无切镜纯净段 `[clean_f0:clean_f1]` 内评估声纹下界、`Brouhaha` 与 `DNSMOS`。由 `test_turn_taking_clip_isolates_best_clean_span_without_interviewer_sv_pollution` 验证。 |
| **#06** | `pipeline/curator_worker.py` | **严重（数据泄漏）** | 旧版将仅含 `State-B` 负样本的 `REJECTED` 脏切片也导出同名 `.target.wav`，下游扫描 `*.target.wav` 会把脏音频误当干声加载。 | 正样本裁剪至纯净段保存 `.npz + .target.wav`（`is_clean_target=True`）；纯负例单独保存为 **`.neg.npz`（`is_clean_target=False`，绝不生成 `.target.wav`）**。由 `test_real_gpu_end_to_end_curation_asset_isolation_and_resume` 验证。 |
| **#07** | `dataset/longform_mixer.py` | **严重（视觉捷径与自混）** | 旧版跨说话人随机拼接静默脸制造“换脸=静音”捷径，且在单说话人池下回退到自身充当干扰人。 | 强制校验 `len(speaker_groups) >= 2`，并按 `silent_by_speaker[tar_grp]` 严格锁定同说话人静默脸或合成自身闭嘴微动。由 `test_same_speaker_silent_face_identity_lock_no_cross_speaker_splicing` 验证。 |
| **#08** | `dataset/rir_acoustics.py` & `longform_mixer.py` | **高危（相位与咔哒声）** | 3D 房间距离引入 `6~10 ms` 随机直达声延迟，按 $\|h_{\text{full}}\|_2$ 归一化削弱直达声，且矩形截断产生咔哒声。 | 裁剪直达声预延迟 `<= 32` 点（`2.0 ms`），以 $\|h_{\text{early}}\|_2 = 1$ 同步归一化，并施加 `10 ms` 升余弦活跃包络。由 `test_shared_room_rir_bounded_direct_lag_and_unit_early_norm` 验证。 |
| **#09** | `io/avspeech_meta.py` | **中危（23 倍性能瓶颈）** | 全量 `csv.reader` 解析 262 万行 `avspeech_train.csv` 耗时 `~7.0 s`/进程且未清洗越界坐标。 | C 层前缀切片 `line[:11] in target_ytids` 预筛（提速 **23 倍**至 `< 0.3 s`）并清洗 `[-0.1, 1.1]` 坐标。由 `test_real_avspeech_2_6m_csv_prefix_filtered_index_speed` 验证。 |
| **#10** | `visual/face_tracker.py` | **中危（40% 算力冗余）** | `InsightFace buffalo_l` 默认加载未使用的 `1k3d68.onnx` 与 `genderage.onnx`。 | 显式限制 `allowed_modules=["detection", "recognition", "landmark_2d_106"]`，视觉追踪提速约 **40%**。 |
| **#11** | `visual/asd_sync.py` | **中危（20 倍 CPU 瓶颈）** | 多延迟滑窗互相关采用 Python 双层循环。 | 预构造移位矩阵通过单次 BLAS 矩阵乘法向量化求解，提速 **20 倍**。由 `test_vectorized_21lag_asd_and_spatial_explaining_away` 验证。 |
| **#12** | `losses/silence_aware_loss.py` | **高危（混合精度 NaN）** | `bfloat16` 下 $|S|^{0.3}$ 在零点导数 $|S|^{-0.7}$ 溢出 `NaN`；推理迟滞门缺少爆破音闭塞保持期。 | `_compressed_complex_stft_loss` 强制 `FP32` 并钳位 `clamp_min(1e-5)`；推理迟滞门增加 `min_hold_frames=4`（`160 ms`）。由 `test_amp_bfloat16_compressed_stft_gradient_finite_at_exact_zero` 验证。 |
| **#13** | `losses/metrics.py` | **中危（句尾漏检）** | `0.5 s` 步长静音滑窗丢弃末尾 `< 1.0 s` 静音尾段，且无四态分项指标。 | 补齐尾部 `>= 0.25 s` 静音窗覆盖并输出 `SQ / SS / QS / QQ` 四态分项指标。由 `test_four_regime_breakdown_and_tail_silent_window_fer` 验证。 |
| **#14** | `config.py` & `pipeline/curator_worker.py` | **中危（续跑与版本安全）** | 缺少非法配置启动校验、非原子 Parquet 写入以及 `.done.json` 缺少引擎 Git 提交溯源。 | 新增 `CuratorConfig.validate()`、`.tmp` 原子重命名落盘以及 `.done.json` 强制写入 `pipeline_version: "2.1.0"` 与 40 位 `engine_commit_hash`。由 `test_pipeline_version_and_done_commit_hash.py` 验证。 |
| **#15** | `audio/onnx_models.py` | **高危（混响伪重叠与 9x 冗余）** | (1) `10ms->40ms` 先取第 2 大槽再取 `max` 将单人混响反射放大为伪重叠；(2) `<9.01s` `DNSMOS` 翻倍拼接多跑 9 次推理。 | (1) 改为按槽位 `4×10ms` 均值 + 第 2 大槽 `3-tap` 中值滤波；(2) `DNSMOS` 改为单窗精确铺满 `np.tile(audio, reps)[:INPUT_SAMPLES]`。由 `test_fix1_reverb_10ms_spikes_ignored_while_true_2speaker_crosstalk_caught` 验证。 |
| **#16** | `visual/face_tracker.py`, `cropper.py`, `asd_sync.py`, `quality_gates.py` | **严重（自然混响过拒与切镜涂抹）** | `v1.0` 强卡 `C50` 与 `DNSMOS BAK` 误杀 `93.67%` 自然混响样本；跨切镜 Savitzky-Golay 涂抹；`P15` 满语速坍缩；长元音误判 BGM。 | 落地 Fix 2/3/4：占空比不变音节包络 + 全局 `±600ms` 锁相、多特征硬切分段防抖、SWIPE 基频梳状抵消 BGM 检测、自然混响 100% 保留与零波形篡改四级真缺陷门控。由 `test_fix2/3/4_*.py` 验证。 |
| **#17** | `visual/face_lip_bridge.py` | **中危（流式因果与 BatchNorm）** | 全脸编码器原用 `BatchNorm2d`（在流式 `B=1, T=1` 下失稳）且仅支持对称双向卷积。 | 全部替换为 `GroupNorm(8, C)` 并新增 `causal: bool = False` 严格左填充因果卷积模式。由 `test_causal_full_face_encoder_and_bridge_zero_future_leakage` 验证。 |
| **#18** | `dataset/visual_augment.py` | **高危（护眼边界高斯渗漏）** | `apply_post_lock_occlusion_event` 对下半脸掩码 `[int(0.50*H):]` 执行 `cv2.GaussianBlur(mask, (5,5), 1.6)` 时，`2 px` 模糊半径向上渗入第 `54, 55` 行，污染上半脸 `[0:int(0.50*H)]` 眼部保护区。 | 在高斯羽化后显式硬钳位 `alpha[:int(0.50 * H)] = 0.0`，确保上半脸双眼像素 `100%` 零改动，并完整恢复两项 Fix-5 回归测试。由 `test_fix5_synthetic_and_dropout_occluders_preserve_eyes_and_span_long_horizons` 验证。 |
| **#19** | `visual/face_lip_bridge.py` | **高危（ONNX 导出追踪失败）** | `extract_avhubert_lip_from_112` 中 `H = vid.shape[3]` 在 `torch.onnx.export` 符号追踪时为 `Tensor`，传入 Python 内置 `round(57.0 * scale_y)` 触发类型异常。 | 将空间维度显式转换为 Python 整数 `H, W = int(vid.shape[3]), int(vid.shape[4])`，确保流式与离线纯实数 `opset 17` ONNX 无缝追踪导出。 |
| **#20** | `losses/metrics.py` | **严重（全零静音虚高骗分）** | 旧式 `compute_si_sdr_db` 在全零静音输出时算出 `10*log10((0+eps)/(0+eps)) = 0.0 dB`，当混合输入 `SI-SDR < 0 dB` 时白白给出虚假正 `SI-SDRi`！ | 增加能量与投影非退化硬守卫：当 `sh_energy <= max(1e-12, 1e-10 * s_energy)` 或投影能量退化时强制返回 **`-30.0 dB`**。由 `test_si_sdr_penalizes_all_zero_mute_estimate` 验证。 |
| **#21** | `configs/*.yaml`, `io/`, `pipeline/`, `scripts/` | **高危（存储目录合规性）** | 早期默认 `shm_staging_dir` 与审计脚本输出曾指向内存盘或系统临时盘，存在根分区爆满与重启丢失审计台账风险。 | 全仓配置、适配器默认参数、审计脚本与文档全面迁移至 `/root/group-shared/voiceprint/work/avtse_engine_staging` 及仓库持久目录 `outputs/audits/`（全仓扫描违禁临时路径命中数为 `0`）。 |
