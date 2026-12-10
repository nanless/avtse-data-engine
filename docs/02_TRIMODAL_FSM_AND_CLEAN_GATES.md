> **文档导航**：[返回仓库主文档 (`../README.md`)](../README.md) · [上一篇：01. 语料污染与管线失配审计](01_PIPELINE_MISMATCH_AUDIT.md) · **当前：02. 三模态状态机与四级真缺陷门控** · [下一篇：03. 四态动态混音与静音感知损失](03_DYNAMIC_MIXING_AND_LOSS_MATH.md) · [04. 跨语料四适配器与双卡 A800 运维](04_MULTI_CORPUS_AND_A800_OPS.md) · [05. 前沿调研与全库代码审计](05_DEEP_RESEARCH_AND_CODE_AUDIT.md) · [06. v2.1 根因修复与实测留存审计](06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md)

# 02. 零漂移流式解码、分段刚性视觉追踪、三模态 25Hz 仲裁状态机与 `v2.1.0` 四级真缺陷门控规范

本白皮书与 `src/avtse_curator/io/`、`src/avtse_curator/visual/`、`src/avtse_curator/audio/` 及 `src/avtse_curator/pipeline/` 生产源码逐行严格对齐，完整定义 `avtse-data-engine` `v2.1.0` 离线多模态提纯引擎的物理时钟对齐、视觉追踪与切镜分段防抖、混响免疫声学前端、25Hz 8 态联合仲裁有限状态机（FSM）以及自然混响无损保留四级真缺陷准入漏斗。

```mermaid
flowchart TD
    IN["输入媒体对 (MP4 视频 + WAV/内嵌音轨) + 可选首帧锚点 (face_x, face_y)"] --> DEC["decode_local_pair_25fps_16k: PTS 二分最近邻映射 25.0fps + B帧 CTS 偏移采样级补偿 (1 帧 = 640 点)"]
    DEC --> V1["track_target_and_competitors: InsightFace 三子网推理 + 重叠框余弦去重 + 首段 <=0.28 锚点原型锁定 + Viterbi 防串人解码"]
    V1 --> V2["detect_visual_cuts_and_jumps: 64x64 YCrCb MAD + 16-bin 巴氏距离 + 框中心/面积/身份余弦跳变 -> cut_before_frame"]
    V2 --> V3["extract_stabilized_visual_track: 无切镜连续段内 9帧2阶零相位 Savitzky-Golay 上脸防抖 -> 112x112 RGB + 2d106det MAR + 真实遮挡分类"]

    DEC --> A1["Nemotron3Diarizer25Hz: 10ms 8槽概率 -> 4x10ms 槽位均值 -> 第1大槽 P_vad & 第2大槽 3点中值滤波 P_ovl (混响伪尖峰衰减 4 倍)"]
    V3 --> A2["score_multicontext_asd_and_sync: 150-3800Hz 语音频带 + 0.25-9.0Hz 音节调制包络 + 全局 ±15帧互相关锁相 + 竞争脸抑制"]
    A1 --> A3["compute_two_pass_voiceprint_trajectory: Pass-1 白金声纹自举 + Pass-2 有声宏岛双尺度 (30f 基线 / 15f 跨人否决) ReDimNet2-Plus 余弦轨迹"]
    A2 --> A3
    A3 --> FSM["run_trimodal_25hz_fsm: 25Hz 8态路由 (含 S_sv < 0.34 声纹一票否决捕获硬负例 + ±3帧发音预备保护领)"]
    FSM --> SEG["extract_best_cutfree_clean_segment: 无切镜段内桥接呼吸停顿、剥离首尾串音、保留锁定后 >=0.8s STATE_C_OCCLUDED 转身/挡嘴持续独白"]
    SEG --> GATE["evaluate_five_stage_clean_gates: 四级真缺陷门控 (自然混响 100% 保留, 绝不卡 C50/DNSMOS, used_phase_mask_purifier=False)"]
    GATE -->|"通过且满足 8 项高标"| GOLD["TIER_GOLD: .npz + .target.wav (20Hz 零相位高通原始波形)"]
    GATE -->|"通过但未满高标"| SILV["TIER_SILVER: .npz + .target.wav (20Hz 零相位高通原始波形)"]
    GATE -->|"存在真缺陷但 State-B >= 10帧"| NEG["物理隔离负例: .neg.npz (无 .target.wav)"]
```

## 1. 零累积漂移物理时钟锁定（`25.0 fps` + `16,000 Hz`）

野生网络视频帧率横跨 `23.976 / 24 / 25 / 29.97 / 30 / 60 fps` 及手机可变帧率（VFR），且容器普遍存在音视频起始时间戳偏移。`io/tos_conformed.py::decode_local_pair_25fps_16k` 与 `io/corpus_adapters.py::decode_local_video_25fps_16k` 强制执行三项底层约束：

1. **整数采样比不变量**：全局固定 $f_v = 25\text{ fps}$（帧周期 $40.0\text{ ms}$）与单声道 $f_a = 16000\text{ Hz}$，每帧视频严格锁定整数 $N_{\text{spf}} = 16000 / 25 = 640$ 个采样点，从根源消除小数帧移累积漂移。
2. **MP4 B 帧 CTS 起始偏移补偿**：记录首帧视频 PTS 时间 $t_{v,0}$ 与首帧音频 PTS 时间 $t_{a,0}$。当 $|t_{v,0} - t_{a,0}| \le 0.50\text{ s}$ 时，在音频重采样至 `16 kHz` 后精确裁剪或前补零 $\Delta n = \mathrm{round}((t_{v,0} - t_{a,0}) \cdot 16000)$ 个采样点；仅当 $|t_{v,0}| > 0.50\text{ s}$（广播流未归零传输时钟）时执行时钟原点归零。
3. **只读冷库字节直读与项目持久暂存区周转**：对 `AVSpeech conformed` 161 卷 `.tar` 冷库归档，解析 `.members.jsonl.gz` 字节偏移与大小，通过无锁 `os.pread()` 将单对媒体读入项目配置的持久暂存目录 `paths.shm_staging_dir`（默认 `/root/group-shared/voiceprint/work/avtse_engine_staging`，严禁使用系统临时目录或内存盘），逐条校验 SHA-256，解码完毕后立即在 `finally` 块中销毁暂存文件句柄。

## 2. 锚点锁定 Viterbi 追踪、镜头硬切检测与分段零相位刚性防抖

### 2.1 精简三子网人脸检测与锚点二状态 Viterbi 防串人追踪（`visual/face_tracker.py`）

- **精简三模块 GPU 推理**：`MultiFaceDetector` 显式向 `InsightFace FaceAnalysis(name="buffalo_l")` 传入 `allowed_modules=["detection", "recognition", "landmark_2d_106"]`，剔除未使用的 `1k3d68.onnx` 与 `genderage.onnx`，单帧 GPU 吞吐提升约 `40%`。同帧候选框满足 $\text{IoU} \ge 0.45$ 或 $(\text{IoU} \ge 0.20 \land \cos(\mathbf{e}_a, \mathbf{e}_b) \ge 0.92)$ 时保留高置信框去重。
- **起始锚点锁定与 Viterbi 动态规划**：若语料提供 `(face_x, face_y)`，在前 `25` 帧内检索归一化中心距离 `<= 0.28` 的最优框锁定目标身份原型 $\mathbf{p}$（无外部锚点语料则在前 `15` 帧按置信度×面积中心先验锁定主脸）。随后在每帧候选集与扩展缺失态上运行全局 Viterbi 动态规划：当相邻帧 $\text{IoU} < 0.15$ 且身份余弦 $< 0.65$ 时施加切换惩罚 `viterbi_switch_penalty = 0.35`，回溯后剔除与原型余弦 `< 0.35` 的伪匹配帧（置为目标不在场），并将每帧其余同框人脸完整存入 `competitor_detections`。

### 2.2 多特征镜头硬切检测与无切镜分段 Savitzky-Golay 防抖（`face_tracker.py` & `cropper.py`）

- **镜头硬切与框突变检测（`detect_visual_cuts_and_jumps`）**：若跨镜头跳切直接施加双向滤波，切镜前后两处不同位置的人脸框会被插值拉出数帧“半空漂移幽灵框”。算法将全片缩至 `64×64` `YCrCb` 色彩空间，联合四类突变信号判定帧前切镜布尔向量 `cut_before_frame[t]`：
  1. 帧间三通道加权平均绝对差分 $\text{MAD}_t = 0.50|\Delta Y| + 0.25|\Delta Cr| + 0.25|\Delta Cb|$ 超过全片中位数动态倍数且绝对值超阈值；
  2. 16-bin 归一化直方图巴氏距离（Bhattacharyya Distance）发生显著分布跃迁；
  3. 相邻可见帧目标框中心归一化位移 $d_{xy}(t) > 0.22$ 或框面积突变比 $\max(A_t/A_{t-1}, A_{t-1}/A_t) > 2.4$；
  4. 切镜前后局部身份余弦骤降。
- **分段零相位刚性上脸防抖与 `112×112` 裁剪（`extract_stabilized_visual_track`）**：按 `target_present` 与 `cut_before_frame` 将轨迹切分为互不跨切镜的连续可见子段（`iter_cutfree_visible_segments`）。在每个子段内部（长度 $\ge 5$ 帧时自适应奇数窗长 $\le 9$ 帧、2 阶多项式）**仅对上脸刚性 5 点（双目、鼻尖及嘴角刚性锚点）**执行双向零相位 Savitzky-Golay 平滑，求解相似变换矩阵映射至 `CANONICAL_112_KPS5` 裁剪 `112×112` 全脸 RGB；**绝不平滑 `2d106det` 内外唇缘关键点**（保留 `/p, b, m/` 单帧爆破闭合），目标缺失帧严格填全零黑帧。

### 2.3 `2d106det` 实证唇动拓扑、离线真实遮挡挖掘与 `112×112 -> 88×88` 双流桥接

1. **`2d106det` 实证校准 MAR 公式**：基于冷库真实样本 106 点实测拓扑，左/右外嘴角为 `52 / 61`，上/下内唇正中点为 `62 / 60`，上/下外唇正中点为 `71 / 53`：

   $$\text{MAR}_t = \frac{\|\mathbf{p}_{t,60} - \mathbf{p}_{t,62}\|_2 + 0.30\,\|\mathbf{p}_{t,53} - \mathbf{p}_{t,71}\|_2}{\|\mathbf{p}_{t,61} - \mathbf{p}_{t,52}\|_2 + 10^{-6}}$$

2. **离线四象限肤色与偏航真实遮挡分类（`_detect_crop_lip_occlusion`）**：在 `112×112` 对齐全脸上：(a) 计算鼻尖至左右外眼角水平距离不对称比 $\frac{|d_L - d_R|}{d_L + d_R + 10^{-5}} > 0.64$ 识别大幅偏航转身（`occlusion_type = 3 [turn_away]`，`severity = 1.0`）；(b) 提取双颊洁净肤色区均值 $\mu_{\text{skin}}$，对比嘴部四象限色块的 L1 色差（$\ge 44.0$）与块内低纹理平坦度：当 $\ge 3$ 个象限被异色物体（麦克风、水杯、口罩、手掌）覆盖时标为 `full_occlusion (2)`（`severity = 0.92`，并仅用双目+鼻尖上半脸 3 点重新求解仿射变换以防遮挡物拉偏嘴角关键点），当 `1~2` 个象限被覆盖时标为 `half_occlusion (1)`（`severity = 0.52`）。
3. **GPU 原位派生 `88×88` `AV-HuBERT` 唇部流（`face_lip_bridge.py`）**：直接切片 `y=[57:112], x=[28:84]`（显式 `int(...)` 尺寸转换确保 ONNX 静态/动态导出零追踪张量类型错误），转 BT.601 灰度双线性缩放至 `88×88`，对非黑屏帧执行 `(x - 0.421) / 0.165` 归一化，对黑屏缺失帧保持严格 `0.0`；并行 `LightweightFullFaceKinematicsEncoder` 全程采用 batch 无关的 `GroupNorm(8, C)` 并支持 `causal=True` 左填充严格因果流式推理。

## 3. 混响免疫声学前端、音节调制锁相与 25Hz 三模态联合仲裁状态机

### 3.1 混响免疫型 `Nemotron-3` 重叠池化（`audio/onnx_models.py`）

`Nemotron3Diarizer25Hz` 输出 `10 ms` 帧移、8 说话人槽位激活概率矩阵 $P \in [0, 1]^{4T \times 8}$。`pool_10ms_probs_to_25hz_vad_and_overlap` 执行三步混响脱敏池化：
1. 将时间轴重塑为 `(T, 4, 8)`，**先沿同一说话人槽位做 `4 × 10 ms` 帧内均值** $\bar{P}_{t, s} = \frac{1}{4}\sum_{r=0}^{3} P_{4t+r, s}$（单人房间混响尾音在相邻槽位产生的 `10 ms` 瞬时散射毛刺立即被平均衰减 4 倍）；
2. 对每个 `40 ms` 帧的 8 个槽位降序排列 $\bar{P}_{t,(1)} \ge \bar{P}_{t,(2)} \ge \dots \ge \bar{P}_{t,(8)}$，取首位 $\bar{P}_{t,(1)}$ 为帧级语音活动度 $P_{\text{vad}}(t)$；
3. 对次席槽位 $\bar{P}_{t,(2)}$ 施加 **`3-tap`（`120 ms`）一维中值滤波**得到多人重叠概率 $P_{\text{ovl}}(t)$，在彻底滤除孤立房间反射伪峰的同时，对持续 `>= 80~120 ms` 的真实双人重叠串音保持 100% 检出灵敏度。

### 3.2 占空比不变音节调制包络与全局 `±15` 帧（`±600 ms`）锁相（`visual/asd_sync.py`）

1. **语音频带起始增强音节调制包络**：先滤出 `[150, 3800] Hz` 核心人声共振峰频带，计算 `25 Hz` 对数能量并融合正半波起始跳变增益（Onset Enhancement），再经过 `[0.25, 9.0] Hz` 零相位带通提取音节开合包络（以 `P90` 高能量分位和调制幅度 `mod_p80` 自适应标定，在 `95%` 满语速连续独白或带长停顿对话下均不发生阈值坍缩）。
2. **未整流口型孔径与全局互相关判别**：视觉端组合未整流连续孔径曲线 $v(t) = \text{MAR}(t) + O_{\text{dark}}(t)$（保留张嘴与闭嘴的完整相位极性）。在全片有声可见支撑集上计算 `[-15, +15]` 帧（`[-600 ms, +600 ms]`）归一化互相关分布：
   - 若峰值延迟 $|\tau^*| \ge 4$ 帧（`>= 160 ms`）且峰值显著高于零延迟邻域（$\tau \in \{-2,-1,0,+1,+2\}$），置 `av_desync_detected = True` 并记录 `global_av_lag_frames = \tau^*`；
   - 若有声期间口型动态调制极微弱（孔径四分位距与帧间速度低于生理发声下限），置 `static_lip_voiceover = True`（精准拦截静态人物配音与 PPT/B-roll 画面）；
   - 同时融合局部滑窗零延迟锁相度 $P_{\text{sync}}(t)$ 与同框竞争人脸空间排他抑制计算目标活跃说话人后验 $P_{\text{asd}}(t)$。

### 3.3 双尺度有声宏岛声纹轨迹与 25Hz 8 态仲裁状态机（`pipeline/state_machine.py`）

1. **两阶段白金声纹自举与双尺度有声宏岛一致性（`compute_two_pass_voiceprint_trajectory`）**：
   - **Pass 1**：筛选满足 $M_{\text{vis}}=1 \land P_{\text{vad}} \ge 0.65 \land P_{\text{ovl}} < 0.18 \land P_{\text{asd}} \ge 0.65 \land P_{\text{asd,other}} < 0.20 \land P_{\text{sync}} \ge 0.52$ 的高纯帧（允许拼接同一切片内多个短语，累计达 `platinum_min_dur_s = 1.2 s`），提取 L2 归一化 `192` 维 `ReDimNet2-Plus` 白金声纹锚点 $\bar{\mathbf{v}}_{\text{plat}}$；
   - **Pass 2**：将有声帧桥接 `<= 25` 帧（`1.0 s`）安静呼吸停顿组成无静音稀释的有声紧凑流，在 **`30` 帧（`1.2 s`）稳态基线窗**上计算逐帧声纹余弦 $S_{\text{sv}}(t)$，并辅以 **`15` 帧（`0.6 s`）短窗跨人突变否决器**（精准揪出零停顿或停顿后紧接换人插话，且不被单句末尾微弱气音误导）。
2. **8 态帧级路由、声纹一票否决与 `±120 ms` 保护领（`run_trimodal_25hz_fsm`）**：
   - `STATE_A_CLEAN (1)`：目标在场且 $P_{\text{vad}} \ge 0.55 \land P_{\text{ovl}} < 0.28 \land P_{\text{asd}} \ge 0.48 \land P_{\text{sync}} \ge 0.44 \land S_{\text{sv}} \ge 0.46$（闭合 `<= 3` 帧词内爆破音间隙，剔除 `< 5` 帧孤立毛刺）；
   - `STATE_A_OVERLAP (2)`：目标发声同时 $P_{\text{ovl}} \ge 0.28$；
   - `STATE_B_STATIC (3)` / `STATE_B_HARD_STILL (4)` / `STATE_B_HARD_MOTION (5)`：当单人语音活跃（$P_{\text{vad}} \ge 0.45$）但**目标声纹一票否决（$S_{\text{sv}} < 0.34$）**或同步否决（$P_{\text{sync}} < 0.32 \land S_{\text{sv}} < 0.44$）时，若目标唇动速度 $\ge 0.015$ 即归入黄金硬负例 `STATE_B_HARD_MOTION`；
   - `STATE_C_OCCLUDED (6)`：目标短暂转身出画（$M_{\text{vis}}=0$），但 $P_{\text{vad}} \ge 0.55 \land P_{\text{ovl}} < 0.25 \land S_{\text{sv}} \ge 0.58$ 证实同一目标人仍在连续独白；
   - `STATE_QUARANTINE (7)`：所有 `State A / C` 区间向两侧膨胀 `guard_collar_frames = 3`（`±120 ms`），将落入其中的相邻 `State B` 边界帧降级隔离，保护发音预备张口帧不被误当静默负例。
3. **无切镜多短语与锁定后遮挡独白段提取（`extract_best_cutfree_clean_segment`）**：
   在 `cut_before_frame` 切出的每个连续单镜头内部，自动桥接同说话人句间安静呼吸停顿（停顿期内无旁人发声且无高重叠），修剪首尾串音污染帧，并**允许在前面已有充足 `STATE_A_CLEAN` 可见锁定语音的前提下并入后续 `>= 20` 帧（`0.80 s`）的 `STATE_C_OCCLUDED` 转身/遮挡持续独白**，实现真实锁定后遮挡正样本的无损回收。

## 4. SWIPE 梳状抵消伴奏检测与 `v2.1.0` 四级真缺陷准入漏斗

### 4.1 SWIPE 人声基频梳状抵消多音伴奏检测（`audio/dsp.py`）

`estimate_bgm_accompaniment_enr_db` 对有声帧功率谱执行三步解耦：首先在 `f0 ∈ [85, 341) Hz` 候选集上以 SWIPE 余弦谐波核追踪每帧主说话人基频 $f_0(t)$；随后在频域建立围绕 $k \cdot f_0(t)$（$k = 1, 2, \dots$）的人声谐波阻带掩码挖除目标人声自身泛音脊；最后对残余谱沿时间轴做中值持续滤波提取非人声稳态乐器/和弦谐波能量与总语音能量之比（dB），彻底消除了长元音与房间混响引发的伴奏误报。

### 4.2 四级真缺陷门控与无损金/银池分级全表（`pipeline/quality_gates.py`）

`evaluate_five_stage_clean_gates` 先对输入音频执行 `20.0 Hz` 4 阶零相位巴特沃斯高通滤波（`apply_20hz_highpass`），**不施加任何 `brouhaha_c50_db` 或 `DNSMOS` 拒收条件，不调用任何波形净化器（`used_phase_mask_purifier` 恒为 `False`）**，严格按以下规则裁决：

| 门控阶段 / 等级 | 检查指标与函数变量 | 拒收 / 晋升精确布尔条件（`configs/default.yaml`） | 产出标签 / 结果 |
| :--- | :--- | :--- | :--- |
| **第 1 级：`stage1_signal`** | 原始有声秒数 `raw_sec`、有声电平 `act_rms`、削顶率 `clip_r`、有效带宽 `eff_bw` | • `raw_sec < 1.20` 或 `act_rms < -48.0 dBFS`<br/>• `clip_r > 0.0020`<br/>• `act_rms >= -48.0` 且 `eff_bw < 6400.0 Hz` | `silent_or_short_speech`<br/>`audio_clipping`<br/>`narrowband_audio` |
| **第 2 级：`stage2_visual`** | 段内切镜 `span_has_cut`、扣除遮挡独白在场率 `face_presence_ratio`、锚点距离 `anchor_norm_dist` | • `segment_reject_code == "cut_error"` 或 `span_has_cut == True`<br/>• `face_presence_ratio < 0.85` 或 `not anchor_matched` 或 `anchor_norm_dist > 0.28` | `cut_error`<br/>`low_face_presence` |
| **第 3 级：`stage3_av_sync`** | 静态配音标志、全局失步标志、平均同步度 `av_sync_mean`、目标 ASD `asd_target_mean` | • `static_lip_voiceover == True`<br/>• `av_desync_detected == True` 或 `av_sync_mean < 0.42` 或 `asd_target_mean < 0.42` | `static_lip_voiceover`<br/>`av_desync` |
| **第 4 级：`stage4_purity`** | 边界重叠 `boundary_overlap_max`、段内重叠 `overlap_ratio`、竞争脸 ASD、滑窗声纹 `min_sliding_sv_cos`、伴奏 `bgm_enr`、物理信噪比 `brouhaha_snr_db`、净时长 `act_sec` | • `segment_reject_code == "boundary_error"`<br/>• `overlap_ratio > 0.05` 或 `boundary_overlap_max > 0.38` 或 `competitor_asd_mean > 0.35`<br/>• `min_sliding_sv_cos < 0.42`<br/>• `bgm_enr > -14.0 dB` 或 `brouhaha_snr_db < 5.0 dB`<br/>• 无前述错误但 `act_sec < 1.20 s` | `boundary_error`<br/>`crosstalk_overlap`<br/>`speaker_switch`<br/>`severe_background_interference`<br/>`insufficient_clean_span` |
| **金池晋升：`TIER_GOLD`** | 零拒收原因（`reasons == []`），进一步核验 8 项高标 | `eff_bw >= 7000.0` 且 `clip_r <= 0.0005` 且 `bgm_enr <= -18.0` 且 `overlap_ratio <= 0.0` 且 `min_sliding_sv_cos >= 0.52` 且 `face_presence_ratio >= 0.95` 且 `av_sync_mean >= 0.55` 且 (`brouhaha_snr_db is None` 或 `>= 16.0`) | **`TIER_GOLD`**（100% 原始高通波形） |
| **银池准入：`TIER_SILVER`** | 零拒收原因（`reasons == []`），未全部达到金池 8 项高标 | 通过全部四级真缺陷门控的其余真实声学/微遮挡单人语音 | **`TIER_SILVER`**（100% 原始高通波形） |
