> **`v2.1.0` 口径更新说明**：自 `v2.1.0` 起，准入门限已升级为**自然混响完全保留、零波形修改（`used_phase_mask_purifier=False`）、仅拦截剪辑切镜/静音过短/音画错位/多人重叠串音四类真缺陷**，并支持目标锁定后 `STATE_C_OCCLUDED` 转身/遮挡持续独白保留与 `.done.json` `engine_commit_hash` 溯源。最新门限与实测留存率请以 [`06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md`](06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md) 为准。

# 02. 多数据集零漂移流式接入、三模态 25Hz 状态机与五级干声准入门控

`avtse-data-engine` 将所有输入多模态语料（AVSpeech、VoxCeleb2、VoxBlink2、LRS2/LRS3、CANDOR、RoomReader、UniTalk-ASD、Real-World-AVSE 及自定义 JSONL 清单）统一到同一套物理时钟与多模态质检契约之下。

## 1. 零累积偏移（Zero A/V Drift）物理时钟锁定：`25 fps` + `16,000 Hz`

野生网络视频跨越 `23.976`、`24`、`25`、`29.97`、`30`、`60 fps` 乃至手机可变帧率（VFR），且普遍存在音视频容器 `start_pts != 0` 与 AAC priming 偏移。若按帧序号顺序解码，长视频末尾可累积数秒的灾难性音画错位。

本引擎在 `avtse_curator.io.tos_conformed.decode_local_pair_25fps_16k` 中强制执行两条底层约束：
1. **基于真实显示时间戳（PTS `frame.time`）的最近邻恒定帧率映射**：统一映射至 `25.0 fps`（帧周期精确为 `40.0 ms`）；
2. **整数采样锁定**：音频重采样至 `16,000 Hz` 单声道 `float32`（不做任何局部幅度归一化），使得**每 1 视频帧严格对应整数 `640` 个音频采样点**（$16000 / 25 = 640$，零小数舍入累积误差）。
3. **只读源数据与项目工作区流式暂存**：对于归档在冷库 `.tar` 分卷中的数据集（如 `conformed` 161 卷 200.9 万对样本），通过 `os.pread()` 按字节偏移定点读取至项目配置的 `shm_staging_dir`（默认 `/root/group-shared/voiceprint/work/avtse_engine_staging`）并逐条核验 SHA-256，解码后自动销毁临时句柄。

## 2. 锚点锁定多人脸追踪与零相位上脸刚性防抖

1. **起始锚点与二状态 Viterbi 防跳变解码**（`avtse_curator.visual.face_tracker`）：
   - 若数据集带起始坐标（如 AVSpeech CSV `(face_x, face_y)` 或自定义 JSONL），在首段有效帧锁定归一化欧氏距离 `≤ 0.28` 的目标框建立身份原型 $\mathbf{f}_{\text{proto}}$；
   - 同帧双框余弦相似度 `≥ 0.92` 且 IoU `≥ 0.20` 时自动去重；
   - 全局动态规划 Viterbi 解码联合优化帧间 IoU 连续性、身份余弦相似度与切换惩罚（`0.35`），同时**完整保留画面中所有同框竞争人脸轨迹**供空间排他 ASD 与下游 ISAM 注意力使用。
2. **只平滑上脸刚性点、绝不平滑嘴唇点**（`avtse_curator.visual.cropper`）：
   - 采用零相位 **Savitzky-Golay 滤波器**（窗长 9 帧、2 阶多项式）平滑双眼与鼻尖刚性基准点，求解 4 自由度相似变换裁剪出 **`112×112` 全脸 RGB 序列**（完整保留下颌、面颊、点头与闭嘴上下文）；
   - **严禁平滑嘴唇内缘关键点**，避免抹平双唇爆破音 `/p/ /b/ /m/` 的单帧闭合瞬态；遮挡/丢帧区间严格置零（全黑），绝不复制上一帧残留的张嘴画面。

## 3. 三模态 25Hz 帧级联合仲裁状态机（彻底拦截“非发声唇动 + 画外音”）

单一活跃说话人检测（ASD）模型在“目标人无声微笑/咀嚼/点头 + 画外记者提问”场景下存在显著竞争误报。`avtse_curator.pipeline.state_machine` 在每个 `40ms` 帧上融合三路正交信号：

- **多上下文空间排他 ASD** $P_{\text{asd}}(t)$：结合同框竞争人脸横向抑制与低同步过激活惩罚（OPP）；
- **21 延迟音画锁相与可同步性打分** $P_{\text{sync}}(t) = P_{\text{zero}}(t) \cdot P_{\text{syncable}}(t)$：在 `[-400ms, +400ms]` 离散时延分布上同时检验零偏移峰值与分布熵，有效拦截画外旁白与配乐；
- **两阶段自举白金声纹轨迹与重叠检测** $(P_{\text{vad}}(t), P_{\text{ovl}}(t), S_{\text{sv}}(t))$：由 `Nemotron-3-Diarization ONNX` 提供 10ms 级 8 说话人重叠概率，由 Pass-1 高置信单人同步帧自举目标人 `ReDimNet2-Plus` 192 维白金声纹质心，并在 Pass-2 计算全片滑窗余弦轨迹。

### 帧级路由规则与两项关键边界保护

- **`STATE_A_CLEAN` / `STATE_A_OVERLAP`**：目标在场且三模态与门（AND-Gate）全部通过；
- **`STATE_B_STATIC` / `STATE_B_HARD_STILL` / `STATE_B_HARD_MOTION`（黄金反例池）**：特别是当单人语音活跃（$P_{\text{vad}} \ge 0.45$）但**目标声纹一票否决（$S_{\text{sv}} < 0.34$）**或**同步锁相否决（$P_{\text{sync}} < 0.32 \land S_{\text{sv}} < 0.44$）**时，即使目标人嘴部剧烈运动（咀嚼/大笑），也强制归入 **`STATE_B_HARD_MOTION`**，成为训练模型抗误触发的最强硬负例！
- **发音预备期保护领（Pre-Articulation Guard Collar, `±3 帧 = ±120 ms`）**：人类发声前 `60~120 ms` 嘴唇已提前张开预备，所有 `State A / C` 边界向两侧膨胀 3 帧并从相邻 `State B` 中腐蚀扣除，转入 `QUARANTINE_IGNORE`，彻底杜绝句首辅音被误标为负样本。

## 4. 五级单人干声准入漏斗（`Tier-Gold` vs. `Tier-Silver`）

| 质检门控 | 核心监控物理量 | `Tier-Gold`（100% 原始只读波形） | `Tier-Silver`（零相移谱掩码扩增） |
| :--- | :--- | :--- | :--- |
| **1. 频宽与削波** | `20Hz HPF` + Welch 有效带宽 $f_{\text{eff}}$ + 削波率 | $f_{\text{eff}} \ge 7.2\text{ kHz}$，削波 $\le 0.05\%$ | $f_{\text{eff}} \ge 6.8\text{ kHz}$，削波 $\le 0.1\%$ |
| **2. BGM 伴奏残余** | 持续谐波伴奏/人声能量比 $\text{ENR}_{\text{inst}}$ | $\le -22.0\text{ dB}$（无需任何分离器介入） | $-22.0\text{ dB} < \text{ENR} \le -12.0\text{ dB}$ |
| **3. 零串音与声纹稳定** | `Nemotron-3` 重叠率 + `ReDimNet2-Plus` 滑窗最小余弦 | 重叠 $= 0.0$，滑窗 $\min\cos \ge 0.82$ | 重叠 $\le 2\%$，滑窗 $\ge 0.75$，**净化前后余弦 $\ge 0.85$** |
| **4. 房间物理门控** | `Brouhaha ONNX` 帧级中位 `SNR` 与早期清晰度 `C50` | $\text{SNR} \ge 25.0\text{ dB}$，$\mathbf{C_{50} \ge 18.0\text{ dB}}$ | $\text{SNR} \ge 18.0\text{ dB}$，$C_{50} \ge 12.0\text{ dB}$ |
| **5. P.835 感知音质** | `DNSMOS P.835` 三维解耦分（重点卡 `BAK` 而非盲卡 `OVRL`） | $\mathbf{\text{BAK} \ge 4.10}$，$\text{SIG} \ge 3.50$，$\text{OVRL} \ge 3.40$ | $\text{BAK} \ge 3.80$，$\text{SIG} \ge 3.20$，$\text{OVRL} \ge 3.20$ |
