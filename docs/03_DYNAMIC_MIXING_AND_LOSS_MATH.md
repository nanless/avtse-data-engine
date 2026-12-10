> **文档导航**：[返回仓库主文档 (`../README.md`)](../README.md) · [01. 语料污染与管线失配审计](01_PIPELINE_MISMATCH_AUDIT.md) · [上一篇：02. 三模态状态机与四级真缺陷门控](02_TRIMODAL_FSM_AND_CLEAN_GATES.md) · **当前：03. 四态动态混音与静音感知损失** · [下一篇：04. 跨语料四适配器与双卡 A800 运维](04_MULTI_CORPUS_AND_A800_OPS.md) · [05. 前沿调研与全库代码审计](05_DEEP_RESEARCH_AND_CODE_AUDIT.md) · [06. v2.1 根因修复与实测留存审计](06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md)

# 03. 长序列（15s~60s）四态动态声学重混、防双重混响 RIR、三路径锁定后遮挡与静音感知损失数学规范

本白皮书与 `src/avtse_curator/dataset/{longform_mixer.py,rir_acoustics.py,visual_augment.py}`、`src/avtse_curator/visual/face_lip_bridge.py`、`src/avtse_curator/losses/{silence_aware_loss.py,metrics.py}` 及 `configs/default.yaml` 生产源码逐行严格对齐，完整定义 `avtse-data-engine` `v2.1.0` 在线长序列动态重混引擎、防双重混响同室脉冲响应（RIR）物理建模、目标锁定后三路径护眼唇部遮挡构造、混合精度安全静音感知损失函数以及防全零虚高的四态长视频评测数学体系。

## 1. 在线单条长序列动态组装与双门控总体架构

在真实多人会议、现场访谈、智能眼镜与视频通话中，单条会话长达数十秒至数十分钟，目标说话人频繁在**重叠抢话（`SS`）**、**独占发言（`SQ`）**、**画面在场静默倾听而旁人高声说话（`QS`）**与**全员静默底噪（`QQ`）**四种交互象限之间切换，且在目标声纹锁定后常发生举手托腮、手持麦克风遮挡、饮水或转身写白板等长时唇部不可见事件。

`LongFormAVTSEDataset` 在严格锁定物理时钟（视频恒定 `25.0 fps`、音频恒定 `16,000 Hz` 单声道 `float32`，每帧视频严格对应整数 `640` 个采样点）的前提下，按确定性伪随机种子 $s_i = s_{\text{base}} + 104729 \cdot i$（默认 $s_{\text{base}} = 2026$）在线实时组装每条 `15.0 s ~ 45.0 s`（评测可扩展至 `60.0 s`）的四态连续训练序列。

```mermaid
flowchart TD
    POOL["提纯资产池: CleanSpeechClipItem (.npz + .target.wav) 与同人静默负例池 (.neg.npz)"] --> GUARD_SPK{"异说话人防自混校验: 独立 speaker_group_id 数量 >= 2?"}
    GUARD_SPK -->|"否"| ERR_SPK["抛出 ValueError: 阻断同说话人自混数据泄漏"]
    GUARD_SPK -->|"是"| TURN_TAR["目标说话人时间轴状态机: 交替拼接有声话轮 (20ms 半汉宁淡入淡出) 与静默话轮 (1.00-4.44s)"]

    TURN_TAR --> SIL_ROUTE{"静默话轮视觉构造路由 (严格锁定同说话人身份)"}
    SIL_ROUTE -->|"30% 概率触发硬负例"| HARD_LIP["同说话人反向失步唇动帧 + 对称乒乓循环 (GT = 0)"]
    SIL_ROUTE -->|"存在同人 State-B 切片"| PAL_SIL["同说话人真实静默微动切片对称乒乓回放 (dV/dt != 0)"]
    SIL_ROUTE -->|"无独立 State-B 切片"| MICRO_SYN["选取自身最低口内对比度闭嘴帧 + 低频刚性微摆动与散粒噪声合成"]

    HARD_LIP --> RIR_GATE
    PAL_SIL --> RIR_GATE
    MICRO_SYN --> RIR_GATE

    RIR_GATE{"防双重混响门: 目标话轮中位 Brouhaha C50 < 15.0 dB?"}
    RIR_GATE -->|"是 (原片已含显著自然混响)"| SKIP_RIR["跳过目标合成 RIR 二次卷积: 保留原始自然混响波形 (target_used_synthetic_rir = False)"]
    RIR_GATE -->|"否 (C50 >= 15.0 dB 较干样本)"| APPLY_RIR["同室 3D 鞋盒房间 RIR (直达声预延迟 <= 2.0ms): 混合卷积 h_full, 真值卷积前 50ms h_early"]

    SKIP_RIR --> TAPER["施加 10ms (160 点) 升余弦活跃包络: 确保 QS / QQ 区间真值恒为 0 且无截断咔哒声"]
    APPLY_RIR --> TAPER

    TAPER --> MIX_INT["抽取 1-3 名异说话人干扰轨 (卷积同室干扰 RIR, SIR ~ U(-10, 15) dB) + 粉红/嘈杂底噪 (SNR ~ U(-5, 20) dB)"]
    MIX_INT --> HEADROOM["防削顶同步缩放 (峰值 > 0.98 时混合轨与真值轨同乘 0.95 / peak) 与 25Hz 四态标签 (SS / SQ / QS / QQ) 生成"]
    HEADROOM --> JITTER["正交时序扰动: 50% 概率 ±3 帧 (±120ms) 全局音画微失步 + 20% 概率局部冻帧追帧"]
    JITTER --> OCC_GATE{"锁定后遮挡注入门: t_lock + 16 < T 且 p < 0.65?"}
    OCC_GATE -->|"是 (保障 t < t_lock 可见发声锁定窗)"| OCC_INJ["三档时长分层 (0.64-2.0s / 2.0-5.04s / 5.2-10.0s) x 三路径 (真实挖掘 / 合成护眼遮挡物 / 视觉丢帧)"]
    OCC_GATE -->|"否"| BRIDGE["批整理与 GPU 原位桥接: 112x112 全脸 RGB -> 88x88 AV-HuBERT 归一化灰度唇部流"]
    OCC_INJ --> BRIDGE
```

## 2. 四象限（`SS / SQ / QS / QQ`）话轮组装与五大防捷径机制

### 2.1 四象限状态定义与黄金时间轴配比

记第 $t \in \{0, 1, \dots, T_f - 1\}$ 个 `25 Hz` 视频帧的目标发声指示量为 $a_{\text{tar}}(t) = \mathbb{I}[\text{pVAD}_{\text{tar}}(t) > 0.5] \in \{0, 1\}$，干扰说话人合成活跃指示量为 $a_{\text{int}}(t) \in \{0, 1\}$。引擎将全序列每一帧精确划分为四个互斥交互象限（存储于 `regime_25hz` 张量）：

| 象限代号 | 编码常量 | 布尔判定条件 | `configs/default.yaml` 目标占比 | 目标音频监督真值 $y_{\text{gt}}(t)$ | 核心声学与跨模态训练作用 |
| :-- | :--: | :-- | :--: | :--: | :-- |
| **`SS`（重叠态）** | `REGIME_SS = 2` | $a_{\text{tar}}(t) = 1 \land a_{\text{int}}(t) = 1$ | **`42%`** (`0.42`) | 目标语音（自然混响或早期反射） | 训练 `1~3` 名竞争说话人强重叠下的目标谐波解耦与干扰抑制 |
| **`SQ`（独白态）** | `REGIME_SQ = 1` | $a_{\text{tar}}(t) = 1 \land a_{\text{int}}(t) = 0$ | **`23%`** (`0.23`) | 目标语音（自然混响或早期反射） | 锚定无串音环境下高频清辅音、塞音瞬态与自然混响音色保真，防止过度削波 |
| **`QS`（静默反例态）** | `REGIME_QS = 3` | $a_{\text{tar}}(t) = 0 \land a_{\text{int}}(t) = 1$ | **`23%`** (`0.23`) | **严格恒等于 `0.0`** | **压制误提取率（`FER`）的核心反例**：目标人在场闭嘴或做非发声唇动而旁人高声说话，强迫网络彻底关断旁人串音 |
| **`QQ`（纯底噪态）** | `REGIME_QQ = 0` | $a_{\text{tar}}(t) = 0 \land a_{\text{int}}(t) = 0$ | **`12%`** (`0.12`) | **严格恒等于 `0.0`** | 消除分离掩码与残差支路在纯环境底噪下的卷积偏置本底嘶嘶声 |

### 2.2 `20 ms` 半汉宁话轮淡入淡出、异说话人防自混与信干噪比标定

1. **`20 ms` 半汉宁接缝平滑（`apply_half_hann_fade`）**：每个有声话轮首尾各 $N_{\text{fade}} = 320$ 个采样点（`20.0 ms`）施加平方正弦包络 $w_{\text{in}}[n] = \sin^2(\frac{\pi n}{2(N_{\text{fade}}-1)})$，消除拼接点宽带高频毛刺捷径。
2. **防自混硬校验（`len(speaker_groups) >= 2`）**：`LongFormAVTSEDataset.__init__` 强制校验独立 `speaker_group_id` 数量 $\ge 2$，干扰说话人数 $K \in \{1, 2, 3\}$ 按 `[0.75, 0.20, 0.05]` 从异说话人集合 $\mathcal{G} \setminus \{g_{\text{tar}}\}$ 中无放回采样。
3. **信干比与信噪比功率缩放**：以目标有声采样参考段均方根幅度 $\mathrm{RMS}(s_{\text{ref}})$ 为基准，按 $\mathrm{SIR}_k \sim \mathcal{U}(-10.0, +15.0)\text{ dB}$ 缩放第 $k$ 路干扰轨，按 $\mathrm{SNR} \sim \mathcal{U}(-5.0, +20.0)\text{ dB}$ 缩放底噪；若合成峰值 $P_{\max} > 0.98$，则对 `mixture_audio` 与 `target_audio` **同步乘以 $0.95 / P_{\max}$**，严格保持线性传递比例不变。

### 2.3 同说话人静默脸锁定、对称乒乓回放与 `30%` 非发声唇动硬负例

`_build_silent_visual_span` 严格按同人身份锁定三级路由生成 `QS / QQ` 静默视觉流，彻底封堵“换脸=静音”与“零帧差 $\Delta V_t = 0$ = 静音”两类捷径：
1. **`30%` 非发声唇动硬负例（`qs_hard_lip_motion_prob = 0.30`）**：取**同一目标说话人**有声人脸序列的时间反转序列 $V_{\text{anchor}}[K-1:0:-1]$（目标音频真值严格为 `0.0`），迫使网络验证 `40 ms` 级音素-视素相位锁定。
2. **同说话人 `State-B` 切片对称乒乓回放（`palindrome_loop_frames`）**：仅检索 `silent_by_speaker[tar_grp]`，按反射核 $[V_0, V_1, \dots, V_{K-1}, V_{K-2}, \dots, V_1]$ 循环平铺，保证相邻帧采集时间步长恒为 `1` 且 $\Delta V_t \neq 0$。
3. **最低口内对比度闭嘴单帧挑选 + 生理微动合成兜底**：若该说话人暂无独立 `State-B` 切片，从其自身片段中挑选内口区域分位对比度 $P_{85} - P_{15}$ 最小的最闭嘴单帧，施加低频头姿刚性微摆动（$\pm 1.6\text{ px}, \pm 1.2\text{ px}, \pm 1.3^\circ$）与像素散粒噪声 $\eta_i \in \{-2..+2\}$。

## 3. 目标锁定后唇部遮挡三路径分层构造与护眼几何约束

1. **锁定期无遮挡硬保障（`t < t_lock`）**：先在序列前段锁定累积 `8 ~ 49` 帧（`0.32 s ~ 1.96 s`）无遮挡目标可见发声帧确定 $t_{\text{lock}}$，仅在 $[t_{\text{lock}}, T_f)$ 内以 **`post_lock_occlusion_prob = 0.65`** 注入遮挡事件。
2. **三档时长分层采样**：按权重 `[0.30, 0.35, 0.35]` 分层覆盖**短时 `0.64–2.00 s`**（`16–50` 帧）、**中时 `2.00–5.04 s`**（`50–126` 帧）与**跨句长时 `5.20–10.00 s`（`>5 s`）**（`130–250` 帧）。
3. **三路径构造与上半脸 `[0 : 0.50H]` 护眼不变量**（`visual_augment.py::apply_post_lock_occlusion_event`）：
   - `real_curated (1)`：继承原片离线挖掘的真实半遮挡、全遮挡与转身；
   - `synthetic_occluder (2)`（占在线注入 `70%`）：合成面颊同源手掌、炭黑手持麦克风、陶瓷水杯或医用口罩遮挡下半脸（`full_occlusion` / `half_occlusion`），以及余弦透视水平压缩渐进转身（`turn_away`）。对下半脸掩码做 `cv2.GaussianBlur(mask, (5, 5), 1.6)` 边缘羽化后，**强制执行硬钳位 `alpha[:int(0.50 * H)] = 0.0`**，确保上半脸双眼区域 `[0 : 56)` 像素 100% 零改动，防止高斯核向上渗漏并杜绝全帧亮度投机；
   - `visual_dropout (3)`（占在线注入 `30%`）：模拟整段黑屏掉帧或前一帧冻结卡顿。

## 4. 防双重混响门（`15.0 dB`）与同室有界预延迟（`<= 2.0 ms`）RIR 建模

1. **防双重混响门（`natural_reverb_c50_guard_db = 15.0 dB`）**：统计当前序列目标话轮的中位离线 `brouhaha_c50_db`。若 `< 15.0 dB`（原片已带显著自然房间混响），自动跳过目标轨迹的合成 RIR 卷积（`target_used_synthetic_rir = False`），直接保留原生态自然混响波形；仅当 `>= 15.0 dB` 时进入合成同室 3D 鞋盒 RIR 分支（`target_used_synthetic_rir = True`）。
2. **预延迟 `<= 2.0 ms` 裁剪与早期 `50 ms` 单位范数对齐（`rir_acoustics.py`）**：
   - 定位目标直达声峰值 $n_d = \arg\max_n |h_{\text{raw}}[n]|$，截除前段多余空气传播死区使残余预延迟 $n_d' = \min(n_d, 32) \le 32\text{ samples }(2.0\text{ ms})$；
   - 截取直达声后 `50.0 ms`（`800` 点）早期响应 $h_{\text{early,raw}}[n] = h_{\text{trim}}[n]\cdot\mathbb{I}[0 \le n < n_d' + 800]$，并以 $Z_{\text{early}} = \|h_{\text{early,raw}}\|_2$ **同步归一化**完整响应 $\tilde{h}_{\text{full}} = h_{\text{trim}} / Z_{\text{early}}$ 与早期真值响应 $\tilde{h}_{\text{early}} = h_{\text{early,raw}} / Z_{\text{early}}$；
   - 对目标有声掩码施加 `10.0 ms`（`160` 点）升余弦平滑包络 $\mathcal{S}_{10\text{ms}}(M_{\text{active}})$，使监督真值 $y_{\text{target}} = \mathcal{S}_{10\text{ms}}(M_{\text{active}}) \odot \tilde{y}_{\text{tar}}$ 在 `QS / QQ` 静默段严格恒等于 `0.0` 且边界平滑无咔哒声。

## 5. `SilenceAwareAVTSELoss`、施密特静音门与 `-30.0 dB` 全零防虚高评测体系

### 5.1 混合精度安全的解耦静音感知损失（`losses/silence_aware_loss.py`）

按采样级有声掩码 $M_a$ 与静默掩码 $M_s = 1 - M_a$ 将损失严格解耦（在 `100%` 目标不说话的全静音 Batch 中跳过有声分支，全程零 `NaN`）：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{active-SDR}} + w_{\text{stft}}\mathcal{L}_{\text{STFT-0.3}} + w_{\text{sil}}\mathcal{L}_{\text{silent}} + w_{\text{vad}}\mathrm{BCE}(\hat{z}_{\text{pVAD}}, y_{\text{pVAD}})$$

1. **有声段尺度敏感 SDR + `FP32` 保护的 `0.3` 次幂压缩复数谱损失**：
   $$\mathcal{L}_{\text{active-SDR}} = -10\log_{10}\!\left(\frac{\|M_a \odot y\|_2^2 + \epsilon}{\|M_a \odot (\hat{y} - y)\|_2^2 + \epsilon}\right)$$
   `_compressed_complex_stft_loss` 强制退出 `torch.amp.autocast` 在显式 `float32` 下将幅度钳位 `clamp_min(1e-5)` 计算 $|S|^{0.3}$ 幅度与相位耦合 L1/L2 误差，彻底消除 `bfloat16` 下 $|S|^{-0.7}$ 在零点处的梯度溢出。
2. **静默段 `-35 dB` 混合功率相对软地板惩罚（$\alpha_{\text{floor}} = 10^{-3.5} \approx 3.1623 \times 10^{-4}$）**：
   $$\mathcal{L}_{\text{silent}} = 10\log_{10}\!\left(\frac{\|M_s \odot \hat{y}\|_2^2 + \alpha_{\text{floor}}\|M_s \odot x_{\text{mix}}\|_2^2 + \epsilon}{\alpha_{\text{floor}}\|M_s \odot x_{\text{mix}}\|_2^2 + \epsilon}\right)$$
   将静音残差压低 `35 dB` 以上后平滑衰减梯度，避免过度静音惩罚吞噬弱清辅音。
3. **推理期 `160 ms` 爆破音保持施密特静音门与双重冻结声纹记忆（`InferenceSilenceGateAndMemoryAnchor`）**：开启阈值 `0.45`、关闭阈值 `0.25`、`min_hold_frames = 4`（`160 ms` 保护词内塞音闭塞期），确认静默段经余弦斜坡平滑钳位；动态声纹记忆仅在 `pVAD >= 0.78` 且 `face_visible == True` 时以 `momentum = 0.92` 慢速更新并保留 `50%` 初始锚点权重。

### 5.2 四态长视频评测套件与 `-30.0 dB` 全零静音防虚高守卫（`losses/metrics.py`）

`evaluate_longform_avtse_episode` 同时输出全局有声指标（`active_si_sdr_db`、`active_si_sdri_db`、`active_sdr_db`）、全局静默指标（`silent_output_power_dbfs`、`silent_esr_db`、`quiet_csr`、`fer`，补齐句尾 `>= 0.25 s` 短静音尾窗覆盖）以及四态分项指标（`sq_si_sdri_db`、`ss_si_sdri_db`、`qs_esr_db`、`qs_fer`、`qq_output_power_dbfs`）。

#### 关键防作弊守卫：全零/极微能量估计 `-30.0 dB` 硬下界（`compute_si_sdr_db`）

在旧式数值实现中，若将小常数 $\epsilon = 10^{-8}$ 直接加在分子与分母上计算 $10\log_{10}((\|s_{\text{tar}}\|^2 + \epsilon)/(\|e_{\text{noise}}\|^2 + \epsilon))$，当模型退化为输出全零向量 $\hat{y} \equiv \mathbf{0}$ 时，有 $\alpha = 0, s_{\text{tar}} = \mathbf{0}, e_{\text{noise}} = \mathbf{0}$，从而得出 $\text{SI-SDR}(\mathbf{0}, s) = 10\log_{10}(\epsilon / \epsilon) = \mathbf{0.0\text{ dB}}$！一旦输入混合信号信干比为负（例如 $\text{SI-SDR}(x_{\text{mix}}, s) = -3.5\text{ dB}$），全零静音死模型竟然会白白获得 $0.0 - (-3.5) = \mathbf{+3.5\text{ dB}}$ 的虚假正 `SI-SDRi`！

为此，`losses/metrics.py::compute_si_sdr_db` 实施了严格的能量与投影非退化校验：

$$\text{SI-SDR}(\hat{y}, s) = \begin{cases} -30.0\;\text{dB}, & \|\hat{y}\|_2^2 \le \max\!\big(10^{-12},\; 10^{-10}\|s\|_2^2\big) \;\lor\; \|\alpha s\|_2^2 \le 10^{-12}\|\hat{y}\|_2^2 \\[6pt] \max\!\left(-30.0,\; 10\log_{10}\dfrac{\|\alpha s\|_2^2}{\max(\|\hat{y} - \alpha s\|_2^2,\; 10^{-12}\|\alpha s\|_2^2)}\right), & \text{otherwise} \end{cases}$$

由 `tests/test_silence_aware_loss_and_metrics.py::test_si_sdr_penalizes_all_zero_mute_estimate` 专项锁定回归：在负信干比混合输入上，全零输出得分严格 `< -20.0 dB` `SI-SDRi`，彻底根绝静音坍缩模型骗分漏洞。
