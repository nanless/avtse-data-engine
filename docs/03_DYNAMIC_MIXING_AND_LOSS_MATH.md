# 03. 长序列（15s~60s）四态动态混音与静音感知损失函数数学规范

本文档给出 `avtse_curator.dataset.longform_mixer` 与 `avtse_curator.losses.silence_aware_loss` 的完整数学定义与超参数设计依据。

## 1. 15s~60s 四象限时间轴黄金配比（Golden Recipe）

沿用四象限交互状态记号（首字母表示目标说话人 `Target`，次字母表示干扰说话人 `Interferer`；`S = Speaking`，`Q = Quiet`），每条在线动态生成的 `15s~60s` 连续训练序列包含完整视频流 $V \in [0, 1]^{T_f \times 3 \times 112 \times 112}$ 与完整混合音频流 $x_{\text{mix}} \in \mathbb{R}^{640 T_f}$：

1. **`SS`（目标发声 + 1~3 名干扰人重叠 + 环境底噪，推荐占比 `40% ~ 45%`）**：
   - 干扰人数 $K \in \{1, 2, 3\}$ 按概率 `[0.75, 0.20, 0.05]` 采样；
   - 信干比 $\text{SIR} \sim \mathcal{U}(-10\text{ dB}, +15\text{ dB})$，环境信噪比 $\text{SNR} \sim \mathcal{U}(-5\text{ dB}, +20\text{ dB})$。
2. **`SQ`（目标单人发声 + 环境底噪，推荐占比 `20% ~ 25%`）**：
   - 锚定无串音条件下的高频谐波与弱辅音自然度，防止分离掩码过度削波。
3. **`QS`（目标在画面中闭嘴/非发声动作 + 强干扰人高声说话 + 噪声，推荐占比 `20% ~ 25%`）**：
   - **决定误提取率（FER）的核心反例区间**，目标监督真值 $y_{\text{target}}(t) \equiv 0$；
   - **防静态单帧冻结捷径**：严禁将上一发声帧静态复制（$\Delta V_t \equiv 0$），统一使用真实 `State B` 静默微动片段的**首尾对称乒乓回放（Palindrome Ping-Pong Looping：$t_0 \to t_{K-1} \to t_1$）**；
   - **30% 非发声唇动硬负例注入**：在 30% 的 `QS` 区间内注入目标人无声唇动或与当前音频完全失步的异源张嘴画面，强制网络校验精细的音素-视素同步相位而非“见嘴动即放行”。
4. **`QQ`（全员静默纯环境底噪，推荐占比 `10% ~ 15%`）+ 正交视觉扰动**：
   - 目标真值 $y_{\text{target}}(t) \equiv 0$，压制静音段本底嘶嘶声；
   - 正交叠加 `50%` 概率的 **$\pm 1\sim 3$ 帧（$\pm 40\sim 120\text{ ms}$）全局音画微失步抖动**、`20%` 概率的局部掉帧追帧以及 `35%` 概率的下半脸自然遮挡/黑屏丢帧（迫使模型在目标人挡嘴说话时无缝切换至声纹记忆）。

## 2. 同房间多声源 RIR 卷积与前 50ms 早期反射真值定义

设目标说话人干声轨为 $s_{\text{tar}}(t)$（拼接边界均经 `20 ms Half-Hann` 平滑过渡），干扰说话人干声轨为 $s_{\text{int}, k}(t)$，在同一模拟房间（$RT_{60} \in [0.15\text{ s}, 0.70\text{ s}]$）内的房间冲激响应分别为 $h_{\text{tar}}(t)$ 与 $h_{\text{int}, k}(t)$，直达声峰值时刻为 $\tau_d = \arg\max_t |h_{\text{tar}}(t)|$。

定义截断早期冲激响应（直达声 + 前 `50 ms` 早期反射，对应 16kHz 下 `800` 个采样点）：

$$h_{\text{tar}}^{\text{early}}(t) = \begin{cases} h_{\text{tar}}(t), & 0 \le t \lt \tau_d + 0.050 \cdot f_s \\ 0, & \text{otherwise} \end{cases}$$

混合输入与监督真值严格按同一线性声学空间构造：

$$x_{\text{mix}}(t) = (h_{\text{tar}} * s_{\text{tar}})(t) + \sum_{k=1}^{K} \alpha_k (h_{\text{int}, k} * s_{\text{int}, k})(t) + \beta n(t)$$

$$y_{\text{target}}(t) = M_{\text{active}}(t) \cdot (h_{\text{tar}}^{\text{early}} * s_{\text{tar}})(t)$$

其中 $M_{\text{active}}(t) \in \{0, 1\}$ 为样本级目标发声掩码，确保早期反射尾音绝不越界污染 `QS / QQ` 零真值区间。

## 3. 静音感知解耦损失函数（`SilenceAwareAVTSELoss`）

标准尺度不变 `SI-SDR` 在全静音段触发 `0/0` 与 $\log_{10}(0)$ 奇点，且因其对输出幅度尺度导数为零（$\partial \mathcal{L}_{\text{SI-SDR}} / \partial \|\hat{y}\| = 0$）而在 `QS` 区间放任串音泄漏。本引擎采用三分支解耦联合损失：

### （1）目标有声帧集合 $\mathcal{A} = \{t : \text{pVAD}(t) = 1\}$：尺度敏感 SDR + 幂律压缩复数 STFT 损失

$$\mathcal{L}_{\text{SDR}}(\hat{y}_{\mathcal{A}}, y_{\mathcal{A}}) = -10 \log_{10} \left( \frac{\|y_{\mathcal{A}}\|_2^2}{\|\hat{y}_{\mathcal{A}} - y_{\mathcal{A}}\|_2^2 + \epsilon} + \epsilon \right)$$

$$\mathcal{L}_{\text{STFT}}(\hat{y}_{\mathcal{A}}, y_{\mathcal{A}}) = \frac{1}{2} \left\| |\hat{Y}_{\mathcal{A}}|^{0.3} - |Y_{\mathcal{A}}|^{0.3} \right\|_F^2 + \frac{1}{2} \left\| |\hat{Y}_{\mathcal{A}}|^{0.3} e^{j\angle\hat{Y}_{\mathcal{A}}} - |Y_{\mathcal{A}}|^{0.3} e^{j\angle Y_{\mathcal{A}}} \right\|_F^2$$

### （2）目标静默反例帧集合 $\bar{\mathcal{A}} = \{t : \text{pVAD}(t) = 0\}$：带 `-35 dB` 混合能量软地板的对数能量惩罚

$$\mathcal{L}_{\text{silent}}(\hat{y}_{\bar{\mathcal{A}}}, x_{\text{mix}, \bar{\mathcal{A}}}) = 10 \log_{10} \left( \frac{1}{|\bar{\mathcal{A}}|} \|\hat{y}_{\bar{\mathcal{A}}}\|_2^2 + \tau_{\text{floor}} \cdot \frac{1}{|\bar{\mathcal{A}}|} \|x_{\text{mix}, \bar{\mathcal{A}}}\|_2^2 + \epsilon \right)$$

取 $\tau_{\text{floor}} = 10^{-3.5}$（即相对于当前混合输入能量压低 `35 dB` 后梯度平滑饱和），既能强力压灭旁人串音，又不会因过度追求 `-120 dB` 绝对零值而在低信干比弱读辅音上诱发**零输出门控坍缩（Zero-Gate Collapse）**。

### （3）并联 25Hz `pVAD` 二分类损失与推理期迟滞钳位 / 声纹记忆冻结

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{SDR}} + 0.50 \cdot \mathcal{L}_{\text{STFT}} + 0.05 \cdot \mathcal{L}_{\text{silent}} + 0.20 \cdot \text{BCE}(\hat{z}_{\text{pVAD}}, y_{\text{pVAD}})$$

推理阶段（`InferenceSilenceGateAndMemoryAnchor`）：
- **施密特迟滞静音钳位**：开启阈值 `0.45`、关闭阈值 `0.25`，经 `40 ms` 线性斜坡插值将非活跃区间平滑压至 `-80 dB`（系数 $10^{-4}$）；
- **锚定声纹记忆冻结**：仅当 $p_{\text{pVAD}}(t) \ge 0.78$ 且目标人脸未遮挡时更新说话人 EMA 记忆向量，彻底根除 `15s~60s` 长静默期内的声纹漂移锁错人问题。
