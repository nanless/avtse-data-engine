> **文档导航**：[返回仓库主文档 (`../README.md`)](../README.md) · **当前：01. 语料污染与管线失配审计** · [下一篇：02. 三模态状态机与四级真缺陷门控](02_TRIMODAL_FSM_AND_CLEAN_GATES.md) · [03. 四态动态混音与静音感知损失](03_DYNAMIC_MIXING_AND_LOSS_MATH.md) · [04. 跨语料四适配器与双卡 A800 运维](04_MULTI_CORPUS_AND_A800_OPS.md) · [05. 前沿调研与全库代码审计](05_DEEP_RESEARCH_AND_CODE_AUDIT.md) · [06. v2.1 根因修复与实测留存审计](06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md)

# 01. 野生多模态语料结构性污染、传统 AVSR 反向改造与伪真值/过严消声门限双重陷阱深度审计

本文档基于 `avtse-data-engine` `v2.1.0` 在双卡 NVIDIA A800 服务器（`dev_a800_2gpus`）冷存储真实分片上的实测波形与视觉帧级审计，系统剖析四个核心工程命题：
1. 为何原始野生音视频语料（**AVSpeech**、**VoxCeleb2**、**VoxBlink2**、**WildVSR**）在底层建库协议上天然混入切镜、画外配音、多人串音与背景音乐，绝不能未经提纯直接充当分离监督真值；
2. 为何面向唇读与音视频语音识别（AVSR，如 `Auto-AVSR`、`AV-HuBERT`、`Whisper-Flamingo`）构建的标准预处理管线对长视频静音抑制型音视频目标说话人提取（Long-Form Silence-Suppressing AV-TSE）构成六重破坏；
3. 为何使用生成式声码器或谱掩码降噪器篡改原始音频波形会破坏线性声学可加性与高频瞬时相位，锁死时域 `SI-SDR` 上限；
4. 为何 `v1.0.0` 早期“消声室洁癖”门限（强卡 `Brouhaha C50` 与 `DNSMOS BAK`，并对银池施加维纳谱掩码）误杀了超过 `93%` 的真实单人纯净样本，以及 `v2.1.0` 如何通过**“自然房间混响完全保留 + 零波形修改 + 四级真缺陷精准拦截 + 在线 `C50 < 15.0 dB` 防双重混响守卫”**实现物理真实性与样本留存率的双重跃升。

```mermaid
flowchart TD
    subgraph SG1["野生多模态源语料固有污染 (AVSpeech / VoxCeleb2 / WildVSR)"]
        W1["官方建库无逐帧音唇锁相: 允许 15% 丢帧与 B-roll 插播切镜"]
        W2["17 dB 单通道伪信噪比盲区: 画外提问 / 哄堂笑声 / 持续垫乐穿透"]
        W3["仅首帧 (face_x, face_y) 锚定: 无跨帧身份轨迹与越界坐标清洗"]
    end

    subgraph SG2["传统 AVSR 预处理管线六大反向改造"]
        A1["逐帧盲选 max(w+h) 最大框 -> 双人对话频繁身份串人"]
        A2["仅裁 88x88 窄唇框 + 12 帧单向平滑 -> 丢失颌面遮挡线索且滞后 240 ms"]
        A3["Whisper 非空转写过滤 -> 0% 目标静默反例导致恒开漏音 (高 FER)"]
        A4["原样保存带垫乐与串音音轨 -> 分离网络学成保噪与串音直通"]
        A5["窗口独立 RMS / LayerNorm -> 静音微弱残差被放大 50+ dB"]
        A6["标准尺度不变 SI-SDR -> 零真值区间触发 0/0 与对数奇点崩溃"]
    end

    subgraph SG3["伪真值相位重写与 v1.0 消声室洁癖双重陷阱"]
        T1["陷阱一: 声码器或谱掩码篡改波形 -> 30 度相位偏移锁死 SI-SDR 上限"]
        T2["陷阱二: 盲卡 C50 >= 12/18 dB 与 BAK >= 3.80 -> 误杀 93.67% 自然房间纯净人声"]
    end

    subgraph SG4["avtse-data-engine v2.1.0 物理一致性提纯范式"]
        V1["100% 原始只读波形 (仅 20 Hz 零相位高通, used_phase_mask_purifier=False)"]
        V2["完全保留自然房间混响与反射: 彻底废除 C50 与 DNSMOS 拒收门限"]
        V3["四级真缺陷精准门控: 仅拦静音窄带削顶 / 切镜丢脸 / 音画错位配音 / 串音换人强 BGM"]
        V4["在线混音 C50 < 15.0 dB 防双重混响守卫: 原片带混响时自动跳过合成 RIR"]
    end

    SG1 --> SG2
    SG2 --> SG3
    SG3 --> SG4
```

## 1. 野生多模态语料底层采样审计

### 1.1 AVSpeech 280 万切片 CSV 结构与底层建库协议剖析

Google Research 发布的 **AVSpeech**（Ephrat et al., SIGGRAPH 2018, *Looking to Listen at the Cocktail Party*）总规模达 `4,700` 小时，官方索引 `avspeech_train.csv`（约 `262` 万行）与 `avspeech_test.csv` 共计包含 `2,805,118` 条时长 `3~10 s` 的 YouTube 切片。每条记录仅由无表头的 5 列逗号分隔字段构成（由 `src/avtse_curator/io/avspeech_meta.py::AVSpeechAnnotation` 解析）：

```text
youtube_id, start_sec, end_sec, face_x, face_y
```

其中 `youtube_id` 为 11 位视频标识符，`[start_sec, end_sec]` 为母视频内的起止时间戳（秒），`(face_x, face_y)` **仅定义首帧 `t = start_sec` 时刻目标说话人人脸中心的归一化横纵坐标**。对建库论文与冷库 `conformed` 161 卷（`200.9` 万对 `.mp4 + .wav`）实测抽样审计揭示了三项严重违背 AV-TSE 真值假设的底层采样机制：

1. **无逐帧 SyncNet 音唇锁相导致 15% 切镜与 B-roll 画外配音混入**：
   不同于牛津 VGG 体系（LRS2 / LRS3）强制要求全片逐帧通过 `SyncNet` 音唇互相关锁相检验，AVSpeech 第一阶段仅依赖粗粒度的语音活动检测（VAD）区间与 `FaceNet` 人脸轨迹在时间轴上的共现二分图匹配，且在建库筛选规则中**显式容忍单个切片内高达 `15%` 的人脸丢帧或镜头切换**。这意味着一条 `10 s` 的合法 AVSpeech 切片内部，完全可以合法包含 `1.5 s` 的 PPT 幻灯片特写、观众席反应镜头（B-roll 插播）、导播多机位硬切跳变，甚至整段静态人物肖像配后期画外旁白。在 `dev_a800_2gpus` 冷库 `300` 条真实切片（`avspeech_train-00-01` 前 `200` 条 + `avspeech_test-00-07` 前 `100` 条）实测审计中，`av_desync`（`206/300`）与 `static_lip_voiceover`（`149/300`）高居所有野生缺陷首位。
2. **`17 dB` 单通道伪信噪比（Pseudo-SNR）过滤器的三大穿透机理**：
   AVSpeech 第二阶段采用在 `LibriVox + AudioSet` 上训练的单通道“人声对非人声（Speech-vs-Noise）”时频掩码增强网络估算整段信噪比：

   $$\widehat{\text{SNR}}_{\text{pred}} = 10 \log_{10} \frac{\sum_t |\hat{s}_{\text{speech}}(t)|^2}{\sum_t |x(t) - \hat{s}_{\text{speech}}(t)|^2 + \epsilon} \ge 17.0\text{ dB}$$

   该判据在多说话人与复杂节目制作场景下存在三类系统性失灵：
   - **画外音、主持人插话与哄堂笑声 `100%` 穿透**：单通道语音增强掩码仅区分“人类声带谐波”与“非人声环境噪声”，不具备任何说话人声纹辨识或视觉唇动绑定能力。当画面对准闭嘴微笑或点头倾听的受访嘉宾，而画外记者高声提问、同台嘉宾接话或台下观众哄堂大笑时，所有旁人语音能量均被增强器悉数归入分子 $\hat{s}_{\text{speech}}(t)$，计算出的 $\widehat{\text{SNR}}_{\text{pred}}$ 反而虚高至 `20~35 dB`！在冷库 `300` 条实测中，仅片段中途发生说话人切换（`speaker_switch`）就命中了 `80` 条（`train 52` 条 + `test 28` 条）。
   - **持续多音背景伴奏（BGM）穿透**：$\widehat{\text{SNR}}_{\text{pred}} = 17\text{ dB}$ 对应的线性均方根幅值比为 $10^{-17/20} \approx 14.1\%$，叠加单通道盲信噪比估计器在非平稳音乐上的 $\pm 4\text{ dB}$ 估计方差，大量铺有钢琴、弦乐或吉他轻音乐垫底的访谈与纪录片片段（伴奏与人声能量比 `BGM ENR` 落在 `-14 ~ -8 dB`）直接穿过阈值。若将含 BGM 的音频当作提取真值 $y_{\text{gt}}$，分离模型为压低复数谱回归损失，会把乐器持续谐波学成目标人声的一部分。
   - **远场礼堂与大教室混响无差别穿透**：公开课、TED 演讲与教堂布道的晚期房间混响（$RT_{60} \in [0.35, 0.85]\text{ s}$，$C_{50} \in [6, 15]\text{ dB}$）与直达声共享连续共振峰结构，单通道加性噪声掩码器默认将其视为纯净人声。虽然自然房间混响本身是合法且宝贵的真实声学样本（详见第 4 章），但若离线阶段完全不测量记录 `C50`，在线动态混音器又盲目给所有样本二次卷积一层合成房间冲激响应（RIR），就会制造违背物理规律的**双重混响（Double Reverberation）**。
3. **首帧坐标越界与跨帧无身份锚定**：
   官方 CSV 仅给出 `t = start_sec` 一帧的 `(face_x, face_y)`，不仅后续数百帧无框无 ID，且原始 CSV 中存在少量因人脸检测框中心外推导致的轻微越界坐标（如 `-0.04` 或 `1.03`）乃至严重脏坐标。`avspeech_meta.py::AVSpeechMetadataIndex.from_csv_files` 专门将合法容忍域约束在 `[-0.10, 1.10]` 并钳位回 `[0.0, 1.0]`，同时剔除 `ed <= st` 或非有限值脏行。

### 1.2 VoxCeleb2、VoxBlink2 与 WildVSR 的同源结构缺陷

上述结构性污染并非 AVSpeech 独有，而是所有野生爬取音视频语料的共性病灶：
- **VoxCeleb2（Chung et al., INTERSPEECH 2018, `2,442` 小时）与 VoxBlink2**：建库目标为**说话人声纹确认（Speaker Verification）**而非波形级语音分离。声纹编码器通过统计池化（Attentive Statistics Pooling）聚合句级特征，对 `-12 dB` 背景音乐、红毯环境嘈杂人声、采访者短暂插话（Backchannel `"yeah" / "right"`）高度鲁棒；其 `SyncNet` 阈值亦针对句级平均置信度设定，无法剔除句首句尾 `0.3~0.8 s` 的主持人串音残留（Boundary Bleed）。
- **WildVSR 与野外多语种唇读语料（如 MuAViC 野生子集）**：面向视觉语音识别构建，筛选焦点集中于唇部可见度与 ASR 词错率（WER）置信度。由于交叉熵文本解码器天然具备离散符号瓶颈，即便音轨中含有明显伴奏或削顶失真（Clipping），只要可懂度尚存便会被保留；一旦将其直接转用于连续波形回归任务（AV-TSE），声学伪影会直接污染分离器输出层。

## 2. 传统 AVSR 预处理管线对长视频 AV-TSE 的六大破坏机制

在主流开源 AVSR 管线（如 `Auto-AVSR`、`AV-HuBERT preprocess`、`Whisper-Flamingo` 以及早期的 `avspeech_scaled_v1/preprocessed`）中，原始视频经历了六个针对“短句唇读识别”设计的预处理步骤，每一项操作都与**长视频（`15~60 s`）静音抑制型 AV-TSE** 的物理目标直接冲突：

| 审计维度 | 传统 AVSR 预处理管线行为 (`Auto-AVSR` / `AV-HuBERT` / `Whisper`) | 对长视频静音抑制型 AV-TSE 的物理破坏机制 | `avtse-data-engine` `v2.1.0` 根治方案 |
| :-- | :-- | :-- | :-- |
| **1. 目标身份追踪** | 丢弃官方 `(face_x, face_y)` 首帧锚点，每帧独立执行 `argmax(w + h)` 盲选画面最大人脸框；漏检帧直接复制首尾邻近帧 | 双人访谈或多人同框镜头中，当旁人凑近镜头或目标人侧头导致框面积缩小时，立即发生**目标身份跳变（Track Swap）**；漏检静态复制则伪造出“张嘴定格”假象 | `face_tracker.py` 首秒 `25` 帧内锁定 `anchor_max_norm_dist <= 0.28` 建立原型，执行含切换惩罚 `0.35` 的多候选 + 缺失态 Viterbi 全局动态规划，漏检帧严格填零黑屏 |
| **2. 视觉裁剪视野** | 仅裁剪 `96×96`（网络输入 `88×88` 单通道灰度）局部嘴唇框 | 永久丢失**下颌-面颊-喉部协同发音运动**、**闭嘴点头/微笑倾听负例姿态**以及**麦克风/手掌挡嘴时的上半脸在场先验**；且丢弃同框竞争说话人人脸轨迹 | `cropper.py` 统一落盘 `112×112` 刚性对齐全脸 RGB；训练时由 `face_lip_bridge.py` 在 GPU 上零开销原位切片 `y=[57:112], x=[28:84]` 派生 `88×88` `AV-HuBERT` 标准灰度唇部流 |
| **3. 关键点时序滤波** | `AV-HuBERT` 等管线使用 `12` 帧单向滑动队列均值滤波平滑包括嘴唇在内的特征点 | 单向 FIR 均值引入 $(12-1)/2 \times 40\text{ ms} \approx 220\sim 240\text{ ms}$ **因果相位滞后**，破坏音唇零延迟对齐；平滑嘴唇点还会抹平 `/p, b, m/` 双唇塞音的 `40 ms` 单帧闭合瞬态；跨硬切镜头滤波更会拉出“幽灵平移轨迹” | `cropper.py::smooth_rigid_upper_face_kps` 先按 `cut_before_frame` 切分无切镜可见段，**分段**仅对上脸刚性 5 点施加 `9` 帧 2 阶双向零相位 `savgol_filter`（零群延迟，100% 保留唇动瞬态） |
| **4. 静音负例分布** | 依赖 `Whisper` 非空文本转写切分出 `1~12 s` 100% 持续说话短句，**目标闭嘴静默负例占比为 `0%`** | 真实 `15~60 s` 会议/对话中目标人有 `35%~70%` 时间处于在场倾听状态（`QS / QQ`）。`0%` 静默负例使网络习得恒开先验 $P(\text{active}) \approx 1$，目标人一闭嘴便原样放出高能量干扰人语音（高误提取率 `FER`） | 离线独立挖掘 `STATE_B_STATIC` 与声纹否决型 `STATE_B_HARD_MOTION` 存入隔离的 `.neg.npz`；在线按 `SS 42% : SQ 23% : QS 23% : QQ 12%` 组装 `35%` 零真值静默区间并注入 `30%` 非发声唇动硬负例 |
| **5. 音频真值留存** | 原样导出未做串音剥离、伴奏筛查与起止边界修剪的 `16 kHz` 原始音轨 | ASR 交叉熵损失可将稳态垫乐与首尾串音投影至空白符 `<blank>`，但波形回归模型必须拟合每一个采样点，导致分离输出自带底噪、音乐残余与首尾旁人字头泄漏 | `extract_best_cutfree_clean_segment` 精准剥离首尾串音并桥接纯净句间停顿；`dsp.py` SWIPE 人声梳状抵消检测 `BGM ENR <= -14.0 dB`（金池 `<= -18.0 dB`） |
| **6. 幅度归一化与损失** | 普遍开启句级/窗口级 `RMS` 或 `LayerNorm` 独立幅度归一化，并使用标准尺度不变 `SI-SDR` | 滑窗独立归一化会将静音窗内 `-65 dBFS` 的微弱残差强行放大 `50+ dB` 成刺耳爆音；标准 `SI-SDR` 在目标静音真值 $y = \mathbf{0}$ 处直接触发 `0/0` 与 $\log_{10}(0)$ 梯度崩溃，且对输出尺度缩放导数恒为零 | `config.py` 强制校验 `pipeline.normalize_audio == False`；`SilenceAwareAVTSELoss` 解耦有声段尺度敏感 SDR + `FP32` 幂律复数谱损失与静音段 `-35 dB` 混合能量软地板惩罚 |

### 2.1 窗口独立归一化与标准 `SI-SDR` 在零真值区间的数学奇点证明

标准尺度不变信噪失真比（Le Roux et al., ICASSP 2019）定义为：

$$\text{SI-SDR}(\hat{y}, y) = 10 \log_{10} \frac{\|\alpha y\|_2^2}{\|\hat{y} - \alpha y\|_2^2}, \qquad \alpha = \frac{\langle \hat{y}, y \rangle}{\|y\|_2^2}$$

在长视频多轮对话的 `QS` 或 `QQ` 区间内，目标监督真值严格恒等于零向量 $y \equiv \mathbf{0}$：
1. **零除奇点崩溃**：当 $\|y\|_2^2 = 0$ 时，最优投影系数 $\alpha = 0 / 0$ 无定义；即便在分母加上数值保护项 $\epsilon = 10^{-8}$，分子 $\|\alpha y\|_2^2 \equiv 0$ 仍使对数项退化为常数，梯度完全消失或溢出。
2. **尺度不变性放任串音幅度漂移**：对于任意非零标量 $c > 0$，恒有 $\partial \mathcal{L}_{\text{SI-SDR}}(c\hat{y}, y) / \partial c \equiv 0$。若推理端再叠加窗口独立 RMS 归一化，静音窗内原本已被压制到 `-60 dBFS` 的微弱串音残差会被瞬间放大 `60 dB`，在听感上形成刺耳爆音与鬼影人声。因此 `CuratorConfig.validate()` 一旦检测到 `normalize_audio == True` 立即拒绝启动。

## 3. 声码器伪干声与谱掩码篡改的瞬时相位陷阱

在真实物理声场中，混合信号严格服从采样点级线性叠加：$x_{\text{mix}}[n] = s_{\text{tar}}[n] + \sum_{k=1}^{K} s_{\text{int}, k}[n] + v[n]$。假设生成式声码器（如 `HiFi-GAN`、`VoiceFixer`、`Sidon`）完美恢复了幅度谱 $|\tilde{S}_{\text{voc}}(f, t)| \equiv |S_{\text{tar}}(f, t)|$，但重写了瞬时相位，引入相位偏移 $\Delta\phi(f, t)$（或亚毫秒级群延迟 $\tau_g$，对应 $\Delta\phi(f) = 2\pi f \tau_g$）。

考虑单频分量 $s(t) = A\cos(\omega t)$ 与相位偏移后的伪真值 $\tilde{s}(t) = A\cos(\omega t + \Delta\phi)$，最优线性投影系数为 $\alpha = \cos(\Delta\phi)$，正交误差能量为 $\sin^2(\Delta\phi)\|s\|_2^2$，仅由相位偏差决定的 `SI-SDR` 理论绝对上限为：

$$\text{SI-SDR}_{\max}(\Delta\phi) = 10 \log_{10}\!\left(\cot^2(\Delta\phi)\right) = -20 \log_{10} |\tan(\Delta\phi)|$$

- 当存在恒定 $30^\circ$ 相位偏移时，$\cot^2(30^\circ) = 3$，时域 `SI-SDR` 上限跌至 **`4.77 dB`**；即便在 $[-30^\circ, +30^\circ]$ 均匀随机相位抖动下（均方根误差约 $17.3^\circ$），理论 `SI-SDR` 上限亦被死死锁在 **`10.4 ~ 11.4 dB`**！
- 在 `16 kHz` 下，仅 **`0.10 ms`（`1.6` 采样点）** 群延迟抖动在 `6000 Hz` 清擦音区即产生 $\Delta\phi = 360^\circ \times 6000 \times 0.0001 = 216^\circ$ 反相抵消，迫使网络直接抹平 `4~8 kHz` 高频齿音。
- 同理，对次优样本施加维纳谱掩码降噪也会把自然早期房间反射误当稳态底噪剥离，留下孤立音乐噪声峰并破坏输入-真值的线性传递函数一致性。

## 4. `v1.0` “消声室洁癖”误区复盘与 `v2.1.0` 自然房间混响保留范式

### 4.1 冷库 `300` 条实测与受控物理探针铁证：消声门限误杀 `93.67%` 真实纯净人声

早期 `v1.0.0` 曾硬性设置 `Brouhaha C50 >= 18.0 / 12.0 dB` 与 `DNSMOS P.835 BAK >= 4.10 / 3.80`。我们在 `dev_a800_2gpus` 上通过两组实测数据彻底证伪了该消声假设：

1. **受控混响探针铁证**：取冷库真实单人高同步无噪原片 `-1k0SFFOr_Y_206.139267-209.976433`（原片 `C50 = 59.05 dB`、`DNSMOS BAK = 4.186`），在**零串音、零 BGM、零加性噪声**前提下仅卷积一条 `RT60 = 0.60 s` 的自然室内 RIR，其 `Brouhaha C50` 立即降至 **`6.55 dB`**，`DNSMOS BAK` 暴跌至 **`1.356`**，`OVRL` 跌至 **`1.126`**——原因在于 `DNSMOS P.835` 将任何自然房间反射均视作背景退化重罚。
2. **冷库 `300` 条大样本统计铁证**：在 `avspeech_train-00-01`（`200` 条）与 `avspeech_test-00-07`（`100` 条）经四级真缺陷门控严格筛出的 **`79` 条真正单人、零串音、音唇同步、无伴奏纯净样本**中，高达 **`74 / 79`（`93.67%`）的 `DNSMOS BAK < 3.80`**，准入样本最低 `C50` 达 `10.72 dB`。

### 4.2 `v2.1.0` 离线无损准入 + 在线防双重混响闭环方案

遵循 **SLT 2026 REAL-TSE** 真实世界目标说话人提取准则，`avtse-data-engine` `v2.1.0` 确立了严谨的物理闭环：
1. **离线提纯端**：彻底移除 `brouhaha_c50_db` 与 `DNSMOS` 的拒收条件，彻底禁用谱掩码波形修改（`used_phase_mask_purifier = False`），仅用四级真缺陷门控拦截静音/窄带/削顶、镜头硬切/丢脸、音画错位/静态配音、多人串音/换人/SWIPE 强伴奏，同时将测得的 `brouhaha_c50_db` 精确写入 `.npz` 与 Parquet；
2. **在线重混端**：`LongFormAVTSEDataset` 读取目标话轮中位 `brouhaha_c50_db`——当 `< 15.0 dB`（`natural_reverb_c50_guard_db`）时自动跳过目标轨迹的合成 RIR 二次卷积（`target_used_synthetic_rir = False`），直接以原生态自然混响语音作为真值；仅当 `>= 15.0 dB`（较干录音）时才卷积有界预延迟（`<= 2.0 ms`）同室 3D RIR 并取直达声 + 前 `50 ms` 早期反射作为真值，完美兼顾高样本留存率、真实声场多样性与零双重混响失真。
