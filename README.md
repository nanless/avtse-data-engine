# avtse-data-engine（v2.2.0）

**帮你把网上杂乱的视频，做成高质量「长视频音视频语音分离」训练集与测试集的全自动数据引擎。**

---

## 一、这个工具到底是干嘛的？（30 秒看懂）

想象你在热闹的火锅店或多人会议室里拍了一段 **30 秒视频**：画面里有几个人，环境很吵，大家轮流说话甚至互相抢话。你想训练一个 AI 模型，让它**盯着画面里某一个主角的脸和嘴唇**：

1. **主角开口说话时**：把旁边抢话的人、背景音乐和环境噪音全消掉，**只留下主角的声音**（带正常房间回音/混响完全正常且正确！）；
2. **主角闭嘴听别人说时**：就算旁边人嗓门很大、甚至主角在无声点头/微笑/咀嚼，模型输出也必须**彻底安静（全是 0）**；
3. **主角说到一半抬手/拿杯子/举话筒挡住嘴或转头时**：只要前面露过脸让模型记住了声音，挡嘴期间依然能**稳稳跟住主角**，继续只输出主角的声音。

**为什么要这个工具？**  
因为你不能直接把网上的吵闹视频喂给 AI 训练——你手里没有「纯净标准答案音轨」，而且网上的单人视频里经常偷偷混着切镜、后期配音、画外插话和背景音乐。

`avtse-data-engine` 用清晰的两步帮你把数据难题一次解决：

```text
原始杂乱视频（普通文件夹 / 长会议录像 / CANDOR / RoomReader / AVSpeech 冷库）
   │
   ▼  第一步｜洗菜备料（离线提纯：avtse-curate-corpus / avtse-curate-fleet）
      自动剔除切镜、对不上嘴、画外串音、强背景音乐；保留带自然房间回音的 100% 原始人声
      ├── 干净单人说话素材 ──► .target.wav + .npz（含 112×112 全脸、混响清晰度、遮挡标记）
      └── 主角闭嘴倾听画面 ──► .neg.npz（纯视觉负例，绝不附带脏音频）
   │
   ▼  第二步｜炒菜出题（在线造训练集 / 固化造测试集）
      ├── 训练集（LongFormAVTSEDataset）：实时拼成 15~45 秒长视频，自动制造「抢话 / 独白 / 闭嘴倾听 / 冷场」
      │   四态场景 + 真实房间回音 + 真实噪声/BGM + 锁定后挡嘴/转头，同时给出绝对精确的标准答案音轨
      └── 测试集（avtse-build-benchmark）：一键固化 6 大分桶可复现压测基准 + 真实多方对话评测
```

---

## 二、你是谁？选一条最适合你的阅读路线

| 你现在的目标 | 请直接点这里 | 预计耗时 |
| :--- | :--- | :---: |
| **第一次来 / 不懂音视频术语** | 👉 [5 分钟小白入门：从生活例子看懂全流程](docs/getting-started/01_what_is_this.md) | 5 分钟 |
| **想跟着一条 10 秒视频看懂每一步干了啥** | 👉 [一条 10 秒访谈视频的奇幻漂流](docs/getting-started/02_walkthrough_one_clip.md) | 5 分钟 |
| **想马上跑自己的视频造训练集 / 测试集** | 👉 [实操手册 Cookbook：复制粘贴就能跑](docs/cookbook/01_curate_your_videos.md) | 10 分钟 |
| **想亲眼看、亲耳听造出来的数据好不好** | 👉 [一键生成离线 HTML 试听体检报告](docs/cookbook/03_visual_audit_and_listening.md) | 5 分钟 |
| **看不懂 `C50 / RIR / QS / FER / SI-SDR`** | 👉 [《小白黑话翻译词典》（50+ 术语秒懂）](docs/concepts/00_glossary.md) | 随时查 |
| **资深开发者 / 查 48 列字段 / YAML / A800 运维** | 👉 [开发者参考手册 (`docs/reference/`)](docs/reference/architecture_and_codebase.md) | 查字典 |

---

## 三、30 秒极速体验（无需下载大数据集，直接验证环境全通）

```bash
# 1. 激活环境（如尚未建环境，先运行 bash env/setup_env.sh）
source /root/miniforge3/bin/activate avtse-data-engine

# 2. 一键跑通端到端合成长视频混音 + 双流视觉 + 损失函数 + 评测冒烟
avtse-verify-e2e --episode-sec 16.0 --batch-size 2

# 3. 一键生成一份离线交互式 HTML 试听体检报告（浏览器双击打开，按 1/2 键听混合音 vs 标准答案！）
avtse-inspect-html --mode mixing --samples 4 --episode-sec 16.0 --out-html outputs/reports/demo_mixing.html
```

看到终端打印 `"grad_norm_finite": true` 且 `QQ / SQ / SS / QS` 四个比例接近 `0.12 / 0.23 / 0.42 / 0.23`，就说明你的环境、动态混音、视觉桥接和损失函数全部畅通！

---

## 四、支持的数据源与核心命令一览

| 你手里的数据形态 | 适配器参数 (`--corpus-type`) | 一句话说明 |
| :--- | :--- | :--- |
| 普通 `.mp4` 文件夹（如 VoxCeleb2 / LRS3 / 自有视频） | `directory_tree` | 自动按文件夹识别说话人并探测同名 `.wav` |
| 30 分钟会议/访谈长录像 | `longform_dialog` | 自动切窗（不丢结尾），按需解码不爆内存 |
| CANDOR 原始 `.zip` 双人自然对话 | `candor_zip` | 免解压直读独立双声道与真实说话人 ID |
| RoomReader 多人会议语料 | `roomreader` | 保留跨场次参与者/导师 ID（防泄漏） |
| 自定义视频清单（支持指定起止秒和人脸位置） | `jsonl_manifest` | 每行一个 JSON，最灵活的私有数据入口 |
| AVSpeech 161 卷冷库 `.tar` | `avspeech_conformed` | 免解压内存零落盘流式直读 + 262 万行锚点绑定 |

**常用命令行工具**（详细参数见 [CLI 手册](docs/reference/cli_and_api_reference.md)）：
- `avtse-download-models`：检查所需 AI 权重是否齐全
- `avtse-curate-corpus` / `avtse-curate-fleet`：单卡 / 双卡多进程跑离线提纯（A800 单路稳态 **~1.9 秒/条**）
- `avtse-inspect-html`：生成离线交互式 HTML 试听体检页（支持 `1/2` 键零延迟切换混合音与答案音）
- `avtse-build-benchmark` / `avtse-eval-benchmark`：构建与评测 6 大分桶固化可复现测试集
- `avtse-omni-audit`：接入 2026 多模态 Omni 大模型（本地 `Qwen3-Omni-30B`，`WeMM-Video-9B` 可选；云端 `Qwen3.8-Omni-Flash` / `Gemini`）做灰区裁判与测试集双盲复核
- `avtse-verify-e2e`：端到端训练前反向与评测冒烟检查

---

- **当前版本**：`2.2.0` · **Python** `>= 3.10` · **PyTorch** `>= 2.1 (CUDA 12.x)` · **许可协议**：`Apache-2.0`
- **完整文档地图**：[`docs/README.md`](docs/README.md) · **历史演进与审计归档**：[`docs/archive/`](docs/archive/v1_to_v2p1_evolution_and_retention_audit.md)
