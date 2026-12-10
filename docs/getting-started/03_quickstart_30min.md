# 03｜30 分钟从零跑通实战（小白手把手指南）

跟着下面 4 步做，每一步都有**直接复制粘贴的命令**和**预期看到的输出**。

> ⚠️ **唯一一条重要铁律**：本机系统根盘 `/` 空间较小，跑测试或临时缓存时请统一使用仓库内 `.tmp` 目录或 `/root/group-shared/`，不要写到系统 `/tmp`。

---

## 第 1 步（5 分钟）：激活环境并检查模型权重

```bash
cd /root/code/github_repos/avtse-data-engine

# 激活已装好的 Conda 环境（如果新机器还没装，先执行 bash env/setup_env.sh）
source /root/miniforge3/bin/activate avtse-data-engine

# 检查所有必需的 AI 模型权重是否就绪
avtse-download-models --config configs/dev_a800_2gpus.yaml
```

**看到下面最后一行就说明权重全齐了：**
```text
=== avtse-data-engine Model Registry Audit ===
  nemotron3_diar_onnx    : OK -> ...
  redimnet2_plus_onnx    : OK -> ...
  brouhaha_onnx          : OK -> ...
  dnsmos_primary_onnx    : OK -> ...
All required ONNX weights verified.
```

---

## 第 2 步（5 分钟）：拿 20 条视频跑通第一次离线提纯

### 情况 A：如果你手里有一个自己的 `.mp4` 文件夹（最常见）
假设你的目录长这样（每个子文件夹代表一个说话人）：
```text
my_videos/
├── zhangsan/
│   ├── clip1.mp4
│   └── clip2.mp4
└── lisi/
    └── clip1.mp4
```
直接跑：
```bash
avtse-curate-corpus \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type directory_tree \
  --corpus-name my_data \
  --source-path /path/to/my_videos \
  --max-clips 20 \
  --device-id 0 \
  --out-dir outputs/my_first_run \
  --save-assets \
  --resume
```

### 情况 B：如果你就在 A800 服务器上，想直接拿 AVSpeech 冷库体验
```bash
avtse-curate-corpus \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type avspeech_conformed \
  --volume-label test-00-07 \
  --max-clips 20 \
  --device-id 0 \
  --out-dir outputs/my_first_run \
  --save-assets \
  --resume
```

大约 **40 秒** 就能跑完 20 条！跑完后，看看 `outputs/my_first_run/` 里多出了什么：

```text
outputs/my_first_run/
├── avspeech_test-00-07_n20.done.json         # 👈 成绩单汇总（留存率多少、耗时多少、代码版本）
├── avspeech_test-00-07_n20.curated.parquet   # 👈 每一条视频的 48 列详细体检表
└── assets/avspeech_test-00-07_n20/           # 👈 真正用来训练的成品素材都在这里！
    ├── avspeech__xxx.target.wav              # ✅ 合格正样本的干净音频（保留自然回音）
    ├── avspeech__xxx.npz                     # ✅ 合格正样本的对齐人脸 + 混响 C50 + 遮挡标签
    └── avspeech__yyy.neg.npz                 # 🔇 被拒视频里回收的纯闭嘴画面（没有 .wav！）
```

---

## 第 3 步（5 分钟）：生成交互式 HTML 网页，亲眼看、亲耳听！

不要干瞪着 `.npz` 发呆！敲下面两条命令，生成纯离线网页（下载到本地电脑双击浏览器就能打开）：

```bash
# 1. 看「第一步提纯」结果：为什么有的留、有的扔
avtse-inspect-html \
  --mode curation \
  --parquet outputs/my_first_run/avspeech_test-00-07_n20.curated.parquet \
  --assets-dir outputs/my_first_run/assets/avspeech_test-00-07_n20 \
  --samples 12 \
  --out-html outputs/reports/my_curation_check.html

# 2. 听「第二步混音」效果：按空格播放，按键盘 1/2 瞬切「混合吵闹音 ↔ 目标答案音」
avtse-inspect-html \
  --mode mixing \
  --assets-dir outputs/my_first_run/assets/avspeech_test-00-07_n20 \
  --samples 6 \
  --episode-sec 18.0 \
  --out-html outputs/reports/my_mixing_preview.html
```

---

## 第 4 步（5 分钟）：验证数据能直接流进 PyTorch 训练

```bash
avtse-verify-e2e \
  --assets-dir outputs/my_first_run/assets/avspeech_test-00-07_n20 \
  --episode-sec 16.0 \
  --batch-size 2
```

只要终端输出 `"grad_norm_finite": true`，就代表：**从原始视频 → 提纯资产 → 16 秒四态动态混音 → 全脸+嘴唇双流 → 静音感知 Loss 反向传播 → 四态评测打分**，整条产线已在你的机器上 100% 闭环打通！

---

👉 **下一步去哪？**
- 想大规模跑自己的全部数据集（包括 CANDOR / RoomReader / 长会议录像）→ [实操手册 01：造训练集](../cookbook/01_curate_your_videos.md)
- 想造一份防作弊的标准化测试集 → [实操手册 02：造测试集](../cookbook/02_build_eval_benchmark.md)
- 想把数据接入你自己的 PyTorch 训练脚本 → [实操手册 04：接入训练代码](../cookbook/04_connect_to_training.md)
