# 实操 02｜造一份防泄漏、可复现的标准化测试集

训练模型最怕两件事：
1. **“考题泄露”**：同一个说话人既出现在训练集、又出现在测试集，模型靠背熟声音拿了虚假高分；
2. **“每次考卷不一样”**：改完模型再测，结果随机拼出的混音变简单了，根本不知道模型是真变强还是运气好。

本引擎自带 **防泄漏隔离器（Stage-1.5）+ 双轨标准化测试集产线（Track A 固化压测 + Track B 真实对话）**，彻底堵死这两个坑。

---

## 第 1 步：跨库说话人零泄漏隔离（严防同人跨集）

就算你已经按文件夹分开了训练集和测试集，来自 YouTube 的不同视频（或跨 AVSpeech / VoxCeleb2 / LRS3 / CANDOR）里依然可能有**同一个人**。用 `speaker_dedup.py` 跑一次「声纹 + 人脸」双模态查重，只要测试集出现过的说话人簇，一律从训练集里物理剔除：

```python
from avtse_curator.pipeline.speaker_dedup import (
    cluster_and_quarantine_speaker_leakage,
    load_identity_records_from_assets,
)

train_recs = load_identity_records_from_assets("outputs/curated_train/assets", corpus="avspeech", split="train")
test_recs = load_identity_records_from_assets("outputs/curated_test/assets", corpus="avspeech", split="test")

audit = cluster_and_quarantine_speaker_leakage(train_recs + test_recs)
print("跨集泄漏说话人簇数量（必须为 0）:", audit["train_eval_cluster_overlap"])
print("已从训练集自动隔离的潜在泄漏片段数:", len(audit["quarantined_train_ids"]))
# 将每个片段的 speaker_group_id 替换为 audit["cluster_ids"][clip_id]，既防泄漏又防训练自混！
```

---

## 第 2 步：一键固化 Track A「6 大分桶」长视频压测基准

只使用**测试集专属说话人**的提纯目录（且自动切出 OpenSLR28 真实 RIR 和噪声的 `test` 专属房间/文件，不与训练集重叠）：

```bash
# scale=1.0 生成完整 600 条（~5 小时）；初次验证可先用 --scale 0.1 生成 60 条快速体验
avtse-build-benchmark \
  --assets-dir outputs/curated_test/assets \
  --rir-root /root/group-shared/voiceprint/data/noise/rirs_noises/RIRS_NOISES \
  --noise-root /root/group-shared/voiceprint/data/noise \
  --scale 0.1 \
  --seed 202601 \
  --out-dir outputs/benchmarks/avtse_bench_v1
```

`--noise-root` 会自动发现并分层采样服务器上最干净的真实环境声库（`WHAM!` 真实咖啡馆/酒吧、`CHiME-4` 咖啡/街景/公交、`DEMAND` 净场景、`QUT-NOISE`、`OpenSLR28` 实测房间底噪、白名单日常键盘/关门/脚步自录声、`MUSAN` 纯器乐轻音乐），并经过 80Hz 高通 + 6 维声学体检门控（自动剔除刺耳警笛/尖啸/爆音/漏网人声）。

它会确定性地固化出 **6 个专门挑刺的压测分桶**（`PCM_24` 无损静音底噪，两次构建 SHA-256 比特完全一致）：

| 分桶代号 | 专门考模型什么本事？ |
| :--- | :--- |
| **`A1_standard_4state`** | 综合主榜：书房/客厅/办公室自然多人对话（`SS/SQ/QS/QQ`）+ 自然房间混响保留 + 多句零复读 |
| **`A2_zero_target_silence`** | **绝对静音考卷（0% 主角说话）**：主角全程闭嘴，旁人持续自然交谈，专门抓“爱漏音、关不掉话筒”的模型 |
| **`A3_post_lock_occlusion`** | **锁定后挡嘴考卷**：前段露脸锁定后，分别考 `0.6–2s`、`2–5s`、`5–10s+` 三档遮挡是否掉链子 |
| **`A4_strong_natural_reverb`** | **大房间/咖啡馆强回音考卷（`RT60 0.45–0.85s`）**：检验模型是否忠实保留自然混响、不产生金属去混响怪声 |
| **`A5_hard_neg_lip_motion`** | **假动嘴地狱考卷**：大量 `QS` 区间主角张嘴但不发声 + 旁人声音更响（`-10~0 dB SIR`），`QQ` 冷场严格闭嘴 |
| **`A6_wild_compound_stress`** | **野外复合考卷**：2~3 人自然抢话 + 同室真实器乐 BGM + H.264 压缩模糊暗光 + 遮挡 + 音画微错位 |

---

## 第 3 步：一键评测你的模型 & 看懂小白成绩单

把你的模型在 `outputs/benchmarks/avtse_bench_v1/episodes/.../mixture.wav` 上跑出的预测音频存成 `<predictions_dir>/<episode_id>.wav`，然后跑：

```bash
# 不传 --predictions-dir 会自动跑「原始混合音直通」当 0 dB 下界基线
avtse-eval-benchmark \
  --benchmark-dir outputs/benchmarks/avtse_bench_v1 \
  --predictions-dir outputs/my_model_preds \
  --out-json outputs/benchmarks/my_model_scorecard.json
```

### 小白成绩单速查表（多少分算好、多少分算翻车？）

| 成绩单指标 | 一句话大白话 | 翻车警报 | 刚入门 | 优秀线 |
| :--- | :--- | :---: | :---: | :---: |
| **`active_si_sdri_db`** | 主角说话时，声音变干净了多少 dB（越高越好） | `< 0 dB`（若出现 **`-27 dB`** 说明模型偷懒全输出静音！） | `+6 ~ +9 dB` | **`>= +12 dB`** |
| **`ss_si_sdri_db`** | 多人同时抢话时的分离提升（最硬指标） | `< +3 dB` | `+7 ~ +10 dB` | **`>= +12 dB`** |
| **`fer` / `qs_fer`** | 主角闭嘴时，有多少比例的静音窗漏出了别人声音（越低越好） | `> 20%`（0.20） | `5% ~ 10%` | **`<= 2%`（0.02）** |
| **`qs_esr_db`** | 主角闭嘴、旁人大声说时，把旁人声音压低了多少 dB（越高越好） | `< 15 dB` | `25 ~ 35 dB` | **`>= 40 dB`** |
| **`qq_output_power_dbfs`** | 大家都安静冷场时，输出底噪有多小（越负越安静） | `> -45 dBFS` | `-55 ~ -65 dBFS` | **`<= -70 dBFS`** |
| **`occ_0_2s / 2_5s / 5s_plus`** | 挡嘴 `0–2s / 2–5s / >5s` 时还能不能跟住主角 | 相比 `vis_active` 掉点 `> 5 dB` | 掉点 `2 ~ 4 dB` | **`>5s` 仍稳住 `<= 2 dB` 掉点** |

---

## 第 4 步（进阶）：Track B 真实世界无真值测试 + 2026 Omni 双盲复核

如果要在真实录制的无干声测试集（如本机已有的 `RealSSA-Real`、`Real-World-AVSE`、`CANDOR` 留出会话、`MISP`）上评测：
1. 用 `avtse_curator.benchmark.evaluate_bidirectional_visual_bypass` 做**双向配对防作弊检查**（同一双人视频分别喂 A 和 B 的脸，确认模型不是偷懒一直输出声音大的人）；
2. 用 `evaluate_reference_free_real_episode` 统计 **静音段 `FER` + `Qwen3-ASR` 词错误率 WER + 目标声纹余弦/串音差值 + `DNSMOS-P808`**；
3. 用 `avtse-omni-audit` 让本地 `Qwen3-Omni-30B`（或可选 `WeMM-Video-9B`）与云端 `Qwen3.8-Omni-Flash` / `Gemini` 对真实测试集做双盲质检，只把 5% 分歧样本交给人工 1 分钟复核！
