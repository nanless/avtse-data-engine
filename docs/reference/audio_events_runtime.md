# FireRedVAD AED 本地运行说明（2026-12-11）

## 当前状态

- **AED 后端已跑通**：`FireRedAedaed` 加载 `.../FireRedVAD/AED`，在真实 benchmark 片段上返回 speech/singing/music 概率。
- **仍为 advisory**：没有进 `stage4_purity` 硬门控，也没有写回 Parquet；先用于观察和校准。
- 权重：`/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/FireRedVAD`（VAD / Stream-VAD / AED）。

## 隔离运行环境

```text
/root/group-shared/voiceprint/models/a800_2gpus/code/fireredvad_runtime/pydeps
```

安装：`fireredvad==0.0.2` + `kaldiio` + `kaldi-native-fbank` + `textgrid`。不要把其依赖装进主环境；用 `PYTHONPATH` 隔离。

## 运行

```bash
cd /root/code/github_repos/avtse-data-engine
./scripts/run_fireredvad_smoke.sh
./scripts/run_fireredvad_smoke.sh --wav outputs/demo_production_v2p3/demo_benchmark/episodes/A5_hard_neg_lip_motion/A5_hard_neg_lip_motion__0000/mixture.wav
```

`FireRedVADAEDWrapper` 支持传根目录（自动识别 `AED/` 子目录）或直接传 `.../FireRedVAD/AED`。

## 实测结果

| 片段 | speech | singing | music | backend |
| :--- | ---: | ---: | ---: | :--- |
| A1 常规对话 | 0.9204 | 0.0035 | 0.0217 | `fireredvad_aed` |
| A5 假动嘴硬负例 | 0.8945 | 0.0033 | 0.0221 | `fireredvad_aed` |

## 已知限制

- 输入必须是 16 kHz 单声道 WAV；当前 wrapper 用 float32，内部转 PCM-16。
- `FireRedAedConfig()` 使用默认阈值；未针对本数据集的音乐/歌唱边界校准。
- 只输出 clip-level 均值/比例；要进硬门控需要按 `stage4_purity` 的误拒率做 20–50 条校准。
- 当前没有 GPU 加速配置；CPU 可用。

## 下一步

1. 在 20 条含 BGM/歌唱/纯人声片段上跑 AED，与 SWIPE/Brouhaha 对比。
2. 只对 `music_prob_mean` / `singing_prob_mean` 超阈值的样本做软告警，不直接拒收。
3. 确认误拒率不增加后，再考虑接入 `stage4_purity`。
