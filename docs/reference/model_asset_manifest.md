# 模型与关键资产清单（2026-12-11 核验）

> 目的：把“文档声称已下载”的模型与磁盘实际路径、大小、许可状态对齐。  
> 方法：`du -shL`（跟随符号链接，统计实际权重体积）+ `find` 路径核验。  
> 注意：符号链接指向 `/aispeech-cfs/.../20261204-migration/...` 冷备；删除或迁移冷备会使本地路径失效。

## 1. 已核验可用的本地模型

| 模型 | 本地路径 | 实际体积 | 用途 | 许可/备注 |
| :--- | :--- | ---: | :--- | :--- |
| `Qwen3-Omni-30B-A3B-Instruct` | `/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/Qwen--Qwen3-Omni-30B-A3B-Instruct` | 66G | 本地 Omni 灰区裁判/双盲投票默认备选 | 见上游模型卡；权重为符号链接 |
| `Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | `/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | 62G | 本地 Omni 备选 | NVIDIA Open Model License；见模型卡 |
| `MiniCPM-o-4_5` | `/root/group-shared/voiceprint/models/MiniCPM-o-4_5` | 19G | 端侧/全双工 Omni 备选 | 见上游模型卡 |
| `audio-flamingo-next-hf` | `/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/audio-flamingo-next-hf` | 16G | 音频理解/时序推理 | 见上游模型卡 |
| `Nemotron-3 Diarization` ONNX | `/root/group-shared/voiceprint/annotation_v2_20261125/models_v80/nemotron-3-diarization-onnx/onnx/` | 571M（FP16 191M data） | 10ms 8-speaker diarization / VAD | 见模型卡；`model.onnx` 依赖 external data |
| `Qwen3-ASR-1.7B` | `/root/group-shared/voiceprint/models/Qwen3-ASR-1.7B_7278e1e` | 4.4G | ASR | 见上游模型卡 |
| `Qwen3-ForcedAligner-0.6B` | `/root/group-shared/voiceprint/models/models--Qwen--Qwen3-ForcedAligner-0.6B` | 1.8G | 80 ms 词级时间戳 | 见上游模型卡 |
| `PE-A-Frame-Large` | `/root/group-shared/voiceprint/models/a800_2gpus/PE-A-Frame-Large_d7fd29e06eff` | 5.5G | 音视频帧/事件表征 | 见上游模型卡 |
| `AV-HuBERT` | `/root/group-shared/voiceprint/models/a800_2gpus/code/github_repos/MMS-LLaMA-fork/pretrained_models/avhubert` | 3.7G | 唇读/视觉语音特征 | 见上游模型卡 |
| `FireRedVAD` | `/root/.cache/huggingface/hub/models--FireRedTeam--FireRedVAD` | 指针（1.5K） | Speech/Singing/Music AED | 实际权重路径待补；见 HF 模型卡 |
| `SAM-Audio` 代码仓 | `/root/group-shared/voiceprint/models/a800_2gpus/code/github_repos/sam-audio` | 4.5G（含 `imagebind_huge.pth`） | 只读残差探针（SAJ） | `sam-audio-large` / `sam-audio-judge` 权重未找到 |

## 2. 未找到/待下载（不得在文档中写成“本机已下载”）

| 资产 | 状态 | 处理 |
| :--- | :--- | :--- |
| `Tencent WeMM-Video-9B` | 未在模型根目录找到 | 标“待下载/可选”；若启用需 patched vLLM |
| `facebook/sam-audio-large` | 未找到 safetensors | 标“待下载/可选”；找到后补绝对路径 |
| `facebook/sam-audio-judge` | 未找到 safetensors | 同上 |
| `stable_syncnet16.onnx` | 在 `/root/group-shared/voiceprint` 7 层内未找到 | 补路径或标“待核验” |
| `BiSeNet 79999_iter.pth` | 在 `/root/group-shared/voiceprint` 7 层内未找到 | 补路径或标“待核验” |

## 3. 维护规则

1. 新增/迁移模型后，先跑 `du -shL <path>` 与 `find <path> -maxdepth 2 -type f -size +100M`，再更新本表。
2. 文档引用模型时，必须同时写“路径 + 体积 + 许可 + 是否已落盘”；不得只写“本机已有”。
3. 符号链接模型必须在备注中标注“冷备符号链接”，避免误删冷备后仍以为本地可用。
4. 每次发布前用 `scripts/audit_model_assets.py`（若已落地）或本表人工复核。
