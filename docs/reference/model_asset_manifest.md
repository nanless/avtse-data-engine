# 模型与关键资产清单（2026-12-11 核验）

> 目的：把“文档声称已下载”的模型与磁盘实际路径、大小、许可状态对齐。  
> 方法：`du -shL`（跟随符号链接，统计实际权重体积）+ `scripts/audit_model_assets.py` 精确文件大小/SHA256 核验。
>
> 注意：部分符号链接指向 `/aispeech-cfs/.../20261204-migration/...` 冷备；删除或迁移冷备会使本地路径失效。

## 1. 已核验可用的本地模型

| 模型 | 本地路径 | 实际体积 | 用途 | 许可/备注 |
| :--- | :--- | ---: | :--- | :--- |
| `WeMM-Video-9B` BF16 | `/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/WeMM-Video-9B` | 20.98G | 本地 Omni 灰区裁判（可选主力） | Apache-2.0；5 个 shard SHA OK；Transformers smoke 与 OpenAI-compatible server 均跑通（20.98GB 显存）；vLLM 待部署 |
| `Qwen3-Omni-30B-A3B-Instruct` | `/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/Qwen--Qwen3-Omni-30B-A3B-Instruct` | 66G | 本地 Omni 默认备选 | 见上游模型卡；权重为冷备符号链接 |
| `Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | `/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | 62G | 本地 Omni 备选 | NVIDIA Open Model License；见模型卡 |
| `MiniCPM-o-4_5` | `/root/group-shared/voiceprint/models/MiniCPM-o-4_5` | 19G | 端侧/全双工 Omni 备选 | 见上游模型卡 |
| `audio-flamingo-next-hf` | `/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/audio-flamingo-next-hf` | 16G | 音频理解/时序推理 | 见上游模型卡 |
| `SAM-Audio large` | `/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/sam-audio-large` | 14.86G | 只读残差探针（SAJ） | SAM License；ModelScope `facebook/sam-audio-large`；`checkpoint.pt` 14,861,356,211 B |
| `SAM-Audio judge` | `/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/sam-audio-judge` | 6.14G | SAJ 感知评分 | SAM License；ModelScope `facebook/sam-audio-judge`；`model.safetensors` 6,135,257,784 B |
| `StableSyncNet` | `/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/stable_syncnet` | 1.61G `.pt` + 1.61G ONNX | 口型同步/ASD 可选 hook | 官方 `stable_syncnet.pt` SHA256 `77678d...`；ONNX 已接入 `visual.stable_syncnet_onnx`（默认关闭）；112→256 上采样校准不可靠，需 256p 面孔流后再启用 |
| `FireRedVAD` | `/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/FireRedVAD` | 6.8M | Speech/Singing/Music AED | Apache-2.0；AED 后端已跑通（A1 speech 0.9204 / music 0.0217；A5 0.8945 / 0.0221）；advisory，未进硬门控 |
| `BiSeNet face-parsing` | `/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/face-parse-bisent` | 147M | 像素级嘴唇遮挡 | `79999_iter.pth` SHA256 `468e13...`；已导出 `bisenet_face_parsing.onnx`，ORT 跑通；已接入 `visual.lip_occlusion_onnx` 可选开关（默认关闭） |
| `Nemotron-3 Diarization` ONNX | `/root/group-shared/voiceprint/annotation_v2_20261125/models_v80/nemotron-3-diarization-onnx/onnx/` | 571M（FP16 191M data） | 10ms 8-speaker diarization / VAD | 见模型卡；`model.onnx` 依赖 external data |
| `Qwen3-ASR-1.7B` | `/root/group-shared/voiceprint/models/Qwen3-ASR-1.7B_7278e1e` | 4.4G | ASR | 见上游模型卡 |
| `Qwen3-ForcedAligner-0.6B` | `/root/group-shared/voiceprint/models/models--Qwen--Qwen3-ForcedAligner-0.6B` | 1.8G | 80 ms 词级时间戳 | 见上游模型卡 |
| `PE-A-Frame-Large` | `/root/group-shared/voiceprint/models/a800_2gpus/PE-A-Frame-Large_d7fd29e06eff` | 5.5G | 音视频帧/事件表征 | 见上游模型卡 |
| `AV-HuBERT` | `/root/group-shared/voiceprint/models/a800_2gpus/code/github_repos/MMS-LLaMA-fork/pretrained_models/avhubert` | 3.7G | 唇读/视觉语音特征 | 见上游模型卡 |

## 2. 未完成的是“接入”，不是权重

| 项目 | 状态 | 说明 |
| :--- | :--- | :--- |
| `WeMM-Video-9B` 服务 | 待部署 | 权重已落盘；需 patched vLLM 0.18.0/0.31.0 或 Transformers `trust_remote_code` |
| `SAM-Audio` 推理代码 | 待接入 | 权重已落盘；需 `facebookresearch/sam-audio` 与 `sam_audio` 包；当前只作为只读资产 |

## 3. 维护规则

1. 新增/迁移模型后，先跑 `python scripts/audit_model_assets.py --out-json outputs/audits/model_assets_2026_12_11.json`。
2. 文档引用模型时，必须同时写“路径 + 体积 + 许可 + 是否已落盘”；不得只写“本机已有”。
3. 符号链接模型必须在备注中标注“冷备符号链接”，避免误删冷备后仍以为本地可用。
4. 每次发布前复核本表；`audit_model_assets.py` 失败时不得对外声称资产齐全。
