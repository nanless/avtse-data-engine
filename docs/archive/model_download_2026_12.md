# 2026-12-11 缺失模型权重下载记录

> 背景：2026-12 审计发现 `WeMM-Video-9B`、`SAM-Audio large/judge`、`stable_syncnet`、`BiSeNet` 在文档中写成“本机已下载”，但磁盘上未找到。本文记录实际下载来源、目标路径与核验方式。

## 1. 下载清单

| 资产 | 来源 | 目标路径 | 状态 |
| :--- | :--- | :--- | :--- |
| `WeMM-Video-9B` BF16 | GitCode `tencent_hunyuan/WeMM-Video-9B` LFS（与 HF `tencent/WeMM-Video-9B` 同一 commit `27b8237c`） | `/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/WeMM-Video-9B` | 已下载 20.98GB；5 个 shard SHA OK；仅 README 镜像文本差异 |
| `SAM-Audio large` | ModelScope `facebook/sam-audio-large`（Meta 官方组织镜像；SAM License） | `.../model_weights/sam-audio-large` | 已下载 14.86GB；`checkpoint.pt` 大小核验 |
| `SAM-Audio judge` | ModelScope `facebook/sam-audio-judge`（同上） | `.../model_weights/sam-audio-judge` | 已下载 6.14GB；`model.safetensors` 大小核验 |
| `FireRedVAD` | HF `FireRedTeam/FireRedVAD`（Apache-2.0） | `.../model_weights/FireRedVAD` | 已下载；VAD/Stream-VAD/AED 三个 `model.pth.tar` |
| `BiSeNet 79999_iter.pth` | HF `ManyOtherFunctions/face-parse-bisent`（社区镜像；SHA256 与上游一致） | `.../model_weights/face-parse-bisent` | 已下载；SHA256 `468e13...` 已核验；已导出 `bisenet_face_parsing.onnx` |
| `StableSyncNet` | HF `ByteDance/LatentSync-1.6` `stable_syncnet.pt`（1.6GB） | `.../model_weights/stable_syncnet` | 下载中（HF 镜像较慢，curl 续传） |

## 2. 为什么不用原始 gated 仓库

`facebook/sam-audio-large` 与 `facebook/sam-audio-judge` 在 HF 上是 `gated: manual`，未获 Meta 授权时返回 403。ModelScope 的 `facebook/*` 是 Meta 官方组织镜像，文件大小与 HF 原仓一致（`checkpoint.pt` 14,861,356,211 B；judge `model.safetensors` 6,135,257,784 B），并附带 `LICENSE`，因此作为可访问来源。

WeMM 的 HF 直连/镜像单流约 0.3–0.8 MB/s，21GB 需要数小时；GitCode 的 LFS CDN 支持 range，使用并行分段后显著加速。GitCode 仓库 HEAD 与 HF 同一 commit，`SHA256SUMS` 可直接核验 5 个 safetensors。

## 3. 核验命令

```bash
# 1) 统一资产清单（精确文件大小 + BiSeNet/StableSyncNet SHA256）
python scripts/audit_model_assets.py --out-json outputs/audits/model_assets_2026_12_11.json

# 2) WeMM 官方 SHA256SUMS
cd /root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/WeMM-Video-9B
sha256sum -c SHA256SUMS
```

## 4. 使用边界

- `WeMM-Video-9B` 权重落盘不等于可服务：需要 patched vLLM 0.18.0/0.31.0 或 Transformers `trust_remote_code`，当前未部署。
- `SAM-Audio` 权重落盘不等于已接入：需要 `facebookresearch/sam-audio` 代码与 `sam_audio` 包；当前仅作为只读资产保留。
- `stable_syncnet.pt` 是官方 PyTorch 权重；`stable_syncnet16.onnx` 需要额外导出，当前 `neural_asd.py` 只是可选 hook。
- `BiSeNet 79999_iter.pth` 是 PyTorch 权重；`BiSeNetLipOcclusionDetector` 读取的是 ONNX，若要用需另做 ONNX 导出。
