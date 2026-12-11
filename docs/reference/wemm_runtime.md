# WeMM-Video-9B 本地运行说明（2026-12-11）

## 当前状态

- **Transformers 单路 smoke 已跑通**：文本、视频+音频均返回非空答案。
- **OpenAI-compatible smoke server 已跑通**：`/v1/chat/completions` 可被 `avtse-omni-audit` 直接调用。
- **vLLM 服务尚未部署**：WeMM 需要 patched vLLM 0.18.0/0.31.0；当前先用 Transformers server 做质量验证。
- 模型：`/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/WeMM-Video-9B`（20.98GB，5 shard SHA256 已核验）。

## 隔离运行环境

不要把 Transformers 5.2 装进主 `avtse-data-engine` 环境。当前使用持久化的隔离目录：

```text
/root/group-shared/voiceprint/models/a800_2gpus/code/wemm_runtime/
├── pydeps/          # transformers 5.2.0 + huggingface_hub 1.3.0 + torchcodec 0.10.0
└── ffmpeg8/         # FFmpeg 8 shared libs（torchcodec 需要 libavutil.so.60）
```

关键版本：

| 组件 | 版本 | 原因 |
| :--- | :--- | :--- |
| Python | 3.10（主 Conda 环境） | 当前主机可用 |
| PyTorch | 2.10.0+cu128 | 主环境已有 |
| Transformers | 5.2.0 | 旧版 4.57 不兼容 WeMM Processor |
| Hugging Face Hub | 1.3.0 | Transformers 5.2 要求 `>=1.3.0` |
| torchcodec | 0.10.0 | 与 torch 2.10 ABI 匹配 |
| FFmpeg | 8（shared） | torchcodec 0.10 不支持系统 FFmpeg 9 |

## 运行命令

```bash
cd /root/code/github_repos/avtse-data-engine
CUDA_VISIBLE_DEVICES=0 ./scripts/run_wemm_smoke.sh --text-only --max-new-tokens 32
CUDA_VISIBLE_DEVICES=0 ./scripts/run_wemm_smoke.sh --max-new-tokens 48
```

脚本会设置：

```bash
PYTHONPATH=$WEMM_RUNTIME/pydeps
LD_LIBRARY_PATH=$WEMM_RUNTIME/ffmpeg8/lib:/root/miniforge3/envs/avtse-data-engine/lib
HF_HUB_OFFLINE=1
```

## OpenAI-compatible server

启动：

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/run_wemm_server.sh --port 8010
```

就绪标志：日志出现 `READY http://127.0.0.1:8010/v1`。检查：

```bash
curl http://127.0.0.1:8010/health
curl http://127.0.0.1:8010/v1/models
```

`avtse-omni-audit` 两种模式都已端到端跑通：

```bash
avtse-omni-audit --parquet ... --assets-dir ... --max-clips 1 \
  --primary-url http://127.0.0.1:8010/v1 --primary-model WeMM-Video-9B \
  --media-mode frames_plus_audio --out-json /tmp/omni_frames.json

avtse-omni-audit --parquet ... --assets-dir ... --max-clips 1 \
  --primary-url http://127.0.0.1:8010/v1 --primary-model WeMM-Video-9B \
  --media-mode video_url --out-json /tmp/omni_video.json
```

实测结果：

| 模式 | `total_audited` | `admit_as_clean_target` | `confidence` | `raw_error` |
| :--- | ---: | :---: | ---: | :--- |
| `frames_plus_audio` | 1 | true | 0.95 | null |
| `video_url` | 1 | true | 0.95 | null |

13 条 Track A 分桶校准已通过：**13/13 返回合法 JSON、`raw_error=null`**；A1（3/3）、A3（3/3）、A4（2/2）、A6（1/1）接受；A2 目标缺席（2/2）与 A5 假动嘴（2/2）拒绝。首轮 A2 曾误收，在 system prompt 增加“目标身份一致性/目标缺席必须拒绝”规则后修复。13 条约 108s（单进程串行）。

服务端限制：

- 单进程 + `MODEL_LOCK`，同一时刻只跑一个 generate；适合 smoke/低并发，不适合生产吞吐。
- 图片模式最多取 8 帧；`video_url` 模式优先用原生视频并忽略抽帧。
- 只支持 base64 `data:` URI；不支持 HTTP 拉流、streaming、tools、并发批处理。
- 峰值 CUDA 显存约 **20.98GB**（BF16）。
- 生产并发请走 patched vLLM；此 server 只作为审计/回归桥接。

## 实测结果（A800 80GB，CUDA 0）

| 项目 | 结果 |
| :--- | ---: |
| Processor 加载 | ~4 s |
| 模型加载（BF16, device_map=auto） | 22.5 s |
| 文本生成（32–64 new tokens） | 2.0–2.5 s |
| 视频+音频生成（48 new tokens） | 2.5 s |
| 峰值 CUDA 显存 | 21.22 GB |

文本答案示例（截断）：`To find the end time, add the duration of the meeting to the start time: 1. Start Time: 09:45 ...`
视频+音频答案示例（截断）：`The video features a split-screen layout. On the left, a man ... is speaking directly to the camera ...`

## 已知限制

- 当前是**单路 Transformers**，不是 OpenAI-compatible server；`avtse-omni-audit` 还不能直接指向它。
- 下一步二选一：
  1. 按 Tencent serving guide 部署 patched vLLM 0.18/0.31，暴露 `/v1/chat/completions`；
  2. 写一个 FastAPI 包装层，把 `processor.apply_chat_template + model.generate` 暴露成 OpenAI-compatible endpoint（只建议 smoke/低并发）。
- `torchcodec` 依赖 FFmpeg 8 shared libs；不要用系统 `/usr/bin/ffmpeg`（4.2）或主环境 FFmpeg 9 替代。
- 模型卡要求 `enable_thinking` 控制 Instruct/Thinking；当前 smoke 用 `enable_thinking=False`。
- 生成结果用于质检时需要结构化 JSON prompt；当前 smoke 只验证“能看能听能答”。

## 后续验收

1. ~~5 条 BORDERLINE 片段用 `--media-mode video_url` 走 `avtse-omni-audit`~~（已完成 1 条 frames+audio 和 1 条 video_url）。
2. 扩到 20 条片段，记录 p50/p95 延迟、峰值显存、并发 1/2/3。
3. 与 Qwen3-Omni / Qwen3.8-Omni-Flash 做 50 条黄金集对比后，再决定是否设为默认本地裁判。
4. 若并发需求明确，按 Tencent serving guide 部署 patched vLLM 0.18/0.31，替换本 server。
