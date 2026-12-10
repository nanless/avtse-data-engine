# 04. 跨数据集扩展指南与双 A800 服务器（`dev_a800_2gpus`）生产运维手册

## 1. 多数据集接入矩阵（Pluggable Multi-Corpus Adapters）

`avtse-data-engine` 原生内置三类通用适配器，无需修改核心状态机或门控代码即可处理任意新数据集：

| 适配器类型 (`--corpus-type`) | 适用数据集 | 输入结构要求 | CLI 调用示例 |
| :--- | :--- | :--- | :--- |
| `avspeech_conformed` | **AVSpeech** 冷库 `conformed` 分卷 | 161 卷 `.tar` + `*.members.jsonl.gz` + 官方 `avspeech_{train,test}.csv` | `avtse-curate-corpus --config configs/dev_a800_2gpus.yaml --corpus-type avspeech_conformed --volume-label train-00-01 --out-dir outputs/avspeech` |
| `directory_tree` | **VoxCeleb2**、**VoxBlink2**、**LRS2/LRS3**、**MuAViC**、**Mandarin-AVSR**、**WildVSR** | 任意层级目录下的 `.mp4`（自动解码内嵌音轨或匹配同名 `.wav`） | `avtse-curate-corpus --config configs/dev_a800_2gpus.yaml --corpus-type directory_tree --corpus-name voxceleb2 --source-path /path/to/vox2/mp4 --out-dir outputs/vox2` |
| `jsonl_manifest` | **CANDOR**、**RoomReader**、**UniTalk-ASD**、**Real-World-AVSE**、私有长视频集 | 每行 JSON：`{"item_key", "video_path", "audio_path"?, "group_id"?, "speaker_id"?, "face_x"?, "face_y"?}` | `avtse-curate-corpus --config configs/dev_a800_2gpus.yaml --corpus-type jsonl_manifest --corpus-name candor --source-path manifests/candor.jsonl --out-dir outputs/candor` |

## 2. `dev_a800_2gpus` 资源规划与两阶段课程训练建议

### 硬件与存储黄金法则
- **只读冷库 + 项目持久目录流式周转**：所有原始媒体与冷库 `.tar` 保持 100% 只读，流式解码暂存区默认绑定至项目共享目录 `/root/group-shared/voiceprint/work/avtse_engine_staging`（可通过 `paths.shm_staging_dir` 配置），单 Worker 峰值暂存占用低于 `120 MiB`。
- **双卡 A800-80GB 并行分片**：通过 `--device-id 0` 与 `--device-id 1` 按卷/分片双进程并行，所有 ONNX 会话自动启用 `CUDAExecutionProvider`（`cudnn_conv_algo_search="HEURISTIC"`），单卡显存占用约 `3.5 ~ 6.0 GiB`。
- **输出台账校验契约**：每个分片落盘 Zstd 压缩的 `*.curated.parquet` 及配套 `*.done.json`（记录 `parquet_sha256`、各门控淘汰原因分布、金银池留存率以及 `State B` 硬负例捕获数）。

### 推荐两阶段训练课程（Two-Stage Curriculum）
1. **Stage 1（高重叠分离主干预训练）**：使用 `AVSpeech` + `VoxCeleb2` 的 `Tier-Gold + Tier-Silver` 干声池，以较高重叠率（`SS` 占 60%+）预训练 `AV-TFGridNet + ISAM` 或 `AV-MossFormer2`，建立强时频掩码分离能力；
2. **Stage 2（真实长时话轮与静音零输出精调）**：切换至 **纯 `Tier-Gold` 原生态干声池 + 真实 `State B-Hard-Motion` 硬负例池 + `CANDOR / RoomReader` 原生 `30s~60s` 长对话片段**，按 `SS:SQ:QS:QQ = 42%:23%:23%:12%` 黄金配比开启 `SilenceAwareAVTSELoss` 联合微调，彻底压低误提取率（FER）并锁住长静默声纹记忆。
