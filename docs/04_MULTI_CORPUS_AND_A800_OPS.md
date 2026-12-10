> **文档导航**：[返回仓库主文档 (`../README.md`)](../README.md) · [01. 语料污染与管线失配审计](01_PIPELINE_MISMATCH_AUDIT.md) · [02. 三模态状态机与四级真缺陷门控](02_TRIMODAL_FSM_AND_CLEAN_GATES.md) · [上一篇：03. 四态动态混音与静音感知损失](03_DYNAMIC_MIXING_AND_LOSS_MATH.md) · **当前：04. 跨语料四适配器与双卡 A800 运维** · [下一篇：05. 前沿调研与全库代码审计](05_DEEP_RESEARCH_AND_CODE_AUDIT.md) · [06. v2.1 根因修复与实测留存审计](06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md)

# 04. 跨语料四适配器架构、资产存储 Schema、版本溯源契约与双卡 A800 生产运维手册

本文档与 `src/avtse_curator/io/{corpus_adapters.py,tos_conformed.py,companion_corpora.py}`、`src/avtse_curator/pipeline/curator_worker.py` 及 `configs/dev_a800_2gpus.yaml` 逐行对齐，系统说明如何零代码修改接入任意新多模态语料、输出资产与 48 列 Parquet / `.done.json` 的精确落盘契约，以及在双卡 NVIDIA A800 服务器（`dev_a800_2gpus`）上的大规模分片并发调度与严格项目目录存储规范。

## 1. 插件化跨语料四适配器架构（`io/corpus_adapters.py`）

`build_corpus_adapter` 工厂函数将不同物理组织形式的数据集统一抽象为 `BaseCorpusAdapter`（输出标准 `CorpusMediaItem` 元数据并通过上下文会话 `open_session()` 解码为 `25.0 fps / 16,000 Hz` 的 `DecodedAVClip`）：

| 适配器类型 (`--corpus-type`) | 实现类名 | 适用语料生态 | 核心 I/O 与解码机制 |
| :--- | :--- | :--- | :--- |
| **`avspeech_conformed`** | `AVSpeechConformedAdapter` | **AVSpeech** 冷库 `conformed` 161 卷 `.tar`（`200.9` 万对） | 解析 `<vol>.members.jsonl.gz` 偏移索引 + C 层前缀过滤 `<0.3s` 匹配 262 万行官方 CSV `(face_x, face_y)`；使用 `os.pread()` 免解压定点读取单条 `.mp4 + .wav` 至项目暂存目录 `shm_staging_dir` 并校验 SHA-256 |
| **`directory_tree`** | `DirectoryVideoCorpusAdapter` | **VoxCeleb2**、**VoxBlink2**、**LRS2 / LRS3**、**MuAViC**、**WildVSR** | 递归扫描目录树下全部 `.mp4 / .mkv / .webm / .mov`，自动以父目录层级提取说话人聚类 `group_id = f"{corpus_name}:{speaker_dir}"`，优先配对同名 `.wav` 或自动提取容器内嵌音轨 |
| **`longform_dialog`** | `LongFormDialogCorpusAdapter` | **CANDOR**、**RoomReader**、**MISP**（单文件 `30~60` 分钟长对话录像） | 只读探测容器总时长，自动按滑窗（默认 `window_sec=15.0`、`hop_sec=12.0`）切分为带 `[window_start_sec, window_end_sec]` 的子任务；解码时通过 PyAV 关键帧 `container.seek()` 与 `soundfile` `start/stop` 局部读取，内存占用恒定在百兆以内 |
| **`jsonl_manifest`** | `JSONLManifestCorpusAdapter` | **UniTalk-ASD**、**Real-World-AVSE** 及任意私有标注清单 | 逐行解析自定义 JSON 对象，原生支持可选子时间窗裁剪与首帧归一化人脸锚点绑定 |

### 1.1 `jsonl_manifest` 标准输入行格式规范

每行一个 UTF-8 JSON 对象（注释外的可选字段均可省略）：

```json
{
  "item_key": "candor_sess042_p1_0120_0135",
  "video_path": "/aispeech-cfs/voiceprint/data/multimodal/candor/session_042/speaker_A.mp4",
  "audio_path": "/aispeech-cfs/voiceprint/data/multimodal/candor/session_042/speaker_A_16k.wav",
  "group_id": "candor:session_042_spkA",
  "window_start_sec": 120.0,
  "window_end_sec": 135.0,
  "face_x": 0.512,
  "face_y": 0.384
}
```

### 1.2 冷库辅助多模态语料免解包盘点（`avtse-inspect-corpora`）

在启动多语料联合提纯前，可执行以下命令一键核查 `/aispeech-cfs/voiceprint/data/multimodal` 下各多模态语料的挂载状态、归档数量与总容量，并将清单一键归档至仓库持久目录：

```bash
mkdir -p /root/code/github_repos/avtse-data-engine/.tmp
export TMPDIR=/root/code/github_repos/avtse-data-engine/.tmp
avtse-inspect-corpora \
  --config configs/dev_a800_2gpus.yaml \
  --out-json /root/code/github_repos/avtse-data-engine/outputs/audits/companion_corpora_inventory.json
```

## 2. 输出资产物理隔离规范与二进制键名契约

开启 `--save-assets` 时，`curator_worker.py` 在 `<out_dir>/assets/<shard_label>/` 下采用**正负样本物理文件名隔离协议**，从文件系统层面杜绝被拒收脏音频混入训练干声池：

### 2.1 金/银池正样本资产对：`<safe_name>.npz` + `<safe_name>.target.wav`

仅当 `clean_tier in ("TIER_GOLD", "TIER_SILVER")` 时生成。音频文件 `<safe_name>.target.wav` 为严格裁剪至 `[clean_f0 * 640 : clean_f1 * 640]` 的 `16 kHz` 单声道 `PCM_16` 纯净目标语音（经 `20 Hz` 零相位高通，100% 原始采样相位）；配对压缩包 `<safe_name>.npz` 包含 **14 个精确数组键**：

| 键名 | 数组形状 | 数据类型 | 精确物理含义 |
| :--- | :--- | :--- | :--- |
| `is_clean_target` | `()` 标量 | `bool` | 恒为 `True`，标识合法准入正样本 |
| `group_id` | `()` 标量 | `<U*` 字符串 | 说话人会话聚类 ID（用于在线混音异说话人防自混与同人静默脸检索） |
| `face_rgb` | `(T_clean, 112, 112, 3)` | `uint8` | `[clean_f0:clean_f1]` 无切镜刚性防抖对齐全脸 RGB 图像序列 |
| `silent_face_rgb` | `(T_neg, 112, 112, 3)` | `uint8` | 同一切片内挖掘出的同说话人 `State-B` 静默/非发声唇动人脸帧（不足 10 帧时为空 `(0,112,112,3)`） |
| `frame_states` | `(T_clean,)` | `uint8` | 纯净裁剪段内的 `25 Hz` FSM 状态码序列（含 `STATE_A_CLEAN=1` 与锁定后 `STATE_C_OCCLUDED=6`） |
| `full_frame_states` | `(T_full,)` | `uint8` | 裁剪前整条原始切片的完整 `25 Hz` 8 态序列 |
| `target_present` | `(T_clean,)` | `bool` | 裁剪段内目标人脸逐帧可见掩码 |
| `mar_curve` | `(T_clean,)` | `float32` | 实证校准 `2d106det` 内外唇纵横比曲线 |
| `occlusion_type_25hz` | `(T_clean,)` | `uint8` | 离线真实遮挡类型：`0=无遮挡, 1=半遮挡, 2=全遮挡, 3=转身` |
| `occlusion_severity_25hz` | `(T_clean,)` | `float32` | 离线真实遮挡逐帧严重度 $\in [0.0, 1.0]$ |
| `brouhaha_c50_db` | `()` 标量 | `float32` | 早期混响清晰度 $C_{50}$（dB，供在线混音 `C50 < 15.0 dB` 防双重混响门直接读取） |
| `brouhaha_snr_db` | `()` 标量 | `float32` | `Brouhaha` 估计语音段物理信噪比（dB） |
| `clean_tier` | `()` 标量 | `<U*` 字符串 | `"TIER_GOLD"` 或 `"TIER_SILVER"` |
| `voiceprint` | `(192,)` | `float32` | L2 归一化的目标说话人 `ReDimNet2-Plus` 白金声纹原型向量 |

### 2.2 纯静默/动嘴反例隔离资产：`<safe_name>.neg.npz`（无 `.target.wav`）

当样本因存在切镜、串音或首尾失步被判为 `REJECTED`，但片内成功捕获到 `>= 10` 帧（`>= 400 ms`）经声纹否决核实的 `State-B`（`STATE_B_STATIC / HARD_STILL / HARD_MOTION`）同人静默或非发声唇动画面时，仅单独写出 `<safe_name>.neg.npz`（含 `is_clean_target=False`、`group_id`、`silent_face_rgb`、`frame_states`、`voiceprint` 共 5 个键），**物理上绝不生成 `.target.wav`**。

### 2.3 原子落盘与 `.done.json` 版本及 Commit Hash 强溯源机制

`run_adapter_curation` 采用严格的两阶段原子提交与版本失效保护：
1. 先写出隐藏临时文件 `.<shard_label>.curated.parquet.tmp`（Zstd 压缩，完整 48 列定义见主 `README.md` 第 8.3 节），写完落盘后通过 POSIX 原子操作 `tmp_pq.replace(parquet_path)` 正式生效，并计算 64 位十六进制 `parquet_sha256`；
2. 调用 `get_engine_git_commit_info()` 实时读取当前代码仓 `git rev-parse HEAD` 与 `git status --porcelain`，原子生成 `<shard_label>.done.json`：

```json
{
  "pipeline_version": "2.1.0",
  "engine_commit_hash": "c40596e6bf704ca78ebbfb50561b77fac58c4347",
  "engine_git_dirty": false,
  "corpus": "avspeech",
  "shard_label": "avspeech_train-00-01",
  "attempted_clips": 200,
  "processed_ok": 200,
  "error_count": 0,
  "tier_counts": {"REJECTED": 154, "TIER_GOLD": 35, "TIER_SILVER": 11},
  "tier_gold_rate": 0.175,
  "tier_silver_rate": 0.055,
  "usable_negative_span_clips": 134,
  "hard_lip_motion_negative_clips": 49,
  "same_session_multiclip_groups": 3,
  "parquet_path": "/root/group-shared/.../avspeech_train-00-01.curated.parquet",
  "parquet_sha256": "...",
  "elapsed_sec": 2764.12,
  "errors_sample": []
}
```

当携带 `--resume`（`skip_if_done=True`）重跑时，只有当 `.done.json` 中的 `pipeline_version` 与当前 `cfg.get("pipeline.version")` 完全相等、**且**磁盘上 `.curated.parquet` 实时计算的 SHA-256 与 `parquet_sha256` 逐字节吻合时才会秒级跳过；任何旧版（如 `"1.0.0"`）或损坏分片均会被自动重算覆盖。

## 3. 双卡 A800 服务器（`dev_a800_2gpus`）生产运维规范与排障手册

### 3.1 存储红线与双卡多进程分片并发策略

1. **严禁使用系统临时目录与内存盘铁律**：在 `dev_a800_2gpus`（根分区 `/` 仅约 `15 GiB` 剩余，而共享持久盘 `/root/group-shared` 拥有 `6.6 TiB` 空间）上，**严禁将 `shm_staging_dir`、`TMPDIR`、审计报告或 `pytest --basetemp` 指向系统临时目录或内存盘**。必须统一绑定至 `/root/group-shared/voiceprint/work/avtse_engine_staging`（或为每个并发分片分配独立子目录 `/root/group-shared/voiceprint/work/avtse_engine_staging/<shard_label>`）以及仓库本地 `.tmp` / `.pytest_tmp`。
2. **双卡 6 Worker 并行吞吐配比**：单进程 `MultiCorpusAVTSECurator`（设置 `ort_gpu_mem_limit_gb: 6.0`）峰值显存仅占 `~4.5–6.0 GiB`，瓶颈部分在于 PyAV 视频软解码与 CPU/GPU 流水切换。在 `2 × A800-80GB` + `128` 核 Xeon 服务器上，推荐每张 GPU 绑定 `2~3` 个分片 Worker（总计 `4~6` 路并发进程，分别绑定 `device_id=0` 与 `device_id=1`，且确保训练卷 `train-*` 与测试卷 `test-*` 物理目录彻底隔离，零说话人交叉）。
3. **正式生产分片提交前工作区洁净度要求**：启动大规模生产分片前必须先执行 `git status` 确认无未提交改动，确保生成的 `.done.json` 中 `"engine_git_dirty": false`，满足完整可复现审计要求。

### 3.2 常见生产运维故障排查速查表

| 故障现象或报错信息 | 根因定位 | 标准处置方案 |
| :--- | :--- | :--- |
| `RuntimeError: Insufficient free space in staging dir ...` | `paths.shm_staging_dir` 所在挂载点可用空间低于 `min_shm_free_mb`（默认 `4096 MiB`） | 检查 `paths.shm_staging_dir` 是否指向 `/root/group-shared/voiceprint/work/avtse_engine_staging`（`6.6 TiB` 可用），清理历史废弃实验目录 |
| `ValueError: CRITICAL INVARIANT VIOLATION: pipeline.normalize_audio MUST be False` | 外部配置或环境变量误开启了音频归一化 | 将 YAML 中 `pipeline.normalize_audio` 恢复为 `false` |
| `Missing required ONNX weights: ['nemotron3_diar_onnx', ...]` | 使用了相对路径 `default.yaml` 而未加载服务器模型路径配置 | 运行 CLI 时显式传入 `--config configs/dev_a800_2gpus.yaml`，并跑一次 `avtse-download-models` 校验 |
| 下游 `LongFormAVTSEDataset` 报 `ValueError: requires >= 2 distinct speaker_group_id` | 试跑 `--max-clips` 过小（例如只准入了同一 YouTube 视频的 1~2 条切片） | 扩大分片 `--max-clips`（建议训练池 `>= 50` 条跨视频准入正样本、验证池 `>= 20` 条跨视频准入正样本） |
