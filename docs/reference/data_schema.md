# 输出资产隔离协议、`.npz`、48 列 Parquet 与 `.done.json` 数据契约

> 本文档为全仓库磁盘落盘格式的单一事实来源（SSOT），由 `tests/test_docs_sync.py` 强制校验。

---

## 一、正负资产物理隔离协议（POSIX 原子写）

所有资产均先写入 `.tmp` 临时文件再原子 `replace`，绝不出现半截损坏文件：

1. **准入正样本（`TIER_GOLD` / `TIER_SILVER`）**：成对产出 `<safe_name>.target.wav`（`16 kHz PCM_16`，已强断言长度严格等于 `len(face_rgb) * 640`）+ `<safe_name>.npz`（20 键，向下兼容旧版 14 键）：
   - 核心标识与波形元信息：`is_clean_target` (`True`)、`group_id`、`clean_tier`、`brouhaha_c50_db`、`brouhaha_snr_db`；
   - 对齐视觉与轨迹：`face_rgb (T_c, 112, 112, 3)`、`target_present (T_c,)`、`mar_curve (T_c,)`、`occlusion_type_25hz (T_c,)`、`occlusion_severity_25hz (T_c,)`、`target_bbox_xyxy_norm (T_c, 4)`、`target_kps5_norm (T_c, 5, 2)`、`target_det_score (T_c,)`；
   - 连续无跳切静默负例池：`silent_face_rgb`、`silent_static_face_rgb`、`silent_hard_motion_face_rgb`；
   - 状态与双模态身份指纹：`frame_states (T_c,)` (`int32`)、`full_frame_states (T,)` (`int32`)、`voiceprint (192,)`、`face_prototype (512,)`。
2. **纯视觉负样本（`REJECTED` 且 `State-B >= 10` 帧）**：仅产出 `<safe_name>.neg.npz`（8 键，**绝不生成 `.target.wav`**）：
   - `is_clean_target` (`False`)、`group_id`、`silent_face_rgb`、`silent_static_face_rgb`、`silent_hard_motion_face_rgb`、`frame_states` (`int32`)、`voiceprint`、`face_prototype`。

---

## 二、固定 48 列 Zstd Parquet 台账契约（`CURATED_PARQUET_SCHEMA`）

显式绑定 `pyarrow.Schema`，保证任意全空/全准入/全拒收分片跨卷合并零类型冲突：

| 序号 | 列名 | Arrow 类型 | 含义 |
|---:|:---|:---|:---|
| 1–7 | `corpus`, `clip_key`, `group_id`, `start_sec`, `end_sec`, `duration_s`, `num_frames_25hz` | string×3, float64×3, int64 | 语料名、切片唯一键、聚类/会话组 ID、起止秒、时长、25Hz 帧数 |
| 8–17 | `clean_span_start_frame`, `clean_span_end_frame`, `clean_span_sec`, `active_speech_sec`, `occluded_speech_sec`, `num_merged_phrases`, `num_clip_cuts`, `global_av_lag_frames`, `failed_stage`, `occlusion_events_json` | int64×2, float64×3, int64×3, string×2 | 裁剪净段起止帧与秒数、有声/遮挡秒数、桥接短语数、硬切数、全局延迟帧、首败阶段、遮挡事件 JSON |
| 18–22 | `anchor_found`, `anchor_norm_dist`, `face_detector_backend`, `valid_face_ratio`, `max_competitor_faces` | bool, float64, string, float64, int64 | 锚点提供标记与归一化距离、视觉后端、人脸在场占比、单帧最大竞争人脸数 |
| 23–32 | `platinum_enrolled`, `clean_tier`, `used_phase_mask_purifier`, `reject_reasons_json`, `has_usable_negative_span`, `has_hard_lip_motion_negative`, `state_a_clean_sec`, `state_b_negative_sec`, `state_ratios_json`, `spans_json` | bool, string, bool, string, bool×2, float64×2, string×2 | 白金声纹自举、准入等级、净化器标记（恒 `False`）、拒收标签 JSON、负例标记、State-A/B 秒数与区间 JSON |
| 33–44 | `eff_bandwidth_hz`, `clipping_ratio`, `bgm_enr_db`, `overlap_ratio`, `min_sliding_sv_cos`, `purified_raw_sv_cos`, `brouhaha_snr_db`, `brouhaha_c50_db`, `dnsmos_sig`, `dnsmos_bak`, `dnsmos_ovrl`, `dnsmos_p808` | float64×12 | 频宽、削顶、SWIPE 伴奏、重叠、最低滑窗声纹、保真余弦、Brouhaha SNR/C50、DNSMOS 4 项 |
| 45–48 | `mp4_sha256`, `wav_sha256`, `asset_pack`, `elapsed_ms` | string×3, float64 | 源文件 SHA-256、落盘 `.npz`/`.neg.npz` 文件名、单条耗时（ms） |

---

## 三、`.done.json` 分片溯源与 `--resume` 契约

每个分片在 Parquet 原子落盘后再原子写入 `<shard_label>.done.json`，包含：
- `pipeline_version`（`"2.2.0"`）、40 位 `engine_commit_hash`、`engine_git_dirty`、`config_sha256`、`save_curated_assets`、`max_clips`、`parquet_sha256`（流式分块校验）、各类计数与耗时；
- `--resume` 仅当**版本号 + 配置指纹 + 资产开关 + 条数 + 实时 Parquet SHA-256 全部一致**才跳过重算；任何旧版（如 `2.1.0`/`1.0.0`）或损坏文件自动触发重算。

---

## 四、Track A 固化测试集目录契约（`avtse-build-benchmark`）

```text
<benchmark_dir>/
├── benchmark_card.json     # 版本、git commit、seed、总条数、总时长、manifest_sha256
├── manifest.jsonl          # 逐条测试样本路径、mixture/target_gt SHA-256、四态比例与遮挡统计
└── episodes/<bucket>/<ep_id>/
    ├── mixture.wav         # 16kHz PCM_24（-144 dB 底噪且文件头比特确定性）
    ├── target_gt.wav       # 16kHz PCM_24（保留自然混响，QS/QQ 严格 0.0）
    ├── target_visual.npz   # uint8 face_rgb (T, 112, 112, 3)
    ├── labels_25hz.npz     # target_pvad, regime_25hz, reverb_tail_collar_25hz, occlusion_*_25hz
    └── episode_meta.json   # 完整配方元数据
```
