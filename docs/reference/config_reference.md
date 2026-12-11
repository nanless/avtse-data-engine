# 全量 YAML 配置参数字典（与 `configs/*.yaml` 100% 自动对齐）

> 本文档覆盖 `configs/default.yaml` 与 `configs/dev_a800_2gpus.yaml` 中的**每一个叶节点配置键**，受 `tests/test_docs_sync.py` 双向断言锁定。  
> 环境变量覆盖支持：`AVTSE_TOS_CONFORMED_ROOT`、`AVTSE_ANNOTATIONS_DIR`、`AVTSE_SHM_DIR`、`AVTSE_OUTPUT_ROOT`。

---

## 一、`pipeline` 与 `hardware`

| 参数路径 | 默认值（`dev_a800_2gpus.yaml` 覆盖） | 含义与硬约束 |
| :--- | :--- | :--- |
| `pipeline.version` | `"2.2.0"` | 管线协议版本，写入 `.done.json`，版本不一致自动触发续跑重算 |
| `pipeline.video_fps` | `25` | 全局统一视频帧率（`40.0 ms/帧`） |
| `pipeline.audio_sample_rate` | `16000` | 全局统一单声道音频采样率（Hz） |
| `pipeline.samples_per_video_frame` | `640` | 每帧精确采样点数，启动校验 `16000 == 25 * 640` |
| `pipeline.normalize_audio` | `false` | **硬红线：必须为 `false`**，严禁局部独立幅度归一化 |
| `pipeline.enable_early_exit` | `true` | 开启 Stage-0 音频快速早退（~20ms 秒杀静音/削顶/窄带废片） |
| `pipeline.dnsmos_admitted_only` | `true` | 仅对准入样本运行只读 DNSMOS 打分，省去 ~70% 拒收样本计算 |
| `hardware.num_gpus` | `2`（A800: `2`） | 服务器可用 GPU 数量 |
| `hardware.io_prefetch_workers` | `4`（A800: `8`） | `run_adapter_curation` 多线程异步 I/O 预取解码线程数 |
| `hardware.ort_gpu_mem_limit_gb` | `6.0`（A800: `6.0`） | ONNXRuntime CUDAExecutionProvider 显存池上限（GiB） |

---

## 二、`paths` 与 `models`

| 参数路径 | 默认值（A800 覆盖已标注） | 含义 |
| :--- | :--- | :--- |
| `paths.tos_conformed_root` | `"/aispeech-cfs/.../avspeech_scaled_v1/conformed"` | 只读冷库 161 卷 `.tar` 根目录 |
| `paths.avspeech_annotations_dir` | `"/root/group-shared/voiceprint/data/multimodal/avspeech/annotations"` | 官方 `avspeech_{train,test}.csv` 目录 |
| `paths.companion_multimodal_root` | `"/aispeech-cfs/voiceprint/data/multimodal"` | 伴随多模态冷库根目录（CANDOR / RoomReader / MISP / RealSSA 等） |
| `paths.shm_staging_dir` | `"/root/group-shared/voiceprint/work/avtse_engine_staging"` | 项目持久暂存目录（严禁指向系统 `/` 或内存盘） |
| `paths.min_shm_free_mb` | `4096` | 暂存目录最低剩余磁盘空间门槛（MiB） |
| `paths.output_root` | `"./outputs/avtse_curated_v2"`（A800: `/root/group-shared/.../avtse_curated_v2`） | 默认提纯输出根目录 |
| `models.nemotron3_diar_onnx` | `".../nemotron-3-diarization-onnx/onnx/model.onnx"` | `Nemotron-3` 10ms 8 槽说话人日志 ONNX |
| `models.redimnet2_plus_onnx` | `".../redimnet2-plus-onnx/speaker/redimnet2_plus_fp32.onnx"` | `ReDimNet2-Plus` 192 维声纹编码器 ONNX（固定 CUDA 桶） |
| `models.brouhaha_onnx` | `".../tier_a_2026/brouhaha.onnx"` | `Brouhaha` SNR 与 C50 声学估计 ONNX |
| `models.silero_vad_onnx` | `".../tier_a_2026/silero_vad_v6.3.onnx"` | 可选备用 `Silero VAD v6.3` ONNX |
| `models.dnsmos_primary_onnx` | `".../DNSMOS/sig_bak_ovr.onnx"` | Microsoft ITU-T P.835 主打分 ONNX（仅元数据记录） |
| `models.dnsmos_p808_onnx` | `".../DNSMOS/model_v8.onnx"` | Microsoft ITU-T P.808 打分 ONNX（推荐评测参考分） |
| `models.insightface_root` | `".../avtse_engine/insightface"` | InsightFace `buffalo_l` 权重根目录 |
| `models.talknet_asd_ckpt` | `".../avtse_engine/pretrain_AVA.model"` | 可选神经 ASD 参考权重预留路径 |

---

## 三、`visual` 与 `arbitration_fsm`

| 参数路径 | 默认值 | 含义 |
| :--- | :--- | :--- |
| `visual.allow_detector_fallback` | `false` | 生产默认 `false`（缺 InsightFace 权重立即报错而非静默退化到 Haar） |
| `visual.crop_size` | `112` | 落盘刚性对齐全脸 RGB 尺寸（`112×112`） |
| `visual.mouth_roi_size` | `88` | 辅助唇部灰度 ROI 尺寸（`88×88`） |
| `visual.savgol_window_frames` | `9` | 无切镜可见段内零相位 Savitzky-Golay 防抖窗长（帧） |
| `visual.savgol_polyorder` | `2` | 防抖多项式阶数（校验必须 `< savgol_window_frames`） |
| `visual.anchor_max_norm_dist` | `0.28` | 首秒匹配官方 `(face_x, face_y)` 的最大归一化欧氏距离 |
| `visual.viterbi_switch_penalty` | `0.35` | Viterbi 防串人跳变惩罚系数 |
| `visual.duplicate_box_cos_thresh` | `0.92` | 同帧重叠检测框身份余弦去重阈值 |
| `visual.min_valid_face_ratio` | `0.85` | 参考人脸在场率下限 |
| `visual.lip_occlusion_onnx` | `""` | 可选 BiSeNet face-parsing ONNX 路径；空字符串 = 几何 fallback |
| `visual.stable_syncnet_onnx` | `""` | 可选 StableSyncNet 16 帧 ONNX 路径；空字符串 = 仅 heuristic sync |
| `visual.detect_stride` | `2` | SCRFD 抽帧步长（首秒与硬切边界自动强制 25Hz 全检） |
| `visual.rec_keyframe_stride` | `5` | 稳定单人脸批处理 ArcFace 抽取步长（帧） |
| `arbitration_fsm.platinum_min_dur_s` | `1.2` | Pass-1 白金声纹自举最短累计时长（秒） |
| `arbitration_fsm.platinum_asd_min` | `0.65` | Pass-1 自举帧目标 ASD 下限 |
| `arbitration_fsm.platinum_other_asd_max` | `0.20` | Pass-1 自举帧竞争人脸 ASD 上限 |
| `arbitration_fsm.platinum_vad_min` | `0.65` | Pass-1 自举帧 VAD 下限 |
| `arbitration_fsm.platinum_ovl_max` | `0.18` | Pass-1 自举帧重叠概率上限 |
| `arbitration_fsm.platinum_sync_min` | `0.52` | Pass-1 自举帧音画同步度下限 |
| `arbitration_fsm.state_a_clean.{vad_min, ovl_max, asd_min, sync_min, sv_min}` | `0.55, 0.28, 0.48, 0.44, 0.46` | `STATE_A_CLEAN` 单人纯净发声五维门限 |
| `arbitration_fsm.state_a_overlap.{ovl_min, asd_min, sync_min, sv_min}` | `0.28, 0.68, 0.48, 0.48` | `STATE_A_OVERLAP` 目标发声伴随重叠门限 |
| `arbitration_fsm.state_b_static.{vad_max, asd_max}` | `0.25, 0.25` | `STATE_B_STATIC` 安静静默帧上限 |
| `arbitration_fsm.state_b_hard.{vad_min, ovl_single_max, sv_veto_max, sync_veto_max, sv_ambig_max, mar_diff_motion_min}` | `0.45, 0.25, 0.34, 0.32, 0.44, 0.015` | 声纹一票否决（`<0.34`）、同步否决及动嘴硬负例拆分门限 |
| `arbitration_fsm.state_c_occluded.{vad_min, ovl_max, sv_min}` | `0.55, 0.25, 0.58` | 锁定后转身/遮挡独白（`STATE_C_OCCLUDED`）门限 |
| `arbitration_fsm.{guard_collar_frames, min_state_a_frames, fill_state_a_gap_frames, min_state_b_frames}` | `3, 5, 3, 10` | `±120ms` 保护领、`200ms` 最短发声、`<=120ms` 闭塞填缝、`400ms` 最短负例 |

---

## 四、`quality_gates`、`dynamic_mixing` 与 `loss`

| 参数路径 | 默认值 | 含义 |
| :--- | :--- | :--- |
| `quality_gates.hpf_cutoff_hz` | `20.0` | 4 阶零相位高通截止频率（Hz） |
| `quality_gates.stage1_signal.{min_active_speech_sec, min_active_rms_dbfs, max_clipping_ratio, min_eff_bandwidth_hz}` | `1.20, -48.0, 0.0020, 6400.0` | 第 1 级物理信号硬门控 |
| `quality_gates.stable_syncnet_blend_weight` | `0.50` | 启用 StableSyncNet ONNX 时与 heuristic sync 的融合权重 |
| `quality_gates.stage2_visual.{min_face_presence_ratio, anchor_max_norm_dist, min_face_sharpness_lap_var, max_dup_frame_frac}` | `0.85, 0.28, 25.0, 0.55` | 第 2 级视觉连续性、清晰度（拉普拉斯方差）与有效帧率硬门控 |
| `quality_gates.stage3_av_sync.{min_av_sync_mean, min_asd_target_mean}` | `0.42, 0.42` | 第 3 级音画同步门控 |
| `quality_gates.stage4_purity.{max_overlap_ratio, max_boundary_overlap, max_competitor_asd_mean, min_sliding_sv_cos, max_bgm_enr_db, min_hard_snr_db}` | `0.05, 0.38, 0.35, 0.42, -14.0, 5.0` | 第 4 级单人纯净度门控（不拦截自然混响 C50/DNSMOS） |
| `quality_gates.tier_gold.{min_eff_bandwidth_hz, max_clipping_ratio, max_bgm_enr_db, max_overlap_ratio, min_sliding_sv_cos, min_face_presence_ratio, min_av_sync_mean, max_abs_av_lag_frames, min_face_sharpness_lap_var, max_mean_yaw_asym, min_dnsmos_ovrl, min_brouhaha_snr_db}` | `7000, 0.0005, -18, 0.0, 0.52, 0.95, 0.55, 3, 80, 0.48, 2.20, 16.0` | `TIER_GOLD` 12 项高标门槛（将低清/侧脸/低 DNSMOS/中低 SNR 干净分流至 `TIER_SILVER`） |
| `dynamic_mixing.{episode_min_s, episode_max_s, crossfade_ms}` | `15.0, 45.0, 20.0` | 长序列时长区间与拼接半汉宁淡变时长 |
| `dynamic_mixing.{target_ratio_ss, target_ratio_sq, target_ratio_qs, target_ratio_qq}` | `0.42, 0.23, 0.23, 0.12` | 四态活跃控制目标配比（强制校验和为 1.0 且非负） |
| `dynamic_mixing.full_ta_episode_prob` | `0.10` | 整段 0% 目标发声（100% TA）纯静音压测序列生成概率 |
| `dynamic_mixing.interferer_count_probs` | `[0.10, 0.65, 0.20, 0.05]` | `0 / 1 / 2 / 3` 路干扰说话人采样概率 |
| `dynamic_mixing.{sir_db_range, snr_db_range}` | `[-10.0, 15.0]` / `[-5.0, 20.0]` | 干信比与信噪比随机范围（dB） |
| `dynamic_mixing.{qs_hard_lip_motion_prob, av_jitter_prob, av_jitter_max_frames, piecewise_freeze_prob, post_lock_occlusion_prob, video_degradation_prob, prefer_non_repeating_targets, min_target_unique_ratio}` | `0.20, 0.20, 2, 0.05, 0.65, 0.15, true, 1.0` | 仅限 QS 硬负例唇动、音画微失步、锁定后短冻帧、锁定后遮挡、视频退化、优先多句非重复主角与严格 100% 独特语音预算 |
| `dynamic_mixing.{use_acoustic_scenes, allowed_scenes, allow_vocal_bgm}` | `true, [quiet_study ... nearfield_dry], false` | 联合物理声学场景采样开关、允许场景列表（房间/RT60/干扰人数/SIR/SNR/环境噪/BGM 联合自洽）与是否允许含人声 BGM（默认仅纯器乐） |
| `dynamic_mixing.{burst_prob, bgm_prob}`（可选覆盖） | 不设则用场景默认 | 可显式覆盖所有场景的日常突发声 / 背景音乐概率（Track A6 压测等使用） |
| `dynamic_mixing.rir.{enabled, reverb_target_policy, reverb_tail_collar_sec, rt60_range_s, early_reflection_ms, natural_reverb_c50_guard_db}` | `true, "preserve_full", 0.24, [0.15, 0.70], 50.0, 15.0` | 同室 RIR 开关、统一保留自然混响策略、停口余音领、RT60 范围、早期反射参考与防双重混响 C50 门槛 |
| `loss.{stft_weight, stft_compress_exp, silent_weight, silent_soft_floor, pvad_bce_weight, eps}` | `0.5, 0.3, 0.05, 0.00031622776, 0.20, 1.0e-8` | `SilenceAwareAVTSELoss` 各子项权重、0.3 次幂压缩与 `-35 dB` 软地板 |
