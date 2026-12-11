> **文档导航**：[返回仓库主文档 (`../README.md`)](../README.md) · [01. 语料污染与管线失配审计](01_PIPELINE_MISMATCH_AUDIT.md) · [02. 三模态状态机与四级真缺陷门控](02_TRIMODAL_FSM_AND_CLEAN_GATES.md) · [03. 四态动态混音与静音感知损失](03_DYNAMIC_MIXING_AND_LOSS_MATH.md) · [04. 跨语料四适配器与双卡 A800 运维](04_MULTI_CORPUS_AND_A800_OPS.md) · [上一篇：05. 前沿调研与全库代码审计](05_DEEP_RESEARCH_AND_CODE_AUDIT.md) · **当前：06. v2.1 根因修复与实测留存审计**

# 06. `v2.1.0` 数据引擎根因修复、自然混响保留口径、受控探针核验、300 条冷库留存审计与 58 项单测全清单

本文档基于双卡 NVIDIA A800 服务器（`dev_a800_2gpus`）持久归档的真实 `.done.json`、`.curated.parquet` 以及 `outputs/audits/{v2_retention_audit_report.json,v2p1_clean_commit_verify.json}`，如实披露 `avtse-data-engine` 从 `v1.0.0` 到 `v2.1.0` 的实测留存率演进、五项核心算法根因修复方程、受控正负真实样本探针读数、冷库 300 条野生样本逐级拒绝漏斗统计，以及 v2.1.0 时点全仓 **14 个测试文件共 58 个单元测试函数**的完整核验清单（历史快照；当前仓库为 85 项测试）。

## 1. 历次实测留存率演进总表与小样本统计声明（100% 落盘回执核验）

所有留存率数字均严格取自服务器 `/root/group-shared/voiceprint/data/multimodal/multimodal/audio-visual/derived/` 与 `outputs/audits/` 下的真实落盘文件：

| 演进批次与引擎版本 | 引擎 Commit Hash | 冷库实测分片范围 | 尝试样本数 | `TIER_GOLD` | `TIER_SILVER` | 准入总数 (`GOLD+SILVER`) | **真实实测留存率** | 可用 `State-B` 负例切片 | 实证诊断与统计说明 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`v1.0.0` 初版（未修复）** | `b54faf5` (pre-fix) | `train-00-01_n200`, `train-02-03_n200`, `test-00-07_n200` | `600` | `0` | `0` | `0` | **`0.00%`** | `172` | 混响伪重叠放大、`P15` 满语速坍缩、2D 中值泛音误判 BGM 与 `C50/BAK` 级联误拒导致零准入 |
| **`v1.0.0-patched` 中间态** | 未记录（旧版无该键） | `train_v2_{00..08}` (`750`) + `test_v2_{00,08}` (`250`) | `1,000` | `21` (`2.10%`) | `184` (`18.40%`) | `205` | **`20.50%`** | `171` | 分集精确核实：**`train 153 / 750 = 20.40%`**（`15 GOLD + 138 SILVER`，`128 State-B`）；**`test 52 / 250 = 20.80%`**（`6 GOLD + 46 SILVER`，`43 State-B`） |
| **`v2.0.0` 五项根因修复 300 条全量审计** | `b54faf5` + 5 fixes | `avspeech_train-00-01_n200` (`200`) + `avspeech_test-00-07_n100` (`100`) | `300` | `62` (`20.67%`) | `17` (`5.67%`) | `79` | **`26.33%`** | `196` | `train-00-01`: **`46 / 200 = 23.00%`** (`35G + 11S`, `134 State-B`)；`test-00-07`: **`33 / 100 = 33.00%`** (`27G + 6S`, `62 State-B`)；**`74 / 79` (`93.67%`) 准入样本 `DNSMOS BAK < 3.80`** |
| **`v2.1.0` 洁净提交小样本冒烟复核** | `45ce1e48b6367ea8a8046cec3e566c85df6328c9` (`dirty=false`) | `avspeech_train-00-01_n20_v2p1` (`20`) + `avspeech_test-00-07_n10_v2p1` (`10`) | `30` | `10` (`33.33%`) | `2` (`6.67%`) | `12` | **`40.00%`** | `21` | `train`: `8 / 20 = 40.00%` (`7G + 1S`, `13 State-B`)；`test`: `4 / 10 = 40.00%` (`3G + 1S`, `8 State-B`)。**统计说明：该 `40.00%` 仅基于 30 条小样本冒烟验证，二项置信区间较宽，统计意义有限；真实大样本留存基准应以 300 条全量审计（`26.33%`）及更大规模分片为准** |

## 2. 五大核心算法根因修复细节（Fix 1 ~ Fix 5 + 评测零输出守卫）

1. **Fix 1（`audio/onnx_models.py` & `pipeline/state_machine.py`）——混响免疫重叠池化与无静音稀释双尺度声纹**：
   - 旧版在每个 `10 ms` 步先排序取第 2 大槽位再对 `4` 步取 `max`，把单人房间混响尾音在相邻槽位的瞬时散射放大为伪 `P_ovl`；新版先沿固定说话人槽位做 `4 × 10 ms` 帧内均值，再取第 2 大槽位并施加 `3-tap` 中值滤波，混响散射尖峰衰减 4 倍。
   - 声纹轨迹桥接 `<= 1.0 s` 呼吸停顿构造紧凑有声宏岛，以 `30` 帧基线窗配合 `15` 帧短窗跨人突变否决，消除静音呼吸稀释与句尾弱气音误报。
2. **Fix 2（`visual/asd_sync.py`）——占空比不变音节调制包络与全局 `±600 ms` 锁相**：
   - 废除在满语速演讲下会把最弱 `15%` 语音帧截零的整片 `P15` 底噪基准，改用 `[150, 3800] Hz` 半波起始增强 + `[0.25, 9.0] Hz` 音节调制包络（锚定 `P90` 与调制深度），结合未整流口型孔径在全局 `[-15, +15]` 帧互相关，精确区分微幅同步唇动真样本与 `av_desync` / `static_lip_voiceover`。
3. **Fix 3（`visual/face_tracker.py`, `cropper.py` & `pipeline/state_machine.py`）——多特征切镜检测、分段零相位防抖与锁定后真实遮挡保留**：
   - `detect_visual_cuts_and_jumps` 融合 `64×64` `YCrCb` `MAD`、16-bin 巴氏直方图距离与框跳变检出 `cut_before_frame`，使 Savitzky-Golay 严格在无切镜段内分段平滑；`extract_best_cutfree_clean_segment` 桥接同人安静呼吸停顿、剥离首尾串音，并保留目标可见锁定后 `>= 0.80 s` 的 `STATE_C_OCCLUDED` 转身/遮挡持续独白。
4. **Fix 4（`audio/dsp.py` & `pipeline/quality_gates.py`）——自然混响无损保留、SWIPE 梳状抵消伴奏检测与零波形修改四级门控**：
   - 彻底移除 `brouhaha_c50_db` 与 `DNSMOS` 的拒收条件，`used_phase_mask_purifier` 恒为 `False`；`estimate_bgm_accompaniment_enr_db` 通过 SWIPE 追踪基频挖除人声 $k f_0(t)$ 谐波梳齿后再测持续伴奏脊，长元音与房间混响零误报。
5. **Fix 5（`dataset/visual_augment.py`, `longform_mixer.py` & `pipeline/curator_worker.py`）——护眼三路径锁定后遮挡、`C50 < 15 dB` 防双混响门与 Commit Hash 强溯源**：
   - 在 `t >= t_lock` 后按 `0.64–2.0s / 2.0–5.04s / 5.2–10.0s` 分层注入三路径遮挡，高斯羽化后显式钳位 **`alpha[:int(0.50 * H)] = 0.0`** 保护双眼区域 `100%` 零渗漏；当原片中位 `brouhaha_c50_db < 15.0 dB` 时跳过目标路合成 RIR；`.done.json` 强制绑定 `pipeline_version: "2.1.0"` 与 40 位 `engine_commit_hash`。
6. **评测防作弊补充修复（`losses/metrics.py`）——全零静音输出 `-30.0 dB` `SI-SDR` 守卫**：
   - 对 `sh_energy <= max(1e-12, 1e-10 * s_energy)` 的全零或极低能量输出强制返回 `-30.0 dB`，彻底封堵 `(0+eps)/(0+eps) = 0.0 dB` 在负信干比混合下骗取正 `SI-SDRi` 的漏洞。

## 3. 真实冷存储样本受控正负探针实测核验

基于冷存储 `AVSpeech` 真实同步单人切片 `-1k0SFFOr_Y_206.139267-209.976433`（及多场景故障注入）在 `dev_a800_2gpus` 上的端到端实测探针结果（归档于 `outputs/audits/v2p1_clean_commit_verify.json` 与 `v2_retention_audit_report.json`）：

| 受控探针标识 | 物理构造方式 | 契约预期裁决 | 实测 `clean_tier` | 实测首败阶段 | 关键实测声学与同步读数 | 实测 `reject_reasons` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `good_raw_clean` | 冷库真实单人同步切片原片直通 | **无损准入** | **`TIER_GOLD`** | `null` | `span = 3.76 s, C50 = 59.05 dB, BAK = 4.186, OVRL = 3.508, lag = +1f` | `[]` |
| `good_rt60_0p60s_natural_reverb` | 原片卷积 `RT60 = 0.60 s` 自然房间 RIR（`C50` 跌至 `6.55 dB`、`BAK` 跌至 `1.356`） | **无损准入（绝不因混响拒收）** | **`TIER_GOLD`** | `null` | `span = 3.88 s, C50 = 6.55 dB, BAK = 1.356, OVRL = 1.126` | `[]` |
| `bad_av_desync_360ms` | 音轨整体平移 `+9` 帧（`+360 ms` 音画失步） | **拒收（音画错位）** | **`REJECTED`** | `stage3_av_sync` | `global_av_lag_frames = +10f (+400 ms)` | `["av_desync"]` |
| `bad_static_lip_voiceover` | 视频冻结为单帧静态肖像 + 原正常语音（画外配音） | **拒收（静态唇配音）** | **`REJECTED`** | `stage3_av_sync` | `static_lip_voiceover = True` | `["static_lip_voiceover", "av_desync"]` |
| `bad_pure_silence` | 视频正常张嘴说话、音轨置为全零静音 | **拒收（静音/过短）** | **`REJECTED`** | `stage1_signal` | `active_speech_sec = 0.0 s` | `["silent_or_short_speech", ...]` |
| `bad_fractured_jump_cuts` | 每 `1.1 s` 插入硬切跳变（共 `6` 次切镜，无 `>= 1.2 s` 单镜） | **拒收（剪辑硬切）** | **`REJECTED`** | `stage2_visual` | `num_clip_cuts = 6` | `["cut_error", ...]` |
| `bad_2speaker_0db_crosstalk` | 在含双人重叠切片上叠加 `0 dB` 异说话人连续串音 | **拒收（串音/换人）** | **`REJECTED`** | `stage1_signal / stage4_purity` | `overlap_ratio = 0.3227, min_sliding_sv_cos = 0.2866` | `[..., "crosstalk_overlap", "speaker_switch"]` |

> **探针边界补充说明**：在 `v2_retention_audit_report.json` 中若以原始分片第 0 条样本 `--Hll5rhd0c_245.111533-255.555300`（该野生原片本身即为 B-roll 静态配音坏片）作为基底，原片与混响探针均被正确识别为 `REJECTED`（`static_lip_voiceover`）；而在 `v2p1_clean_commit_verify.json` 中换用真实同步好片 `-1k0SFFOr_Y` 时，原片与 `RT60 = 0.60 s` 混响版均稳定获评 `TIER_GOLD`（注：`v2p1_clean_commit_verify.json` 中简化的合成正弦波串音探针因正弦波未激活真实人声分离槽而由单测 `test_fix1_reverb_10ms_spikes_ignored_while_true_2speaker_crosstalk_caught` 与真实双人混合探针完整覆盖）。

## 4. 冷库 300 条真实样本逐级漏斗与拒收标签精确统计（`v2_retention_audit_report.json`）

| 统计维度 | `avspeech_train-00-01_n200` (`n = 200`) | `avspeech_test-00-07_n100` (`n = 100`) | **300 条合计 (`Total = 300`)** |
| :--- | ---: | ---: | ---: |
| **准入正样本总数 (`ADMITTED`)** | **`46` (`23.00%`)** | **`33` (`33.00%`)** | **`79` (`26.33%`)** |
| — 其中 `TIER_GOLD` / `TIER_SILVER` | `35` / `11` | `27` / `6` | **`62` (`20.67%`) / `17` (`5.67%`)** |
| **拒收样本总数 (`REJECTED`)** | `154` (`77.00%`) | `67` (`67.00%`) | **`221` (`73.67%`)** |
| **回收可用 `State-B` 静默/动嘴负例切片** | `134` (`67.00%`) | `62` (`62.00%`) | **`196` (`65.33%`)** |
| **准入样本中 `DNSMOS BAK < 3.80`（自然混响受益数）** | `42 / 46` (`91.30%`) | `32 / 33` (`96.97%`) | **`74 / 79` (`93.67%`)** |
| **准入样本 `Brouhaha C50` `[min, P25, median]` (dB)** | `[10.72, 53.68, 58.35]` | `[14.27, 47.73, 56.43]` | 最低准入 `C50 = 10.72 dB` |
| **准入正样本内挖掘出的真实自然遮挡事件段数** | `half: 41, full: 7` (`48` 段) | `half: 26, turn_away: 2` (`28` 段) | **共 `76` 段**（`67` 半遮 + `7` 全遮 + `2` 转身） |
| **首败阶段漏斗分布 (`stage_funnel`)**：`stage1_signal` | `128` | `56` | `184` |
| — `stage2_visual` / `stage3_av_sync` / `stage4_purity` | `10` / `4` / `12` | `6` / `1` / `4` | `16` / `5` / `16` |
| **多标签并存拒收原因频次 (`reject_reason_counts`)**：`av_desync` | `144` | `62` | **`206`** |
| — `silent_or_short_speech` / `static_lip_voiceover` | `141` / `104` | `61` / `45` | **`202` / `149`** |
| — `speaker_switch` / `cut_error` / `boundary_error` | `52` / `10` / `9` | `28` / `5` / `3` | **`80` / `15` / `12`** |
| — `low_face_presence` / `severe_background_interference` | `5` / `7` | `4` / `2` | **`9` / `9`** |
| — `crosstalk_overlap` / `narrowband_audio` / `audio_clipping` | `3` / `2` / `0` | `4` / `3` / `1` | **`7` / `5` / `1`** |

## 5. 测试诚信审计披露与全仓 14 文件 58 项 `pytest` 单测完整清单

> **测试完整性更正记录**：在历史提交 `45ce1e4` 中，`tests/test_fix5_occlusion_and_rir_guard.py` 因高斯模糊核向上半脸 `[0:int(0.50*H)]` 渗漏 2 行像素导致护眼断言失败而被错误留为 `0` 字节空文件（当时实跑 `55` 项测试）。在提交 `c40596e` 中已从根源修复 `visual_augment.py`（`alpha[:int(0.50*H)] = 0.0`）并恢复 `test_fix5_occlusion_and_rir_guard.py` 的全部 2 项真实测试（达 `57` 项）；随后为封堵全零静音输出 `0/0 = 0 dB` 虚高 `SI-SDRi` 漏洞，在 `tests/test_silence_aware_loss_and_metrics.py` 中新增第 **58** 项测试 `test_si_sdr_penalizes_all_zero_mute_estimate`，全量 **`58 / 58`** 项测试在项目目录 `--basetemp=/root/code/github_repos/avtse-data-engine/.pytest_tmp` 下 `100%` 实测通过。

| 序号 | 所属测试文件 (`tests/`) | 单元测试函数名 (`def test_*`) |
| ---: | :--- | :--- |
| 1 | `test_cold_storage_integration_a800.py` | `test_real_cold_storage_tar_pread_and_exact_pts_25fps_16k_lock` |
| 2 | `test_cold_storage_integration_a800.py` | `test_real_avspeech_2_6m_csv_prefix_filtered_index_speed` |
| 3 | `test_cold_storage_integration_a800.py` | `test_real_gpu_end_to_end_curation_asset_isolation_and_resume` |
| 4 | `test_config_and_io_boundaries.py` | `test_config_validation_accepts_default_and_rejects_broken_invariants` |
| 5 | `test_config_and_io_boundaries.py` | `test_parse_clip_stem_strict_avspeech_vs_generic_multi_corpus` |
| 6 | `test_config_and_io_boundaries.py` | `test_avspeech_csv_fast_prefix_filter_and_coordinate_sanitization` |
| 7 | `test_config_and_io_boundaries.py` | `test_decode_local_video_25fps_16k_and_subwindow_seeking` |
| 8 | `test_config_and_io_boundaries.py` | `test_directory_and_longform_dialog_corpus_adapters_and_factory` |
| 9 | `test_config_and_io_boundaries.py` | `test_companion_corpora_inspector_handles_present_and_missing` |
| 10 | `test_dsp_and_gates.py` | `test_20hz_hpf_removes_dc_and_infrasound` |
| 11 | `test_dsp_and_gates.py` | `test_effective_bandwidth_distinguishes_true_16k_vs_upsampled_8k` |
| 12 | `test_dsp_and_gates.py` | `test_half_hann_fade_zeros_endpoints` |
| 13 | `test_dsp_and_gates.py` | `test_dsp_empty_short_and_silent_boundaries` |
| 14 | `test_dsp_and_gates.py` | `test_phase_preserving_wiener_retains_exact_length_and_phase` |
| 15 | `test_dsp_and_gates.py` | `test_bgm_detector_catches_continuous_music_bed_during_speech` |
| 16 | `test_dsp_and_gates.py` | `test_five_stage_gates_tier_gold_silver_sv_veto_and_reject` |
| 17 | `test_face_lip_bridge.py` | `test_extract_avhubert_lip_geometry_and_blackout_zeroing` |
| 18 | `test_face_lip_bridge.py` | `test_dual_stream_face_lip_fusion_bridge_forward_backward` |
| 19 | `test_face_lip_bridge.py` | `test_causal_full_face_encoder_and_bridge_zero_future_leakage` |
| 20 | `test_face_lip_bridge.py` | `test_single_frame_streaming_batch_empty_and_invalid_inputs` |
| 21 | `test_fix1_vad_sv_trajectory.py` | `test_fix1_reverb_10ms_spikes_ignored_while_true_2speaker_crosstalk_caught` |
| 22 | `test_fix1_vad_sv_trajectory.py` | `test_fix1_multiphrase_single_speaker_with_pauses_enrolled_without_pause_dilution` |
| 23 | `test_fix1_vad_sv_trajectory.py` | `test_fix1_zero_gap_and_pause_separated_speaker_switches_vetoed` |
| 24 | `test_fix2_asd_av_sync.py` | `test_fix2_continuous_95pct_duty_reverberant_speech_high_sync_zero_desync` |
| 25 | `test_fix2_asd_av_sync.py` | `test_fix2_shifted_320ms_audio_flagged_as_av_desync` |
| 26 | `test_fix2_asd_av_sync.py` | `test_fix2_static_lip_voiceover_broll_flagged` |
| 27 | `test_fix2_asd_av_sync.py` | `test_fix2_natural_breathing_pause_does_not_collapse_sync` |
| 28 | `test_fix3_cuts_trimming_and_real_occlusion.py` | `test_fix3_hard_jump_cut_detected_and_piecewise_savgol_no_smear` |
| 29 | `test_fix3_cuts_trimming_and_real_occlusion.py` | `test_fix3_boundary_bleed_trimming_and_multiphrase_pause_bridging` |
| 30 | `test_fix3_cuts_trimming_and_real_occlusion.py` | `test_fix3_post_lock_turn_away_and_mouth_occlusion_preserved_and_annotated` |
| 31 | `test_fix4_natural_reverb_quality_gates.py` | `test_fix4_naturally_reverberant_speech_with_held_vowel_admitted_untouched` |
| 32 | `test_fix4_natural_reverb_quality_gates.py` | `test_fix4_true_defects_rejected_with_exact_canonical_tags` |
| 33 | `test_fix5_occlusion_and_rir_guard.py` | `test_fix5_synthetic_and_dropout_occluders_preserve_eyes_and_span_long_horizons` |
| 34 | `test_fix5_occlusion_and_rir_guard.py` | `test_fix5_double_reverb_rir_guard_and_dataset_post_lock_occlusion` |
| 35 | `test_longform_mixer_and_rir.py` | `test_palindrome_loop_eliminates_zero_frame_difference_shortcut` |
| 36 | `test_longform_mixer_and_rir.py` | `test_visual_augmentations_short_and_normal_copy_safety` |
| 37 | `test_longform_mixer_and_rir.py` | `test_shared_room_rir_bounded_direct_lag_and_unit_early_norm` |
| 38 | `test_longform_mixer_and_rir.py` | `test_single_speaker_pool_rejected_preventing_same_speaker_interferer_leakage` |
| 39 | `test_longform_mixer_and_rir.py` | `test_same_speaker_silent_face_identity_lock_no_cross_speaker_splicing` |
| 40 | `test_longform_mixer_and_rir.py` | `test_longform_4state_mixer_guarantees_zero_gt_on_silent_intervals` |
| 41 | `test_pipeline_version_and_done_commit_hash.py` | `test_pipeline_version_bumped_to_2_1_0_and_git_hash_recorded` |
| 42 | `test_pipeline_version_and_done_commit_hash.py` | `test_stage1_raw_vad_mask_prevents_masking_stage3_av_desync` |
| 43 | `test_silence_aware_loss_and_metrics.py` | `test_silence_aware_loss_handles_mixed_and_100pct_target_absent_without_nan` |
| 44 | `test_silence_aware_loss_and_metrics.py` | `test_amp_bfloat16_compressed_stft_gradient_finite_at_exact_zero` |
| 45 | `test_silence_aware_loss_and_metrics.py` | `test_plosive_hold_prevents_intraword_chopping_in_hysteresis_clamp` |
| 46 | `test_silence_aware_loss_and_metrics.py` | `test_four_regime_breakdown_and_tail_silent_window_fer` |
| 47 | `test_silence_aware_loss_and_metrics.py` | `test_hysteresis_clamp_and_anchored_memory_freezing_and_fer_metrics` |
| 48 | `test_silence_aware_loss_and_metrics.py` | `test_si_sdr_penalizes_all_zero_mute_estimate` |
| 49 | `test_trimodal_fsm.py` | `test_voiceprint_veto_catches_nonvocal_lip_motion_with_offscreen_speaker` |
| 50 | `test_trimodal_fsm.py` | `test_turn_taking_clip_isolates_best_clean_span_without_interviewer_sv_pollution` |
| 51 | `test_trimodal_fsm.py` | `test_overlap_occluded_empty_and_shape_mismatch_paths` |
| 52 | `test_visual_and_adapters.py` | `test_deduplicate_frame_detections_merges_colliding_boxes` |
| 53 | `test_visual_and_adapters.py` | `test_2d106det_empirical_mouth_landmark_topology_mar` |
| 54 | `test_visual_and_adapters.py` | `test_viterbi_tracker_locks_anchored_target_against_larger_competitor` |
| 55 | `test_visual_and_adapters.py` | `test_vectorized_21lag_asd_and_spatial_explaining_away` |
| 56 | `test_visual_and_adapters.py` | `test_savgol_cropper_stabilizes_crop_and_zeros_occluded_frames` |
| 57 | `test_visual_and_adapters.py` | `test_avspeech_metadata_index_and_multiclip_grouping` |
| 58 | `test_visual_and_adapters.py` | `test_jsonl_manifest_adapter_and_shot_cut_detector` |
