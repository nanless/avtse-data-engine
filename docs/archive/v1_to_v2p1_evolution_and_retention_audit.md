# `v1.0 → v2.2.0` 架构演进史、五大根因修复与实测留存率审计归档

> **归档说明**：本文记录项目历史演进与实证实验数据，供研发审计与论文复现查阅。日常新手入门与实操请前往 [5 分钟小白入门](../getting-started/01_what_is_this.md) 与 [实操手册](../cookbook/01_curate_your_videos.md)。原始专题详细技术记录保留于 [`docs/06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md`](../06_V2_ROOT_CAUSE_FIXES_OCCLUSION_AND_RETENTION_AUDIT.md)。

---

## 一、四代版本留存率与吞吐演进总表（`dev_a800_2gpus` 冷库实测）

| 演进版本 | 审计报告文件 | 实测样本 | `TIER_GOLD` | `TIER_SILVER` | 总留存率 | 单路稳态耗时 | 里程碑变化 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`v1.0.0`** | 历史基线 | 600 | 0 | 0 | **0.00%** | ~25 s/clip | 消声室 `C50/BAK` 过拒 + 混响伪重叠导致全灭 |
| **`v1.0.0-patched`** | 历史中间态 | 1,000 | 21 (2.1%) | 184 (18.4%) | **20.50%** | ~24 s/clip | 第一阶段 17 项工程与算法审计修复 |
| **`v2.0.0`** | `outputs/audits/v2_retention_audit_report.json` | 300 | 62 (20.7%) | 17 (5.7%) | **26.33%** | 23.5 s/clip | 落地 Fix 1~5，取消 C50/BAK 拒收，挽救 93.7% 自然混响好片 |
| **`v2.1.0`** | `outputs/audits/v2p1_clean_commit_verify.json` | 30 | 10 (33.3%) | 2 (6.7%) | **40.00%** | 22.5 s/clip | 引入 `raw_vad_mask_25hz`、40 位 Git Hash 溯源、`-30 dB` 全零守卫 |
| **`v2.2.0`（现行）** | `outputs/audits/v2p2_retention_audit_report.json` | 60 (train 40 + test 20) | 16 (26.7%) | 1 (1.7%) | **28.33%** | **中位 `1.41 s/clip`（`18.3×`）；均值 `2.10 s/clip`（`12.3×`）** | 根除 190× ReDimNet cuDNN 退化、根除 7.7% 音画错位、修 44% 假遮挡、统一 `preserve_full` 混响契约、7/7 探针 100% 精准命中、上线双轨基准与 Omni 审计 |

---

## 二、`v2.2.0` 受控好坏探针 7/7 实测全绿结果（单一洁净真实基底 `-1k0SFFOr_Y`）

| 探针名称 | 预期判定 | `v2.2.0` 实测结果 | 耗时 | 核心证据 |
| :--- | :---: | :--- | ---: | :--- |
| `good_raw_clean` | 准入 | **`TIER_GOLD`** | 1,804 ms | `span=3.76s, C50=59.42 dB, sv=0.7016` |
| `good_rt60_0p60s_reverb` | 准入 | **`TIER_GOLD`** | 1,140 ms | **`C50=13.37 dB, BAK=1.796` 仍 100% 无损准入！** |
| `bad_av_desync_360ms` | 拒收 | **`REJECTED`** (`stage3_av_sync`) | 1,095 ms | 精准检出 `lag=+10f`, `av_desync` |
| `bad_static_lip_voiceover` | 拒收 | **`REJECTED`** (`stage3_av_sync`) | 1,065 ms | `static_lip_voiceover` + `av_desync` |
| `bad_fractured_jump_cuts` | 拒收 | **`REJECTED`** (`stage2_visual`) | 1,071 ms | 精准检出 `num_clip_cuts=5`, `cut_error` |
| `bad_pure_silence` | 拒收 | **`REJECTED`** (`stage1_signal`) | **`20.8 ms`** | Stage-0 极速早退（较旧版提速 **1,130×**） |
| `bad_2speaker_0db_crosstalk` | 拒收 | **`REJECTED`** (`stage4_purity`) | 1,075 ms | 真实异说话人 0 dB 混音检出 `overlap=0.6939` |
