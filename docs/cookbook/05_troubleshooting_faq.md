# 实操 05｜常见报错急诊与小白高频提问 FAQ

---

## 一、常见报错 10 秒急诊

### 1. `ValueError: LongFormAVTSEDataset requires >= 2 distinct speaker_group_ids`
- **为什么报错**：你想拼一个「主角 + 干扰说话人」的混合视频，但你传进去的干净素材里**只有 1 个说话人**，引擎强行拦住了你（防止拿同一个人自己的声音当干扰源自混！）。
- **怎么修**：多跑一点原始视频（至少产出 2 个不同说话人的正样本），或者训练池建议攒够 `>= 50` 个不同说话人。

### 2. `ValueError: pipeline.normalize_audio MUST remain False`
- **为什么报错**：你在配置里把 `normalize_audio` 改成了 `true`。
- **怎么修**：改回 `false`。因为静音段里只有极微弱底噪，一旦做独立音量归一化，底噪会被瞬间放大几百倍变成刺耳电流声，毁掉静音抑制训练。

### 3. `RuntimeError: Insufficient staging disk free space`
- **为什么报错**：配置的暂存盘目录所在磁盘剩余空间低于 `paths.min_shm_free_mb`（默认 4096 MiB）。
- **怎么修**：把 `paths.shm_staging_dir` 指向剩余空间大的共享盘（如 `/root/group-shared/voiceprint/work/avtse_engine_staging`），或者覆盖 `paths.min_shm_free_mb=512`。

### 4. `FileNotFoundError: InsightFace buffalo_l pack not found ... (allow_fallback=False)`
- **为什么报错**：生产模式默认关闭了“静默降级到粗糙 OpenCV Haar 框”的危险行为，必须有正版 InsightFace 权重才能跑。
- **怎么修**：运行 `avtse-download-models --config configs/dev_a800_2gpus.yaml --fetch-insightface` 自动拉取，或在纯 CPU 测试脚本里显式覆盖 `visual.allow_detector_fallback=true`。

---

## 二、小白最常问的 6 个问题

### Q1：我跑了 100 条网上下载的视频，最后只留下来 25~35 条，是不是代码坏了？
**完全正常，甚至非常健康！**  
网上的野生视频（尤其是 YouTube / AVSpeech）本来就有超过 60% 存在各种硬伤：后期画外配音（画面里的嘴跟声音对不上）、频繁切镜头、强背景音乐、或者多个人同时说话。如果强行留 80%，你的模型学到的全是脏答案。正常野生语料留存 **25%~40%**、同时还能顺手回收 **65% 左右**的闭嘴画面负例，正是理想状态。

### Q2：为什么参数名叫 `shm_staging_dir`（`shm` 不是内存盘吗），文档却不让我放内存盘？
这是一个历史命名遗留：最初版本把临时解压文件放 `/dev/shm` 内存盘，后来为了避免多进程跑满系统根盘或内存盘，改成指向大容量持久共享盘 `/root/group-shared/...`，保留旧键名是为了不破坏老配置文件。（另外在 `v2.2.0` 中，AVSpeech `.tar` 读取已全面升级为纯 RAM `BytesIO` 零磁盘写入，几乎不再消耗暂存盘 I/O！）

### Q3：目标说话人声音有回音（混响），模型到底要不要去混响？
**不要！按本引擎默认物理契约（`reverb_target_policy: "preserve_full"`），保留自然房间混响是正常且正确的。**  
无论原片本身就带自然混响（离线零降噪保留），还是干声在混音时叠加了真实/模拟房间 RIR，标准答案 `target_audio` 都统一保留目标说话人完整的自然房间声学——让分离模型专心把别人的声音和噪声清干净，避免一边分离一边硬去混响把人声修出金属失真。

### Q4：为什么评测时看到 `active_si_sdri_db = -27 dB` 这么吓人的负分？
**这是我们的“防作弊警报”生效了！**  
这说明你的分离模型在主角说话期间偷懒输出了**几乎全静音**。老式评测脚本遇到全零输出会算出 `0/0 = 0 dB`，在负信干比输入上竟然会送给死模型 `+3.5 dB` 的假高分；我们的守卫把全零输出强制打成 `-30 dB`，帮你第一时间揪出模型坍缩。

### Q5：什么时候该接入 2026 多模态 Omni 大模型（如 `Qwen3-Omni-30B` / `Qwen3.8-Omni-Flash`；`WeMM-Video-9B` 为可选）？
不要拿大模型去跑 100% 原始视频（太贵太慢、且 2fps 切不准 40ms 边界）。最省钱最牛的用法是两处：
1. 在配置里打开 `quality_gates.enable_borderline_tier: true`，让小模型先把明确好/坏的 85%~90% 秒判完，只把最难拿捏的 **5%~15% `BORDERLINE_REVIEW` 灰区**交给 `avtse-omni-audit` 终审；
2. 造完测试集后，用本地 `Qwen3-Omni-30B`（或可选 `WeMM-Video-9B`）+ 云端 `Qwen3.8-Omni-Flash`（或 `Gemini`）做一次双盲复核，花几块钱就能把测试集纯净度拉到接近 99%！

### Q6：跑单元测试时要注意什么？
务必把临时目录指向仓库内 `.tmp` / `.pytest_tmp`（避开系统盘 `/`）：
```bash
TMPDIR=/root/code/github_repos/avtse-data-engine/.tmp \
  /root/miniforge3/envs/avtse-data-engine/bin/pytest \
  --basetemp=/root/code/github_repos/avtse-data-engine/.pytest_tmp -v
```
