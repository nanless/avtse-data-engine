# 实操 01｜用你自己的视频造训练集（6 套复制粘贴配方）

无论你手里的原始视频是普通文件夹、30 分钟会议录像，还是 CANDOR / RoomReader / AVSpeech 冷库，照着下面对应配方复制粘贴就能直接跑出干净单人素材。

> 先记住两个通用开关：
> - `--save-assets`：加上它才会把 `.target.wav`、`.npz`、`.neg.npz` 成品素材落盘（不加只生成体检表 `.curated.parquet`）；
> - `--resume`：支持断点续跑，中途断了再跑一遍会自动跳过已完成且校验通过的分片。

---

## 配方 A｜普通 `.mp4` 视频文件夹（最常用，如 VoxCeleb2 / LRS3 / 自采视频）

目录建议按「说话人子文件夹」摆放（如果有同名 `.wav` 会自动优先用它当音轨）：
```text
/data/my_videos/
├── speaker_001/
│   ├── video_a.mp4
│   └── video_b.mp4
└── speaker_002/
    └── video_c.mp4
```

```bash
avtse-curate-corpus \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type directory_tree \
  --corpus-name my_videos \
  --source-path /data/my_videos \
  --device-id 0 \
  --out-dir outputs/curated_my_videos \
  --save-assets \
  --resume
```

---

## 配方 B｜30 分钟会议 / 访谈长录像（`longform_dialog`）

长录像直接全量解码会爆内存，用 `longform_dialog` 会自动切成 15 秒窗口（且已修复结尾不丢秒、按需局部寻道解码）：

```bash
avtse-curate-corpus \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type longform_dialog \
  --corpus-name my_meetings \
  --source-path /data/my_meetings \
  --device-id 0 \
  --out-dir outputs/curated_meetings \
  --save-assets \
  --resume
```

---

## 配方 C｜CANDOR 双人自然视频对话（免解压直读 `.zip`，强烈推荐！）

`CANDOR` 天然包含 5~30 秒的真实闭嘴倾听、微笑点头非发声唇动和真实喝水/托腮挡嘴独白，且每个 `.zip` 里自带跨场次唯一说话人 ID（Prolific ID），不会跨集泄漏：

```bash
avtse-curate-corpus \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type candor_zip \
  --corpus-name candor \
  --source-path /aispeech-cfs/voiceprint/data/multimodal/candor \
  --max-clips 200 \
  --device-id 0 \
  --out-dir outputs/curated_candor \
  --save-assets \
  --resume
```

---

## 配方 D｜RoomReader 多方会议语料（保留参与者与导师 ID）

```bash
avtse-curate-corpus \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type roomreader \
  --corpus-name roomreader \
  --source-path /aispeech-cfs/voiceprint/data/multimodal/roomreader \
  --max-clips 200 \
  --device-id 0 \
  --out-dir outputs/curated_roomreader \
  --save-assets \
  --resume
```

---

## 配方 E｜自定义 JSONL 清单（最灵活：可指定精确时间段与人脸坐标）

先准备一个 `manifest.jsonl`，每行是一条样本（`audio_path`、`face_x/face_y`、`start_sec/end_sec` 均可选）：
```json
{"video_path": "/data/clip1.mp4", "group_id": "spk_wang", "start_sec": 12.0, "end_sec": 22.0, "face_x": 0.52, "face_y": 0.41}
{"video_path": "/data/clip2.mp4", "audio_path": "/data/clip2.wav", "group_id": "spk_li"}
```

```bash
avtse-curate-corpus \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type jsonl_manifest \
  --corpus-name custom_list \
  --source-path /data/manifest.jsonl \
  --device-id 0 \
  --out-dir outputs/curated_custom \
  --save-assets \
  --resume
```

---

## 配方 F｜公司双卡 A800 大规模跑 AVSpeech 冷库（单卷或双卡并发舰队）

```bash
# 单卡跑 1 卷测试（例如 train-00-01 前 100 条）
avtse-curate-corpus \
  --config configs/dev_a800_2gpus.yaml \
  --corpus-type avspeech_conformed \
  --volume-label train-00-01 \
  --max-clips 100 \
  --device-id 0 \
  --out-dir outputs/avspeech_pilot \
  --save-assets \
  --resume

# 双卡 A800 多进程并发跑多卷（每卡开 4 个进程 = 共 8 进程，自动隔离 CUDA 与 CPU 核数）
avtse-curate-fleet \
  --config configs/dev_a800_2gpus.yaml \
  --split train \
  --max-volumes 8 \
  --gpu-ids 0,1 \
  --workers-per-gpu 4 \
  --out-dir outputs/avspeech_fleet_train \
  --save-assets \
  --resume
```

---

## 跑完怎么一眼看懂 `.done.json` 成绩单？

打开 `outputs/.../*.done.json`，重点看这 5 个数字就够了：
- `error_count`：应为 `0`（或极低）；
- `tier_gold_rate + tier_silver_rate`：野生 YouTube 视频留存率在 **25%~40%** 属于非常健康（本来就有 60%~75% 存在配音、切镜、串音或强音乐）；
- `usable_negative_span_clips`：代表顺手回收了多少条“主角闭嘴画面”；
- `pipeline_version`：应为 `"2.2.0"`；
- `elapsed_sec`：A800 单路稳态约 **1.8~2.3 秒/条**。

👉 接下来，强烈建议用 [实操 03：HTML 试听体检](03_visual_audit_and_listening.md) 抽听 10 条确认听感，再去 [实操 02：造测试集](02_build_eval_benchmark.md)！
