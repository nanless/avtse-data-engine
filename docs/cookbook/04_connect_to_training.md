# 实操 04｜完整接入 PyTorch 训练框架（可直接运行）

旧文档只给了一半伪代码，新手经常漏读 `brouhaha_c50_db` 和真实遮挡标签。现在我们提供了官方公开函数 **`load_curated_asset_pool()`**，1 行代码帮你把磁盘上全部正/负素材与元数据完整读出来！

---

## 一、完整可运行的训练 DataLoader + 双流视觉 + 静音感知损失样例

```python
import torch
from torch.utils.data import DataLoader

from avtse_curator.config import load_config
from avtse_curator.dataset import (
    HybridRIRBank,
    LongFormAVTSEDataset,
    ThreeLayerNoiseBank,
    collate_avtse_batch,
    discover_default_natural_noise_dirs,
    load_curated_asset_bundle,
)
from avtse_curator.losses import (
    InferenceSilenceGateAndMemoryAnchor,
    SilenceAwareAVTSELoss,
)
from avtse_curator.visual import DualStreamFaceLipFusionBridge

# 1. 加载配置与离线提纯素材（自动校验 is_clean_target==True，完整读取 C50、真实遮挡与静默/动嘴负例）
cfg = load_config("configs/dev_a800_2gpus.yaml")
clean_pool, silent_by_spk, hard_motion_by_spk = load_curated_asset_bundle(
    "outputs/curated_train/assets"
)

# 2. （强烈推荐）接入本机真实实测 RIR 库与三层真实自然噪声库（严格使用 split="train" 防泄漏）
#    `discover_default_natural_noise_dirs()` 自动接入 WHAM!/CHiME-4/DEMAND/QUT/自录白名单/MUSAN 纯器乐，
#    并经过 80Hz 高通 + 6 维声学门控，彻底剔除刺耳警笛/尖啸/爆音/漏网人声。
rir_bank = HybridRIRBank(
    "/root/group-shared/voiceprint/data/noise/rirs_noises/RIRS_NOISES",
    split="train",
)
noise_bank = ThreeLayerNoiseBank(
    **discover_default_natural_noise_dirs("/root/group-shared/voiceprint/data/noise"),
    split="train",
)

# 3. 构造在线动态混音 Dataset（每轮训练记得调 train_ds.set_epoch(epoch) 刷新组合！）
train_ds = LongFormAVTSEDataset(
    clean_pool,
    silent_face_by_speaker=silent_by_spk,
    silent_hard_motion_by_speaker=hard_motion_by_spk,
    rir_bank=rir_bank,
    noise_bank=noise_bank,
    mix_cfg=cfg.get("dynamic_mixing"),
    epoch_length=10000,
    seed=2026,
    mode="train_dynamic",
)
train_loader = DataLoader(train_ds, batch_size=4, num_workers=4, collate_fn=collate_avtse_batch)

# 4. 构造双流视觉前端（causal=False 离线双向；流式实时模型改为 causal=True！）与静音感知损失
#    这里假设你已加载预训练 AV-HuBERT 作为 lip_backbone
# visual_bridge = DualStreamFaceLipFusionBridge(lip_backbone=avhubert, lip_dim=1024, fused_dim=512, causal=False)
criterion = SilenceAwareAVTSELoss(
    stft_weight=cfg.get("loss.stft_weight", 0.5),
    silent_weight=cfg.get("loss.silent_weight", 0.05),
    silent_soft_floor=cfg.get("loss.silent_soft_floor", 10**-3.5),
    pvad_bce_weight=cfg.get("loss.pvad_bce_weight", 0.20),
)

# 5. 训练循环示范
for epoch in range(50):
    train_ds.set_epoch(epoch)  # 👈 极其重要！让每个 Epoch 生成全新的动态混合长视频
    for batch in train_loader:
        mix = batch["mixture_audio"]                    # (B, T_s) float32 混合吵闹音
        tar = batch["target_audio"]                     # (B, T_s) float32 答案音（QS/QQ 严格为 0.0）
        vid = batch["target_video"]                     # (B, T_f, 3, 112, 112) 全脸 RGB [0,1]
        lip88 = batch["target_lip_avhubert"]            # (B, 1, T_f, 88, 88) 标准灰度嘴唇流
        pvad = batch["target_pvad"]                     # (B, T_f) 25Hz 主角发声标签 (1/0)
        valid_f = batch["valid_frames_25hz"]            # (B,) 每条样本真实帧数（区分尾部补零）
        collar = batch["reverb_tail_collar_25hz"]       # (B, T_f) 停口自然混响余音过渡领

        # est_wav, pred_pvad_logits = your_avtse_model(mix, vid, lip88)
        # losses = criterion(
        #     est_wav, tar, mix, pvad,
        #     pred_pvad_logits_25hz=pred_pvad_logits,
        #     valid_frames_25hz=valid_f,
        #     reverb_tail_collar_25hz=collar,
        # )
        # losses["loss"].backward()
        break
    break
```

---

## 二、`batch` 字典里最常用的张量速查（以一条 20 秒视频为例）

| 张量键名 | 20 秒样本的具体形状 | 里面装的什么（大白话） |
| :--- | :--- | :--- |
| `mixture_audio` | `(B, 320000)` | 16 kHz 混合吵闹输入音（模型听到的声音） |
| `target_audio` | `(B, 320000)` | 16 kHz 主角纯净答案音（带自然混响；主角闭嘴段全为 `0.0`） |
| `target_video` | `(B, 500, 3, 112, 112)` | 25 fps 对齐好的主角全脸视频（含遮挡/转头/微失步） |
| `target_lip_avhubert` | `(B, 1, 500, 88, 88)` | 自动切好的标准灰度嘴唇视频（黑屏与补零区已归零防偏置） |
| `target_pvad` | `(B, 500)` | 每一帧主角在说话=`1.0`，闭嘴=`0.0` |
| `regime_25hz` | `(B, 500)` | 每一帧的四态编号：`0=QQ, 1=SQ, 2=SS, 3=QS` |
| `reverb_tail_collar_25hz` | `(B, 500)` | 主角刚停口后 ~240ms 的自然混响余音过渡领（传给损失防切尾） |
| `occlusion_type_25hz` | `(B, 500)` | `0=无, 1=半遮, 2=全遮, 3=转头, 4=黑屏, 5=冻帧` |
| `occlusion_elapsed_sec_25hz` | `(B, 500)` | 当前连续挡嘴已经持续了多少秒（评测 `0–2s / 2–5s / >5s` 用） |
| `valid_frames_25hz` | `(B,)` | batch 里变长样本各自的真实有效帧数（评测和算 Loss 必传！） |

---

## 三、推理部署期：套上静音门与 50% 声纹锚点防漂移

```python
gate = InferenceSilenceGateAndMemoryAnchor(
    open_thresh=0.45,
    close_thresh=0.25,
    min_hold_frames=4,       # 160ms 保持期，防切碎词中轻爆破音 /p,t,k/
    anchor_weight=0.50,      # 永久保留 50% 初始锁定声纹权重，长视频绝不漂移
)
# 1. 对模型输出的波形施加静音压制（非发声段压至 -80 dB）
clean_out = gate.apply_hysteresis_clamp(est_wav, torch.sigmoid(pred_pvad_logits))

# 2. 逐帧安全更新说话人记忆（仅在无重叠、无遮挡、高置信可见发声时更新！）
mem = gate.update_anchored_speaker_memory(
    mem,
    candidate_emb,
    frame_pvad_prob=0.92,
    face_visible=True,
    initial_anchor_vec=initial_lock_emb,
    overlap_prob=0.05,
    occlusion_severity=0.0,
)
```
