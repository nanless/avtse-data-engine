"""Zero-overhead GPU Face-to-Lip ROI splitter & Dual-Stream Face-Lip Gated Fusion Frontend.

Bridges `avtse-data-engine`'s canonical 5-point similarity-aligned `112x112` full-face RGB tensor
with pretrained `AV-HuBERT` / `Auto-AVSR` / `BRAVEn` (`88x88` grayscale mouth ROI) WITHOUT
requiring runtime landmark re-detection:
  - In `CANONICAL_112_KPS5`, left/right mouth corners sit strictly at `(41.55, 87.37)` and
    `(70.73, 87.20)` (mouth center `(56, 85)`).
  - Slicing `y=[57:112], x=[28:84]` (`55x56` pixels around `(56, 85)`), converting to ITU-R BT.601
    grayscale, bilinearly resampling to `88x88`, and applying official `AV-HuBERT` normalization
    `(x - 0.421) / 0.165` reproduces the exact mouth scale (~52px lip width inside `88x88`) expected
    by `AV-HuBERT`'s 3D-ResNet18 frontend while preserving the `112x112` full-face stream for jaw-cheek
    articulatory coupling, head-nod listening suppression, and mouth-occlusion confidence gating.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

AVHUBERT_LIP_MEAN: float = 0.421
AVHUBERT_LIP_STD: float = 0.165


def extract_avhubert_lip_from_112(
    target_video_rgb: torch.Tensor,
    *,
    out_size: int = 88,
    mean: float = AVHUBERT_LIP_MEAN,
    std: float = AVHUBERT_LIP_STD,
    zero_padded_frames: torch.Tensor | None = None,
) -> torch.Tensor:
    """Derive `(B, 1, T, 88, 88)` `AV-HuBERT`-normalized grayscale mouth tensor from `112x112` RGB.

    Args:
        target_video_rgb: `(B, T, 3, H, W)` or `(T, 3, H, W)` float32 tensor in `[0, 1]`.
        out_size: Spatial size expected by lip backbone (`88` for official `AV-HuBERT`).
        mean: Pretraining grayscale mean (`0.421` for official `AV-HuBERT`).
        std: Pretraining grayscale std (`0.165` for official `AV-HuBERT`).
        zero_padded_frames: Optional `(B, T)` boolean mask of valid frames; invalid padded frames
            are explicitly zeroed after normalization so zero-padding stays `0.0`.
    """
    if std <= 0.0:
        raise ValueError(f"std must be > 0, got {std}")
    unbatched = target_video_rgb.ndim == 4
    vid = target_video_rgb.unsqueeze(0) if unbatched else target_video_rgb
    if vid.ndim != 5 or int(vid.shape[2]) != 3:
        raise ValueError(f"Expected (B, T, 3, H, W) or (T, 3, H, W), got shape {tuple(target_video_rgb.shape)}")

    B = vid.shape[0]
    T = vid.shape[1]
    C = int(vid.shape[2])
    H = int(vid.shape[3])
    W = int(vid.shape[4])
    if (not torch.jit.is_tracing()) and int(T) == 0:
        empty = vid.new_zeros((B, 1, 0, out_size, out_size))
        return empty.squeeze(0) if unbatched else empty

    scale_y = H / 112.0
    scale_x = W / 112.0
    y0 = max(0, min(H - 2, round(57.0 * scale_y)))
    y1 = max(y0 + 2, min(H, round(112.0 * scale_y)))
    x0 = max(0, min(W - 2, round(28.0 * scale_x)))
    x1 = max(x0 + 2, min(W, round(84.0 * scale_x)))

    mouth_rgb = vid[:, :, :, y0:y1, x0:x1].reshape(B * T, C, y1 - y0, x1 - x0)
    luma_w = mouth_rgb.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    mouth_gray = (mouth_rgb * luma_w).sum(dim=1, keepdim=True)
    lip_88 = F.interpolate(mouth_gray, size=(out_size, out_size), mode="bilinear", align_corners=False)

    # Zero-out pure black occluded/missing frames instead of shifting them to (-0.421 / 0.165) = -2.55
    frame_energy = mouth_gray.flatten(1).amax(dim=1).view(B * T, 1, 1, 1)
    present_mask = frame_energy > 1e-4
    lip_norm = torch.where(present_mask, (lip_88 - float(mean)) / float(std), torch.zeros_like(lip_88))
    lip_5d = lip_norm.view(B, T, 1, out_size, out_size).permute(0, 2, 1, 3, 4).contiguous()

    if zero_padded_frames is not None:
        vmask = zero_padded_frames.to(device=lip_5d.device, dtype=lip_5d.dtype).view(B, 1, T, 1, 1)
        lip_5d = lip_5d * vmask

    return lip_5d.squeeze(0) if unbatched else lip_5d


def split_face_and_avhubert_lip(
    target_video_rgb: torch.Tensor,
    *,
    valid_frames_25hz: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split `(B, T, 3, 112, 112)` aligned full-face video into dual visual streams + visibility prior.

    Returns:
        full_face_5d: `(B, 3, T, H, W)` float32 in `[0, 1]` for full-face dynamics & pVAD/occlusion stream.
        avhubert_lip_5d: `(B, 1, T, 88, 88)` float32 normalized for pretrained `AV-HuBERT` lip stream.
        mouth_vis_prior: `(B, T)` float32 in `[0, 1]` estimating per-frame unoccluded mouth visibility.
    """
    if target_video_rgb.ndim != 5 or int(target_video_rgb.shape[2]) != 3:
        raise ValueError(f"Expected 5D (B, T, 3, H, W) tensor, got {tuple(target_video_rgb.shape)}")
    B = target_video_rgb.shape[0]
    T = target_video_rgb.shape[1]
    H = int(target_video_rgb.shape[3])
    W = int(target_video_rgb.shape[4])
    if (not torch.jit.is_tracing()) and int(T) == 0:
        return (
            target_video_rgb.permute(0, 2, 1, 3, 4).contiguous(),
            target_video_rgb.new_zeros((B, 1, 0, 88, 88)),
            target_video_rgb.new_zeros((B, 0)),
        )

    vmask_bt: torch.Tensor | None = None
    if valid_frames_25hz is not None:
        t_idx = torch.arange(T, device=target_video_rgb.device).unsqueeze(0)
        vmask_bt = t_idx < valid_frames_25hz.to(target_video_rgb.device).unsqueeze(1)

    avhubert_lip_5d = extract_avhubert_lip_from_112(
        target_video_rgb, zero_padded_frames=vmask_bt
    )
    full_face_5d = target_video_rgb.permute(0, 2, 1, 3, 4).contiguous()

    # Compare mouth ROI spatial standard deviation against upper-face ROI to detect mouth occlusion/blackout
    sy = H / 112.0
    sx = W / 112.0
    upper_roi = target_video_rgb[:, :, :, round(20 * sy) : round(66 * sy), round(22 * sx) : round(90 * sx)]
    mouth_roi = target_video_rgb[:, :, :, round(57 * sy) : round(112 * sy), round(28 * sx) : round(84 * sx)]
    upper_std = upper_roi.flatten(2).std(dim=-1, unbiased=False) + 1e-5
    mouth_std = mouth_roi.flatten(2).std(dim=-1, unbiased=False)
    face_present = (target_video_rgb.flatten(2).amax(dim=-1) > 1e-3).float()
    vis_ratio = torch.clamp(mouth_std / (0.65 * upper_std), 0.0, 1.0) * face_present
    if vmask_bt is not None:
        vis_ratio = vis_ratio * vmask_bt.float()

    return full_face_5d, avhubert_lip_5d, vis_ratio


class _CausalOrSymmetricDepthwiseConv1d(nn.Module):
    """Depthwise 1D temporal convolution supporting both bidirectional offline & strict causal streaming."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, *, causal: bool = False) -> None:
        super().__init__()
        self.causal = bool(causal)
        self.pad_total = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0 if self.causal else self.pad_total // 2,
            groups=channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.causal and self.pad_total > 0:
            x = F.pad(x, (self.pad_total, 0))
        return self.conv(x)


class LightweightFullFaceKinematicsEncoder(nn.Module):
    """GroupNorm-stabilized 2D-Spatial + Depthwise-TCN Full-Face Encoder (supports offline & strict causal)."""

    def __init__(self, out_dim: int = 256, dropout: float = 0.1, *, causal: bool = False) -> None:
        super().__init__()
        self.causal = bool(causal)
        # GroupNorm avoids single-frame / small-batch BatchNorm instability across DDP & streaming modes
        self.spatial = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 192),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.temporal = nn.Sequential(
            _CausalOrSymmetricDepthwiseConv1d(192, kernel_size=5, dilation=1, causal=self.causal),
            nn.GELU(),
            nn.Conv1d(192, out_dim, kernel_size=1),
            nn.Dropout(dropout),
            _CausalOrSymmetricDepthwiseConv1d(out_dim, kernel_size=5, dilation=2, causal=self.causal),
            nn.GELU(),
            nn.Conv1d(out_dim, out_dim, kernel_size=1),
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, full_face_5d: torch.Tensor) -> torch.Tensor:
        """Encode `(B, 3, T, 112, 112)` -> `(B, T, out_dim)` at 25Hz."""
        B, C, T, H, W = full_face_5d.shape
        if T == 0:
            return full_face_5d.new_zeros((B, 0, self.norm.normalized_shape[0]))
        x = full_face_5d.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        sp = self.spatial(x).reshape(B, T, 192).transpose(1, 2)
        tp = self.temporal(sp).transpose(1, 2)
        return self.norm(tp)


class DualStreamFaceLipFusionBridge(nn.Module):
    """Confidence-Gated Dual-Stream Visual Frontend combining `AV-HuBERT` Lip + `112x112` Full-Face.

    Takes `target_video` `(B, T, 3, 112, 112)` directly from `LongFormAVTSEDataset`, derives the
    `88x88` grayscale `AV-HuBERT` mouth ROI on-GPU, runs `lip_backbone` + `LightweightFullFaceKinematicsEncoder`,
    and fuses them via a dynamic occlusion-aware confidence gate `alpha_t in [0, 1]`.
    """

    def __init__(
        self,
        lip_backbone: nn.Module,
        *,
        lip_dim: int = 1024,
        face_dim: int = 256,
        fused_dim: int = 512,
        freeze_lip_backbone: bool = True,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.lip_backbone = lip_backbone
        self.freeze_lip_backbone = bool(freeze_lip_backbone)
        self.causal = bool(causal)
        if self.freeze_lip_backbone:
            for p in self.lip_backbone.parameters():
                p.requires_grad_(False)

        self.face_encoder = LightweightFullFaceKinematicsEncoder(out_dim=face_dim, causal=self.causal)
        self.lip_adapter = nn.Sequential(
            nn.LayerNorm(lip_dim),
            nn.Linear(lip_dim, fused_dim),
            nn.GELU(),
        )
        self.face_proj = nn.Sequential(
            nn.Linear(face_dim, fused_dim),
            nn.GELU(),
        )
        self.alpha_gate = nn.Sequential(
            nn.Linear(fused_dim * 2 + 1, fused_dim),
            nn.Sigmoid(),
        )
        self.out_norm = nn.LayerNorm(fused_dim)
        self.visual_pvad_head = nn.Linear(fused_dim + face_dim, 1)

    def forward(
        self,
        target_video_rgb: torch.Tensor,
        *,
        valid_frames_25hz: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        full_face_5d, avhubert_lip_5d, vis_prior = split_face_and_avhubert_lip(
            target_video_rgb, valid_frames_25hz=valid_frames_25hz
        )
        if self.freeze_lip_backbone:
            self.lip_backbone.eval()
            with torch.no_grad():
                raw_lip_feat = self.lip_backbone(avhubert_lip_5d)
        else:
            raw_lip_feat = self.lip_backbone(avhubert_lip_5d)

        lip_h = self.lip_adapter(raw_lip_feat)
        face_raw = self.face_encoder(full_face_5d)
        face_h = self.face_proj(face_raw)

        gate_in = torch.cat([lip_h, face_h, vis_prior.unsqueeze(-1)], dim=-1)
        alpha = self.alpha_gate(gate_in)
        fused = self.out_norm(alpha * lip_h + (1.0 - alpha) * face_h)
        vis_pvad_logits = self.visual_pvad_head(torch.cat([fused, face_raw], dim=-1)).squeeze(-1)

        return {
            "visual_embedding_25hz": fused,          # (B, T, fused_dim)
            "lip_embedding_25hz": raw_lip_feat,      # (B, T, lip_dim) for optional distillation
            "face_embedding_25hz": face_raw,         # (B, T, face_dim)
            "lip_gate_alpha_25hz": alpha.mean(-1),   # (B, T) scalar confidence diagnostic
            "visual_pvad_logits_25hz": vis_pvad_logits,  # (B, T)
            "avhubert_lip_input": avhubert_lip_5d,   # (B, 1, T, 88, 88)
        }
