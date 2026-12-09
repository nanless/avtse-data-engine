"""Unit tests for `112x112` Full-Face -> `88x88` AV-HuBERT Lip ROI Splitter & Dual-Stream Bridge."""
from __future__ import annotations

import torch
from torch import nn

from avtse_curator.visual.face_lip_bridge import (
    DualStreamFaceLipFusionBridge,
    extract_avhubert_lip_from_112,
    split_face_and_avhubert_lip,
)


class _DummyAVHuBERTBackbone(nn.Module):
    def __init__(self, out_dim: int = 1024) -> None:
        super().__init__()
        self.conv = nn.Conv3d(1, 16, kernel_size=(3, 5, 5), stride=(1, 4, 4), padding=(1, 2, 2))
        self.proj = nn.Linear(16, out_dim)

    def forward(self, lip_5d: torch.Tensor) -> torch.Tensor:
        # lip_5d: (B, 1, T, 88, 88)
        h = self.conv(lip_5d).mean(dim=(-2, -1)).transpose(1, 2)
        return self.proj(h)


def test_extract_avhubert_lip_geometry_and_blackout_zeroing() -> None:
    B, T = 2, 25
    vid = torch.zeros((B, T, 3, 112, 112), dtype=torch.float32)
    # Paint bright signal ONLY inside canonical mouth region y=[65:105], x=[35:77] on frames 0..19
    vid[:, :20, :, 65:105, 35:77] = 0.80
    # Frames 20..24 remain pure black (occluded/padded)
    valid_f = torch.tensor([20, 18], dtype=torch.long)

    lip_5d = extract_avhubert_lip_from_112(
        vid,
        zero_padded_frames=(torch.arange(T).unsqueeze(0) < valid_f.unsqueeze(1)),
    )
    assert lip_5d.shape == (B, 1, T, 88, 88)
    # Active mouth frames have positive normalized energy (> (0.8 - 0.421)/0.165 > 2.0 at center)
    assert float(lip_5d[0, 0, 5, 44, 44].item()) > 2.0
    # Occluded/padded frames remain strictly 0.0 (not -0.421 / 0.165 = -2.55!)
    assert torch.all(lip_5d[0, :, 20:] == 0.0)
    assert torch.all(lip_5d[1, :, 18:] == 0.0)


def test_dual_stream_face_lip_fusion_bridge_forward_backward() -> None:
    torch.manual_seed(0)
    vid = torch.rand((2, 30, 3, 112, 112), dtype=torch.float32)
    # Simulate mouth occlusion on sample 0 frames 10..18 while upper face remains visible
    vid[0, 10:18, :, 57:112, 28:84] = 0.25

    full_5d, lip_5d, vis_prior = split_face_and_avhubert_lip(vid)
    assert full_5d.shape == (2, 3, 30, 112, 112)
    assert lip_5d.shape == (2, 1, 30, 88, 88)
    assert vis_prior.shape == (2, 30)
    # Mouth visibility prior drops sharply during mouth occlusion (frames 10..18) vs unoccluded frames!
    assert float(vis_prior[0, 12].item()) < 0.25 * float(vis_prior[0, 2].item())

    bridge = DualStreamFaceLipFusionBridge(
        _DummyAVHuBERTBackbone(out_dim=1024),
        lip_dim=1024,
        face_dim=128,
        fused_dim=256,
        freeze_lip_backbone=True,
    )
    out = bridge(vid, valid_frames_25hz=torch.tensor([30, 24]))
    assert out["visual_embedding_25hz"].shape == (2, 30, 256)
    assert out["visual_pvad_logits_25hz"].shape == (2, 30)

    loss = out["visual_embedding_25hz"].pow(2).mean() + out["visual_pvad_logits_25hz"].pow(2).mean()
    loss.backward()
    # Frozen lip backbone receives no grads; trainable face encoder & fusion gate receive finite grads
    assert all(p.grad is None for p in bridge.lip_backbone.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in bridge.face_encoder.parameters())
