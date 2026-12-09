"""Unit tests for `112x112` Full-Face -> `88x88` AV-HuBERT Lip ROI Splitter & Dual-Stream Bridge."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from avtse_curator.visual.face_lip_bridge import (
    DualStreamFaceLipFusionBridge,
    LightweightFullFaceKinematicsEncoder,
    extract_avhubert_lip_from_112,
    split_face_and_avhubert_lip,
)


class _DummyAVHuBERTBackbone(nn.Module):
    def __init__(self, out_dim: int = 1024, *, causal: bool = False) -> None:
        super().__init__()
        self.causal = causal
        self.conv = nn.Conv3d(1, 16, kernel_size=(3, 5, 5), stride=(1, 4, 4), padding=(0 if causal else 1, 2, 2))
        self.proj = nn.Linear(16, out_dim)

    def forward(self, lip_5d: torch.Tensor) -> torch.Tensor:
        if self.causal:
            lip_5d = torch.nn.functional.pad(lip_5d, (0, 0, 0, 0, 2, 0))
        h = self.conv(lip_5d).mean(dim=(-2, -1)).transpose(1, 2)
        return self.proj(h)


def test_extract_avhubert_lip_geometry_and_blackout_zeroing() -> None:
    B, T = 2, 25
    vid = torch.zeros((B, T, 3, 112, 112), dtype=torch.float32)
    vid[:, :20, :, 65:105, 35:77] = 0.80
    valid_f = torch.tensor([20, 18], dtype=torch.long)

    lip_5d = extract_avhubert_lip_from_112(
        vid,
        zero_padded_frames=(torch.arange(T).unsqueeze(0) < valid_f.unsqueeze(1)),
    )
    assert lip_5d.shape == (B, 1, T, 88, 88)
    assert float(lip_5d[0, 0, 5, 44, 44].item()) > 2.0
    assert torch.all(lip_5d[0, :, 20:] == 0.0)
    assert torch.all(lip_5d[1, :, 18:] == 0.0)

    # Unbatched 4D input support
    lip_4d = extract_avhubert_lip_from_112(vid[0])
    assert lip_4d.shape == (1, T, 88, 88)


def test_dual_stream_face_lip_fusion_bridge_forward_backward() -> None:
    torch.manual_seed(0)
    vid = torch.rand((2, 30, 3, 112, 112), dtype=torch.float32)
    vid[0, 10:18, :, 57:112, 28:84] = 0.25

    full_5d, lip_5d, vis_prior = split_face_and_avhubert_lip(vid)
    assert full_5d.shape == (2, 3, 30, 112, 112)
    assert lip_5d.shape == (2, 1, 30, 88, 88)
    assert vis_prior.shape == (2, 30)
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
    assert all(p.grad is None for p in bridge.lip_backbone.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in bridge.face_encoder.parameters())


def test_causal_full_face_encoder_and_bridge_zero_future_leakage() -> None:
    """Strict causality assertion: modifying frames `t > 12` must leave outputs `t <= 12` bit-identical!"""
    torch.manual_seed(7)
    bridge = DualStreamFaceLipFusionBridge(
        _DummyAVHuBERTBackbone(out_dim=128, causal=True),
        lip_dim=128,
        face_dim=64,
        fused_dim=96,
        freeze_lip_backbone=True,
        causal=True,
    ).eval()

    vid_a = torch.rand((1, 25, 3, 112, 112), dtype=torch.float32)
    vid_b = vid_a.clone()
    vid_b[:, 13:] = torch.rand_like(vid_b[:, 13:])

    with torch.no_grad():
        out_a = bridge(vid_a)["visual_embedding_25hz"]
        out_b = bridge(vid_b)["visual_embedding_25hz"]

    max_past_diff = float((out_a[:, :13] - out_b[:, :13]).abs().max().item())
    assert max_past_diff < 1e-6


def test_single_frame_streaming_batch_empty_and_invalid_inputs() -> None:
    enc = LightweightFullFaceKinematicsEncoder(out_dim=64, causal=True)
    # Single-frame (B=1, T=1) in .train() mode works cleanly because of GroupNorm!
    enc.train()
    one_frame = torch.rand((1, 3, 1, 112, 112), dtype=torch.float32)
    assert enc(one_frame).shape == (1, 1, 64)

    # Empty T=0 tensor
    empty_vid = torch.zeros((2, 0, 3, 112, 112), dtype=torch.float32)
    f5, l5, vp = split_face_and_avhubert_lip(empty_vid)
    assert f5.shape == (2, 3, 0, 112, 112) and l5.shape == (2, 1, 0, 88, 88) and vp.shape == (2, 0)
    assert enc(f5).shape == (2, 0, 64)

    with pytest.raises(ValueError):
        extract_avhubert_lip_from_112(torch.zeros((2, 5, 1, 112, 112)))
    with pytest.raises(ValueError):
        extract_avhubert_lip_from_112(torch.zeros((2, 5, 3, 112, 112)), std=0.0)
