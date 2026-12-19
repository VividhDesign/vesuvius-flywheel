"""Recto-Constrained Hybrid 3D Network with Multi-Task Geometric Supervision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn
import torch.nn.functional as F

from vesuvius_flywheel.ink3d.dinovol_adapter import (
    DINOVOL_V2_PARIS4_CONFIG,
    DinovolContextStream,
)
from vesuvius_flywheel.ink3d.local_stream import (
    ConvNeXtBlock3d,
    CrossScaleGatedFusion,
    HighResLocalEncoder3d,
)


@dataclass
class RectoInkOutput:
    """Outputs of RectoConstrainedHybrid3DNet."""

    surface_logits: torch.Tensor      # Head A: (B, 1, D, H, W) sheet & surface occupancy
    recto_verso_logits: torch.Tensor  # Head B: (B, 2, D, H, W) [recto_logit, verso_logit]
    normal_field: torch.Tensor        # Head B: (B, 3, D, H, W) unit normal (nz, ny, nx)
    ink_logits_raw: torch.Tensor      # Head C (ungated): (B, 1, D, H, W)
    ink_logits: torch.Tensor          # Head C (recto-gated): (B, 1, D, H, W)
    ink_prob: torch.Tensor            # Head C gated probability: sigmoid(ink_logits_raw) * p_recto^gate


def _valid_gn_groups(channels: int, max_groups: int = 8) -> int:
    """Return largest group count <= max_groups that evenly divides channels."""
    c = max(1, int(channels))
    for g in range(min(int(max_groups), c), 0, -1):
        if c % g == 0:
            return g
    return 1


class DecoderBlock3d(nn.Module):
    """FiLM-conditioned 3D U-Net decoder stage."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.merge = nn.Sequential(
            nn.Conv3d(out_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_valid_gn_groups(out_ch), out_ch),
            nn.GELU(),
        )
        self.block = ConvNeXtBlock3d(out_ch, kernel_size=3)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, spacing_um: torch.Tensor) -> torch.Tensor:
        up = self.up(x)
        if up.shape[2:] != skip.shape[2:]:
            up = F.interpolate(up, size=skip.shape[2:], mode="trilinear", align_corners=False)
        h = self.merge(torch.cat([up, skip], dim=1))
        return self.block(h, spacing_um)


class RectoConstrainedHybrid3DNet(nn.Module):
    """Dual-stream (DINOVOL v2 + FiLM ConvNeXt-3D) network with coupled Heads A/B/C.

    Head A: Papyrus sheet & surface occupancy.
    Head B: Recto vs. Verso logits + unit 3D surface normal vector field.
    Head C: Tight-receptive-field 3D ink prediction explicitly gated by Head B's recto field
            to prevent false positives in air gaps, verso fibers, and adjacent windings.
    """

    def __init__(
        self,
        *,
        dinovol_config: Mapping[str, Any] | None = None,
        dinovol_checkpoint: str | None = None,
        freeze_dinovol: bool = True,
        lora_last_n_blocks: int = 4,
        lora_rank: int = 8,
        local_widths: tuple[int, int, int, int] = (24, 48, 96, 160),
        recto_gate_power: float = 1.0,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.recto_gate_power = float(recto_gate_power)
        self.context_stream = DinovolContextStream(
            backbone_config=dinovol_config or DINOVOL_V2_PARIS4_CONFIG,
            checkpoint_path=dinovol_checkpoint,
            freeze_backbone=freeze_dinovol,
            lora_last_n_blocks=lora_last_n_blocks,
            lora_rank=lora_rank,
            grad_checkpointing=grad_checkpointing,
        )
        self.local_stream = HighResLocalEncoder3d(in_channels=1, widths=local_widths)
        ctx_dim = self.context_stream.embed_dim

        # Fuse DINOVOL 1/8-scale embeddings at both 1/8 and 1/4 encoder skips.
        self.fuse_s3 = CrossScaleGatedFusion(local_widths[3], ctx_dim)
        self.fuse_s2 = CrossScaleGatedFusion(local_widths[2], ctx_dim)

        self.dec2 = DecoderBlock3d(local_widths[3], local_widths[2], local_widths[2])
        self.dec1 = DecoderBlock3d(local_widths[2], local_widths[1], local_widths[1])
        self.dec0 = DecoderBlock3d(local_widths[1], local_widths[0], local_widths[0])

        feat_dim = local_widths[0]
        # Head A: Sheet & Surface Occupancy
        self.head_surface = nn.Sequential(
            nn.Conv3d(feat_dim, feat_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_valid_gn_groups(feat_dim), feat_dim),
            nn.GELU(),
            nn.Conv3d(feat_dim, 1, kernel_size=1),
        )
        # Head B: Recto vs. Verso & Surface Normal Field
        self.head_recto_verso = nn.Sequential(
            nn.Conv3d(feat_dim, feat_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_valid_gn_groups(feat_dim), feat_dim),
            nn.GELU(),
            nn.Conv3d(feat_dim, 2, kernel_size=1),
        )
        self.head_normals = nn.Sequential(
            nn.Conv3d(feat_dim, feat_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_valid_gn_groups(feat_dim), feat_dim),
            nn.GELU(),
            nn.Conv3d(feat_dim, 3, kernel_size=1),
        )
        # Head C: Tight-receptive-field ink head (1x1x1 + 3x3x3 + 1x1x1) to avoid hallucination
        ink_mid_dim = max(1, feat_dim // 2)
        self.head_ink = nn.Sequential(
            nn.Conv3d(feat_dim + 2, feat_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_valid_gn_groups(feat_dim), feat_dim),
            nn.GELU(),
            nn.Conv3d(feat_dim, ink_mid_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_valid_gn_groups(ink_mid_dim), ink_mid_dim),
            nn.GELU(),
            nn.Conv3d(ink_mid_dim, 1, kernel_size=1),
        )

    def forward(
        self,
        ct_volume: torch.Tensor,
        spacing_um: torch.Tensor | None = None,
    ) -> RectoInkOutput:
        if ct_volume.ndim != 5 or ct_volume.shape[1] != 1:
            raise ValueError(f"Expected ct_volume (B, 1, D, H, W), got {tuple(ct_volume.shape)}")
        if spacing_um is None:
            spacing_um = torch.full((ct_volume.shape[0],), 9.0, dtype=ct_volume.dtype, device=ct_volume.device)

        ctx_feat = self.context_stream(ct_volume)  # (B, C_dino, D/8, H/8, W/8)
        s0, s1, s2, s3 = self.local_stream(ct_volume, spacing_um)

        s3_fused = self.fuse_s3(s3, ctx_feat)
        s2_fused = self.fuse_s2(s2, ctx_feat)

        d2 = self.dec2(s3_fused, s2_fused, spacing_um)
        d1 = self.dec1(d2, s1, spacing_um)
        d0 = self.dec0(d1, s0, spacing_um)

        surface_logits = self.head_surface(d0)
        recto_verso_logits = self.head_recto_verso(d0)
        raw_normals = self.head_normals(d0)
        normal_field = F.normalize(raw_normals, dim=1, eps=1e-6)

        # Feed recto/surface cues into tight ink head and apply explicit recto-gating.
        p_surface = torch.sigmoid(surface_logits)
        p_recto = torch.sigmoid(recto_verso_logits[:, :1])
        ink_in = torch.cat([d0, p_surface.detach(), p_recto], dim=1)
        ink_logits_raw = self.head_ink(ink_in)

        # Log-space recto gating: suppresses ink outside predicted recto surface while staying smooth.
        gate_term = self.recto_gate_power * torch.log(p_recto.clamp(min=1e-4, max=1.0))
        ink_logits_gated = ink_logits_raw + gate_term
        ink_prob = torch.sigmoid(ink_logits_raw) * (p_recto ** self.recto_gate_power)

        return RectoInkOutput(
            surface_logits=surface_logits,
            recto_verso_logits=recto_verso_logits,
            normal_field=normal_field,
            ink_logits_raw=ink_logits_raw,
            ink_logits=ink_logits_gated,
            ink_prob=ink_prob,
        )
