"""High-resolution 3D local stream with FiLM spacing conditioning & cross-scale DINOVOL gating."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class SpacingFiLM3d(nn.Module):
    """Voxel-spacing FiLM conditioning extending `stos` (`log2(spacing_um)` -> scale & shift)."""

    def __init__(self, channels: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.channels = int(channels)
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * self.channels),
        )
        nn.init.normal_(self.mlp[0].weight, std=0.1)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x: torch.Tensor, spacing_um: torch.Tensor) -> torch.Tensor:
        s = spacing_um.reshape(-1, 1).to(dtype=x.dtype, device=x.device).clamp(min=0.25)
        gamma, beta = self.mlp(torch.log2(s)).chunk(2, dim=1)
        return (1.0 + gamma[:, :, None, None, None]) * x + beta[:, :, None, None, None]


class ConvNeXtBlock3d(nn.Module):
    """Native-resolution 3D ConvNeXt block with GroupNorm + FiLM spacing modulation."""

    def __init__(self, channels: int, *, kernel_size: int = 3, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.dwconv = nn.Conv3d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=pad,
            groups=channels,
            bias=True,
        )
        num_groups = min(8, channels)
        while channels % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        self.norm = nn.GroupNorm(num_groups, channels)
        hidden = max(channels, int(channels * mlp_ratio))
        self.pw1 = nn.Conv3d(channels, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv3d(hidden, channels, kernel_size=1)
        self.film = SpacingFiLM3d(channels)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor, spacing_um: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dwconv(x))
        h = self.film(h, spacing_um)
        h = self.pw2(self.act(self.pw1(h)))
        return x + self.gamma * h


class LocalStage3d(nn.Module):
    """Downsampling + stacked ConvNeXt3D blocks at one resolution scale."""

    def __init__(self, in_ch: int, out_ch: int, *, stride: int = 1, num_blocks: int = 2) -> None:
        super().__init__()
        if stride > 1:
            self.down = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=stride, stride=stride, bias=False),
                nn.GroupNorm(min(8, out_ch), out_ch),
            )
        elif in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.GroupNorm(min(8, out_ch), out_ch),
            )
        else:
            self.down = nn.Identity()
        self.blocks = nn.ModuleList([ConvNeXtBlock3d(out_ch) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor, spacing_um: torch.Tensor) -> torch.Tensor:
        x = self.down(x)
        for blk in self.blocks:
            x = blk(x, spacing_um)
        return x


class HighResLocalEncoder3d(nn.Module):
    """Multi-scale native-resolution 3D encoder preserving sub-sheet ink crackle.

    Outputs 4 feature scales at `[1×, 1/2×, 1/4×, 1/8×]` spatial resolution.
    """

    def __init__(
        self,
        in_channels: int = 1,
        widths: tuple[int, int, int, int] = (24, 48, 96, 160),
        blocks_per_stage: tuple[int, int, int, int] = (2, 2, 2, 2),
    ) -> None:
        super().__init__()
        self.widths = tuple(int(w) for w in widths)
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, self.widths[0], kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, self.widths[0]), self.widths[0]),
            nn.GELU(),
        )
        self.stage0 = LocalStage3d(self.widths[0], self.widths[0], stride=1, num_blocks=blocks_per_stage[0])
        self.stage1 = LocalStage3d(self.widths[0], self.widths[1], stride=2, num_blocks=blocks_per_stage[1])
        self.stage2 = LocalStage3d(self.widths[1], self.widths[2], stride=2, num_blocks=blocks_per_stage[2])
        self.stage3 = LocalStage3d(self.widths[2], self.widths[3], stride=2, num_blocks=blocks_per_stage[3])

    def forward(self, x: torch.Tensor, spacing_um: torch.Tensor) -> list[torch.Tensor]:
        s0 = self.stage0(self.stem(x), spacing_um)
        s1 = self.stage1(s0, spacing_um)
        s2 = self.stage2(s1, spacing_um)
        s3 = self.stage3(s2, spacing_um)
        return [s0, s1, s2, s3]


class CrossScaleGatedFusion(nn.Module):
    """Cross-scale gated fusion combining global DINOVOL context with high-res local features."""

    def __init__(self, local_channels: int, context_channels: int) -> None:
        super().__init__()
        self.ctx_proj = nn.Sequential(
            nn.Conv3d(context_channels, local_channels, kernel_size=1, bias=False),
            nn.GroupNorm(min(8, local_channels), local_channels),
        )
        self.gate = nn.Sequential(
            nn.Conv3d(local_channels * 2, local_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv3d(local_channels, local_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, local_channels), local_channels),
            nn.GELU(),
        )

    def forward(self, local_feat: torch.Tensor, context_feat: torch.Tensor) -> torch.Tensor:
        if context_feat.shape[2:] != local_feat.shape[2:]:
            ctx_up = F.interpolate(
                context_feat,
                size=local_feat.shape[2:],
                mode="trilinear",
                align_corners=False,
            )
        else:
            ctx_up = context_feat
        ctx_proj = self.ctx_proj(ctx_up)
        alpha = self.gate(torch.cat([local_feat, ctx_proj], dim=1))
        fused = local_feat + alpha * ctx_proj
        return self.refine(fused)
