"""Sub-slice 1-2 um depth divergence scan & shallow-receptive-field contrastive title probe."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import wasserstein_distance
import torch
from torch import nn
import torch.nn.functional as F


def scan_subslice_depth_divergence(
    slab_dhw: np.ndarray,
    candidate_mask_hw: np.ndarray,
    bare_mask_hw: np.ndarray,
    *,
    depth_step_um: float = 1.5,
) -> dict[str, object]:
    """Scan sub-slices every 1-2 um in depth to locate razor-thin faint ink strata.

    Faint title ink often resides within a 1-3 um layer; computing Wasserstein-1 distance
    between candidate anomaly pixels and bare papyrus pixels at each sub-slice reveals the
    exact depth plane with peak physical signal.
    """
    slab = np.asarray(slab_dhw, dtype=np.float32)
    cand = np.asarray(candidate_mask_hw, dtype=bool)
    bare = np.asarray(bare_mask_hw, dtype=bool)
    if slab.ndim != 3 or cand.shape != slab.shape[1:] or bare.shape != slab.shape[1:]:
        raise ValueError("Shape mismatch in scan_subslice_depth_divergence")
    if not np.any(cand) or not np.any(bare):
        raise ValueError("Both candidate_mask_hw and bare_mask_hw must be non-empty")

    d = slab.shape[0]
    divergences: list[float] = []
    for k in range(d):
        w_dist = float(wasserstein_distance(slab[k][cand], slab[k][bare]))
        divergences.append(w_dist)
    best_idx = int(np.argmax(divergences))
    center = (d - 1) / 2.0
    return {
        "depth_step_um": float(depth_step_um),
        "per_slice_wasserstein": divergences,
        "peak_slice_index": best_idx,
        "peak_offset_um": float((best_idx - center) * depth_step_um),
        "peak_wasserstein": float(divergences[best_idx]),
    }


class ShallowTitleProbe3D(nn.Module):
    """Strict <= 5x5x5 receptive-field contrastive + linear classifier preventing glyph hallucination.

    Two 3x3x3 convolutions give a maximum receptive field of 5x5x5 voxels (~12 um at 2.4 um/vox),
    strictly smaller than Greek character width so it can detect local ink micro-texture without
    inventing spurious letters.
    """

    def __init__(self, in_channels: int = 1, hidden_dim: int = 32, proj_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden_dim, affine=True),
            nn.GELU(),
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden_dim, affine=True),
            nn.GELU(),
        )
        self.proj = nn.Conv3d(hidden_dim, proj_dim, kernel_size=1)
        self.cls = nn.Conv3d(hidden_dim, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder(x)
        emb = F.normalize(self.proj(feat), dim=1, eps=1e-6)
        logits = self.cls(feat)
        return logits, emb


def _supervised_contrastive_voxel_loss(
    emb_bcdhw: torch.Tensor,
    labels_bdhw: torch.Tensor,
    *,
    max_samples: int = 256,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Supervised contrastive loss over sampled ink vs papyrus voxel embeddings."""
    c = emb_bcdhw.shape[1]
    emb_flat = emb_bcdhw.permute(0, 2, 3, 4, 1).reshape(-1, c)
    lbl_flat = labels_bdhw.reshape(-1)
    pos_idx = torch.nonzero(lbl_flat > 0.5, as_tuple=False).squeeze(1)
    neg_idx = torch.nonzero(lbl_flat <= 0.5, as_tuple=False).squeeze(1)
    if pos_idx.numel() < 2 or neg_idx.numel() < 2:
        return emb_bcdhw.sum() * 0.0
    n_pos = min(max_samples // 2, pos_idx.numel())
    n_neg = min(max_samples // 2, neg_idx.numel())
    sel_pos = pos_idx[torch.randperm(pos_idx.numel(), device=emb_flat.device)[:n_pos]]
    sel_neg = neg_idx[torch.randperm(neg_idx.numel(), device=emb_flat.device)[:n_neg]]
    sel = torch.cat([sel_pos, sel_neg], dim=0)
    z = emb_flat[sel]
    y = (lbl_flat[sel] > 0.5).long()

    sim = (z @ z.T) / float(temperature)
    eye = torch.eye(len(sel), device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    same_class = (y[:, None] == y[None, :]) & (~eye)
    log_prob = F.log_softmax(sim, dim=1)
    pos_per_row = same_class.sum(dim=1).clamp(min=1)
    loss = -(log_prob * same_class.float()).sum(dim=1) / pos_per_row.float()
    return loss.mean()


def train_shallow_contrastive_probe(
    subvolumes: Sequence[np.ndarray],
    labels: Sequence[np.ndarray],
    *,
    steps: int = 40,
    lr: float = 1e-3,
    contrastive_weight: float = 0.25,
    device: str | torch.device = "cpu",
    seed: int = 42,
) -> tuple[ShallowTitleProbe3D, list[float]]:
    """Train ShallowTitleProbe3D strictly on non-title Scroll 1 ink subvolumes."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    model = ShallowTitleProbe3D().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    x_batch = torch.stack(
        [torch.from_numpy(np.asarray(v, dtype=np.float32))[None] for v in subvolumes], dim=0
    ).to(dev)
    y_batch = torch.stack(
        [torch.from_numpy(np.asarray(lbl, dtype=np.float32)) for lbl in labels], dim=0
    ).to(dev)

    losses: list[float] = []
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits, emb = model(x_batch)
        bce = F.binary_cross_entropy_with_logits(logits[:, 0], y_batch)
        con = _supervised_contrastive_voxel_loss(emb, y_batch)
        loss = bce + float(contrastive_weight) * con
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))
    model.eval()
    return model, losses
