"""Mar/Apr 2027 Deliverable: GPU-Accelerated Vectorized Multi-Sheet lasagna / Spiral Optimizer."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from vesuvius_flywheel.io.tifxyz import TifxyzSurface


@dataclass
class MultiSheetOptimizerConfig:
    steps: int = 80
    lr: float = 0.15
    data_weight: float = 1.0
    ink_coherence_weight: float = 0.5
    stretch_weight: float = 0.5
    bend_weight: float = 0.25
    non_intersection_weight: float = 2.0
    min_sheet_gap_vox: float = 2.5
    device: str | None = None


def _sample_volume_differentiable(field_zyx: torch.Tensor, coords_zyx: torch.Tensor) -> torch.Tensor:
    """Trilinear differentiable sampling of `(D, H, W)` field at `coords_zyx (..., 3)`."""
    d, h, w = field_zyx.shape
    lead_shape = coords_zyx.shape[:-1]
    flat = coords_zyx.reshape(-1, 3)
    gz = 2.0 * flat[:, 0] / max(d - 1, 1) - 1.0
    gy = 2.0 * flat[:, 1] / max(h - 1, 1) - 1.0
    gx = 2.0 * flat[:, 2] / max(w - 1, 1) - 1.0
    grid = torch.stack([gx, gy, gz], dim=-1).view(1, 1, 1, -1, 3)
    sampled = F.grid_sample(
        field_zyx[None, None],
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled.view(*lead_shape)


def _compute_mesh_normals_zyx(pos_khw3: torch.Tensor) -> torch.Tensor:
    du = pos_khw3[:, 2:, 1:-1] - pos_khw3[:, :-2, 1:-1]
    dv = pos_khw3[:, 1:-1, 2:] - pos_khw3[:, 1:-1, :-2]
    cross = torch.cross(dv, du, dim=-1)
    return F.normalize(cross, dim=-1, eps=1e-6)


def count_sheet_intersections(positions_khw3: torch.Tensor, *, min_gap_vox: float = 0.5) -> int:
    """Count `(k, h, w)` pairs where sheet `k+1` crosses inside or below `sheet k + min_gap`."""
    if positions_khw3.shape[0] < 2:
        return 0
    normals = _compute_mesh_normals_zyx(positions_khw3[:-1])  # (K-1, H-2, W-2, 3)
    diff = positions_khw3[1:, 1:-1, 1:-1] - positions_khw3[:-1, 1:-1, 1:-1]
    # Use consistent sign convention matching initial mean orientation
    signed_sep = (diff * normals).sum(dim=-1)
    sign_ref = torch.sign(signed_sep.mean()).clamp(min=-1.0)
    if sign_ref == 0:
        sign_ref = 1.0
    ordered_sep = signed_sep * sign_ref
    return int((ordered_sep < float(min_gap_vox)).sum().item())


def optimize_multisheet_stack(
    surfaces: Sequence[TifxyzSurface],
    surface_prob_zyx: np.ndarray,
    *,
    ink_prob_zyx: np.ndarray | None = None,
    config: MultiSheetOptimizerConfig | None = None,
) -> tuple[list[TifxyzSurface], dict[str, Any]]:
    """Jointly optimize `K` stacked papyrus surfaces in vectorized PyTorch with non-intersection."""
    if not surfaces:
        raise ValueError("surfaces must be non-empty")
    cfg = config or MultiSheetOptimizerConfig()
    if cfg.device:
        dev = torch.device(cfg.device)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    shapes = {s.shape for s in surfaces}
    if len(shapes) != 1:
        raise ValueError(f"All stacked sheets must share grid shape, got {shapes}")

    init_zyx = np.stack([s.zyx for s in surfaces], axis=0)  # (K, H, W, 3)
    valid_mask = np.stack([s.valid for s in surfaces], axis=0)
    pos = torch.tensor(init_zyx, dtype=torch.float32, device=dev, requires_grad=True)
    init_pos = pos.detach().clone()
    valid_t = torch.tensor(valid_mask, dtype=torch.bool, device=dev)

    surf_field = torch.tensor(np.asarray(surface_prob_zyx, dtype=np.float32), device=dev)
    ink_field = (
        torch.tensor(np.asarray(ink_prob_zyx, dtype=np.float32), device=dev)
        if ink_prob_zyx is not None
        else None
    )

    # Target edge lengths from initial parameterization (preserve isometric spacing)
    with torch.no_grad():
        target_du = torch.linalg.norm(init_pos[:, 1:, :] - init_pos[:, :-1, :], dim=-1).clamp(min=1e-3)
        target_dv = torch.linalg.norm(init_pos[:, :, 1:] - init_pos[:, :, :-1], dim=-1).clamp(min=1e-3)
        if pos.shape[0] >= 2 and pos.shape[1] >= 3 and pos.shape[2] >= 3:
            n0 = _compute_mesh_normals_zyx(init_pos[:-1])
            d0 = init_pos[1:, 1:-1, 1:-1] - init_pos[:-1, 1:-1, 1:-1]
            sep_sign = float(torch.sign((d0 * n0).sum(dim=-1).mean()).item()) or 1.0
        else:
            sep_sign = 1.0

    crossings_before = count_sheet_intersections(init_pos, min_gap_vox=cfg.min_sheet_gap_vox)
    optimizer = torch.optim.Adam([pos], lr=cfg.lr)

    t0 = time.perf_counter()
    loss_history: list[float] = []
    for _ in range(cfg.steps):
        optimizer.zero_grad(set_to_none=True)

        # 1. Surface probability alignment (maximize surface probability sampled at mesh vertices)
        sampled_surf = _sample_volume_differentiable(surf_field, pos)
        data_loss = ((1.0 - sampled_surf) * valid_t.float()).mean()

        # 2. Optional 3D ink coherence reward along sheet
        if ink_field is not None:
            sampled_ink = _sample_volume_differentiable(ink_field, pos)
            ink_loss = ((1.0 - sampled_ink) * valid_t.float()).mean()
        else:
            ink_loss = pos.new_zeros(())

        # 3. Isometric stretch preservation
        du_len = torch.linalg.norm(pos[:, 1:, :] - pos[:, :-1, :], dim=-1)
        dv_len = torch.linalg.norm(pos[:, :, 1:] - pos[:, :, :-1], dim=-1)
        stretch_loss = F.mse_loss(du_len, target_du) + F.mse_loss(dv_len, target_dv)

        # 4. Bending curvature smoothness (2nd differences along u and v)
        bend_u = pos[:, 2:, :] - 2.0 * pos[:, 1:-1, :] + pos[:, :-2, :] if pos.shape[1] >= 3 else pos.new_zeros(())
        bend_v = pos[:, :, 2:] - 2.0 * pos[:, :, 1:-1] + pos[:, :, :-2] if pos.shape[2] >= 3 else pos.new_zeros(())
        bend_loss = (bend_u.pow(2).mean() if pos.shape[1] >= 3 else 0.0) + (
            bend_v.pow(2).mean() if pos.shape[2] >= 3 else 0.0
        )

        # 5. Non-intersection barrier between adjacent layers k and k+1
        if pos.shape[0] >= 2 and pos.shape[1] >= 3 and pos.shape[2] >= 3:
            normals = _compute_mesh_normals_zyx(pos[:-1])
            diff = pos[1:, 1:-1, 1:-1] - pos[:-1, 1:-1, 1:-1]
            ordered_sep = sep_sign * (diff * normals).sum(dim=-1)
            gap_violation = F.relu(float(cfg.min_sheet_gap_vox) - ordered_sep)
            barrier_loss = gap_violation.pow(2).mean()
        else:
            barrier_loss = pos.new_zeros(())

        total = (
            cfg.data_weight * data_loss
            + cfg.ink_coherence_weight * ink_loss
            + cfg.stretch_weight * stretch_loss
            + cfg.bend_weight * bend_loss
            + cfg.non_intersection_weight * barrier_loss
        )
        total.backward()
        optimizer.step()
        with torch.no_grad():
            pos.data[~valid_t] = init_pos[~valid_t]
        loss_history.append(float(total.detach().item()))

    elapsed = max(time.perf_counter() - t0, 1e-6)
    crossings_after = count_sheet_intersections(pos.detach(), min_gap_vox=cfg.min_sheet_gap_vox)

    out_zyx = pos.detach().cpu().numpy()
    optimized_surfaces = [
        TifxyzSurface(
            xyz=out_zyx[k][..., ::-1].copy(),
            scale=surfaces[k].scale,
            uuid=surfaces[k].uuid,
            source=surfaces[k].source,
            extra_meta={**surfaces[k].extra_meta, "optimized_multisheet": True},
        )
        for k in range(len(surfaces))
    ]
    metrics = {
        "device": str(dev),
        "steps": cfg.steps,
        "num_sheets": len(surfaces),
        "vertices_total": int(np.prod(init_zyx.shape[:3])),
        "initial_loss": loss_history[0] if loss_history else 0.0,
        "final_loss": loss_history[-1] if loss_history else 0.0,
        "crossings_before": crossings_before,
        "crossings_after": crossings_after,
        "elapsed_seconds": elapsed,
        "steps_per_sec": float(cfg.steps) / elapsed,
    }
    return optimized_surfaces, metrics
