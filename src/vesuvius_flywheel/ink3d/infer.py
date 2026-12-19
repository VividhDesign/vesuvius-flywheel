"""Tiled 3D Hann-window blended inference with 8x dihedral TTA and OME-Zarr/tifxyz export."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from vesuvius_flywheel.ink3d.augment import local_3d_quantile_normalize
from vesuvius_flywheel.ink3d.model import RectoConstrainedHybrid3DNet
from vesuvius_flywheel.io.ome_zarr import write_ome_zarr_pyramid
from vesuvius_flywheel.io.tifxyz import TifxyzSurface


def hann_window_3d(shape_zyx: tuple[int, int, int], *, device: torch.device | str = "cpu", min_weight: float = 1e-3) -> torch.Tensor:
    """Separable 3D Hann blending window `(1, 1, D, H, W)` eliminating tile seam artifacts."""
    d, h, w = (int(v) for v in shape_zyx)
    wz = torch.hann_window(d, periodic=False, dtype=torch.float32, device=device).clamp(min=min_weight)
    wy = torch.hann_window(h, periodic=False, dtype=torch.float32, device=device).clamp(min=min_weight)
    wx = torch.hann_window(w, periodic=False, dtype=torch.float32, device=device).clamp(min=min_weight)
    win = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
    return win[None, None]


def _tile_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    last = length - tile
    if starts[-1] != last:
        starts.append(last)
    return starts


def predict_tile_8x_tta(
    model: RectoConstrainedHybrid3DNet,
    tile_norm: torch.Tensor,
    spacing_um: torch.Tensor,
    *,
    enable_tta: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run forward pass (and optional 8x flip/rot90 TTA) returning `(ink_prob, recto_prob)`."""
    if not enable_tta:
        out = model(tile_norm, spacing_um)
        return out.ink_prob, torch.sigmoid(out.recto_verso_logits[:, :1])

    ink_acc = torch.zeros_like(tile_norm)
    recto_acc = torch.zeros_like(tile_norm)
    count = 0
    for flip_z in (False, True):
        for k in range(4):
            x_aug = torch.flip(tile_norm, dims=(-3,)) if flip_z else tile_norm
            if k:
                x_aug = torch.rot90(x_aug, k=k, dims=(-2, -1))
            out = model(x_aug, spacing_um)
            p_ink = out.ink_prob
            p_recto = torch.sigmoid(out.recto_verso_logits[:, :1])
            if k:
                p_ink = torch.rot90(p_ink, k=-k, dims=(-2, -1))
                p_recto = torch.rot90(p_recto, k=-k, dims=(-2, -1))
            if flip_z:
                p_ink = torch.flip(p_ink, dims=(-3,))
                p_recto = torch.flip(p_recto, dims=(-3,))
            ink_acc = ink_acc + p_ink
            recto_acc = recto_acc + p_recto
            count += 1
    return ink_acc / float(count), recto_acc / float(count)


@torch.no_grad()
def infer_subvolume_tiled(
    model: RectoConstrainedHybrid3DNet,
    raw_volume_zyx: np.ndarray,
    *,
    spacing_um: float = 9.0,
    tile_size: tuple[int, int, int] = (256, 256, 256),
    stride: tuple[int, int, int] | None = None,
    enable_tta: bool = True,
    batch_size: int = 1,
    device: torch.device | str | None = None,
    use_autocast: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Tile a raw 3D CT array with 50% stride, 3D Hann blending, and optional 8x TTA."""
    model.eval()
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model = model.to(dev)
    bs = max(1, int(batch_size))

    vol = np.asarray(raw_volume_zyx, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D ZYX volume, got shape {vol.shape}")
    vd, vh, vw = vol.shape
    td, th, tw = (min(int(t), int(s)) for t, s in zip(tile_size, (vd, vh, vw)))
    # Ensure divisible by 8 (DINOVOL patch size)
    td = max(8, (td // 8) * 8)
    th = max(8, (th // 8) * 8)
    tw = max(8, (tw // 8) * 8)
    pad_d = max(0, td - vd)
    pad_h = max(0, th - vh)
    pad_w = max(0, tw - vw)
    if pad_d or pad_h or pad_w:
        vol_padded = np.pad(vol, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="edge")
    else:
        vol_padded = vol

    pd, ph, pw = vol_padded.shape
    if stride is None:
        sd, sh, sw = max(8, td // 2), max(8, th // 2), max(8, tw // 2)
    else:
        sd, sh, sw = (int(v) for v in stride)

    z_starts = _tile_starts(pd, td, sd)
    y_starts = _tile_starts(ph, th, sh)
    x_starts = _tile_starts(pw, tw, sw)

    ink_sum = np.zeros((pd, ph, pw), dtype=np.float32)
    recto_sum = np.zeros((pd, ph, pw), dtype=np.float32)
    weight_sum = np.zeros((pd, ph, pw), dtype=np.float32)
    win_np = hann_window_3d((td, th, tw), device="cpu")[0, 0].numpy()

    coords = [(z0, y0, x0) for z0 in z_starts for y0 in y_starts for x0 in x_starts]
    amp_enabled = bool(use_autocast and dev.type == "cuda")

    for i in range(0, len(coords), bs):
        chunk = coords[i : i + bs]
        crop_t = torch.stack(
            [local_3d_quantile_normalize(vol_padded[z0 : z0 + td, y0 : y0 + th, x0 : x0 + tw])[None] for z0, y0, x0 in chunk],
            dim=0,
        ).to(dev)
        spacing_t = torch.full((len(chunk),), float(spacing_um), dtype=torch.float32, device=dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            p_ink, p_recto = predict_tile_8x_tta(model, crop_t, spacing_t, enable_tta=enable_tta)
        ink_batch = p_ink[:, 0].float().cpu().numpy()
        recto_batch = p_recto[:, 0].float().cpu().numpy()
        for (z0, y0, x0), ink_tile, recto_tile in zip(chunk, ink_batch, recto_batch):
            ink_sum[z0 : z0 + td, y0 : y0 + th, x0 : x0 + tw] += ink_tile * win_np
            recto_sum[z0 : z0 + td, y0 : y0 + th, x0 : x0 + tw] += recto_tile * win_np
            weight_sum[z0 : z0 + td, y0 : y0 + th, x0 : x0 + tw] += win_np

    denom = np.maximum(weight_sum, 1e-6)
    ink_prob = (ink_sum / denom)[:vd, :vh, :vw]
    recto_prob = (recto_sum / denom)[:vd, :vh, :vw]
    return ink_prob, recto_prob


def infer_and_export(
    model: RectoConstrainedHybrid3DNet,
    raw_volume_zyx: np.ndarray,
    out_zarr_path: str | Path,
    *,
    spacing_um: float = 9.0,
    tile_size: tuple[int, int, int] = (256, 256, 256),
    enable_tta: bool = True,
    surface: TifxyzSurface | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Run 3D tiled inference and save uint8 OME-Zarr (and optional 2D surface max-projection)."""
    ink_prob, recto_prob = infer_subvolume_tiled(
        model,
        raw_volume_zyx,
        spacing_um=spacing_um,
        tile_size=tile_size,
        enable_tta=enable_tta,
        device=device,
    )
    ink_u8 = np.clip(np.rint(ink_prob * 255.0), 0, 255).astype(np.uint8)
    zarr_out = write_ome_zarr_pyramid(
        out_zarr_path,
        ink_u8,
        voxel_size_um=spacing_um,
        extra_attrs={"model": "RectoConstrainedHybrid3DNet", "tta_8x": enable_tta},
    )
    result: dict[str, Any] = {
        "ink_zarr": str(zarr_out),
        "ink_prob_max": float(ink_prob.max()),
        "recto_prob_max": float(recto_prob.max()),
    }
    if surface is not None:
        slab, valid_slab = surface.sample_volume_slab(ink_prob, offsets=(-2.0, -1.0, 0.0, 1.0, 2.0))
        proj = np.where(valid_slab.any(axis=0), slab.max(axis=0), 0.0)
        result["surface_ink_map"] = proj
    return result
