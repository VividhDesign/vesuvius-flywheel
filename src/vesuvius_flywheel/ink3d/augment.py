"""Domain-invariant normalization and CT-physics training augmentations."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def local_3d_quantile_normalize(
    volume: np.ndarray | torch.Tensor,
    *,
    q_low: float = 0.5,
    q_high: float = 99.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Normalize a local 3D subvolume solely from its own quantiles (zero global Z-leakage)."""
    t = torch.as_tensor(volume, dtype=torch.float32)
    flat = t.reshape(-1)
    if flat.numel() == 0:
        return t
    # Subsample deterministically if huge (>4M voxels) for instant quantile estimation
    if flat.numel() > 2_000_000:
        stride = max(1, flat.numel() // 1_000_000)
        sample = flat[::stride]
    else:
        sample = flat
    lo = torch.quantile(sample, q_low / 100.0)
    hi = torch.quantile(sample, q_high / 100.0)
    span = (hi - lo).clamp(min=eps)
    norm = ((t - lo) / span).clamp(0.0, 1.0)
    mean = norm.mean()
    std = norm.std().clamp(min=1e-3)
    return (norm - mean) / std


def random_gamma_curve(x: torch.Tensor, rng: np.random.Generator, *, gamma_range: tuple[float, float] = (0.7, 1.45)) -> torch.Tensor:
    lo = float(x.min().item())
    hi = float(x.max().item())
    span = max(hi - lo, 1e-5)
    u = ((x - lo) / span).clamp(0.0, 1.0)
    gamma = float(rng.uniform(*gamma_range))
    return (u ** gamma) * span + lo


def random_cdf_histogram_shift(
    x: torch.Tensor,
    rng: np.random.Generator,
    *,
    knots: int = 8,
    strength: float = 0.25,
) -> torch.Tensor:
    """Monotonic piecewise-linear CDF intensity warp simulating cross-scanner contrast differences."""
    lo = float(x.min().item())
    hi = float(x.max().item())
    span = max(hi - lo, 1e-5)
    u = ((x - lo) / span).clamp(0.0, 1.0)
    deltas = rng.uniform(1.0 - strength, 1.0 + strength, size=knots).astype(np.float32)
    knots_y = np.concatenate([[0.0], np.cumsum(deltas)])
    knots_y = knots_y / max(knots_y[-1], 1e-6)
    knots_x = np.linspace(0.0, 1.0, knots + 1, dtype=np.float32)
    warped = np.interp(u.cpu().numpy().ravel(), knots_x, knots_y).reshape(u.shape).astype(np.float32)
    return torch.from_numpy(warped).to(device=x.device, dtype=x.dtype) * span + lo


def additive_ct_ring_streak_noise(
    x: torch.Tensor,
    rng: np.random.Generator,
    *,
    ring_prob: float = 0.5,
    streak_prob: float = 0.5,
    sigma_range: tuple[float, float] = (0.02, 0.12),
) -> torch.Tensor:
    """Inject synthetic synchrotron CT ring & linear streak reconstruction artifacts."""
    out = x.clone()
    d, h, w = x.shape[-3:]
    std = float(x.std().clamp(min=1e-4).item())
    if rng.random() < ring_prob:
        cy = float(rng.uniform(0.1 * h, 0.9 * h))
        cx = float(rng.uniform(0.1 * w, 0.9 * w))
        yy = torch.arange(h, device=x.device, dtype=torch.float32)[:, None] - cy
        xx = torch.arange(w, device=x.device, dtype=torch.float32)[None, :] - cx
        r = torch.sqrt(yy * yy + xx * xx)
        freq = float(rng.uniform(0.15, 0.6))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        amp = float(rng.uniform(*sigma_range)) * std
        ring = amp * torch.sin(r * freq + phase)
        out = out + ring[None, None, :, :]
    if rng.random() < streak_prob:
        theta = float(rng.uniform(0.0, np.pi))
        yy = torch.arange(h, device=x.device, dtype=torch.float32)[:, None]
        xx = torch.arange(w, device=x.device, dtype=torch.float32)[None, :]
        proj = yy * np.sin(theta) + xx * np.cos(theta)
        amp = float(rng.uniform(*sigma_range)) * std
        streak = amp * torch.sin(proj * float(rng.uniform(0.3, 1.2)))
        out = out + streak[None, None, :, :]
    gauss_std = float(rng.uniform(0.0, sigma_range[1] * 0.5)) * std
    if gauss_std > 0.0:
        noise = torch.from_numpy(rng.normal(0.0, gauss_std, size=tuple(out.shape)).astype(np.float32)).to(x.device)
        out = out + noise
    return out


def elastic_3d_warp(
    image: torch.Tensor,
    targets: dict[str, torch.Tensor],
    rng: np.random.Generator,
    *,
    max_displacement_vox: float = 2.0,
    grid_points: int = 4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Smooth 3D elastic deformation applied coherently to image and all target masks."""
    d, h, w = image.shape[-3:]
    coarse = torch.from_numpy(
        rng.uniform(-max_displacement_vox, max_displacement_vox, size=(1, 3, grid_points, grid_points, grid_points)).astype(np.float32)
    ).to(image.device)
    disp = F.interpolate(coarse, size=(d, h, w), mode="trilinear", align_corners=True)
    zz, yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, d, device=image.device),
        torch.linspace(-1.0, 1.0, h, device=image.device),
        torch.linspace(-1.0, 1.0, w, device=image.device),
        indexing="ij",
    )
    # Convert voxel displacement to normalized grid [-1, 1] coords (grid_sample uses x, y, z order)
    dx_norm = disp[0, 2] * (2.0 / max(w - 1, 1))
    dy_norm = disp[0, 1] * (2.0 / max(h - 1, 1))
    dz_norm = disp[0, 0] * (2.0 / max(d - 1, 1))
    grid = torch.stack([xx + dx_norm, yy + dy_norm, zz + dz_norm], dim=-1).unsqueeze(0)

    img_in = image.unsqueeze(0) if image.ndim == 4 else image
    warped_img = F.grid_sample(img_in, grid, mode="bilinear", padding_mode="border", align_corners=True)
    if image.ndim == 4:
        warped_img = warped_img.squeeze(0)

    warped_targets: dict[str, torch.Tensor] = {}
    for k, v in targets.items():
        v_in = v.unsqueeze(0).float() if v.ndim == 4 else v.float()
        is_vec = ("normal" in k) and ("mask" not in k) and (v.shape[-4] == 3)
        mode = "bilinear" if is_vec else "nearest"
        pad_mode = "border" if is_vec else "zeros"
        wv = F.grid_sample(v_in, grid, mode=mode, padding_mode=pad_mode, align_corners=True)
        if v.ndim == 4:
            wv = wv.squeeze(0)
        if is_vec:
            wv = F.normalize(wv, dim=0, eps=1e-6)
        warped_targets[k] = wv.to(v.dtype)
    return warped_img, warped_targets


def random_dihedral_3d(
    image: torch.Tensor,
    targets: dict[str, torch.Tensor],
    rng: np.random.Generator,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Apply random 3D 90-degree XY rotations and axis flips, keeping normals consistent."""
    k = int(rng.integers(0, 4))
    flip_axes = [ax for ax in (-3, -2, -1) if rng.random() < 0.5]

    def _xform(t: torch.Tensor, *, is_normal: bool = False) -> torch.Tensor:
        out = torch.rot90(t, k=k, dims=(-2, -1)) if k else t
        if is_normal and k:
            # Rotate (nz, ny, nx) components for k * 90 deg CCW in (Y, X)
            for _ in range(k):
                nz, ny, nx = out[0], out[1], out[2]
                out = torch.stack([nz, -nx, ny], dim=0)
        if flip_axes:
            out = torch.flip(out, dims=flip_axes)
            if is_normal:
                signs = [1.0, 1.0, 1.0]
                for ax in flip_axes:
                    signs[ax + 3] *= -1.0
                sign_t = torch.tensor(signs, dtype=out.dtype, device=out.device)[:, None, None, None]
                out = out * sign_t
        return out.contiguous()

    out_img = _xform(image, is_normal=False)
    out_targets = {
        key: _xform(val, is_normal=(("normal" in key) and ("mask" not in key) and (val.shape[0] == 3)))
        for key, val in targets.items()
    }
    return out_img, out_targets


class TrainingAugmentPipeline3d:
    """Complete domain-invariant CT augmentation pipeline."""

    def __init__(self, seed: int = 42, *, elastic_prob: float = 0.5) -> None:
        self.rng = np.random.default_rng(seed)
        self.elastic_prob = float(elastic_prob)

    def __call__(
        self,
        raw_ct: torch.Tensor,
        targets: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = local_3d_quantile_normalize(raw_ct)
        if self.rng.random() < 0.7:
            x = random_gamma_curve(x, self.rng)
        if self.rng.random() < 0.5:
            x = random_cdf_histogram_shift(x, self.rng)
        x = additive_ct_ring_streak_noise(x, self.rng)
        if self.rng.random() < self.elastic_prob:
            x, targets = elastic_3d_warp(x, targets, self.rng)
        x, targets = random_dihedral_3d(x, targets, self.rng)
        return x, targets
