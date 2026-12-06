"""Unsupervised DINOVOL feature anomaly detection & multi-scale micro-topography probing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA


@dataclass
class DinovolAnomalyResult:
    pca_rgb: np.ndarray            # (..., 3) float32 in [0, 1]
    cluster_labels: np.ndarray     # (...) int32 k-means clusters
    mahalanobis_map: np.ndarray    # (...) float32 anomaly distance vs bare papyrus
    explained_variance_ratio: np.ndarray


@dataclass
class MicroTopographyResult:
    mean_curvature_maps: dict[float, np.ndarray]
    gaussian_curvature_maps: dict[float, np.ndarray]
    roughness_maps: dict[float, np.ndarray]
    combined_anomaly_score: np.ndarray  # (H, W) float32 z-scored topography anomaly


def run_dinovol_unsupervised_anomaly(
    embeddings_cdhw: np.ndarray,
    bare_papyrus_mask: np.ndarray | None = None,
    *,
    n_pca_components: int = 8,
    n_clusters: int = 4,
    seed: int = 42,
) -> DinovolAnomalyResult:
    """Detect material/ink anomalies from dense DINOVOL patch embeddings on a sheet.

    Supports either 3D spatial grid `(C, D, H, W)` or 2D flattened surface grid `(C, H, W)`.
    """
    emb = np.asarray(embeddings_cdhw, dtype=np.float32)
    if emb.ndim not in (3, 4):
        raise ValueError(f"Expected embeddings shape (C, H, W) or (C, D, H, W), got {emb.shape}")
    c = emb.shape[0]
    spatial_shape = emb.shape[1:]
    flat = np.moveaxis(emb, 0, -1).reshape(-1, c)  # (N, C)
    n_pts = flat.shape[0]

    n_comp = min(int(n_pca_components), c, n_pts)
    pca = PCA(n_components=max(1, n_comp), random_state=seed)
    reduced = pca.fit_transform(flat)  # (N, n_comp)

    # Top-3 PCA false-color visualization normalized [0, 1]
    rgb_cols = min(3, reduced.shape[1])
    rgb_flat = np.zeros((n_pts, 3), dtype=np.float32)
    for ch in range(rgb_cols):
        col = reduced[:, ch]
        lo, hi = np.percentile(col, [2.0, 98.0])
        rgb_flat[:, ch] = np.clip((col - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    pca_rgb = rgb_flat.reshape(*spatial_shape, 3)

    # K-means clustering in PCA space to isolate distinct surface/ink material clusters
    k = min(int(n_clusters), n_pts)
    km = KMeans(n_clusters=max(1, k), n_init=5, random_state=seed)
    clusters = km.fit_predict(reduced).reshape(*spatial_shape).astype(np.int32)

    # Mahalanobis distance calibrated against bare papyrus regions of the exact same sheet
    if bare_papyrus_mask is not None:
        bare_m = np.asarray(bare_papyrus_mask, dtype=bool).reshape(-1)
        if bare_m.shape[0] != n_pts:
            raise ValueError(f"bare_papyrus_mask shape {bare_papyrus_mask.shape} != {spatial_shape}")
        ref = reduced[bare_m] if np.any(bare_m) else reduced
    else:
        ref = reduced

    if len(ref) >= 4:
        cov = LedoitWolf().fit(ref)
        diff = reduced - cov.location_[None, :]
        # Squared Mahalanobis -> square root for interpretable distance
        maha_sq = np.einsum("ni,ij,nj->n", diff, cov.precision_, diff)
        maha = np.sqrt(np.maximum(maha_sq, 0.0)).astype(np.float32)
    else:
        maha = np.linalg.norm(reduced - ref.mean(axis=0, keepdims=True), axis=1).astype(np.float32)

    return DinovolAnomalyResult(
        pca_rgb=pca_rgb,
        cluster_labels=clusters,
        mahalanobis_map=maha.reshape(*spatial_shape),
        explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32),
    )


def compute_micro_topography_maps(
    heightmap_hw: np.ndarray,
    *,
    sigmas: Sequence[float] = (1.0, 2.0, 4.0),
    bare_papyrus_mask: np.ndarray | None = None,
) -> MicroTopographyResult:
    """Compute multi-scale surface curvature (H, K) & high-frequency roughness maps.

    Implements Hypothesis B (Angelotti et al., Scientific Reports 2026): dried ink alters
    microscopic papyrus surface relief & roughness even when absorption contrast vanishes.
    """
    z = np.asarray(heightmap_hw, dtype=np.float32)
    if z.ndim != 2:
        raise ValueError(f"Expected 2D heightmap (H, W), got {z.shape}")

    h_maps: dict[float, np.ndarray] = {}
    k_maps: dict[float, np.ndarray] = {}
    r_maps: dict[float, np.ndarray] = {}
    accum_score = np.zeros_like(z, dtype=np.float32)

    for sigma in sigmas:
        s = float(sigma)
        zs = gaussian_filter(z, sigma=s, mode="nearest")
        fy, fx = np.gradient(zs)
        fyy, fyx = np.gradient(fy)
        fxy, fxx = np.gradient(fx)
        denom = np.power(1.0 + fx * fx + fy * fy, 1.5).clip(min=1e-6)
        mean_curv = ((1.0 + fy * fy) * fxx - 2.0 * fx * fy * fxy + (1.0 + fx * fx) * fyy) / (2.0 * denom)
        gauss_curv = (fxx * fyy - fxy * fxy) / np.power(1.0 + fx * fx + fy * fy, 2.0).clip(min=1e-6)

        residual = z - zs
        roughness = np.sqrt(np.maximum(gaussian_filter(residual * residual, sigma=max(1.0, s), mode="nearest"), 0.0))

        h_maps[s] = mean_curv.astype(np.float32)
        k_maps[s] = gauss_curv.astype(np.float32)
        r_maps[s] = roughness.astype(np.float32)

        # Normalize against bare papyrus statistics if provided
        feat = np.abs(mean_curv) + roughness
        ref_vals = feat[bare_papyrus_mask] if (bare_papyrus_mask is not None and np.any(bare_papyrus_mask)) else feat
        mu = float(np.median(ref_vals))
        mad = float(np.median(np.abs(ref_vals - mu))) * 1.4826 + 1e-6
        accum_score += np.maximum((feat - mu) / mad, 0.0).astype(np.float32)

    accum_score /= float(max(1, len(sigmas)))
    return MicroTopographyResult(
        mean_curvature_maps=h_maps,
        gaussian_curvature_maps=k_maps,
        roughness_maps=r_maps,
        combined_anomaly_score=accum_score,
    )
