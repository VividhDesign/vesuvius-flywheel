"""3D ink connected-component hotspot detection & Greek-line spatial periodicity scorer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label as cc_label


@dataclass(frozen=True)
class HotspotPatch:
    rank: int
    component_id: int
    centroid_zyx: tuple[float, float, float]
    bbox_zyx: tuple[int, int, int, int, int, int]
    voxel_count: int
    stroke_density: float
    spatial_periodicity: float
    score: float
    principal_axes_zyx: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


def _measure_line_periodicity(proj_2d: np.ndarray, voxel_size_um: float) -> float:
    """Measure horizontal ancient-Greek line-spacing periodicity in a 2D patch projection."""
    if min(proj_2d.shape) < 8:
        return 0.1
    # Test both axes in case principal plane axes are swapped, take max periodic line signal
    best_ratio = 0.0
    for axis in (0, 1):
        row_profile = proj_2d.mean(axis=axis)
        centered = row_profile - row_profile.mean()
        if np.std(centered) < 1e-6:
            continue
        spec = np.abs(np.fft.rfft(centered)) ** 2
        if len(spec) <= 2:
            continue
        freqs = np.fft.rfftfreq(len(centered), d=float(voxel_size_um) / 1000.0)  # cycles per mm
        # Typical Herculaneum Greek line spacing: 2.0 mm to 8.0 mm -> 0.125 to 0.5 cycles/mm
        band = (freqs >= 0.08) & (freqs <= 0.65)
        sub = spec[band] if np.any(band) else spec[1:]
        ratio = float(sub.max() / max(float(spec[1:].mean()), 1e-8))
        best_ratio = max(best_ratio, ratio)
    return float(np.clip(best_ratio / 8.0, 0.05, 1.0))


def detect_ink_hotspots(
    ink_3d_prob: np.ndarray,
    *,
    voxel_size_um: float = 9.0,
    prob_threshold: float = 0.5,
    min_voxels: int = 40,
    patch_side_mm: float = 20.0,  # 20mm x 20mm = 4 cm^2 target patch
    top_k: int = 5,
) -> list[HotspotPatch]:
    """Screen a 3D ink volume for 4 cm^2 hotspots ranked by `stroke_density * spatial_periodicity`."""
    vol = np.asarray(ink_3d_prob, dtype=np.float32)
    mask = vol >= float(prob_threshold)
    labeled, n_comp = cc_label(mask, structure=np.ones((3, 3, 3), dtype=int))
    if n_comp == 0:
        return []

    patch_vox = max(16, int(round((patch_side_mm * 1000.0) / float(voxel_size_um))))
    half_vox = patch_vox // 2
    d, h, w = vol.shape

    candidates: list[HotspotPatch] = []
    for cid in range(1, int(n_comp) + 1):
        coords = np.argwhere(labeled == cid)
        if len(coords) < int(min_voxels):
            continue
        centroid = coords.mean(axis=0)
        cz, cy, cx = (int(round(v)) for v in centroid)
        z0, z1 = max(0, cz - half_vox), min(d, cz + half_vox)
        y0, y1 = max(0, cy - half_vox), min(h, cy + half_vox)
        x0, x1 = max(0, cx - half_vox), min(w, cx + half_vox)

        sub = vol[z0:z1, y0:y1, x0:x1]
        # Project along local sheet normal (smallest variance PCA axis)
        cov = np.cov(coords.astype(np.float64), rowvar=False) if len(coords) >= 4 else np.eye(3)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # eigvecs[:, 0] is smallest-variance (normal), columns 1,2 span tangent sheet plane
        axes_order = eigvecs[:, [2, 1, 0]].T  # (3, 3)

        # Pick axis closest to smallest-variance normal for quick 2D max-projection periodicity score
        proj_axis = int(np.argmax(np.abs(eigvecs[:, 0])))
        proj_2d = sub.max(axis=proj_axis)
        stroke_density = float((proj_2d >= float(prob_threshold)).mean())
        periodicity = _measure_line_periodicity(proj_2d, voxel_size_um=voxel_size_um)
        score = float(stroke_density * periodicity * np.log1p(len(coords)))

        candidates.append(
            HotspotPatch(
                rank=0,
                component_id=cid,
                centroid_zyx=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
                bbox_zyx=(z0, y0, x0, z1, y1, x1),
                voxel_count=int(len(coords)),
                stroke_density=stroke_density,
                spatial_periodicity=periodicity,
                score=score,
                principal_axes_zyx=(
                    tuple(float(v) for v in axes_order[0]),
                    tuple(float(v) for v in axes_order[1]),
                    tuple(float(v) for v in axes_order[2]),
                ),
            )
        )

    candidates.sort(key=lambda p: p.score, reverse=True)
    return [
        HotspotPatch(
            rank=idx + 1,
            component_id=p.component_id,
            centroid_zyx=p.centroid_zyx,
            bbox_zyx=p.bbox_zyx,
            voxel_count=p.voxel_count,
            stroke_density=p.stroke_density,
            spatial_periodicity=p.spatial_periodicity,
            score=p.score,
            principal_axes_zyx=p.principal_axes_zyx,
        )
        for idx, p in enumerate(candidates[:top_k])
    ]
