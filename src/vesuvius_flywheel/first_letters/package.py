"""Bulletproof First Letters submission packager (tifxyz + 1cm scale bar + baselines + k-fold + embargo)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from vesuvius_flywheel.compliance.holdout import EmbargoGuard, SpatialHoldoutGuard, SpatialRegion3D
from vesuvius_flywheel.io.tifxyz import TifxyzSurface, write_tifxyz


def render_submission_composite(
    ct_fiber_hw: np.ndarray,
    ink_prob_hw: np.ndarray,
    *,
    voxel_size_um: float,
    out_png_path: str | Path,
    row_baselines_y: Sequence[int] | None = None,
    letter_boxes_yx: Sequence[tuple[int, int, int, int]] | None = None,
) -> dict[str, Any]:
    """Generate programmatic composite render with 1 cm scale bar and non-obscuring row baselines."""
    ct = np.asarray(ct_fiber_hw, dtype=np.float32)
    ink = np.asarray(ink_prob_hw, dtype=np.float32)
    if ct.shape != ink.shape:
        raise ValueError(f"CT shape {ct.shape} != ink shape {ink.shape}")
    h, w = ct.shape

    lo, hi = np.percentile(ct, [1.0, 99.0])
    ct_u8 = np.clip((ct - lo) / max(float(hi - lo), 1e-5) * 255.0, 0, 255).astype(np.uint8)
    rgb = np.stack([ct_u8, ct_u8, ct_u8], axis=-1).astype(np.float32)
    # Warm red-gold overlay for ink probability without hiding papyrus fiber background
    alpha = np.clip(ink, 0.0, 1.0)[..., None] * 0.65
    overlay_color = np.array([255.0, 64.0, 32.0], dtype=np.float32)[None, None, :]
    blended = np.clip(rgb * (1.0 - alpha) + overlay_color * alpha, 0, 255).astype(np.uint8)

    img = Image.fromarray(blended)
    draw = ImageDraw.Draw(img)

    # 1 cm scale bar = 10,000 um / voxel_size_um pixels (clamped if patch is smaller for synthetic preview)
    bar_px_exact = 10_000.0 / float(voxel_size_um)
    bar_px = int(min(max(10, round(bar_px_exact)), max(12, w - 20)))
    actual_cm = (bar_px * float(voxel_size_um)) / 10_000.0
    y_bar = max(10, h - 14)
    x0_bar = 10
    draw.rectangle([x0_bar, y_bar - 3, x0_bar + bar_px, y_bar + 2], fill=(255, 255, 255))
    draw.text((x0_bar, max(2, y_bar - 16)), f"{actual_cm:.2f} cm ({bar_px} px)", fill=(255, 255, 255))

    # Non-obscuring row baselines placed beneath/through text rows (thin 1px cyan guideline)
    if row_baselines_y:
        for ry in row_baselines_y:
            if 0 <= int(ry) < h:
                draw.line([(0, int(ry)), (w - 1, int(ry))], fill=(0, 220, 255), width=1)

    letter_dims: list[dict[str, float]] = []
    if letter_boxes_yx:
        mm_per_px = float(voxel_size_um) / 1000.0
        for y0, x0, y1, x1 in letter_boxes_yx:
            draw.rectangle([int(x0), int(y0), int(x1), int(y1)], outline=(80, 255, 120), width=1)
            ph = float(y1 - y0)
            pw = float(x1 - x0)
            letter_dims.append(
                {
                    "height_px": ph,
                    "width_px": pw,
                    "height_mm": ph * mm_per_px,
                    "width_mm": pw * mm_per_px,
                }
            )

    out_p = Path(out_png_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_p)
    return {
        "render_path": str(out_p),
        "scale_bar_1cm_exact_px": bar_px_exact,
        "scale_bar_drawn_px": bar_px,
        "representative_letters": letter_dims,
    }


def build_first_letters_submission(
    *,
    out_dir: str | Path,
    scroll: str,
    volume_id: str,
    mesh_name: str,
    surface: TifxyzSurface,
    ct_fiber_hw: np.ndarray,
    ink_prob_hw: np.ndarray,
    voxel_size_um: float,
    holdout_guard: SpatialHoldoutGuard,
    kfold_validation_metrics: Mapping[str, Any],
    row_baselines_y: Sequence[int] | None = None,
    letter_boxes_yx: Sequence[tuple[int, int, int, int]] | None = None,
) -> dict[str, Any]:
    """Assemble an embargo-locked, non-overlapping First Letters submission directory."""
    if not np.any(surface.valid):
        raise ValueError("Surface has no valid vertices")
    pts = surface.zyx[surface.valid]
    pred_region = SpatialRegion3D(
        scroll=scroll,
        volume_id=volume_id,
        z0=float(pts[:, 0].min()),
        y0=float(pts[:, 1].min()),
        x0=float(pts[:, 2].min()),
        z1=float(pts[:, 0].max()) + 1.0,
        y1=float(pts[:, 1].max()) + 1.0,
        x1=float(pts[:, 2].max()) + 1.0,
        label=mesh_name,
    )
    holdout_guard.assert_no_overlap(pred_region)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tifxyz_dir = write_tifxyz(out / f"{mesh_name}.tifxyz", surface, voxel_size_um=voxel_size_um)
    render_meta = render_submission_composite(
        ct_fiber_hw,
        ink_prob_hw,
        voxel_size_um=voxel_size_um,
        out_png_path=out / f"{mesh_name}.png",
        row_baselines_y=row_baselines_y,
        letter_boxes_yx=letter_boxes_yx,
    )
    isometry = surface.isometric_distortion_metrics()
    manifest = {
        "scroll": scroll,
        "volume_id": volume_id,
        "mesh_name": mesh_name,
        "tifxyz_dir": str(tifxyz_dir),
        "voxel_size_um": float(voxel_size_um),
        "isometry_metrics": isometry,
        "kfold_validation": dict(kfold_validation_metrics),
        "holdout_overlap_verified": True,
        **render_meta,
    }
    EmbargoGuard().assert_export_allowed(track="first_letters", destination_visibility="private")
    EmbargoGuard.write_private_metadata(out / "submission_manifest.json", track="first_letters", summary=manifest)
    return manifest
