"""Ink-guided global unrolling: spiral-fitting manifest, sequential column_* tifxyz, and full banner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

from vesuvius_flywheel.first_letters.package import render_submission_composite
from vesuvius_flywheel.io.catalog import OpenDataCatalog
from vesuvius_flywheel.io.tifxyz import TifxyzSurface, write_tifxyz
from vesuvius_flywheel.progress.sheet_jump_detector import detect_sheet_jumps


def build_spiral_fit_manifest(
    scroll: str,
    volume_id: str,
    *,
    umbilicus_path: str,
    lasagna_manifest_path: str | None = None,
    lasagna_original_url: str | None = None,
    fiber_directions_path: str | None = None,
    winding_inference_dir: str | None = None,
    catalog: OpenDataCatalog | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a `ScrollPrize/villa/spiral-fitting/fit_spiral.py --inputs` manifest."""
    cat = catalog or OpenDataCatalog()
    vol = cat.get_volume(scroll, volume_id)
    if vol.shape_zyx is None:
        raise ValueError(f"Volume {scroll}/{volume_id} is missing base_shape_zyx in catalog")
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "volume_uuid": volume_id,
        "scroll": {
            "name": scroll,
            "voxel_size_um": float(vol.pixel_size_um or 9.0),
            "base_shape_zyx": list(vol.shape_zyx),
            "z_direction_is_top_to_bottom": True,
            "left_handed_coordinates": False,
        },
        "umbilicus": {"path": umbilicus_path, "coordinate_scale": 1},
    }
    if lasagna_manifest_path is not None:
        las: dict[str, Any] = {"manifest": lasagna_manifest_path}
        if lasagna_original_url:
            las["original_url"] = lasagna_original_url
        manifest["lasagna"] = las
    if fiber_directions_path is not None:
        manifest["fiber_directions"] = fiber_directions_path
    if winding_inference_dir is not None:
        manifest["winding_inference"] = winding_inference_dir
    if vol.s3_uri is not None:
        manifest["scroll_zarr"] = f"{vol.s3_uri}/0"

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def export_grand_prize_columns_and_banner(
    *,
    out_dir: str | Path,
    scroll: str,
    volume_id: str,
    column_surfaces: Sequence[TifxyzSurface],
    ct_volume_zyx: np.ndarray,
    ink_3d_prob_zyx: np.ndarray,
    voxel_size_um: float = 9.0,
) -> dict[str, Any]:
    """Export sequential `column_01.tifxyz` + `column_01.png` renders + full-scroll banner."""
    if not column_surfaces:
        raise ValueError("column_surfaces must be non-empty")

    out = Path(out_dir)
    mesh_dir = out / "meshes"
    img_dir = out / "images"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    column_records: list[dict[str, Any]] = []
    banner_tiles: list[np.ndarray] = []
    target_h = max(s.shape[0] for s in column_surfaces)

    for idx, surf in enumerate(column_surfaces, start=1):
        col_name = f"column_{idx:02d}"
        write_tifxyz(mesh_dir / f"{col_name}.tifxyz", surf, voxel_size_um=voxel_size_um)

        # Sample CT fibers + 3D ink along surface
        ct_slab, _ = surf.sample_volume_slab(ct_volume_zyx, offsets=(0.0,))
        ink_slab, valid_slab = surf.sample_volume_slab(ink_3d_prob_zyx, offsets=(-1.0, 0.0, 1.0))
        ct_hw = ct_slab[0]
        ink_hw = np.where(valid_slab.any(axis=0), ink_slab.max(axis=0), 0.0)

        # Topological ink-guided sheet-jump verification
        jump_rep = detect_sheet_jumps(surf, ink_3d_prob_zyx, sheet_pitch_vox=4.0)

        col_img_path = img_dir / f"{col_name}.png"
        render_meta = render_submission_composite(
            ct_hw,
            ink_hw,
            voxel_size_um=voxel_size_um,
            out_png_path=col_img_path,
        )
        tile_img = Image.open(col_img_path).convert("RGB")
        if tile_img.height != target_h:
            new_w = max(1, int(round(tile_img.width * (target_h / tile_img.height))))
            tile_img = tile_img.resize((new_w, target_h))
        banner_tiles.append(np.asarray(tile_img, dtype=np.uint8))

        column_records.append(
            {
                "column_number": idx,
                "column_name": col_name,
                "tifxyz_path": str(mesh_dir / f"{col_name}.tifxyz"),
                "image_path": str(col_img_path),
                "jump_fraction": jump_rep.jump_fraction,
                "flagged_jump_vertices": jump_rep.flagged_jump_vertices,
                "isometry": surf.isometric_distortion_metrics(),
                **render_meta,
            }
        )

    # Concatenate columns horizontally into a single full-scroll banner with column labels
    banner_arr = np.concatenate(banner_tiles, axis=1)
    banner_img = Image.fromarray(banner_arr)
    draw = ImageDraw.Draw(banner_img)
    x_cursor = 0
    for idx, tile in enumerate(banner_tiles, start=1):
        draw.rectangle([x_cursor + 4, 4, x_cursor + 56, 22], fill=(0, 0, 0))
        draw.text((x_cursor + 8, 6), f"COL {idx:02d}", fill=(255, 220, 40))
        x_cursor += tile.shape[1]

    banner_path = out / f"{scroll}_{volume_id}_full_banner.png"
    banner_img.save(banner_path)

    manifest = {
        "scroll": scroll,
        "volume_id": volume_id,
        "banner_path": str(banner_path),
        "num_columns": len(column_surfaces),
        "columns": column_records,
    }
    (out / "unwrap_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
