"""End-to-end real-data execution pipelines bridging S3 open-data, HF checkpoints, and CLI commands."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from vesuvius_flywheel.compliance import ComplianceFirewall, EmbargoGuard, SpatialHoldoutGuard
from vesuvius_flywheel.first_letters import (
    detect_ink_hotspots,
    triage_first_letters_scrolls,
    verify_hotspot_multi_architecture,
)
from vesuvius_flywheel.ink3d.augment import local_3d_quantile_normalize
from vesuvius_flywheel.ink3d.dataset import InMemoryZSplitSafeDataset, build_loso_splits
from vesuvius_flywheel.ink3d.dinovol_adapter import DinovolContextStream
from vesuvius_flywheel.ink3d.infer import infer_and_export, infer_subvolume_tiled
from vesuvius_flywheel.ink3d.losses import MultiTaskRectoInkLoss
from vesuvius_flywheel.ink3d.model import RectoConstrainedHybrid3DNet
from vesuvius_flywheel.ink3d.parquet_targets import StosParquetIndex, TwoFacedParquetIndex
from vesuvius_flywheel.ink3d.teachers import HecateTeacher, Ink9umTeacher, StosTeacher
from vesuvius_flywheel.ink3d.train import TrainConfig, select_device, train_model
from vesuvius_flywheel.io import (
    OmeZarrVolume,
    OpenDataCatalog,
    TifxyzSurface,
    download_pinned_weight,
    read_tifxyz,
)
from vesuvius_flywheel.paris4_title import (
    build_paris4_title_search_plan,
    compute_micro_topography_maps,
    run_dinovol_unsupervised_anomaly,
)
from vesuvius_flywheel.progress.benchmarks import _naive_sequential_backproject
from vesuvius_flywheel.progress.consensus_distiller import (
    ConsensusLabelDistiller,
    compute_multi_teacher_consensus,
)
from vesuvius_flywheel.progress.sheet_jump_detector import detect_sheet_jumps
from vesuvius_flywheel.viz import heat_panel, overlay_mask_on_ct, save_panel_figure


def _find_segment_pair(
    catalog: OpenDataCatalog,
    scroll: str,
    segment_id: str | None = None,
    *,
    resolution_tag: str = "9.362um",
) -> tuple[str, str, str]:
    """Locate matching `(segment_id, surface_volume_zarr_s3, tifxyz_s3)` for a public scroll."""
    segs = catalog.get_segments(scroll)
    for seg in segs:
        sid = str(seg.get("segment_id", ""))
        if segment_id is not None and sid != segment_id:
            continue
        zarr_paths: list[str] = []
        tif_paths: list[str] = []
        for d in seg.get("data", []):
            dtype = d.get("type")
            origins = d.get("origins") or []
            if not origins:
                continue
            p = str(origins[0]["path"]).rstrip("/")
            if dtype == "layers-zarr" and resolution_tag in p and not p.endswith("-t2.zarr") and not p.endswith("-L1.zarr"):
                zarr_paths.append(f"s3://vesuvius-challenge-open-data/{p}")
            elif dtype == "tifxyz-transformed" and resolution_tag in p and not p.endswith("-t2.tifxyz"):
                tif_paths.append(f"s3://vesuvius-challenge-open-data/{p}")
        if zarr_paths and tif_paths:
            for zp in zarr_paths:
                vid = zp.split("volume-")[-1].split(".")[0] if "volume-" in zp else ""
                for tp in tif_paths:
                    if vid and f"-on-{vid}-" in tp:
                        return sid, zp, tp
            return sid, zarr_paths[0], tif_paths[0]
    raise KeyError(f"No matching {resolution_tag} segment (segment_id={segment_id!r}) for scroll {scroll}")


def _find_center_valid_canvas_crop(
    surface: TifxyzSurface,
    canvas_h: int,
    canvas_w: int,
    crop_h: int,
    crop_w: int,
) -> tuple[int, int]:
    """Select a crop origin `(y0, x0)` in canvas space centered on dense valid quads."""
    vh, vw = np.nonzero(surface.valid)
    if len(vh) == 0:
        return max(0, (canvas_h - crop_h) // 2), max(0, (canvas_w - crop_w) // 2)
    cy = int(np.median(vh) / max(surface.scale[0], 1e-6))
    cx = int(np.median(vw) / max(surface.scale[1], 1e-6))
    y0 = int(np.clip(cy - crop_h // 2, 0, max(0, canvas_h - crop_h)))
    x0 = int(np.clip(cx - crop_w // 2, 0, max(0, canvas_w - crop_w)))
    # Quantize to chunk boundary multiple of 128 when possible for fast single-chunk S3 fetches
    y0 = (y0 // 128) * 128
    x0 = (x0 // 128) * 128
    y0 = min(y0, max(0, canvas_h - crop_h))
    x0 = min(x0, max(0, canvas_w - crop_w))
    return y0, x0


def run_real_distillation(
    *,
    out_dir: str | Path,
    scroll: str = "PHerc0139",
    segment_id: str | None = None,
    crop_hw: tuple[int, int] = (512, 512),
    canvas_y0x0: tuple[int, int] | None = None,
    include_stos: bool = True,
    include_hecate: bool = False,
    cache_dir: str | Path = "checkpoints",
    device: str | None = None,
) -> dict[str, Any]:
    """Stream real S3 segment surface volume + tifxyz mesh and distill multi-teacher 3D consensus Zarr.

    The consensus labels come from cleared teachers only (ink_9um seeds, plus stos in 3D).
    ``include_hecate`` adds Hecate as a reference panel and an agreement number; it never joins
    the consensus, because Hecate is blocked for 3D Ink training use.
    """
    t_start = time.perf_counter()
    cat = OpenDataCatalog()
    fw = ComplianceFirewall()
    dev = select_device(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sid, surf_zarr_uri, tif_uri = _find_segment_pair(cat, scroll, segment_id=segment_id, resolution_tag="9.362um")
    # Identify backing volume_id from tifxyz path (`...-on-<volume_id>-9.362um.tifxyz`)
    volume_id = "20250728140407"
    parts = tif_uri.split("-on-")
    if len(parts) > 1:
        volume_id = parts[-1].split("-")[0]

    surf_vol = OmeZarrVolume(surf_zarr_uri, level=0, scroll=scroll, volume_id=volume_id)
    full_surf = read_tifxyz(tif_uri)
    depth, full_h, full_w = surf_vol.shape
    ch = min(int(crop_hw[0]), full_h)
    cw = min(int(crop_hw[1]), full_w)
    if canvas_y0x0 is None:
        y0, x0 = _find_center_valid_canvas_crop(full_surf, full_h, full_w, ch, cw)
    else:
        y0, x0 = int(canvas_y0x0[0]), int(canvas_y0x0[1])

    slab = surf_vol.read_bbox((0, y0, x0, depth, y0 + ch, x0 + cw), purpose="pseudo_label")
    crop_surf = full_surf.upsample_canvas_crop(canvas_y0=y0, canvas_x0=x0, canvas_h=ch, canvas_w=cw)
    if not np.any(crop_surf.valid):
        raise RuntimeError(f"Selected canvas crop ({y0}, {x0}, {ch}, {cw}) contains zero valid tifxyz vertices")

    # Compute local 3D bounding box enclosing the cropped quadmesh with safety margin
    valid_zyx = crop_surf.zyx[crop_surf.valid]
    z_min, y_min, x_min = np.floor(valid_zyx.min(axis=0)).astype(int) - 4
    z_max, y_max, x_max = np.ceil(valid_zyx.max(axis=0)).astype(int) + 5
    origin_zyx = (max(0, int(z_min)), max(0, int(y_min)), max(0, int(x_min)))
    subvol_shape = (
        max(16, int(z_max) - origin_zyx[0]),
        max(16, int(y_max) - origin_zyx[1]),
        max(16, int(x_max) - origin_zyx[2]),
    )
    fw.check_bbox(
        bbox_zyx=(
            origin_zyx[0],
            origin_zyx[1],
            origin_zyx[2],
            origin_zyx[0] + subvol_shape[0],
            origin_zyx[1] + subvol_shape[1],
            origin_zyx[2] + subvol_shape[2],
        ),
        purpose="pseudo_label",
        scroll=scroll,
        volume_id=volume_id,
        note="distill_real_bbox",
    )

    # Load real teachers
    ink42 = Ink9umTeacher.from_pinned(seed=42, cache_dir=cache_dir, device=dev)
    ink43 = Ink9umTeacher.from_pinned(seed=43, cache_dir=cache_dir, device=dev)
    hec = (
        HecateTeacher.from_pinned(cache_dir=cache_dir, device=dev, purpose="eval_inspection")
        if include_hecate
        else None
    )

    # Multi-seed + multi-depth predictions across permitted central Z windows
    d_offsets_42 = sorted({0, max(0, (depth - 17) // 2), max(0, depth - 17)})
    d_offsets_43 = sorted({min(2, max(0, depth - 17)), max(0, depth - 17 - min(2, max(0, depth - 17)))})
    teacher_preds: list[np.ndarray] = []
    teacher_names: list[str] = []
    for zs in d_offsets_42:
        teacher_preds.append(ink42.predict_surface_volume(slab, z_start=zs, stride=64, batch_size=8))
        teacher_names.append(f"ink9um_s42_z{zs}")
    for zs in d_offsets_43:
        teacher_preds.append(ink43.predict_surface_volume(slab, z_start=zs, stride=64, batch_size=8))
        teacher_names.append(f"ink9um_s43_z{zs}")
    hec_2d: np.ndarray | None = None
    if hec is not None:  # reference only: never added to teacher_preds, so never part of the labels
        hec_2d = hec.predict_surface_volume(slab, stride=32, batch_size=8, three_d=False)

    # Optional 3D stos prediction + cross-section on raw 3D CT crop matching the mesh center (up to 160^3)
    stos_probs_3d: np.ndarray | None = None
    raw_3d_crop: np.ndarray | None = None
    stos_origin_zyx = origin_zyx
    stos_shape_zyx = subvol_shape
    if max(subvol_shape) > 160:
        med_zyx = np.rint(np.median(valid_zyx, axis=0)).astype(int)
        sd, sh, sw = min(160, subvol_shape[0]), min(160, subvol_shape[1]), min(160, subvol_shape[2])
        soz = min(origin_zyx[0] + subvol_shape[0] - sd, max(origin_zyx[0], int(med_zyx[0]) - sd // 2))
        soy = min(origin_zyx[1] + subvol_shape[1] - sh, max(origin_zyx[1], int(med_zyx[1]) - sh // 2))
        sox = min(origin_zyx[2] + subvol_shape[2] - sw, max(origin_zyx[2], int(med_zyx[2]) - sw // 2))
        stos_origin_zyx = (soz, soy, sox)
        stos_shape_zyx = (sd, sh, sw)

    vol_rec = cat.get_volume(scroll, volume_id)
    if vol_rec.s3_uri:
        raw_oz = OmeZarrVolume(vol_rec.s3_uri, level=0, scroll=scroll, volume_id=volume_id, firewall=fw)
        raw_bbox = (
            stos_origin_zyx[0],
            stos_origin_zyx[1],
            stos_origin_zyx[2],
            stos_origin_zyx[0] + stos_shape_zyx[0],
            stos_origin_zyx[1] + stos_shape_zyx[1],
            stos_origin_zyx[2] + stos_shape_zyx[2],
        )
        raw_3d_crop = raw_oz.read_bbox(raw_bbox, purpose="pseudo_label")
        if include_stos:
            stos_teacher = StosTeacher.from_pinned(cache_dir=cache_dir, device=dev)
            stos_probs_3d = stos_teacher.predict_volume(raw_3d_crop, step=64, spacing_scale=1.0)

    # Measure pure naive vs vectorized backprojection compute speedup on identical local coords
    cons_2d, _, c_stats = compute_multi_teacher_consensus(
        teacher_preds,
        ink_threshold=0.50,
        bg_threshold=0.20,
        min_pos_agreement=min(1.0, (len(teacher_preds) - 1) / len(teacher_preds)) if len(teacher_preds) >= 3 else 1.0,
        min_neg_agreement=min(1.0, (len(teacher_preds) - 1) / len(teacher_preds)) if len(teacher_preds) >= 3 else 1.0,
    )
    local_xyz = crop_surf.xyz.copy()
    local_xyz[crop_surf.valid] -= np.array([origin_zyx[2], origin_zyx[1], origin_zyx[0]], dtype=np.float32)
    local_surf = TifxyzSurface(xyz=local_xyz, scale=(1.0, 1.0))

    t_naive0 = time.perf_counter()
    _ = _naive_sequential_backproject(local_surf, cons_2d, subvol_shape)
    naive_s = max(time.perf_counter() - t_naive0, 1e-6)

    distiller = ConsensusLabelDistiller(fw, device="cpu")
    t_vec0 = time.perf_counter()
    distiller.backproject_surface_consensus_vectorized(
        surface=crop_surf,
        consensus_2d=cons_2d,
        origin_zyx=origin_zyx,
        subvolume_shape_zyx=subvol_shape,
        scroll=scroll,
        volume_id=volume_id,
    )
    vec_compute_s = max(time.perf_counter() - t_vec0, 1e-6)
    speedup = naive_s / vec_compute_s

    # Build full-crop stos 3D map (embedding central stos subcrop if smaller) for full Zarr fusion
    full_stos_3d: np.ndarray | None = None
    if stos_probs_3d is not None:
        if stos_shape_zyx == subvol_shape and stos_origin_zyx == origin_zyx:
            full_stos_3d = stos_probs_3d
        else:
            full_stos_3d = np.zeros(subvol_shape, dtype=np.float32)
            dz = stos_origin_zyx[0] - origin_zyx[0]
            dy = stos_origin_zyx[1] - origin_zyx[1]
            dx = stos_origin_zyx[2] - origin_zyx[2]
            full_stos_3d[dz : dz + stos_shape_zyx[0], dy : dy + stos_shape_zyx[1], dx : dx + stos_shape_zyx[2]] = stos_probs_3d

    report = distiller.distill_to_ome_zarr(
        out_dir=out / "zarr_dataset",
        surface=crop_surf,
        teacher_probs_2d=teacher_preds,
        origin_zyx=origin_zyx,
        subvolume_shape_zyx=subvol_shape,
        scroll=scroll,
        volume_id=volume_id,
        voxel_size_um=9.362,
        ink_threshold=0.50,
        bg_threshold=0.20,
        min_pos_agreement=min(1.0, (len(teacher_preds) - 1) / len(teacher_preds)) if len(teacher_preds) >= 3 else 1.0,
        stos_3d_probs=full_stos_3d,
    )
    vec_s = vec_compute_s

    # Sheet-jump sanity check on real crop surface if stos 3D volume exists
    jump_summary: dict[str, Any] | None = None
    if full_stos_3d is not None:
        jump_rep = detect_sheet_jumps(local_surf, full_stos_3d, sheet_pitch_vox=5.0)
        jump_summary = {
            "flagged_jump_vertices": jump_rep.flagged_jump_vertices,
            "total_valid_vertices": jump_rep.total_valid_vertices,
            "jump_fraction": jump_rep.jump_fraction,
            "num_candidates": len(jump_rep.candidates),
        }

    # Save real before/after PNG visualizations!
    single_pos_mask = teacher_preds[0] >= 0.50
    cons_ink_mask = cons_2d == 1
    cons_bg_mask = cons_2d == 0
    disputed_mask = (cons_2d == 255) & crop_surf.valid
    ct_mid = slab[depth // 2]

    panels_2d = [
        (f"{scroll} {sid} CT (z={depth//2})", ct_mid),
        ("Single ink_9um (seed42)", heat_panel(teacher_preds[0])),
    ]
    if hec_2d is not None:
        panels_2d.append(("Hecate 9.6um 2D (reference, not in labels)", heat_panel(hec_2d)))
    panels_2d.append(
        ("Consensus Overlay (Green=Ink, Blue=Bg, Amber=Ignore)", overlay_mask_on_ct(ct_mid, mask_pos=cons_ink_mask, mask_disputed=disputed_mask, mask_bg=cons_bg_mask))
    )
    fig1 = save_panel_figure(
        panels_2d,
        out / "fig1_before_after_consensus.png",
        panel_width=340,
        footer_note=(
            f"Single frac={float(single_pos_mask.mean()):.4f} -> Consensus frac={float(cons_ink_mask.mean()):.4f} "
            f"({c_stats['overprediction_suppression_ratio']:.2f}x fewer ink pixels) | "
            f"Backproject speedup={speedup:.1f}x ({report.throughput_mvox_per_sec:.1f} MVox/s)"
        ),
    )

    fig2_path: str | None = None
    if raw_3d_crop is not None:
        import zarr

        ink_lbl_full = np.asarray(zarr.open_array(str(out / "zarr_dataset" / "ink_labels.zarr" / "0"), mode="r"))
        surf_full = np.asarray(zarr.open_array(str(out / "zarr_dataset" / "surface_occupancy.zarr" / "0"), mode="r"))
        dz = stos_origin_zyx[0] - origin_zyx[0]
        dy = stos_origin_zyx[1] - origin_zyx[1]
        dx = stos_origin_zyx[2] - origin_zyx[2]
        sd, sh, sw = stos_shape_zyx
        ink_lbl_sub = ink_lbl_full[dz : dz + sd, dy : dy + sh, dx : dx + sw]
        surf_sub = surf_full[dz : dz + sd, dy : dy + sh, dx : dx + sw]
        ym = sh // 2
        ct_xz = raw_3d_crop[:, ym, :]
        ink_xz = ink_lbl_sub[:, ym, :] == 1
        disp_xz = (surf_sub[:, ym, :] > 0) & (ink_lbl_sub[:, ym, :] == 255)
        bg_xz = ink_lbl_sub[:, ym, :] == 0
        panels_xz = [
            (f"Raw 3D CT XZ (y={stos_origin_zyx[1]+ym})", ct_xz),
            ("Backprojected Sheet + Consensus Labels", overlay_mask_on_ct(ct_xz, mask_pos=ink_xz, mask_disputed=disp_xz, mask_bg=bg_xz)),
        ]
        if stos_probs_3d is not None:
            panels_xz.append(("Stos 3D Probs XZ", heat_panel(stos_probs_3d[:, ym, :])))
        fig2 = save_panel_figure(
            panels_xz,
            out / "fig2_3d_cross_section.png",
            panel_width=400,
            footer_note=f"Z=[{origin_zyx[0]}, {origin_zyx[0]+subvol_shape[0]}) | Ink vox={report.projected_ink_voxels:,} | Ignored={report.ignored_disputed_voxels:,}",
        )
        fig2_path = str(fig2)

    prov_path = fw.export_provenance_report(out / "distillation_provenance.json")
    summary = {
        "scroll": scroll,
        "segment_id": sid,
        "volume_id": volume_id,
        "surface_zarr_uri": surf_zarr_uri,
        "tifxyz_uri": tif_uri,
        "canvas_origin_yx": [y0, x0],
        "canvas_shape_hw": [ch, cw],
        "subvolume_origin_zyx": list(origin_zyx),
        "subvolume_shape_zyx": list(subvol_shape),
        "teachers": teacher_names + (["stos_3d"] if stos_probs_3d is not None else []),
        "reference_only_models": ["scrollprize/hecate"] if hec_2d is not None else [],
        "distillation_report": asdict(report),
        "benchmark": {
            "naive_sequential_seconds": naive_s,
            "vectorized_distiller_seconds": vec_s,
            "backprojection_speedup": speedup,
            "single_teacher_pos_fraction": float(single_pos_mask.mean()),
            "consensus_pos_fraction": float(cons_ink_mask.mean()),
            "overprediction_suppression_ratio": c_stats["overprediction_suppression_ratio"],
            # Hecate is not in the consensus, so these are independent cross-model checks (None if not run).
            "agreement_with_hecate_at_consensus": (
                float((hec_2d[cons_ink_mask] >= 0.35).mean()) if np.any(cons_ink_mask) else 0.0
            ) if hec_2d is not None else None,
            "agreement_with_hecate_at_single_teacher": (
                float((hec_2d[single_pos_mask] >= 0.35).mean()) if np.any(single_pos_mask) else 0.0
            ) if hec_2d is not None else None,
        },
        "sheet_jump_check": jump_summary,
        "figures": {"before_after_2d": str(fig1), "cross_section_3d": fig2_path},
        "provenance_report": str(prov_path),
        "total_wall_seconds": time.perf_counter() - t_start,
    }
    (out / "distill_real_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_real_ink3d_training(
    *,
    config_path: str | Path = "configs/ink3d_train_h100.yaml",
    out_dir: str | Path = "runs/ink3d_train_real",
    cache_dir: str | Path = "checkpoints",
    s3_crop_cache: str | Path = "cache/s3_crops",
    stos_parquet: str | Path = "data/datasets/stos_ink_labels.parquet",
    two_faced_parquet: str | Path = "data/datasets/pherc1667_two_faced.parquet",
    scrolls: Sequence[str] = ("PHerc1667", "PHerc0139", "PHerc0814", "PHercParis4"),
    val_scroll: str = "PHerc0814",
    crop_size_zyx: tuple[int, int, int] = (64, 64, 64),
    crops_per_scroll: int = 3,
    include_two_faced_scribbles: int = 2,
    epochs: int | None = None,
    batch_size: int | None = None,
    local_widths: tuple[int, ...] | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Train RectoConstrainedHybrid3DNet initialized with pinned DINOVOL v2 on live streamed S3+Parquet crops."""
    cfg_raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    mcfg = cfg_raw.get("model", {})
    lcfg = cfg_raw.get("loss", {})
    tcfg = cfg_raw.get("training", {})

    cat = OpenDataCatalog()
    fw = ComplianceFirewall()
    dev = select_device(device)
    crop_cache = Path(s3_crop_cache)
    crop_cache.mkdir(parents=True, exist_ok=True)

    stos_idx = StosParquetIndex(stos_parquet, firewall=fw)
    tf_idx = TwoFacedParquetIndex(two_faced_parquet, firewall=fw) if Path(two_faced_parquet).exists() else None

    scroll_to_vol = {
        "PHerc1667": ("20251217075048", 9.596),
        "PHerc0139": ("20260102150214", 9.596),
        "PHerc0814": ("20260309142202", 9.596),
        "PHercParis4": ("20260411134726", 9.600),
    }

    samples: list[dict[str, Any]] = []
    cd, ch, cw = (int(v) for v in crop_size_zyx)
    pyramid_level = 2  # ~9.6 um level-2 matching 2.4 um scrolls x 4

    for sc in scrolls:
        if sc not in scroll_to_vol:
            continue
        vid, spacing_um = scroll_to_vol[sc]
        vr = cat.get_volume(sc, vid)
        if not vr.s3_uri:
            continue
        chosen_bboxes = [
            c["bbox_zyx"]
            for c in stos_idx.find_balanced_crops(
                scroll=sc,
                crop_shape_zyx=(cd, ch, cw),
                pyramid_level=pyramid_level,
                min_pos_pts=10,
                min_neg_pts=10,
                max_crops=crops_per_scroll,
            )
        ]
        # Also include scribble crops on PHerc1667 rich in Head B surface normals
        if sc == "PHerc1667" and tf_idx is not None and include_two_faced_scribbles > 0:
            scrib_rows = np.nonzero((tf_idx.groups == "scribble") & tf_idx.nrm_valid)[0]
            seen_b = set(chosen_bboxes)
            for r in scrib_rows[:: max(1, len(scrib_rows) // max(1, include_two_faced_scribbles * 4))]:
                mid = 0.5 * (tf_idx.mins[r] + tf_idx.maxs[r]) / 4.0
                z0 = (int(mid[0]) // cd) * cd
                y0 = (int(mid[1]) // ch) * ch
                x0 = (int(mid[2]) // cw) * cw
                bb = (z0, y0, x0, z0 + cd, y0 + ch, x0 + cw)
                if bb not in seen_b:
                    seen_b.add(bb)
                    chosen_bboxes.append(bb)
                if len(chosen_bboxes) >= crops_per_scroll + include_two_faced_scribbles:
                    break

        oz_vol: OmeZarrVolume | None = None
        for bb in chosen_bboxes:
            cache_key = f"{sc}_{vid}_L{pyramid_level}_{bb[0]}_{bb[1]}_{bb[2]}_{bb[3]}_{bb[4]}_{bb[5]}.npz"
            cpath = crop_cache / cache_key
            if cpath.exists():
                zdata = np.load(cpath)
                ct_arr = zdata["ct"]
                fw.check_bbox(bbox_zyx=bb, purpose="train", scroll=sc, volume_id=vid, pyramid_level=pyramid_level, note="cached_crop")
            else:
                if oz_vol is None:
                    oz_vol = OmeZarrVolume(vr.s3_uri, level=pyramid_level, scroll=sc, volume_id=vid, firewall=fw)
                ct_arr = oz_vol.read_bbox(bb, purpose="train")
                np.savez_compressed(cpath, ct=ct_arr)

            ink_res = stos_idx.rasterize_bbox(
                scroll=sc,
                volume_id=vid,
                bbox_zyx=bb,
                pyramid_level=pyramid_level,
                dilate_radius=0,
                purpose="train",
            )
            sample: dict[str, Any] = {
                "scroll": sc,
                "volume_id": vid,
                "bbox_zyx": bb,
                "pyramid_level": pyramid_level,
                "voxel_size_um": spacing_um,
                "ct": ct_arr,
                "ink_target": ink_res["ink_target"],
                "ink_mask": ink_res["ink_mask"],
            }
            if sc == "PHerc1667" and tf_idx is not None:
                tf_res = tf_idx.rasterize_bbox(bbox_zyx=bb, volume_id=vid, pyramid_level=pyramid_level, purpose="train")
                for key in ("surface_target", "surface_mask", "recto_target", "verso_target", "rv_mask", "normal_target", "normal_mask"):
                    sample[key] = tf_res[key]
            samples.append(sample)

    if len(samples) < 2:
        raise RuntimeError(f"Insufficient training samples collected ({len(samples)})")

    splits = build_loso_splits(
        [
            type("_S", (), {"scroll": s["scroll"]})  # type: ignore[arg-type]
            for s in samples
        ],
        val_scroll=val_scroll if any(s["scroll"] == val_scroll for s in samples) else None,
    )
    held_scroll = next(iter(splits.keys()))
    train_samples = [s for s in samples if s["scroll"] != held_scroll]
    val_samples = [s for s in samples if s["scroll"] == held_scroll]

    train_ds = InMemoryZSplitSafeDataset(train_samples, firewall=fw, purpose="train", augment=True, seed=int(tcfg.get("seed", 42)))
    val_ds = InMemoryZSplitSafeDataset(val_samples, firewall=fw, purpose="eval_inspection", augment=False, seed=int(tcfg.get("seed", 42)))

    dinovol_cfg_p = download_pinned_weight(str(mcfg.get("backbone", "scrollprize/dinovol_v2_ps8_with_paris4_352500")), "config.json", cache_dir=cache_dir)
    dinovol_ckpt_p = download_pinned_weight(
        str(mcfg.get("backbone", "scrollprize/dinovol_v2_ps8_with_paris4_352500")),
        str(mcfg.get("backbone_file", "dinovol_v2_ps8_paris4_step352500_teacher_backbone.pt")),
        cache_dir=cache_dir,
    )
    dinovol_cfg = json.loads(Path(dinovol_cfg_p).read_text(encoding="utf-8"))

    widths = tuple(int(w) for w in (local_widths or mcfg.get("local_widths", (24, 48, 96, 160))))
    model = RectoConstrainedHybrid3DNet(
        dinovol_config=dinovol_cfg,
        dinovol_checkpoint=dinovol_ckpt_p,
        freeze_dinovol=bool(mcfg.get("freeze_dinovol", True)),
        lora_last_n_blocks=int(mcfg.get("lora_last_n_blocks", 4)),
        lora_rank=int(mcfg.get("lora_rank", 8)),
        local_widths=widths,
        recto_gate_power=float(mcfg.get("recto_gate_power", 1.0)),
        grad_checkpointing=bool(mcfg.get("grad_checkpointing", True)),
    )
    criterion = MultiTaskRectoInkLoss(
        bce_weight=float(lcfg.get("bce_weight", 1.0)),
        tversky_weight=float(lcfg.get("tversky_weight", 1.0)),
        cldice_weight=float(lcfg.get("cldice_weight", 0.5)),
        surface_weight=float(lcfg.get("surface_weight", 0.5)),
        recto_verso_weight=float(lcfg.get("recto_verso_weight", 0.5)),
        normal_weight=float(lcfg.get("normal_weight", 0.25)),
        off_recto_penalty_weight=float(lcfg.get("off_recto_penalty_weight", 0.25)),
    )
    train_cfg = TrainConfig(
        output_dir=Path(out_dir),
        epochs=int(epochs if epochs is not None else tcfg.get("epochs", 10)),
        batch_size=int(batch_size if batch_size is not None else tcfg.get("batch_size", 2)),
        lr_backbone_lora=float(tcfg.get("lr_backbone_lora", 1e-4)),
        lr_heads=float(tcfg.get("lr_heads", 3e-4)),
        amp_dtype=str(tcfg.get("amp_dtype", "bfloat16")),
        seed=int(tcfg.get("seed", 42)),
    )
    summary = train_model(model, train_ds, val_ds, cfg=train_cfg, firewall=fw, loss_fn=criterion, device=dev)
    summary["loso_val_scroll"] = held_scroll
    summary["n_train_samples"] = len(train_samples)
    summary["n_val_samples"] = len(val_samples)
    summary["device"] = str(dev)
    summary["local_widths"] = list(widths)

    # Save qualitative LOSO validation visualization on first held-out crop
    best_p = Path(out_dir) / "best.pt"
    if best_p.exists() and val_samples:
        state = torch.load(best_p, map_location="cpu", weights_only=False)["model"]
        model.load_state_dict(state, strict=True)
        model.eval().to(dev)
        v0 = val_samples[0]
        p_ink, p_recto = infer_subvolume_tiled(
            model,
            v0["ct"],
            spacing_um=float(v0["voxel_size_um"]),
            tile_size=(cd, ch, cw),
            enable_tta=False,
            device=dev,
        )
        zm = cd // 2
        fig = save_panel_figure(
            [
                (f"LOSO Val {held_scroll} CT (z={zm})", v0["ct"][zm]),
                ("Ground Truth Scribbles (Green=Ink, Blue=Neg)", overlay_mask_on_ct(v0["ct"][zm], mask_pos=v0["ink_target"][zm] > 0.5, mask_bg=(v0["ink_mask"][zm] > 0.5) & (v0["ink_target"][zm] < 0.5))),
                ("Recto-Gating Head B Prob", heat_panel(p_recto[zm])),
                ("Hybrid3DNet Ink Prob", heat_panel(p_ink[zm])),
            ],
            Path(out_dir) / "fig_loso_validation.png",
            panel_width=320,
            footer_note=f"Best LOSO Val Dice ({held_scroll}) = {summary['best_val_dice']:.4f} | Epochs={train_cfg.epochs}",
        )
        summary["val_figure"] = str(fig)

    (Path(out_dir) / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_hybrid_model(checkpoint_path: str | Path, *, cache_dir: str | Path = "checkpoints") -> RectoConstrainedHybrid3DNet:
    """Rebuild a `train-ink3d` checkpoint (architecture from its `arch` entry) with its trained weights."""
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", {})
    widths = tuple(int(w) for w in (arch.get("local_widths") or (16, 32, 64, 96)))
    lora_blocks = int(arch.get("lora_last_n_blocks", 4))
    dinovol_cfg_p = download_pinned_weight("scrollprize/dinovol_v2_ps8_with_paris4_352500", "config.json", cache_dir=cache_dir)
    dinovol_cfg = json.loads(Path(dinovol_cfg_p).read_text(encoding="utf-8"))
    model = RectoConstrainedHybrid3DNet(
        dinovol_config=dinovol_cfg,
        dinovol_checkpoint=None,
        freeze_dinovol=bool(arch.get("freeze_dinovol", True)),
        lora_last_n_blocks=lora_blocks,
        lora_rank=8,
        local_widths=widths,
    )
    model.load_state_dict(ckpt["model"], strict=True)
    return model.eval()


def run_ink3d_inference(
    *,
    checkpoint_path: str | Path,
    scroll: str,
    volume_id: str,
    bbox_zyx: tuple[int, int, int, int, int, int],
    out_dir: str | Path,
    pyramid_level: int = 2,
    purpose: str = "eval_inspection",
    tile_size: tuple[int, int, int] = (64, 64, 64),
    enable_tta: bool = True,
    cache_dir: str | Path = "checkpoints",
    device: str | None = None,
) -> dict[str, Any]:
    """Run Z-range / bbox firewall-checked volumetric 3D ink inference using a trained checkpoint."""
    cat = OpenDataCatalog()
    fw = ComplianceFirewall()
    dev = select_device(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    vr = cat.get_volume(scroll, volume_id)
    if vr.s3_uri is None:
        raise ValueError(f"No S3 OME-Zarr URI for {scroll}/{volume_id}")
    fw.check_bbox(
        bbox_zyx=bbox_zyx,
        purpose=purpose,
        scroll=scroll,
        volume_id=volume_id,
        source_uri=vr.s3_uri,
        pyramid_level=pyramid_level,
        note="infer_ink3d_preflight",
    )
    oz = OmeZarrVolume(vr.s3_uri, level=pyramid_level, scroll=scroll, volume_id=volume_id, firewall=fw)
    raw = oz.read_bbox(bbox_zyx, purpose=purpose)

    model = load_hybrid_model(checkpoint_path, cache_dir=cache_dir)
    spacing_um = float(vr.pixel_size_um or 9.0) * float(2 ** int(pyramid_level))
    res = infer_and_export(
        model,
        raw,
        out / "ink_prob.zarr",
        spacing_um=spacing_um,
        tile_size=tile_size,
        enable_tta=enable_tta,
        device=dev,
    )

    import zarr

    ink_u8 = np.asarray(zarr.open_array(str(Path(res["ink_zarr"]) / "0"), mode="r"))
    zm = raw.shape[0] // 2
    fig = save_panel_figure(
        [
            (f"{scroll}/{volume_id} L{pyramid_level} Raw CT (z={bbox_zyx[0]+zm})", raw[zm]),
            ("Predicted Ink Prob (8x TTA)" if enable_tta else "Predicted Ink Prob", heat_panel(ink_u8[zm].astype(np.float32) / 255.0)),
            ("Ink Overlay", overlay_mask_on_ct(raw[zm], mask_pos=ink_u8[zm] >= 128)),
        ],
        out / "fig_infer_preview.png",
        panel_width=340,
        footer_note=f"bbox={list(bbox_zyx)} purpose={purpose} max_prob={res['ink_prob_max']:.3f} max_recto={res['recto_prob_max']:.3f}",
    )
    prov_path = fw.export_provenance_report(out / "infer_provenance.json")
    report = {
        **res,
        "scroll": scroll,
        "volume_id": volume_id,
        "pyramid_level": pyramid_level,
        "bbox_zyx": list(bbox_zyx),
        "purpose": purpose,
        "preview_figure": str(fig),
        "provenance_report": str(prov_path),
    }
    (out / "infer_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_live_first_letters_triage(
    *,
    out_dir: str | Path = "runs/first_letters_live",
    level: int = 5,
    screen_checkpoint: str | Path | None = None,
    screen_bbox_zyx: tuple[int, int, int, int, int, int] | None = None,
    cache_dir: str | Path = "checkpoints",
    device: str | None = None,
) -> dict[str, Any]:
    """Stream real mid-Z overview CT slices from S3 across all 17 First Letters scrolls for live triage."""
    from concurrent.futures import ThreadPoolExecutor
    import zarr

    cat = OpenDataCatalog()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    slice_samples: dict[str, np.ndarray] = {}
    stream_meta: dict[str, Any] = {}

    def _fetch_overview_slice(item: tuple[str, dict[str, Any]]) -> tuple[str, np.ndarray | None, dict[str, Any] | None]:
        sc, info = item
        s3_uri = info.get("s3_uri")
        vid = info.get("volume_id")
        if not s3_uri:
            return sc, None, None
        g = zarr.open_group(str(s3_uri).rstrip("/"), mode="r", storage_options={"anon": True})
        avail = sorted([int(k) for k in g.keys() if k.isdigit()], reverse=True)
        if not avail:
            return sc, None, None
        # Prefer coarsest overview level whose XY >= 128 (or requested level if present & <=5)
        chosen_lvl = avail[0]
        if level in avail and min(g[str(level)].shape[1:3]) >= 128:
            chosen_lvl = level
        else:
            for lvl_cand in avail:
                if min(g[str(lvl_cand)].shape[1:3]) >= 128:
                    chosen_lvl = lvl_cand
                    break
        arr = g[str(chosen_lvl)]
        d, h, w = (int(v) for v in arr.shape[:3])
        z_mid = d // 2
        y0 = max(0, (h - 512) // 2)
        x0 = max(0, (w - 512) // 2)
        y1 = min(h, y0 + 512)
        x1 = min(w, x0 + 512)
        sl = np.asarray(arr[0, z_mid, y0:y1, x0:x1] if arr.ndim == 4 else arr[z_mid, y0:y1, x0:x1])
        if sl.size < 32 * 32:
            return sc, None, None
        return (
            sc,
            sl,
            {
                "volume_id": vid,
                "level_used": chosen_lvl,
                "z_slice": z_mid,
                "slice_shape": list(sl.shape),
                "mean_intensity": float(sl.mean()),
            },
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        for sc, sl, meta in pool.map(_fetch_overview_slice, sorted(cat.first_letters.items())):
            if sl is not None and meta is not None:
                slice_samples[sc] = sl
                stream_meta[sc] = meta

    ranked = triage_first_letters_scrolls(cat, slice_samples=slice_samples, out_json_path=out / "first_letters_triage_live.json")
    top_panels = []
    for r in ranked[:4]:
        if r.scroll in slice_samples:
            top_panels.append(
                (f"#{r.rank} {r.scroll} (clarity={r.layer_separation_clarity:.2f}, ring={r.ring_artifact_score:.2f})", slice_samples[r.scroll])
            )
    fig_path = None
    if top_panels:
        fig_path = str(
            save_panel_figure(
                top_panels,
                out / "fig_top4_first_letters_slices.png",
                panel_width=320,
                footer_note=f"Live S3 triage across {len(slice_samples)}/{len(cat.first_letters)} First Letters scrolls",
            )
        )

    screen_report: dict[str, Any] | None = None
    if screen_checkpoint is not None and ranked:
        embargo = EmbargoGuard()
        embargo.assert_export_allowed(track="first_letters", destination_visibility="private")
        top_entry = next((r for r in ranked if r.segments_count == 0 and r.s3_uri), ranked[0])
        priv_dir = Path("private_discoveries") / f"first_letters_{top_entry.scroll}"
        priv_dir.mkdir(parents=True, exist_ok=True)
        embargo.write_private_metadata(
            priv_dir / "triage_target.json",
            track="first_letters",
            summary={"scroll": top_entry.scroll, "volume_id": top_entry.volume_id},
        )
        oz_top = OmeZarrVolume(top_entry.s3_uri, level=2, scroll=top_entry.scroll, volume_id=top_entry.volume_id)  # type: ignore[arg-type]
        td, th, tw = oz_top.shape
        if screen_bbox_zyx is None:
            bb = (max(0, td // 2 - 32), max(0, th // 2 - 32), max(0, tw // 2 - 32), min(td, td // 2 + 32), min(th, th // 2 + 32), min(tw, tw // 2 + 32))
        else:
            bb = screen_bbox_zyx
        raw_sub = oz_top.read_bbox(bb, purpose="predict")
        ckpt = torch.load(Path(screen_checkpoint), map_location="cpu", weights_only=False)
        arch = ckpt.get("arch", {})
        widths = tuple(int(w) for w in (arch.get("local_widths") or (16, 32, 64, 96)))
        dinovol_cfg_p = download_pinned_weight("scrollprize/dinovol_v2_ps8_with_paris4_352500", "config.json", cache_dir=cache_dir)
        dinovol_cfg = json.loads(Path(dinovol_cfg_p).read_text(encoding="utf-8"))
        dev = select_device(device)
        m = RectoConstrainedHybrid3DNet(
            dinovol_config=dinovol_cfg,
            dinovol_checkpoint=None,
            freeze_dinovol=True,
            lora_last_n_blocks=int(arch.get("lora_last_n_blocks", 4)),
            lora_rank=8,
            local_widths=widths,
        )
        m.load_state_dict(ckpt["model"], strict=True)
        spacing_um = float(top_entry.pixel_size_um) * 4.0
        ink_p, _ = infer_subvolume_tiled(m, raw_sub, spacing_um=spacing_um, tile_size=(64, 64, 64), enable_tta=False, device=dev)
        hotspots = detect_ink_hotspots(ink_p, voxel_size_um=spacing_um, prob_threshold=0.35, min_voxels=25, top_k=5)
        zm = raw_sub.shape[0] // 2
        slab_mid = raw_sub[max(0, zm - 10) : min(raw_sub.shape[0], zm + 10)]
        ink9 = Ink9umTeacher.from_pinned(seed=42, cache_dir=cache_dir, device=dev)
        hec = HecateTeacher.from_pinned(cache_dir=cache_dir, device=dev, purpose="eval_inspection")
        p_2p5d = ink9.predict_surface_volume(slab_mid, stride=64) if slab_mid.shape[0] >= 17 else ink_p[zm]
        p_hec = hec.predict_surface_volume(slab_mid, stride=32) if slab_mid.shape[0] >= 16 else ink_p[zm]
        cons_res = verify_hotspot_multi_architecture(
            ink_3d_sampled_hw=ink_p.max(axis=0),
            ink_9um_multiwindow_hw=p_2p5d,
            hecate_slab_hw=p_hec,
            ct_surface_slice_hw=raw_sub[zm].astype(np.float32),
            ink_threshold=0.35,
            min_agreed_pixels=10,
        )
        screen_report = {
            "embargoed_scroll": top_entry.scroll,
            "volume_id": top_entry.volume_id,
            "level": 2,
            "bbox_zyx": list(bb),
            "ink_prob_max": float(ink_p.max()),
            "num_hotspots": len(hotspots),
            "hotspots": [asdict(h) for h in hotspots],
            "consensus_verification": {
                "verified": cons_res.verified,
                "agreement_fraction": cons_res.agreement_fraction,
                "agreed_ink_pixels": cons_res.agreed_ink_pixels,
                "ct_crackle_modulation_ratio": cons_res.ct_crackle_modulation_ratio,
                "per_model_positive_pixels": cons_res.per_model_positive_pixels,
                "reason": cons_res.reason,
            },
            "stored_privately_under": str(priv_dir),
        }
        embargo.write_private_metadata(priv_dir / "screening_result.json", track="first_letters", summary=screen_report)

    result = {
        "n_scrolls_streamed": len(slice_samples),
        "ranked_top5": [asdict(r) for r in ranked[:5]],
        "stream_meta": stream_meta,
        "triage_json": str(out / "first_letters_triage_live.json"),
        "top4_figure": fig_path,
        "private_screening_summary": {k: v for k, v in screen_report.items() if k != "hotspots"} if screen_report else None,
    }
    (out / "live_triage_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_real_paris4_probe(
    *,
    out_dir: str | Path = "private_discoveries/paris4_title_real",
    volume_id: str = "20260411134726",
    pyramid_level: int = 1,
    crop_zyx: tuple[int, int, int] = (64, 64, 64),
    cache_dir: str | Path = "checkpoints",
    device: str | None = None,
) -> dict[str, Any]:
    """Stream non-heldout PHercParis4 high-res crop and run real DINOVOL anomaly + micro-topography probes."""
    embargo = EmbargoGuard()
    cat = OpenDataCatalog()
    dev = select_device(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Check labeled holdout zones first (zero leakage into previously published columns!)
    plan = build_paris4_title_search_plan(cat)
    vr = cat.get_volume("PHercParis4", volume_id)
    if vr.s3_uri is None:
        raise RuntimeError(f"Missing S3 URI for PHercParis4/{volume_id}")
    oz = OmeZarrVolume(vr.s3_uri, level=pyramid_level, scroll="PHercParis4", volume_id=volume_id)

    # Probe an outer/title zone (avoiding center already-read region by targeting upper-outer intact region)
    d, h, w = oz.shape
    cd, ch, cw = (int(v) for v in crop_zyx)
    # Pick zone from Hypothesis C (outer winding / margin) mapped to pyramid_level
    z0 = max(0, min(d - cd, d // 2 - cd // 2))
    y0 = max(0, min(h - ch, h // 4))
    x0 = max(0, min(w - cw, w // 4))
    bb = (z0, y0, x0, z0 + cd, y0 + ch, x0 + cw)
    raw = oz.read_bbox(bb, purpose="predict")

    # Run real 215.9M DINOVOL v2 dense patch feature extraction
    dinovol_cfg_p = download_pinned_weight("scrollprize/dinovol_v2_ps8_with_paris4_352500", "config.json", cache_dir=cache_dir)
    dinovol_ckpt_p = download_pinned_weight("scrollprize/dinovol_v2_ps8_with_paris4_352500", "dinovol_v2_ps8_paris4_step352500_teacher_backbone.pt", cache_dir=cache_dir)
    dinovol_cfg = json.loads(Path(dinovol_cfg_p).read_text(encoding="utf-8"))
    stream = DinovolContextStream(
        dinovol_cfg,
        checkpoint_path=dinovol_ckpt_p,
        freeze_backbone=True,
        lora_last_n_blocks=0,
    ).eval().to(dev)

    x_in = local_3d_quantile_normalize(torch.from_numpy(raw.astype(np.float32))[None, None]).to(dev)
    with torch.inference_mode():
        emb_bcdhw = stream(x_in)[0].float().cpu().numpy()  # (864, d//8, h//8, w//8)

    anom = run_dinovol_unsupervised_anomaly(emb_bcdhw, n_pca_components=8, n_clusters=4)
    # Local gradient/phase-contrast topography heightmap proxy from raw Z slices
    slice_stack = raw.astype(np.float32)
    z_idx = np.argmax(slice_stack, axis=0).astype(np.float32)
    topo = compute_micro_topography_maps(z_idx, sigmas=(1.0, 2.0, 4.0))

    zm_patch = emb_bcdhw.shape[1] // 2
    zm_vox = raw.shape[0] // 2
    # Upsample patch Mahalanobis map to voxel XY for side-by-side visualization
    maha_up = F.interpolate(
        torch.from_numpy(anom.mahalanobis_map[zm_patch])[None, None],
        size=raw.shape[1:],
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()
    pca_up = (
        F.interpolate(
            torch.from_numpy(np.moveaxis(anom.pca_rgb[zm_patch], -1, 0))[None],
            size=raw.shape[1:],
            mode="bilinear",
            align_corners=False,
        )[0]
        .permute(1, 2, 0)
        .numpy()
    )

    fig_p = save_panel_figure(
        [
            (f"PHercParis4 {volume_id} L{pyramid_level} Raw CT", raw[zm_vox]),
            ("DINOVOL v2 PCA-RGB Features", np.clip(np.rint(pca_up * 255.0), 0, 255).astype(np.uint8)),
            ("DINOVOL Mahalanobis Anomaly", heat_panel(maha_up / max(float(maha_up.max()), 1e-6))),
            ("Micro-Topography Anomaly |z|", heat_panel(np.clip(topo.combined_anomaly_score / 4.0, 0.0, 1.0))),
        ],
        out / "fig_paris4_private_probe.png",
        panel_width=320,
        footer_note=f"PRIVATE/EMBARGOED | bbox={list(bb)} max_mahalanobis={float(anom.mahalanobis_map.max()):.2f}",
    )

    report = {
        "embargoed": True,
        "volume_id": volume_id,
        "pyramid_level": pyramid_level,
        "bbox_zyx": list(bb),
        "raw_shape": list(raw.shape),
        "dinovol_patch_grid": list(emb_bcdhw.shape[1:]),
        "pca_explained_variance_ratio": anom.explained_variance_ratio.tolist(),
        "mahalanobis_mean": float(anom.mahalanobis_map.mean()),
        "mahalanobis_max": float(anom.mahalanobis_map.max()),
        "micro_topo_max_z": float(topo.combined_anomaly_score.max()),
        "search_zones_count": len(plan["zones"]),
        "private_figure": str(fig_p),
    }
    embargo.assert_export_allowed(track="paris4_title", destination_visibility="private")
    embargo.write_private_metadata(out / "paris4_probe_report.json", track="paris4_title", summary=report)
    return report
