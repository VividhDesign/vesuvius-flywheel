"""Jan/Feb 2027 Deliverable: 3D Ink-Guided Sheet-Jump Detector for VC3D & lasagna."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label as cc_label

from vesuvius_flywheel.io.tifxyz import TifxyzSurface


@dataclass(frozen=True)
class SheetJumpCandidate:
    component_id: int
    row_range: tuple[int, int]
    col_range: tuple[int, int]
    center_zyx: tuple[float, float, float]
    area_vertices: int
    severity: float
    reason: str


@dataclass
class SheetJumpReport:
    surface_uuid: str
    total_valid_vertices: int
    flagged_jump_vertices: int
    jump_fraction: float
    candidates: list[SheetJumpCandidate]
    jump_mask_hw: np.ndarray


def detect_sheet_jumps(
    surface: TifxyzSurface,
    ink_3d_prob: np.ndarray,
    *,
    recto_normal_field_zyx: np.ndarray | None = None,
    sheet_pitch_vox: float = 4.0,
    normal_angle_thresh_deg: float = 35.0,
    ink_break_thresh: float = 0.25,
    min_component_vertices: int = 6,
    out_dir: str | Path | None = None,
) -> SheetJumpReport:
    """Detect where a traced tifxyz mesh jumps to an adjacent papyrus winding.

    Combines three complementary cues:
    1) Local mesh normal discontinuity / divergence from the 3D predicted recto normal field.
    2) Broken intercolumnia / ink drop on the traced sheet accompanied by high ink on an
       adjacent normal-offset slab (`±sheet_pitch_vox`).
    3) Sudden local step-size spikes across adjacent grid quads.
    """
    h, w = surface.shape
    valid = surface.valid
    mesh_normals_zyx = surface.compute_normals_xyz()[..., ::-1]

    # 1. Mesh self-normal discontinuity between neighboring grid cells
    normal_div = np.zeros((h, w), dtype=np.float32)
    cos_thresh = float(np.cos(np.deg2rad(normal_angle_thresh_deg)))
    if h >= 2:
        dot_u = np.sum(mesh_normals_zyx[1:, :] * mesh_normals_zyx[:-1, :], axis=-1)
        vu = valid[1:, :] & valid[:-1, :]
        jump_u = vu & (dot_u < cos_thresh)
        normal_div[1:, :] = np.maximum(normal_div[1:, :], jump_u.astype(np.float32))
        normal_div[:-1, :] = np.maximum(normal_div[:-1, :], jump_u.astype(np.float32))
    if w >= 2:
        dot_v = np.sum(mesh_normals_zyx[:, 1:] * mesh_normals_zyx[:, :-1], axis=-1)
        vv = valid[:, 1:] & valid[:, :-1]
        jump_v = vv & (dot_v < cos_thresh)
        normal_div[:, 1:] = np.maximum(normal_div[:, 1:], jump_v.astype(np.float32))
        normal_div[:, :-1] = np.maximum(normal_div[:, :-1], jump_v.astype(np.float32))

    # Optional external recto normal field agreement check
    if recto_normal_field_zyx is not None:
        sampled_nrm, valid_nrm = [], []
        for c in range(3):
            slab, vmask = surface.sample_volume_slab(recto_normal_field_zyx[c], offsets=(0.0,))
            sampled_nrm.append(slab[0])
            valid_nrm.append(vmask[0])
        pred_nrm = np.stack(sampled_nrm, axis=-1)
        pred_norm_len = np.linalg.norm(pred_nrm, axis=-1, keepdims=True).clip(min=1e-6)
        pred_nrm = pred_nrm / pred_norm_len
        dot_ext = np.abs(np.sum(mesh_normals_zyx * pred_nrm, axis=-1))
        ext_ok = valid & valid_nrm[0]
        ext_jump = ext_ok & (dot_ext < cos_thresh)
        normal_div = np.maximum(normal_div, ext_jump.astype(np.float32))

    # 2. Ink continuity check: compare on-sheet ink (offset=0) vs neighbor windings (±sheet_pitch_vox)
    offsets = (-float(sheet_pitch_vox), 0.0, float(sheet_pitch_vox))
    slab, v_slab = surface.sample_volume_slab(ink_3d_prob, offsets=offsets)
    on_ink = slab[1]
    adj_ink = np.maximum(slab[0], slab[2])
    both_valid = valid & v_slab[1] & (v_slab[0] | v_slab[2])
    # Off-sheet adjacent winding carries clear ink while traced sheet drops near zero
    ink_shift_score = np.where(both_valid, np.maximum(0.0, adj_ink - on_ink), 0.0)
    ink_jump = ink_shift_score > float(ink_break_thresh)

    # 3. Local geometric step-spike across adjacent grid quads (sheet jump tears grid spacing)
    step_spike = np.zeros((h, w), dtype=bool)
    if w >= 2:
        dv_dist = np.linalg.norm(surface.xyz[:, 1:] - surface.xyz[:, :-1], axis=-1)
        vv = valid[:, 1:] & valid[:, :-1]
        if np.any(vv):
            med = float(np.median(dv_dist[vv]))
            bad_v = vv & (dv_dist > max(2.5 * med, med + 3.0))
            step_spike[:, 1:] |= bad_v
            step_spike[:, :-1] |= bad_v
    if h >= 2:
        du_dist = np.linalg.norm(surface.xyz[1:, :] - surface.xyz[:-1, :], axis=-1)
        vu = valid[1:, :] & valid[:-1, :]
        if np.any(vu):
            med = float(np.median(du_dist[vu]))
            bad_u = vu & (du_dist > max(2.5 * med, med + 3.0))
            step_spike[1:, :] |= bad_u
            step_spike[:-1, :] |= bad_u

    # Flag vertices where geometric discontinuity OR ink shift signals a sheet jump
    jump_mask = valid & ((normal_div > 0.5) | ink_jump | step_spike)
    labeled, n_comp = cc_label(jump_mask, structure=np.ones((3, 3), dtype=int))

    candidates: list[SheetJumpCandidate] = []
    for cid in range(1, int(n_comp) + 1):
        ys, xs = np.where(labeled == cid)
        if len(ys) < int(min_component_vertices):
            jump_mask[labeled == cid] = False
            continue
        pts_zyx = surface.zyx[ys, xs]
        center = tuple(float(v) for v in pts_zyx.mean(axis=0))
        has_ink = bool(ink_jump[ys, xs].any())
        has_nrm = bool((normal_div[ys, xs] > 0.5).any())
        reason_parts = []
        if has_ink:
            reason_parts.append("ink_winding_shift")
        if has_nrm:
            reason_parts.append("recto_normal_discontinuity")
        if step_spike[ys, xs].any():
            reason_parts.append("quad_step_spike")
        severity = float(
            np.mean(ink_shift_score[ys, xs]) + 0.5 * np.mean(normal_div[ys, xs]) + 0.3 * float(step_spike[ys, xs].mean())
        )
        candidates.append(
            SheetJumpCandidate(
                component_id=cid,
                row_range=(int(ys.min()), int(ys.max()) + 1),
                col_range=(int(xs.min()), int(xs.max()) + 1),
                center_zyx=(center[0], center[1], center[2]),
                area_vertices=int(len(ys)),
                severity=severity,
                reason="+".join(reason_parts) or "geometric_anomaly",
            )
        )

    candidates.sort(key=lambda c: c.severity, reverse=True)
    n_valid = int(valid.sum())
    n_flagged = int(jump_mask.sum())
    report = SheetJumpReport(
        surface_uuid=surface.uuid,
        total_valid_vertices=n_valid,
        flagged_jump_vertices=n_flagged,
        jump_fraction=float(n_flagged) / max(1, n_valid),
        candidates=candidates,
        jump_mask_hw=jump_mask,
    )

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        Image.fromarray((jump_mask.astype(np.uint8) * 255)).save(out / "sheet_jump_mask.tif")
        payload = {
            "surface_uuid": report.surface_uuid,
            "total_valid_vertices": report.total_valid_vertices,
            "flagged_jump_vertices": report.flagged_jump_vertices,
            "jump_fraction": report.jump_fraction,
            "candidates": [asdict(c) for c in report.candidates],
        }
        (out / "vc3d_sheet_jumps.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return report
