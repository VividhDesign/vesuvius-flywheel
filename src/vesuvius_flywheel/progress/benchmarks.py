"""Reproducible benchmark suite for Genre 2 Monthly Progress Prize submissions."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from vesuvius_flywheel.compliance.firewall import ComplianceFirewall
from vesuvius_flywheel.io.tifxyz import TifxyzSurface
from vesuvius_flywheel.progress.consensus_distiller import ConsensusLabelDistiller
from vesuvius_flywheel.progress.multisheet_optimizer import MultiSheetOptimizerConfig, optimize_multisheet_stack
from vesuvius_flywheel.progress.sheet_jump_detector import detect_sheet_jumps


def _naive_sequential_backproject(
    surface: TifxyzSurface,
    consensus_2d: np.ndarray,
    subvolume_shape: tuple[int, int, int],
) -> np.ndarray:
    d, h, w = subvolume_shape
    out = np.full((d, h, w), 255, dtype=np.uint8)
    normals_zyx = surface.compute_normals_xyz()[..., ::-1]
    sh, sw = surface.shape
    for r in range(sh):
        for c in range(sw):
            if not surface.valid[r, c]:
                continue
            val = int(consensus_2d[r, c])
            if val == 255:
                continue
            p = surface.zyx[r, c]
            n = normals_zyx[r, c]
            for off in (-1.0, -0.5, 0.0, 0.5, 1.0):
                z, y, x = int(round(p[0] + off * n[0])), int(round(p[1] + off * n[1])), int(round(p[2] + off * n[2]))
                if 0 <= z < d and 0 <= y < h and 0 <= x < w:
                    out[z, y, x] = val
    return out


def run_all_progress_benchmarks(out_json_path: str | Path | None = None) -> dict[str, Any]:
    """Run quantitative benchmarks across all 3 Progress Prize tools."""
    rng = np.random.default_rng(42)
    h, w = 96, 96
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    xyz = np.stack([xx + 8.0, yy + 8.0, np.full_like(xx, 24.0)], axis=-1)
    surf = TifxyzSurface(xyz=xyz, scale=(1.0, 1.0))

    # Ground truth ink pattern + noisy over-predicting 2.5D teachers (each teacher has ~2.5x false positives)
    gt = np.zeros((h, w), dtype=bool)
    gt[20:76:8, 20:76] = True
    t1 = np.clip(gt.astype(np.float32) * 0.9 + rng.uniform(0.0, 0.78, size=(h, w)).astype(np.float32) * (rng.random((h, w)) < 0.12), 0.0, 1.0)
    t2 = np.clip(gt.astype(np.float32) * 0.9 + rng.uniform(0.0, 0.78, size=(h, w)).astype(np.float32) * (rng.random((h, w)) < 0.12), 0.0, 1.0)
    t3 = np.clip(gt.astype(np.float32) * 0.9 + rng.uniform(0.0, 0.78, size=(h, w)).astype(np.float32) * (rng.random((h, w)) < 0.12), 0.0, 1.0)
    # Give true ink pixels confident signal across all 3 teachers with small jitter
    for t in (t1, t2, t3):
        t[gt] = np.clip(0.85 + rng.normal(0.0, 0.05, size=int(gt.sum())).astype(np.float32), 0.68, 1.0)

    # Benchmark Dec 2026 Distiller (naive vs vectorized)
    t_naive0 = time.perf_counter()
    _naive_sequential_backproject(surf, (t1 >= 0.65).astype(np.uint8), (48, 112, 112))
    naive_s = max(time.perf_counter() - t_naive0, 1e-6)

    fw = ComplianceFirewall()
    distiller = ConsensusLabelDistiller(fw)
    t_vec0 = time.perf_counter()
    from vesuvius_flywheel.progress.consensus_distiller import compute_multi_teacher_consensus

    cons, _, c_stats = compute_multi_teacher_consensus([t1, t2, t3], ink_threshold=0.65, bg_threshold=0.25)
    ink_3d, _, _ = distiller.backproject_surface_consensus_vectorized(
        surface=surf,
        consensus_2d=cons,
        origin_zyx=(0, 0, 0),
        subvolume_shape_zyx=(48, 112, 112),
        scroll="PHerc0139",
        volume_id="20250728140407",
    )
    vec_s = max(time.perf_counter() - t_vec0, 1e-6)

    single_prec = float((gt & (t1 >= 0.65)).sum()) / max(1, int((t1 >= 0.65).sum()))
    cons_pred = cons == 1
    cons_prec = float((gt & cons_pred).sum()) / max(1, int(cons_pred.sum()))

    # Benchmark Jan/Feb 2027 Sheet-Jump Detector
    jumped_xyz = xyz.copy()
    jumped_xyz[36:56, 36:56, 2] = 30.0  # 6-voxel jump onto adjacent sheet
    jumped_surf = TifxyzSurface(xyz=jumped_xyz, scale=(1.0, 1.0))
    ink_vol = np.zeros((48, 112, 112), dtype=np.float32)
    ink_vol[24, 20:90, 20:90] = 0.9
    jump_rep = detect_sheet_jumps(jumped_surf, ink_vol, sheet_pitch_vox=6.0)

    # Benchmark Mar/Apr 2027 Multi-Sheet GPU/Vectorized Optimizer
    s0 = TifxyzSurface(xyz=np.stack([xx[:32, :32] + 4.0, yy[:32, :32] + 4.0, np.full((32, 32), 16.0)], axis=-1))
    # Initialize sheet 1 intersecting sheet 0 at z=16.5 (violates min_gap=2.5!)
    z1 = np.full((32, 32), 19.0, dtype=np.float32)
    z1[8:20, 8:20] = 15.5
    s1 = TifxyzSurface(xyz=np.stack([xx[:32, :32] + 4.0, yy[:32, :32] + 4.0, z1], axis=-1))
    surf_field = np.zeros((40, 48, 48), dtype=np.float32)
    surf_field[16, :, :] = 1.0
    surf_field[20, :, :] = 1.0
    _, opt_metrics = optimize_multisheet_stack(
        [s0, s1],
        surf_field,
        config=MultiSheetOptimizerConfig(steps=60, lr=0.2, min_sheet_gap_vox=2.5, device="cpu"),
    )

    results = {
        "dec_2026_consensus_distiller": {
            "naive_seconds": naive_s,
            "vectorized_seconds": vec_s,
            "speedup_x": naive_s / vec_s,
            "single_teacher_precision": single_prec,
            "consensus_precision": cons_prec,
            "consensus_stats": c_stats,
            "projected_ink_voxels": int((ink_3d == 1).sum()),
        },
        "jan_feb_2027_sheet_jump_detector": {
            "flagged_jump_vertices": jump_rep.flagged_jump_vertices,
            "num_candidates": len(jump_rep.candidates),
            "top_candidate_reason": jump_rep.candidates[0].reason if jump_rep.candidates else None,
        },
        "mar_apr_2027_multisheet_optimizer": opt_metrics,
    }
    if out_json_path is not None:
        out = Path(out_json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
