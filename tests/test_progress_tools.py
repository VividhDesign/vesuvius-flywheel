"""Tests and benchmarks for Genre 2: Monthly Progress Prize tooling."""

from __future__ import annotations

import numpy as np
import pytest

from vesuvius_flywheel.compliance import ComplianceFirewall, ComplianceViolationError
from vesuvius_flywheel.io.tifxyz import TifxyzSurface
from vesuvius_flywheel.progress import (
    ConsensusLabelDistiller,
    MultiSheetOptimizerConfig,
    compute_multi_teacher_consensus,
    detect_sheet_jumps,
    optimize_multisheet_stack,
    rescale_ink9um_prediction,
    run_all_progress_benchmarks,
)
from vesuvius_flywheel.progress.consensus_distiller import IGNORE_INDEX, align_2p4um_to_9p6um_grid


def test_consensus_distiller_precision_and_z_compliance(tmp_path):
    rescaled = rescale_ink9um_prediction(np.array([0.25, 0.5, 0.75]))
    assert np.allclose(rescaled, [0.0, 0.5, 1.0])

    pooled = align_2p4um_to_9p6um_grid(np.ones((16, 16, 16), dtype=np.float32) * 10.0)
    assert pooled.shape == (4, 4, 4) and np.allclose(pooled, 10.0)

    gt = np.zeros((32, 32), dtype=bool)
    gt[10:15, 10:22] = True
    rng = np.random.default_rng(1)
    t1 = np.clip(gt * 0.9 + rng.uniform(0, 0.7, (32, 32)), 0, 1)
    t2 = np.clip(gt * 0.9 + rng.uniform(0, 0.7, (32, 32)), 0, 1)
    t3 = np.clip(gt * 0.9 + rng.uniform(0, 0.7, (32, 32)), 0, 1)
    cons, sup, stats = compute_multi_teacher_consensus([t1, t2, t3], ink_threshold=0.65, bg_threshold=0.25)
    assert stats["overprediction_suppression_ratio"] >= 1.0
    assert (cons == IGNORE_INDEX).any()
    assert sup.shape == (32, 32)

    yy, xx = np.meshgrid(np.arange(32, dtype=np.float32), np.arange(32, dtype=np.float32), indexing="ij")
    surf = TifxyzSurface(xyz=np.stack([xx + 4.0, yy + 4.0, np.full_like(xx, 100.0)], axis=-1))

    fw = ComplianceFirewall()
    distiller = ConsensusLabelDistiller(fw)

    # Attempting to distill on reserved Z of GP scroll PHerc0826 must fail immediately
    bad_surf = TifxyzSurface(xyz=np.stack([xx + 4.0, yy + 4.0, np.full_like(xx, 11300.0)], axis=-1))
    with pytest.raises(ComplianceViolationError):
        distiller.distill_to_ome_zarr(
            out_dir=tmp_path / "bad",
            surface=bad_surf,
            teacher_probs_2d=[t1, t2, t3],
            origin_zyx=(11280, 0, 0),
            subvolume_shape_zyx=(32, 40, 40),
            scroll="PHerc0826",
            volume_id="20250821151701",
        )

    rep = distiller.distill_to_ome_zarr(
        out_dir=tmp_path / "good",
        surface=surf,
        teacher_probs_2d=[t1, t2, t3],
        origin_zyx=(84, 0, 0),
        subvolume_shape_zyx=(32, 40, 40),
        scroll="PHerc0826",
        volume_id="20250821151701",
    )
    assert rep.projected_ink_voxels > 0
    assert (tmp_path / "good" / "napari_vc3d_overlay.zarr" / "0").exists()
    assert (tmp_path / "good" / "distillation_report.json").is_file()


def test_sheet_jump_detector_and_multisheet_optimizer(tmp_path):
    h, w = 32, 32
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    xyz = np.stack([xx + 4.0, yy + 4.0, np.full((h, w), 16.0)], axis=-1)
    # Create a deliberate 5-voxel sheet jump in the center
    xyz[10:20, 10:20, 2] = 21.0
    surf = TifxyzSurface(xyz=xyz)
    ink_vol = np.zeros((32, 40, 40), dtype=np.float32)
    ink_vol[16, 6:34, 6:34] = 0.9
    rep = detect_sheet_jumps(surf, ink_vol, sheet_pitch_vox=5.0, out_dir=tmp_path / "jumps")
    assert rep.flagged_jump_vertices >= 60
    assert len(rep.candidates) >= 1
    assert (tmp_path / "jumps" / "vc3d_sheet_jumps.json").is_file()

    # Optimize intersecting sheets and verify barrier eliminates crossings
    z0 = np.full((24, 24), 12.0, dtype=np.float32)
    z1 = np.full((24, 24), 16.0, dtype=np.float32)
    z1[6:16, 6:16] = 11.5  # intersects s0!
    s0 = TifxyzSurface(xyz=np.stack([xx[:24, :24] + 4.0, yy[:24, :24] + 4.0, z0], axis=-1))
    s1 = TifxyzSurface(xyz=np.stack([xx[:24, :24] + 4.0, yy[:24, :24] + 4.0, z1], axis=-1))
    surf_field = np.zeros((32, 36, 36), dtype=np.float32)
    surf_field[12, :, :] = 1.0
    surf_field[16, :, :] = 1.0
    opt_surfs, metrics = optimize_multisheet_stack(
        [s0, s1],
        surf_field,
        config=MultiSheetOptimizerConfig(steps=100, lr=0.25, min_sheet_gap_vox=2.0, device="cpu"),
    )
    assert len(opt_surfs) == 2
    assert metrics["crossings_before"] > 0
    assert metrics["crossings_after"] < metrics["crossings_before"]


def test_progress_benchmarks_run(tmp_path):
    res = run_all_progress_benchmarks(tmp_path / "bench.json")
    assert res["dec_2026_consensus_distiller"]["consensus_precision"] >= res["dec_2026_consensus_distiller"]["single_teacher_precision"]
    assert res["dec_2026_consensus_distiller"]["speedup_x"] > 1.0
    assert res["jan_feb_2027_sheet_jump_detector"]["flagged_jump_vertices"] > 0
    assert res["mar_apr_2027_multisheet_optimizer"]["crossings_after"] <= res["mar_apr_2027_multisheet_optimizer"]["crossings_before"]
