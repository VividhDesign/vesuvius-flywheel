"""Tests for Genre 3: First Letters 17-scroll triage, hotspots, 3-arch verification, and submission builder."""

from __future__ import annotations

import numpy as np
import pytest

from vesuvius_flywheel.compliance import SpatialHoldoutGuard, SpatialOverlapError, SpatialRegion3D
from vesuvius_flywheel.first_letters import (
    build_first_letters_submission,
    detect_ink_hotspots,
    estimate_slice_quality_metrics,
    triage_first_letters_scrolls,
    verify_hotspot_multi_architecture,
)
from vesuvius_flywheel.io.tifxyz import TifxyzSurface


def test_triage_17_scrolls_and_slice_quality():
    h, w = 128, 128
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    r = np.sqrt((yy - 64.0) ** 2 + (xx - 64.0) ** 2)
    clean_spiral = np.sin(r * 0.9) * 50.0 + 120.0
    qm_clean = estimate_slice_quality_metrics(clean_spiral)
    assert qm_clean["layer_separation_clarity"] > 0.2

    ranked = triage_first_letters_scrolls(slice_samples={"PHerc0800": clean_spiral})
    assert len(ranked) == 17
    assert ranked[0].rank == 1
    assert ranked[0].triage_score >= ranked[-1].triage_score


def test_4cm2_hotspots_and_multi_arch_verification(tmp_path):
    vol = np.zeros((32, 96, 96), dtype=np.float32)
    # Create periodic horizontal Greek lines at z=16
    for y in range(20, 76, 8):
        vol[15:18, y : y + 2, 24:72] = 0.92
    hotspots = detect_ink_hotspots(vol, voxel_size_um=900.0, prob_threshold=0.5, min_voxels=30)
    assert len(hotspots) >= 1
    assert hotspots[0].rank == 1
    assert hotspots[0].spatial_periodicity > 0.05

    # Multi-architecture verification + raw CT crackle modulation
    m1 = np.zeros((64, 64), dtype=np.float32)
    m2 = np.zeros((64, 64), dtype=np.float32)
    m3 = np.zeros((64, 64), dtype=np.float32)
    ct = np.full((64, 64), 100.0, dtype=np.float32)
    m1[16:40:6, 16:48] = 0.85
    m2[16:40:6, 16:48] = 0.82
    m3[16:40:6, 16:48] = 0.88
    # Add real crackle contrast in CT where all 3 agree
    rng = np.random.default_rng(3)
    ct[16:40:6, 16:48] += rng.choice([-40.0, 50.0], size=ct[16:40:6, 16:48].shape)
    ver = verify_hotspot_multi_architecture(
        ink_3d_sampled_hw=m1,
        ink_9um_multiwindow_hw=m2,
        hecate_slab_hw=m3,
        ct_surface_slice_hw=ct,
    )
    assert ver.verified
    assert ver.ct_crackle_modulation_ratio > 1.2

    # Build submission package + enforce spatial holdout non-overlap
    yy, xx = np.meshgrid(np.arange(64, dtype=np.float32), np.arange(64, dtype=np.float32), indexing="ij")
    surf = TifxyzSurface(xyz=np.stack([xx + 100.0, yy + 100.0, np.full((64, 64), 500.0)], axis=-1))
    holdout = SpatialHoldoutGuard(
        [SpatialRegion3D("PHerc0800", "20250521135224", 10, 10, 10, 50, 50, 50, label="train_patch")]
    )
    manifest = build_first_letters_submission(
        out_dir=tmp_path / "fl_sub",
        scroll="PHerc0800",
        volume_id="20250521135224",
        mesh_name="hotspot_01",
        surface=surf,
        ct_fiber_hw=ct,
        ink_prob_hw=ver.consensus_map_hw,
        voxel_size_um=8.64,
        holdout_guard=holdout,
        kfold_validation_metrics={"mean_dice": 0.78, "folds": 5},
        row_baselines_y=[18, 24, 30],
        letter_boxes_yx=[(14, 16, 20, 22)],
    )
    assert (tmp_path / "fl_sub" / "hotspot_01.tifxyz" / "meta.json").is_file()
    assert (tmp_path / "fl_sub" / "hotspot_01.png").is_file()
    assert manifest["holdout_overlap_verified"]

    # Confirm overlap with training patch raises SpatialOverlapError
    bad_surf = TifxyzSurface(xyz=np.stack([xx + 10.0, yy + 10.0, np.full((64, 64), 25.0)], axis=-1))
    with pytest.raises(SpatialOverlapError):
        build_first_letters_submission(
            out_dir=tmp_path / "fl_bad",
            scroll="PHerc0800",
            volume_id="20250521135224",
            mesh_name="bad",
            surface=bad_surf,
            ct_fiber_hw=ct,
            ink_prob_hw=ver.consensus_map_hw,
            voxel_size_um=8.64,
            holdout_guard=holdout,
            kfold_validation_metrics={"mean_dice": 0.78},
        )
