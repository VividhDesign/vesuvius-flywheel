"""Tests for teacher adapters, Parquet target rasterization, canvas upsampling, and visualizations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from vesuvius_flywheel.compliance import ComplianceFirewall, ComplianceViolationError
from vesuvius_flywheel.ink3d.augment import TrainingAugmentPipeline3d
from vesuvius_flywheel.ink3d.parquet_targets import StosParquetIndex, TwoFacedParquetIndex
from vesuvius_flywheel.ink3d.teachers import (
    HecateTeacher,
    Ink9umTeacher,
    StosTeacher,
    robust_mad_normalize,
)
from vesuvius_flywheel.io.tifxyz import TifxyzSurface
from vesuvius_flywheel.viz import heat_panel, overlay_mask_on_ct, save_panel_figure


def test_robust_mad_normalize_preserves_zeros_and_scales_foreground():
    arr = np.zeros((4, 8, 8), dtype=np.float32)
    arr[1:3, 2:6, 2:6] = np.linspace(10.0, 200.0, 32, dtype=np.float32).reshape(2, 4, 4)
    norm = robust_mad_normalize(arr, lower=1.0, upper=99.0, nonzero=True)
    assert np.all(norm[arr == 0] == 0.0)
    fg = norm[arr != 0]
    assert abs(float(np.median(fg))) < 1e-4
    assert np.isfinite(norm).all()


def test_tifxyz_upsample_canvas_crop_avoids_sentinel_bleeding():
    mh, mw = 10, 10
    gy, gx = np.meshgrid(np.arange(mh, dtype=np.float32) * 2.0, np.arange(mw, dtype=np.float32) * 2.0, indexing="ij")
    xyz = np.stack([gx + 100.0, gy + 200.0, np.full_like(gx, 50.0)], axis=-1)
    xyz[5, 5] = -1.0  # Sentinel hole
    surf = TifxyzSurface(xyz=xyz, scale=(0.5, 0.5))
    cropped = surf.upsample_canvas_crop(canvas_y0=2, canvas_x0=2, canvas_h=12, canvas_w=12)
    assert cropped.shape == (12, 12)
    assert cropped.scale == (1.0, 1.0)
    # Corners adjacent to sentinel (5,5) must stay invalid (-1), intact corners interpolate cleanly
    assert np.allclose(cropped.xyz[0, 0], [102.0, 202.0, 50.0], atol=1e-4)
    # Row 5*2=10 in full canvas starts at local index 10-2=8 -> pixels near (8,8) hit invalid corner
    assert not bool(cropped.valid[8, 8])


def test_stos_and_two_faced_parquet_rasterization_and_firewall(tmp_path: Path):
    # Synthetic stos_ink_labels.parquet
    pts_type = pa.list_(pa.list_(pa.float32(), 3))
    stos_table = pa.table(
        {
            "scroll": pa.array(["PHerc1667", "PHerc1667"], type=pa.string()),
            "scribble_id": pa.array(["s1", "s2"], type=pa.string()),
            "label": pa.array(["ink", "no_ink"], type=pa.string()),
            "grown": pa.array([False, False], type=pa.bool_()),
            "parent_id": pa.array([None, None], type=pa.string()),
            "points_zyx": pa.array(
                [
                    [[40.0, 44.0, 48.0], [40.0, 44.0, 52.0]],
                    [[44.0, 56.0, 60.0], [44.0, 56.0, 64.0]],
                ],
                type=pts_type,
            ),
        }
    )
    stos_pq = tmp_path / "stos.parquet"
    pq.write_table(stos_table, stos_pq)

    tf_table = pa.table(
        {
            "group": pa.array(["scribble", "scribble"], type=pa.string()),
            "label": pa.array(["recto", "verso"], type=pa.string()),
            "winding": pa.array([0, 1], type=pa.int16()),
            "winding_pair": pa.array([None, None], type=pa.list_(pa.int16())),
            "points_zyx": pa.array(
                [
                    [[40.0, 44.0, 48.0]],
                    [[52.0, 44.0, 48.0]],
                ],
                type=pts_type,
            ),
            "touching": pa.array([None, None], type=pa.list_(pa.bool_())),
            "normals_zyx": pa.array(
                [
                    [[1.0, 0.0, 0.0]],
                    [[-1.0, 0.0, 0.0]],
                ],
                type=pts_type,
            ),
        }
    )
    tf_pq = tmp_path / "tf.parquet"
    pq.write_table(tf_table, tf_pq)

    fw = ComplianceFirewall()
    stos_idx = StosParquetIndex(stos_pq, firewall=fw)
    tf_idx = TwoFacedParquetIndex(tf_pq, firewall=fw)

    res_ink = stos_idx.rasterize_bbox(
        scroll="PHerc1667",
        volume_id="20251217075048",
        bbox_zyx=(8, 8, 8, 24, 24, 24),
        pyramid_level=2,  # divides level-0 coords by 4 -> (10,11,12), (11,14,15) inside [8,24)
    )
    assert res_ink["n_pos_pts"] == 2
    assert res_ink["n_neg_pts"] == 2
    assert res_ink["ink_target"][2, 3, 4] == 1.0  # (40/4-8, 44/4-8, 48/4-8) = (2, 3, 4)
    assert res_ink["ink_mask"][3, 6, 7] == 1.0 and res_ink["ink_target"][3, 6, 7] == 0.0

    res_tf = tf_idx.rasterize_bbox(bbox_zyx=(8, 8, 8, 24, 24, 24), pyramid_level=2)
    assert res_tf["surface_target"][2, 3, 4] == 1.0
    assert res_tf["recto_target"][2, 3, 4] == 1.0
    assert res_tf["verso_target"][5, 3, 4] == 1.0
    assert np.allclose(res_tf["normal_target"][:, 2, 3, 4], [1.0, 0.0, 0.0], atol=1e-5)
    assert res_tf["normal_mask"][0, 2, 3, 4] == 1.0

    # Augmentation pipeline must keep normal_mask (1 ch) and normal_target (3 ch) distinct cleanly
    aug = TrainingAugmentPipeline3d(seed=11, elastic_prob=1.0)
    raw = torch.rand(1, 16, 16, 16) * 100.0
    t_dict = {
        "ink_target": torch.from_numpy(res_ink["ink_target"][None]),
        "ink_mask": torch.from_numpy(res_ink["ink_mask"][None]),
        "surface_target": torch.from_numpy(res_tf["surface_target"][None]),
        "surface_mask": torch.from_numpy(res_tf["surface_mask"][None]),
        "recto_target": torch.from_numpy(res_tf["recto_target"][None]),
        "verso_target": torch.from_numpy(res_tf["verso_target"][None]),
        "rv_mask": torch.from_numpy(res_tf["rv_mask"][None]),
        "normal_target": torch.from_numpy(res_tf["normal_target"]),
        "normal_mask": torch.from_numpy(res_tf["normal_mask"]),
    }
    x_aug, y_aug = aug(raw, t_dict)
    assert y_aug["normal_target"].shape == (3, 16, 16, 16)
    assert y_aug["normal_mask"].shape == (1, 16, 16, 16)

    # Firewall must block training on reserved GP volume z >= 2/3 z_max
    with pytest.raises(ComplianceViolationError):
        stos_idx.rasterize_bbox(
            scroll="PHerc0125",
            volume_id="20250821151825",
            bbox_zyx=(14000, 0, 0, 14032, 32, 32),
            pyramid_level=0,
        )


def test_viz_save_panel_figure(tmp_path: Path):
    ct = np.random.default_rng(3).integers(0, 255, size=(64, 64), dtype=np.uint8)
    pr = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    ov = overlay_mask_on_ct(ct, mask_pos=pr > 0.7, mask_disputed=(pr > 0.4) & (pr <= 0.7), mask_bg=pr < 0.2)
    out = save_panel_figure([("CT", ct), ("Heat", heat_panel(pr)), ("Overlay", ov)], tmp_path / "panel.png", footer_note="test")
    assert out.exists() and out.stat().st_size > 500


def test_cached_official_teachers_load_and_forward_when_present():
    """Verify strict checkpoint load & inference if pinned weights are present locally."""
    ckpt_root = Path("checkpoints")
    if not (ckpt_root / "models--scrollprize--stos").exists():
        pytest.skip("Cached HuggingFace teacher weights not present")
    rng = np.random.default_rng(0)
    raw = rng.integers(10, 200, size=(32, 32, 32), dtype=np.uint8)
    slab = rng.integers(10, 200, size=(20, 64, 64), dtype=np.uint8)

    stos = StosTeacher.from_pinned(cache_dir=ckpt_root, device="cpu")
    p_s = stos.predict_volume(raw, step=32)
    assert p_s.shape == (32, 32, 32) and 0.0 <= float(p_s.min()) <= float(p_s.max()) <= 1.0

    ink42 = Ink9umTeacher.from_pinned(seed=42, cache_dir=ckpt_root, device="cpu")
    p_i = ink42.predict_surface_volume(slab, stride=64)
    assert p_i.shape == (64, 64) and 0.0 <= float(p_i.min()) <= float(p_i.max()) <= 1.0

    hec = HecateTeacher.from_pinned(cache_dir=ckpt_root, device="cpu", purpose="eval_inspection")
    p_h = hec.predict_surface_volume(slab, stride=32)
    assert p_h.shape == (64, 64) and 0.0 <= float(p_h.min()) <= float(p_h.max()) <= 1.0
