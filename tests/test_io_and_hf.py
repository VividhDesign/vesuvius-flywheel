"""Tests for OpenDataCatalog, OME-Zarr pyramid I/O, tifxyz meshes, and HF pinned manifest."""

from __future__ import annotations

import numpy as np

from vesuvius_flywheel.compliance import ComplianceFirewall, ComplianceViolationError
from vesuvius_flywheel.io import (
    OpenDataCatalog,
    TifxyzSurface,
    load_weights_manifest,
    read_ome_zarr_crop,
    read_tifxyz,
    sha256_file,
    write_ome_zarr_pyramid,
    write_tifxyz,
)


def test_catalog_and_weights_manifest():
    cat = OpenDataCatalog()
    assert len(cat.grand_prize_volumes()) == 13
    assert len(cat.first_letters_volumes()) == 17
    p4 = cat.get_volume("PHercParis4", "20260411134726")
    assert p4.pixel_size_um == 2.4
    assert p4.shape_zyx == (75784, 32693, 32693)

    manifest = load_weights_manifest()
    assert "scrollprize/dinovol_v2_ps8_with_paris4_352500" in manifest
    assert manifest["scrollprize/stos"]["files"]["stos-25.57m-linear-fs4.pt"]["sha256"].startswith("6f6e11")


def test_ome_zarr_pyramid_roundtrip_and_firewall(tmp_path):
    vol = (np.arange(32 * 32 * 32, dtype=np.uint8).reshape(32, 32, 32) % 200)
    zpath = write_ome_zarr_pyramid(
        tmp_path / "PHerc0125_20250821151825.zarr",
        vol,
        voxel_size_um=9.362,
        chunks=(16, 16, 16),
        num_levels=3,
    )
    crop = read_ome_zarr_crop(zpath, (4, 4, 4, 20, 20, 20), level=0)
    assert np.array_equal(crop, vol[4:20, 4:20, 4:20])

    # Level 1 downsampled shape should be (16, 16, 16)
    crop_l1 = read_ome_zarr_crop(zpath, (0, 0, 0, 16, 16, 16), level=1)
    assert crop_l1.shape == (16, 16, 16)

    # Firewall integrated into OmeZarrVolume.read_bbox
    fw = ComplianceFirewall()
    try:
        read_ome_zarr_crop(
            zpath,
            (13900, 0, 0, 13964, 64, 64),
            scroll="PHerc0125",
            volume_id="20250821151825",
            purpose="train",
            firewall=fw,
        )
        raise AssertionError("Expected ComplianceViolationError")
    except ComplianceViolationError:
        pass


def test_tifxyz_roundtrip_normals_and_sampling(tmp_path):
    h, w = 16, 20
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    xyz = np.stack([xx * 2.0 + 4.0, yy * 2.0 + 4.0, np.full_like(xx, 10.0)], axis=-1)
    surf = TifxyzSurface(xyz=xyz, scale=(0.5, 0.5), source="test")
    tdir = write_tifxyz(tmp_path / "seg_01", surf, voxel_size_um=9.0)
    loaded = read_tifxyz(tdir)
    assert loaded.shape == (h, w)
    assert np.allclose(loaded.xyz, surf.xyz)

    normals = loaded.compute_normals_xyz()
    # Flat Z=10 plane in XY should have normal parallel to ±Z axis
    assert np.allclose(np.abs(normals[1:-1, 1:-1, 2]), 1.0, atol=1e-4)

    metrics = loaded.isometric_distortion_metrics(target_step_vox=2.0)
    assert metrics["stretch_cv"] < 1e-4
    assert metrics["mean_abs_cos_shear"] < 1e-4

    vol = np.zeros((24, 48, 48), dtype=np.float32)
    vol[10, :, :] = 255.0
    slab, valid = loaded.sample_volume_slab(vol, offsets=[-1.0, 0.0, 1.0])
    assert slab.shape == (3, h, w)
    assert valid[1].all()
    assert np.allclose(slab[1], 255.0, atol=1e-3)
    assert np.allclose(slab[0], 0.0, atol=1e-3)


def test_sha256_file(tmp_path):
    p = tmp_path / "blob.bin"
    p.write_bytes(b"vesuvius")
    digest = sha256_file(p)
    assert len(digest) == 64
