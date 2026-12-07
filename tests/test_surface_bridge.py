"""Tests for the 3D -> surface bridge (evaluation.surface_bridge) and the bridge-ink3d CLI. All synthetic."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

from vesuvius_flywheel.cli import main
from vesuvius_flywheel.compliance import ComplianceFirewall, ComplianceViolationError
from vesuvius_flywheel.evaluation.surface_bridge import (
    bridge_surface,
    choose_tiles,
    parse_volume_ref,
    render_grid,
    render_size,
    vertex_normals,
)
from vesuvius_flywheel.io.tifxyz import TifxyzSurface

S = 0.25  # grid cells per render pixel, as in the PHerc1447 surfaces


def plane(h: int, w: int, *, z: float = 50.0, tilt: float = 0.0, x0: float = 100.0, y0: float = 200.0) -> TifxyzSurface:
    """Vertex (i, j) at x = x0 + 2j, y = y0 + 3i, z = z + tilt * j. Normal of the flat plane is +z."""
    i, j = np.mgrid[0:h, 0:w].astype(np.float32)
    return TifxyzSurface(xyz=np.stack([x0 + 2 * j, y0 + 3 * i, z + tilt * j], axis=-1), scale=(S, S))


class FakeVolume:
    def __init__(self, data: np.ndarray) -> None:
        self.data = data
        self.shape = data.shape
        self.reads: list[tuple[tuple[int, ...], str]] = []

    def read_bbox(self, bbox_zyx, *, purpose: str = "eval_inspection", fill_value: int = 0) -> np.ndarray:
        z0, y0, x0, z1, y1, x1 = bbox_zyx
        self.reads.append((tuple(bbox_zyx), purpose))
        return self.data[z0:z1, y0:y1, x0:x1].copy()


class ZeroVolume:
    """Lazy stand-in with the PHerc1447 shape; returns zeros."""

    shape = (24297, 8343, 8343)

    def __init__(self) -> None:
        self.reads: list[tuple[int, ...]] = []

    def read_bbox(self, bbox_zyx, *, purpose: str = "eval_inspection", fill_value: int = 0) -> np.ndarray:
        self.reads.append(tuple(bbox_zyx))
        z0, y0, x0, z1, y1, x1 = bbox_zyx
        return np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint8)


class SpyFirewall(ComplianceFirewall):
    def __init__(self) -> None:
        super().__init__()
        self.checked: list[tuple[tuple[int, ...], str]] = []

    def check_bbox(self, **kw):  # type: ignore[override]
        self.checked.append((tuple(kw["bbox_zyx"]), kw["purpose"]))
        return super().check_bbox(**kw)


def identity(crop: np.ndarray) -> np.ndarray:
    return crop.astype(np.float32) / 255.0


def inky_volume() -> np.ndarray:
    """Ink on one voxel layer at z = 53 (3 voxels above the z = 50 plane, along +z), only where x < 120."""
    data = np.zeros((128, 256, 256), np.uint8)
    data[53, :, :120] = 255
    return data


OFFS = np.arange(-6, 7, dtype=np.float32)
WIN = {"above": ("max", 2.0, 4.0), "below": ("max", -4.0, -2.0), "mean": ("mean", -6.0, 6.0)}


def test_render_grid_plane_uses_pixel_centres():
    s = plane(8, 10)
    assert render_size(s) == (32, 40)
    xyz, nrm, ok = render_grid(s, 0, 0, 32, 40)
    r, c = np.mgrid[0:32, 0:40]
    gy, gx = (r + 0.5) * S, (c + 0.5) * S
    assert np.array_equal(ok, (gy <= 7) & (gx <= 9))
    np.testing.assert_allclose(xyz[..., 0][ok], (100 + 2 * gx)[ok], atol=1e-4)
    np.testing.assert_allclose(xyz[..., 1][ok], (200 + 3 * gy)[ok], atol=1e-4)
    np.testing.assert_allclose(xyz[..., 2][ok], 50.0, atol=1e-5)
    np.testing.assert_allclose(nrm[ok], np.broadcast_to([0.0, 0.0, 1.0], nrm[ok].shape), atol=1e-6)
    assert (xyz[~ok] == -1).all() and (nrm[~ok] == 0).all()
    # a window of the canvas is the same as the matching slice of the full render
    xyz2, nrm2, ok2 = render_grid(s, 5, 7, 10, 12)
    np.testing.assert_array_equal(xyz2, xyz[5:15, 7:19])
    np.testing.assert_array_equal(ok2, ok[5:15, 7:19])


def test_vertex_normals_ignore_invalid_border():
    xyz = plane(6, 7, tilt=1.0).xyz.copy()  # z rises 1 voxel per column
    xyz[0] = -1.0
    xyz[:, 0] = -1.0
    s = TifxyzSurface(xyz=xyz, scale=(S, S))
    n, ok = vertex_normals(s)
    assert np.array_equal(ok, s.valid)
    expected = np.array([-1.0, 0.0, 2.0]) / np.sqrt(5.0)  # cross(d/dcol, d/drow) = (-3, 0, 6)
    np.testing.assert_allclose(n[ok], np.broadcast_to(expected, n[ok].shape), atol=1e-6)
    assert (n[~ok] == 0).all()


def _run(tile: int, max_voxels: int):
    s = plane(16, 24)
    canvas = render_size(s)
    vol = FakeVolume(inky_volume())
    fw = SpyFirewall()
    res = bridge_surface(
        s,
        vol,
        identity,
        tiles=choose_tiles(canvas, tile, None),
        tile=tile,
        firewall=fw,
        scroll=None,
        volume_id=None,
        offsets=OFFS,
        windows=WIN,
        margin=4,
        max_voxels=max_voxels,
    )
    return res, vol, fw


def test_bridge_offset_sign_windows_and_coverage():
    res, vol, fw = _run(32, 48_000_000)
    assert res["maps"]["above"].shape == (64, 96)
    cov = res["coverage"]
    r, c = np.mgrid[0:64, 0:96]
    assert np.array_equal(cov, ((r + 0.5) * S <= 15) & ((c + 0.5) * S <= 23))
    above, below, mean = res["maps"]["above"], res["maps"]["below"], res["maps"]["mean"]
    inky, clean = cov & (c <= 37), cov & (c >= 40)  # x = 100.25 + 0.5c; ink stops at x = 120
    assert (above[inky] == 255).all() and (above[clean] == 0).all()
    assert (below[cov] == 0).all()  # ink is on the +normal side only
    assert (mean[inky] == round(255 / 13)).all()  # 1 of 13 offsets hits the ink layer
    for m in res["maps"].values():
        assert (m[~cov] == 0).all()
    # every crop is firewall-checked as teacher_inference, and checked before it is read
    assert fw.checked == vol.reads
    assert {p for _, p in fw.checked} == {"teacher_inference"}
    assert len(res["tiles"]) == 6 and sum(t.covered_px for t in res["tiles"]) == int(cov.sum())


def test_bridge_splits_large_crops_without_changing_maps():
    whole, _, _ = _run(64, 48_000_000)
    split, _, _ = _run(64, 1)
    assert len(whole["tiles"]) == 2  # 64x64 and 64x32
    assert len(split["tiles"]) == 5  # the 64x64 tile became four 32x32 tiles
    for name in WIN:
        np.testing.assert_array_equal(split["maps"][name], whole["maps"][name])
    np.testing.assert_array_equal(split["coverage"], whole["coverage"])


@pytest.mark.parametrize(
    "z, allowed",
    [
        (15000.0, True),  # well below the 15942 training limit
        (15900.0, False),  # surface below the limit, but normals + margin reach past it
        (16300.0, False),  # inside the reserved top third (cutoff 16198)
    ],
)
def test_bridge_refuses_pherc1447_reserved_region(z: float, allowed: bool):
    s = plane(8, 8, z=z, x0=4000.0, y0=4000.0)
    vol = ZeroVolume()
    kw = dict(
        tiles=[(0, 0)],
        tile=32,
        firewall=ComplianceFirewall(),
        scroll="PHerc1447",
        volume_id="20250521151220",
    )
    zeros = lambda crop: np.zeros(crop.shape, np.float32)  # noqa: E731
    if allowed:
        res = bridge_surface(s, vol, zeros, **kw)
        assert res["coverage"].any() and len(vol.reads) == 1
        assert vol.reads[0][3] <= 15942
    else:
        with pytest.raises(ComplianceViolationError):
            bridge_surface(s, vol, zeros, **kw)
        assert vol.reads == []  # refused before any voxel was read


def test_choose_tiles_mask_fill_seed_and_cap():
    mask = np.zeros((100, 100), np.uint8)
    mask[:, :60] = 255
    full = choose_tiles((100, 100), 25, None, mask=mask)
    assert full == [(y, x) for y in (0, 25, 50, 75) for x in (0, 25)]  # x=50 tiles are only 40% inside
    loose = choose_tiles((100, 100), 25, None, mask=mask, min_fill=0.3)
    assert loose == [(y, x) for y in (0, 25, 50, 75) for x in (0, 25, 50)]
    a = choose_tiles((100, 100), 25, 3, mask=mask, seed=1)
    assert a == choose_tiles((100, 100), 25, 3, mask=mask, seed=1)
    assert len(a) == 3 and a == sorted(a) and set(a) <= set(full)
    assert choose_tiles((100, 100), 25, 50, mask=mask) == full
    assert len(choose_tiles((100, 100), 25, None)) == 16
    with pytest.raises(ValueError, match="mask shape"):
        choose_tiles((100, 100), 25, 2, mask=mask[:50])


def test_parse_volume_ref():
    ref = "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr"
    assert parse_volume_ref(ref) == ("PHerc1447", "20250521151220")
    assert parse_volume_ref("/" + ref + "/") == ("PHerc1447", "20250521151220")
    with pytest.raises(ValueError):
        parse_volume_ref("PHerc1447/20250521151220.zarr")


def _save(path: Path, arr: np.ndarray) -> Path:
    Image.fromarray(arr).save(path)
    return path


def test_score_ink_coverage_restricts_pixels(tmp_path: Path):
    labels = np.zeros((64, 64), np.uint8)
    labels[:, :32] = 255
    pred = np.where(labels > 0, 255, 0).astype(np.uint8)
    pred[32:] = 255 - pred[32:]  # right on the top half, inverted on the bottom half
    cov = np.zeros((64, 64), np.uint8)
    cov[:32] = 255
    p = {k: _save(tmp_path / f"{k}.png", v) for k, v in dict(labels=labels, mask=np.full_like(labels, 255), pred=pred, cov=cov).items()}
    base = ["score-ink", str(p["labels"]), str(p["mask"]), f"pred={p['pred']}", "--tile", "16", "--boot", "50"]
    runner = CliRunner()
    r1 = runner.invoke(main, base + ["--json-out", str(tmp_path / "all.json")])
    r2 = runner.invoke(main, base + ["--coverage", str(p["cov"]), "--json-out", str(tmp_path / "cov.json")])
    assert r1.exit_code == 0, r1.output
    assert r2.exit_code == 0, r2.output
    all_px = json.loads((tmp_path / "all.json").read_text(encoding="utf-8"))
    cov_px = json.loads((tmp_path / "cov.json").read_text(encoding="utf-8"))
    assert all_px["results"]["pred"]["auc"] == pytest.approx(0.5)
    assert cov_px["results"]["pred"]["auc"] == pytest.approx(1.0)
    assert cov_px["mask_px"] == 32 * 64 and cov_px["coverage"] == str(p["cov"])
    bad = _save(tmp_path / "bad.png", cov[:16])
    r3 = runner.invoke(main, base + ["--coverage", str(bad)])
    assert r3.exit_code == 2 and "coverage shape" in r3.output


def test_bridge_ink3d_cli_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import vesuvius_flywheel.cli as cli
    import vesuvius_flywheel.evaluation.surface_bridge as sb
    import vesuvius_flywheel.io as vio
    from vesuvius_flywheel.io.catalog import VolumeRecord
    from vesuvius_flywheel.io.tifxyz import write_tifxyz

    s = plane(16, 24)
    s.extra_meta["volume"] = "TESTSCROLL/volumes/v1-9.000um.zarr"
    surf_dir = write_tifxyz(tmp_path / "surf", s)
    data = inky_volume()

    class Catalog:
        def get_volume(self, scroll, volume_id):
            assert (scroll, volume_id) == ("TESTSCROLL", "v1")
            return VolumeRecord(scroll, volume_id, 9.0, None, "s3://example-bucket/v1.zarr")

    monkeypatch.setattr(cli, "OpenDataCatalog", Catalog)
    monkeypatch.setattr(vio, "OmeZarrVolume", lambda uri, **kw: FakeVolume(data))
    monkeypatch.setattr(sb, "stos_predictor", lambda **kw: identity)
    mask = _save(tmp_path / "mask.png", np.full((64, 96), 255, np.uint8))
    out = tmp_path / "bridge"
    runner = CliRunner()
    args = ["bridge-ink3d", "--surface", str(surf_dir), "--mask", str(mask), "--tiles", "0", "--tile-size", "32"]
    r = runner.invoke(main, args + ["--device", "cpu", "--save-stacks", "--out", str(out)])
    assert r.exit_code == 0, r.output
    rep = json.loads((out / "bridge_report.json").read_text(encoding="utf-8"))
    assert (rep["scroll"], rep["volume_id"], rep["model"]) == ("TESTSCROLL", "v1", "stos")
    assert rep["covered_px"] == 60 * 92 and len(rep["tiles"]) == 6
    assert (out / "bridge_provenance.json").is_file() and len(list((out / "stacks").glob("*.npz"))) == 6

    labels = np.zeros((64, 96), np.uint8)
    labels[:, :40] = 255
    _save(tmp_path / "labels.png", labels)
    sc = runner.invoke(
        main,
        [
            "score-ink",
            str(tmp_path / "labels.png"),
            str(mask),
            f"max={out / 'max.png'}",
            f"mean={out / 'mean.png'}",
            "--coverage",
            str(out / "coverage.png"),
            "--tile",
            "16",
            "--boot",
            "50",
            "--json-out",
            str(tmp_path / "score.json"),
        ],
    )
    assert sc.exit_code == 0, sc.output
    res = json.loads((tmp_path / "score.json").read_text(encoding="utf-8"))
    assert res["mask_px"] == 60 * 92
    assert res["results"]["max"]["auc"] == pytest.approx(1.0)

    bad_mask = _save(tmp_path / "bad_mask.png", np.full((32, 32), 255, np.uint8))
    r2 = runner.invoke(main, ["bridge-ink3d", "--surface", str(surf_dir), "--mask", str(bad_mask), "--out", str(tmp_path / "x")])
    assert r2.exit_code == 2 and "render size" in r2.output
