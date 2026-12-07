"""3D -> surface bridge: score a 3D ink model on a rendered surface.

A 3D model predicts ink per voxel. Human ink labels (such as PHerc1447 w058/w060) are drawn
on a flattened surface render. The bridge samples the 3D prediction along the surface
normals at every render pixel and reduces over the normal offsets, so the result is a 2D
map on the same grid as the labels and can be scored with ``score_maps``.

Geometry (VC3D tifxyz, as in the PHerc1447 surfaces dataset): ``x/y/z.tif`` hold each grid
vertex's XYZ in level-0 voxels. With ``scale = s``, the centre of render pixel ``(r, c)`` sits
at grid position ``((r + 0.5) * s, (c + 0.5) * s)``, and rendered layer ``k`` of ``K`` sits at
offset ``k - (K - 1) / 2`` voxels along ``vertex_normals``. Checked on w058 against the released
layers 00, 12 and 23: sampling the CT volume this way reproduces layer 12 with correlation
1.000 and a mean difference of 0.5 grey levels (uint8 rounding). ``DEFAULT_OFFSETS`` matches the
24 released layers.

Compliance: every crop is checked by ``ComplianceFirewall`` before it is read. The default
purpose is ``teacher_inference``, a forbidden purpose: these scores are used to choose
models, so a surface that reaches the reserved region (minus the 256-voxel margin) is
refused instead of scored.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np
from scipy.ndimage import map_coordinates

from vesuvius_flywheel.compliance.firewall import ComplianceFirewall
from vesuvius_flywheel.io.tifxyz import TifxyzSurface

Predictor = Callable[[np.ndarray], np.ndarray]
"""Maps a raw ``(Z, Y, X)`` CT crop to an ink probability volume of the same shape."""

DEFAULT_OFFSETS = np.arange(24, dtype=np.float32) - 11.5

# name -> (op, lowest offset, highest offset), offsets inclusive, in voxels along the normal
DEFAULT_WINDOWS: dict[str, tuple[str, float, float]] = {
    "max": ("max", -11.5, 11.5),
    "mean": ("mean", -11.5, 11.5),
    "max_mid": ("max", -5.5, 5.5),
}


class CropSource(Protocol):
    shape: tuple[int, ...]

    def read_bbox(self, bbox_zyx: Sequence[int], *, purpose: str = ..., fill_value: int | float = ...) -> np.ndarray: ...


def _axis_diff(a: np.ndarray, valid: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Finite difference along ``axis`` using only valid vertices (central, else one-sided)."""
    a = np.moveaxis(a, axis, 0)
    v = np.moveaxis(valid, axis, 0)
    d = np.zeros_like(a)
    ok = np.zeros(v.shape, dtype=bool)
    if v.shape[0] >= 3:
        c = v[2:] & v[:-2] & v[1:-1]
        d[1:-1][c] = 0.5 * (a[2:] - a[:-2])[c]
        ok[1:-1] |= c
    if v.shape[0] >= 2:
        pair = v[1:] & v[:-1]
        step = a[1:] - a[:-1]
        fwd = pair & ~ok[:-1]
        d[:-1][fwd] = step[fwd]
        ok[:-1] |= fwd
        bwd = pair & ~ok[1:]
        d[1:][bwd] = step[bwd]
        ok[1:] |= bwd
    ok &= v
    return np.moveaxis(d, 0, axis), np.moveaxis(ok, 0, axis)


def vertex_normals(surface: TifxyzSurface) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals ``(H, W, 3)`` in XYZ and their validity ``(H, W)``.

    Same orientation as ``TifxyzSurface.compute_normals_xyz`` (``cross(d/dcol, d/drow)``), but
    differences never use invalid (``-1``) vertices, so normals at the surface edge are correct.
    """
    xyz = surface.xyz.astype(np.float64)
    du, ok_u = _axis_diff(xyz, surface.valid, 0)
    dv, ok_v = _axis_diff(xyz, surface.valid, 1)
    n = np.cross(dv, du)
    norm = np.linalg.norm(n, axis=-1)
    ok = ok_u & ok_v & (norm > 1e-9)
    out = np.zeros_like(n, dtype=np.float32)
    out[ok] = (n[ok] / norm[ok][:, None]).astype(np.float32)
    return out, ok


def render_size(surface: TifxyzSurface) -> tuple[int, int]:
    """Render canvas size implied by the vertex grid and its scale (e.g. 1128 x 2046 at 0.25 -> 4512 x 8184)."""
    mh, mw = surface.shape
    return int(round(mh / surface.scale[0])), int(round(mw / surface.scale[1]))


def render_grid(
    surface: TifxyzSurface,
    y0: int,
    x0: int,
    h: int,
    w: int,
    *,
    normals: tuple[np.ndarray, np.ndarray] | None = None,
    pixel_center: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinearly interpolate vertex XYZ and unit normals onto render pixels ``[y0, y0+h) x [x0, x0+w)``.

    Pixel ``r`` maps to grid row ``(r + pixel_center) * scale`` (0.5 = pixel centres, as in VC3D renders).

    Returns ``(xyz, nrm, ok)``: ``(h, w, 3)``, ``(h, w, 3)``, ``(h, w)``. A pixel is ok when its four
    surrounding vertices are valid and have valid normals.
    """
    mh, mw = surface.shape
    if mh < 2 or mw < 2:
        raise ValueError(f"surface grid too small: {surface.shape}")
    nrm_v, nok = normals if normals is not None else vertex_normals(surface)
    sy, sx = float(surface.scale[0]), float(surface.scale[1])
    gy = (np.arange(h, dtype=np.float64) + y0 + pixel_center) * sy
    gx = (np.arange(w, dtype=np.float64) + x0 + pixel_center) * sx
    iy = np.clip(np.floor(gy), 0, mh - 2).astype(np.int64)
    ix = np.clip(np.floor(gx), 0, mw - 2).astype(np.int64)
    fy = (gy - iy)[:, None, None]
    fx = (gx - ix)[None, :, None]
    Y, X = iy[:, None], ix[None, :]
    good = nok & surface.valid
    ok = (
        ((gy >= 0) & (gy <= mh - 1))[:, None]
        & ((gx >= 0) & (gx <= mw - 1))[None, :]
        & good[Y, X]
        & good[Y + 1, X]
        & good[Y, X + 1]
        & good[Y + 1, X + 1]
    )

    def lerp(a: np.ndarray) -> np.ndarray:
        return (
            (1 - fy) * (1 - fx) * a[Y, X]
            + fy * (1 - fx) * a[Y + 1, X]
            + (1 - fy) * fx * a[Y, X + 1]
            + fy * fx * a[Y + 1, X + 1]
        )

    xyz = lerp(surface.xyz.astype(np.float64))
    nrm = lerp(nrm_v.astype(np.float64))
    norm = np.linalg.norm(nrm, axis=-1)
    ok &= norm > 1e-6
    nrm = nrm / np.maximum(norm, 1e-6)[..., None]
    xyz[~ok] = -1.0
    nrm[~ok] = 0.0
    return xyz.astype(np.float32), nrm.astype(np.float32), ok


def tile_bbox_zyx(
    xyz: np.ndarray,
    nrm: np.ndarray,
    ok: np.ndarray,
    offsets: np.ndarray,
    *,
    margin: int,
    volume_shape: Sequence[int],
) -> tuple[int, int, int, int, int, int]:
    """Integer ZYX bbox ``[z0, y0, x0, z1, y1, x1)`` holding every sample point plus ``margin`` voxels of context."""
    p = xyz[ok][:, ::-1].astype(np.float64)
    n = nrm[ok][:, ::-1].astype(np.float64)
    ends = [p + float(offsets.min()) * n, p + float(offsets.max()) * n]
    lo = np.floor(np.minimum(*ends).min(axis=0)).astype(np.int64) - margin
    hi = np.floor(np.maximum(*ends).max(axis=0)).astype(np.int64) + 2 + margin
    shape = np.asarray(volume_shape[:3], dtype=np.int64)
    lo = np.clip(lo, 0, shape - 1)
    hi = np.clip(hi, lo + 1, shape)
    return (int(lo[0]), int(lo[1]), int(lo[2]), int(hi[0]), int(hi[1]), int(hi[2]))


def sample_along_normals(
    prob_zyx: np.ndarray,
    origin_zyx: Sequence[int],
    xyz: np.ndarray,
    nrm: np.ndarray,
    ok: np.ndarray,
    offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Trilinear samples ``(D, h, w)`` of ``prob_zyx`` at ``xyz + offset * nrm``; second value marks pixels with every offset inside the crop."""
    p = xyz[..., ::-1].astype(np.float64) - np.asarray(origin_zyx, dtype=np.float64)
    n = nrm[..., ::-1].astype(np.float64)
    hi = np.asarray(prob_zyx.shape[:3], dtype=np.float64) - 1.0
    out = np.zeros((len(offsets),) + ok.shape, dtype=np.float32)
    covered = ok.copy()
    vol = np.asarray(prob_zyx, dtype=np.float32)
    for off in offsets:
        c = p + float(off) * n
        covered &= np.all((c >= 0.0) & (c <= hi), axis=-1)
    if covered.any():
        for k, off in enumerate(offsets):
            c = (p + float(off) * n)[covered]
            out[k][covered] = map_coordinates(vol, c.T, order=1, mode="nearest")
    return out, covered


def reduce_offsets(stack: np.ndarray, offsets: np.ndarray, op: str, lo: float, hi: float) -> np.ndarray:
    sel = (offsets >= lo - 1e-6) & (offsets <= hi + 1e-6)
    if not sel.any():
        raise ValueError(f"window [{lo}, {hi}] holds no offsets")
    if op == "max":
        return stack[sel].max(axis=0)
    if op == "mean":
        return stack[sel].mean(axis=0)
    raise ValueError(f"unknown op {op!r}; use 'max' or 'mean'")


def choose_tiles(
    canvas_hw: tuple[int, int],
    tile: int,
    n_tiles: int | None,
    *,
    mask: np.ndarray | None = None,
    min_fill: float = 0.5,
    seed: int = 0,
) -> list[tuple[int, int]]:
    """Top-left corners of grid tiles with at least ``min_fill`` of their area in ``mask``.

    Picks ``n_tiles`` of them at random (all if ``None``), in raster order. Selection uses the
    mask only, never the labels, so it does not favour easy or inky tiles.
    """
    H, W = canvas_hw
    if mask is not None and mask.shape != (H, W):
        raise ValueError(f"mask shape {mask.shape} != canvas {(H, W)}")
    cands: list[tuple[int, int]] = []
    for y in range(0, H, tile):
        for x in range(0, W, tile):
            if mask is None:
                cands.append((y, x))
                continue
            m = mask[y : y + tile, x : x + tile]
            if float((m > 0).sum()) / float(tile * tile) >= min_fill:
                cands.append((y, x))
    if n_tiles is None or n_tiles >= len(cands):
        return cands
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(cands), size=n_tiles, replace=False)
    return sorted(cands[i] for i in pick)


def _to_u8(p: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.nan_to_num(p, nan=0.0) * 255.0), 0, 255).astype(np.uint8)


@dataclass
class TileRecord:
    y0: int
    x0: int
    h: int
    w: int
    bbox_zyx: tuple[int, int, int, int, int, int]
    voxels: int
    covered_px: int
    read_s: float
    model_s: float


def bridge_surface(
    surface: TifxyzSurface,
    volume: CropSource,
    predictor: Predictor,
    *,
    tiles: Sequence[tuple[int, int]],
    tile: int,
    firewall: ComplianceFirewall,
    scroll: str | None,
    volume_id: str | None,
    source_uri: str | None = None,
    purpose: str = "teacher_inference",
    offsets: np.ndarray = DEFAULT_OFFSETS,
    windows: Mapping[str, tuple[str, float, float]] = DEFAULT_WINDOWS,
    margin: int = 32,
    max_voxels: int = 48_000_000,
    canvas_hw: tuple[int, int] | None = None,
    on_tile: Callable[[TileRecord, np.ndarray], None] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run ``predictor`` on the crops behind ``tiles`` and sample it along the surface.

    Returns ``{"maps": {name: uint8 (H, W)}, "coverage": bool (H, W), "tiles": [TileRecord, ...]}``.
    Pixels outside the covered area are 0; score only on ``coverage``. A tile whose crop would
    exceed ``max_voxels`` is split into quarters. ``on_tile`` receives each tile's record and its
    per-offset stack ``(D, h, w)``.
    """
    offsets = np.asarray(offsets, dtype=np.float32)
    H, W = canvas_hw or render_size(surface)
    normals = vertex_normals(surface)
    maps = {name: np.zeros((H, W), dtype=np.uint8) for name in windows}
    coverage = np.zeros((H, W), dtype=bool)
    records: list[TileRecord] = []
    work = [(int(y), int(x), min(tile, H - int(y)), min(tile, W - int(x))) for y, x in tiles]
    while work:
        y0, x0, h, w = work.pop(0)
        if h <= 0 or w <= 0:
            continue
        xyz, nrm, ok = render_grid(surface, y0, x0, h, w, normals=normals)
        if not ok.any():
            continue
        bbox = tile_bbox_zyx(xyz, nrm, ok, offsets, margin=margin, volume_shape=volume.shape)
        nvox = (bbox[3] - bbox[0]) * (bbox[4] - bbox[1]) * (bbox[5] - bbox[2])
        if nvox > max_voxels and min(h, w) > 32:
            hh, hw = (h + 1) // 2, (w + 1) // 2
            work[:0] = [(y0, x0, hh, hw), (y0, x0 + hw, hh, w - hw), (y0 + hh, x0, h - hh, hw), (y0 + hh, x0 + hw, h - hh, w - hw)]
            continue
        firewall.check_bbox(
            bbox_zyx=bbox,
            purpose=purpose,
            scroll=scroll,
            volume_id=volume_id,
            source_uri=source_uri,
            pyramid_level=0,
            note=f"surface_bridge {surface.uuid} tile y={y0} x={x0} h={h} w={w}",
        )
        t0 = time.perf_counter()
        crop = volume.read_bbox(bbox, purpose=purpose)
        t1 = time.perf_counter()
        prob = np.asarray(predictor(crop), dtype=np.float32)
        t2 = time.perf_counter()
        if prob.shape != crop.shape:
            raise ValueError(f"predictor returned {prob.shape} for a crop of {crop.shape}")
        stack, cov = sample_along_normals(prob, bbox[:3], xyz, nrm, ok, offsets)
        sl = (slice(y0, y0 + h), slice(x0, x0 + w))
        for name, (op, lo, hi) in windows.items():
            maps[name][sl] = np.where(cov, _to_u8(reduce_offsets(stack, offsets, op, lo, hi)), maps[name][sl])
        coverage[sl] |= cov
        rec = TileRecord(y0, x0, h, w, bbox, int(nvox), int(cov.sum()), round(t1 - t0, 3), round(t2 - t1, 3))
        records.append(rec)
        if on_tile is not None:
            on_tile(rec, stack)
        if log is not None:
            log(f"tile y={y0} x={x0} {h}x{w}: crop {bbox[3]-bbox[0]}x{bbox[4]-bbox[1]}x{bbox[5]-bbox[2]} read {rec.read_s:.1f}s model {rec.model_s:.1f}s covered {rec.covered_px} px")
    return {"maps": maps, "coverage": coverage, "tiles": records}


def tile_records_json(records: Sequence[TileRecord]) -> list[dict[str, Any]]:
    return [asdict(r) for r in records]


def parse_volume_ref(volume_field: str) -> tuple[str, str]:
    """``'PHerc1447/volumes/20250521151220-8.640um-...zarr'`` -> ``('PHerc1447', '20250521151220')``."""
    parts = volume_field.strip("/").split("/")
    if len(parts) < 3 or parts[1] != "volumes":
        raise ValueError(f"cannot parse volume reference {volume_field!r}")
    return parts[0], parts[2].split("-")[0]


def stos_predictor(*, cache_dir: str = "checkpoints", device: str = "cpu", step: int = 64, spacing_scale: float = 1.0) -> Predictor:
    """``scrollprize/stos`` (cleared teacher) as a predictor."""
    from vesuvius_flywheel.ink3d.teachers import StosTeacher

    teacher = StosTeacher.from_pinned(cache_dir=cache_dir, device=device)
    return lambda crop: teacher.predict_volume(crop, step=step, spacing_scale=spacing_scale)


def hybrid_predictor(
    checkpoint: str,
    *,
    spacing_um: float,
    cache_dir: str = "checkpoints",
    device: str = "cpu",
    tile_size: tuple[int, int, int] = (64, 64, 64),
    tta: bool = False,
) -> Predictor:
    """A ``train-ink3d`` checkpoint (``RectoConstrainedHybrid3DNet``) as a predictor."""
    from vesuvius_flywheel.ink3d.infer import infer_subvolume_tiled
    from vesuvius_flywheel.pipeline import load_hybrid_model

    model = load_hybrid_model(checkpoint, cache_dir=cache_dir)

    def run(crop: np.ndarray) -> np.ndarray:
        ink, _ = infer_subvolume_tiled(model, crop, spacing_um=spacing_um, tile_size=tile_size, enable_tta=tta, device=device)
        return ink

    return run
