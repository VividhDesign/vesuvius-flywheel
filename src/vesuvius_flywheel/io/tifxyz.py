"""VC3D-compatible tifxyz quadmesh I/O, surface normals, isometry, and volume sampling."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import json
import math
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates


@dataclass
class TifxyzSurface:
    """In-memory representation of a tifxyz quadmesh (`xyz` grid in XYZ order, -1 sentinel)."""

    xyz: np.ndarray  # (H, W, 3) float32
    scale: tuple[float, float] = (1.0, 1.0)  # stored cells per full-res pixel: (rows, cols)
    uuid: str = field(default_factory=lambda: str(uuid4()))
    source: str = ""
    extra_meta: dict[str, Any] = field(default_factory=dict)
    valid: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.xyz = np.asarray(self.xyz, dtype=np.float32)
        if self.xyz.ndim != 3 or self.xyz.shape[2] != 3:
            raise ValueError(f"Expected xyz shape (H, W, 3), got {self.xyz.shape}")
        self.valid = np.isfinite(self.xyz).all(axis=-1) & np.any(self.xyz != -1.0, axis=-1)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.xyz.shape[0]), int(self.xyz.shape[1]))

    @property
    def zyx(self) -> np.ndarray:
        return self.xyz[..., ::-1]

    @property
    def valid_quad_mask(self) -> np.ndarray:
        v = self.valid
        return v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]

    def compute_normals_xyz(self) -> np.ndarray:
        """Estimate smooth unit surface normals `(H, W, 3)` in XYZ coordinates."""
        h, w = self.shape
        normals = np.zeros((h, w, 3), dtype=np.float32)
        # Central finite differences where neighbors are valid, falling back to forward/backward.
        du = np.zeros_like(self.xyz)
        dv = np.zeros_like(self.xyz)
        if h >= 3:
            du[1:-1] = 0.5 * (self.xyz[2:] - self.xyz[:-2])
        if h >= 2:
            du[0] = self.xyz[1] - self.xyz[0]
            du[-1] = self.xyz[-1] - self.xyz[-2]
        if w >= 3:
            dv[:, 1:-1] = 0.5 * (self.xyz[:, 2:] - self.xyz[:, :-2])
        if w >= 2:
            dv[:, 0] = self.xyz[:, 1] - self.xyz[:, 0]
            dv[:, -1] = self.xyz[:, -1] - self.xyz[:, -2]
        cross = np.cross(dv, du)
        norm = np.linalg.norm(cross, axis=-1, keepdims=True)
        good = self.valid & (norm[..., 0] > 1e-6)
        normals[good] = cross[good] / norm[good]
        return normals

    def isometric_distortion_metrics(self, target_step_vox: float | None = None) -> dict[str, float]:
        """Measure edge stretch CV, shear angle, and area distortion across valid quads."""
        if self.shape[0] < 2 or self.shape[1] < 2:
            return {"valid_quads": 0.0, "stretch_cv": 0.0, "mean_step_vox": 0.0, "mean_cos_shear": 0.0}
        vq = self.valid_quad_mask
        if not np.any(vq):
            return {"valid_quads": 0.0, "stretch_cv": 0.0, "mean_step_vox": 0.0, "mean_cos_shear": 0.0}
        tl = self.xyz[:-1, :-1][vq]
        tr = self.xyz[:-1, 1:][vq]
        bl = self.xyz[1:, :-1][vq]
        e_u = bl - tl
        e_v = tr - tl
        len_u = np.linalg.norm(e_u, axis=-1)
        len_v = np.linalg.norm(e_v, axis=-1)
        expected = target_step_vox if target_step_vox is not None else float(1.0 / max(1e-6, self.scale[0]))
        all_len = np.concatenate([len_u, len_v])
        mean_step = float(all_len.mean())
        stretch_cv = float(all_len.std() / max(mean_step, 1e-6))
        denom = np.maximum(len_u * len_v, 1e-6)
        cos_shear = np.abs((e_u * e_v).sum(axis=-1) / denom)
        return {
            "valid_quads": float(vq.sum()),
            "expected_step_vox": float(expected),
            "mean_step_vox": mean_step,
            "stretch_cv": stretch_cv,
            "mean_abs_cos_shear": float(cos_shear.mean()),
        }

    def sample_volume_slab(
        self,
        volume_zyx: np.ndarray,
        *,
        offsets: np.ndarray | Sequence[float] = (-2.0, -1.0, 0.0, 1.0, 2.0),
        coordinate_scale: float = 1.0,
        order: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample a 3D `(Z, Y, X)` volume along surface normals -> `(D, H, W)` slab & valid mask."""
        offs = np.asarray(offsets, dtype=np.float32)
        normals_zyx = self.compute_normals_xyz()[..., ::-1]
        base_zyx = self.zyx * float(coordinate_scale)
        h, w = self.shape
        d = len(offs)
        slab = np.zeros((d, h, w), dtype=np.float32)
        valid_slab = np.zeros((d, h, w), dtype=bool)
        shape_3 = np.asarray(volume_zyx.shape[:3], dtype=np.float32)
        for k, off in enumerate(offs):
            coords = base_zyx + off * normals_zyx
            inb = (
                self.valid
                & np.all(coords >= 0.0, axis=-1)
                & np.all(coords <= (shape_3 - 1.0), axis=-1)
            )
            valid_slab[k] = inb
            if np.any(inb):
                pts = coords[inb]
                vals = map_coordinates(
                    volume_zyx,
                    [pts[:, 0], pts[:, 1], pts[:, 2]],
                    order=order,
                    mode="nearest",
                )
                slab[k, inb] = vals.astype(np.float32)
        return slab, valid_slab

    def upsample_canvas_crop(
        self,
        *,
        canvas_y0: int,
        canvas_x0: int,
        canvas_h: int,
        canvas_w: int,
    ) -> "TifxyzSurface":
        """Interpolate this stored tifxyz surface onto full-resolution `(canvas_h, canvas_w)` canvas coordinates."""
        sy, sx = float(self.scale[0]), float(self.scale[1])
        ys = (np.arange(canvas_y0, canvas_y0 + canvas_h, dtype=np.float32) * sy)[:, None]
        xs = (np.arange(canvas_x0, canvas_x0 + canvas_w, dtype=np.float32) * sx)[None, :]
        mh, mw = self.shape
        yy = np.broadcast_to(ys, (canvas_h, canvas_w))
        xx = np.broadcast_to(xs, (canvas_h, canvas_w))

        # Check all 4 surrounding grid corners are valid before interpolating (no sentinel blending)
        y0i = np.floor(yy).astype(np.int64)
        x0i = np.floor(xx).astype(np.int64)
        y1i = y0i + 1
        x1i = x0i + 1
        inb = (y0i >= 0) & (x0i >= 0) & (y1i < mh) & (x1i < mw)
        yc = np.clip(y0i, 0, mh - 1)
        xc = np.clip(x0i, 0, mw - 1)
        y1c = np.clip(y1i, 0, mh - 1)
        x1c = np.clip(x1i, 0, mw - 1)
        v4 = self.valid[yc, xc] & self.valid[y1c, xc] & self.valid[yc, x1c] & self.valid[y1c, x1c]
        good = inb & v4

        out = np.full((canvas_h, canvas_w, 3), -1.0, dtype=np.float32)
        if np.any(good):
            wy = (yy - yc).astype(np.float32)
            wx = (xx - xc).astype(np.float32)
            for ch in range(3):
                c00 = self.xyz[yc, xc, ch]
                c10 = self.xyz[y1c, xc, ch]
                c01 = self.xyz[yc, x1c, ch]
                c11 = self.xyz[y1c, x1c, ch]
                interp = (
                    (1.0 - wy) * (1.0 - wx) * c00
                    + wy * (1.0 - wx) * c10
                    + (1.0 - wy) * wx * c01
                    + wy * wx * c11
                )
                out[..., ch] = np.where(good, interp, -1.0)
        return TifxyzSurface(xyz=out, scale=(1.0, 1.0), uuid=self.uuid, source=self.source, extra_meta=self.extra_meta)


def read_tifxyz(path: str | Path) -> TifxyzSurface:
    """Read a local or anonymous `s3://` tifxyz directory (`x.tif`, `y.tif`, `z.tif`, `meta.json`, optional `mask.tif`)."""
    raw_path = str(path).rstrip("/")
    if raw_path.startswith("s3://"):
        import s3fs

        fs = s3fs.S3FileSystem(anon=True)
        bucket_key = raw_path[len("s3://") :]
        meta: dict[str, Any] = {}
        if fs.exists(f"{bucket_key}/meta.json"):
            meta = json.loads(fs.cat(f"{bucket_key}/meta.json").decode("utf-8"))

        def _read_s3_tif(name: str) -> np.ndarray:
            with fs.open(f"{bucket_key}/{name}", "rb") as f:
                return np.asarray(Image.open(io.BytesIO(f.read())))

        x = _read_s3_tif("x.tif").astype(np.float32, copy=False)
        y = _read_s3_tif("y.tif").astype(np.float32, copy=False)
        z = _read_s3_tif("z.tif").astype(np.float32, copy=False)
        xyz = np.stack([x, y, z], axis=-1)
        if fs.exists(f"{bucket_key}/mask.tif"):
            m = _read_s3_tif("mask.tif")
            if m.ndim == 3:
                m = m[..., 0]
            xyz[m == 0] = -1.0
    else:
        root = Path(raw_path)
        meta_path = root / "meta.json"
        meta = {}
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        x = np.asarray(Image.open(root / "x.tif"), dtype=np.float32)
        y = np.asarray(Image.open(root / "y.tif"), dtype=np.float32)
        z = np.asarray(Image.open(root / "z.tif"), dtype=np.float32)
        xyz = np.stack([x, y, z], axis=-1)
        mask_path = root / "mask.tif"
        if mask_path.is_file():
            m = np.asarray(Image.open(mask_path))
            if m.ndim == 3:
                m = m[..., 0]
            xyz[m == 0] = -1.0

    raw_scale = meta.get("scale", [1.0, 1.0])
    scale = (float(raw_scale[0]), float(raw_scale[1]))
    extra = {k: v for k, v in meta.items() if k not in {"scale", "uuid", "source"}}
    return TifxyzSurface(
        xyz=xyz,
        scale=scale,
        uuid=str(meta.get("uuid") or uuid4()),
        source=str(meta.get("source") or ""),
        extra_meta=extra,
    )


def write_tifxyz(
    path: str | Path,
    surface: TifxyzSurface,
    *,
    voxel_size_um: float = 9.0,
    write_mask: bool = True,
) -> Path:
    """Write a VC3D-compatible tifxyz directory."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    xyz = surface.xyz.astype(np.float32, copy=False)
    Image.fromarray(xyz[..., 0]).save(out / "x.tif")
    Image.fromarray(xyz[..., 1]).save(out / "y.tif")
    Image.fromarray(xyz[..., 2]).save(out / "z.tif")
    if write_mask:
        mask_u8 = (surface.valid.astype(np.uint8) * 255)
        Image.fromarray(mask_u8).save(out / "mask.tif")
    step_row = 1.0 / max(surface.scale[0], 1e-6)
    step_col = 1.0 / max(surface.scale[1], 1e-6)
    area_vx2 = float(surface.valid_quad_mask.sum()) * step_row * step_col
    if np.any(surface.valid):
        pts = xyz[surface.valid]
        bbox = [pts.min(axis=0).tolist(), pts.max(axis=0).tolist()]
    else:
        bbox = [[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]
    meta = {
        "scale": [float(surface.scale[0]), float(surface.scale[1])],
        "bbox": bbox,
        "area_vx2": area_vx2,
        "area_cm2": area_vx2 * (float(voxel_size_um) ** 2) / 1e8,
        "format": "tifxyz",
        "type": "seg",
        "uuid": surface.uuid,
        "source": surface.source,
        **surface.extra_meta,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out
