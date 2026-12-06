"""Streaming OME-Zarr reader & pyramid writer with compliance firewall integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import zarr

from vesuvius_flywheel.compliance.firewall import ComplianceFirewall


def _is_s3(uri: str | Path) -> bool:
    return str(uri).startswith("s3://")


def _storage_options(uri: str | Path) -> dict[str, Any] | None:
    if _is_s3(uri):
        return {"anon": True}
    return None


class OmeZarrVolume:
    """Lazy OME-Zarr volume handle supporting local, HTTP, and anonymous S3 streaming."""

    def __init__(
        self,
        uri: str | Path,
        *,
        level: int = 0,
        scroll: str | None = None,
        volume_id: str | None = None,
        firewall: ComplianceFirewall | None = None,
    ) -> None:
        self.uri = str(uri).rstrip("/")
        self.level = int(level)
        self.scroll = scroll
        self.volume_id = volume_id
        self.firewall = firewall
        opts = _storage_options(self.uri)
        kwargs: dict[str, Any] = {"mode": "r"}
        if opts is not None:
            kwargs["storage_options"] = opts
        self.group = zarr.open_group(self.uri, **kwargs)
        key = str(self.level)
        if key not in self.group:
            raise KeyError(f"Level {key!r} not found in OME-Zarr {self.uri}; keys={list(self.group.keys())}")
        self.array = self.group[key]
        self.shape = tuple(int(v) for v in self.array.shape[:3])
        self.chunks = tuple(int(v) for v in self.array.chunks[:3])
        self.dtype = np.dtype(self.array.dtype)

    @property
    def voxel_size_um(self) -> tuple[float, float, float] | None:
        multiscales = self.group.attrs.get("multiscales")
        if not isinstance(multiscales, list) or not multiscales:
            return None
        datasets = multiscales[0].get("datasets", [])
        for ds in datasets:
            if str(ds.get("path")) == str(self.level):
                for tx in ds.get("coordinateTransformations", []):
                    if tx.get("type") == "scale" and len(tx.get("scale", [])) >= 3:
                        s = tx["scale"][-3:]
                        return (float(s[0]), float(s[1]), float(s[2]))
        return None

    def read_bbox(
        self,
        bbox_zyx: Sequence[int],
        *,
        purpose: str = "eval_inspection",
        fill_value: int | float = 0,
    ) -> np.ndarray:
        """Read a padded `[z0, y0, x0, z1, y1, x1]` crop after checking compliance."""
        if len(bbox_zyx) != 6:
            raise ValueError(f"Expected 6 bbox coords, got {bbox_zyx!r}")
        z0, y0, x0, z1, y1, x1 = (int(v) for v in bbox_zyx)
        if z1 <= z0 or y1 <= y0 or x1 <= x0:
            raise ValueError(f"Empty bbox {bbox_zyx!r}")
        if self.firewall is not None:
            self.firewall.check_bbox(
                bbox_zyx=(z0, y0, x0, z1, y1, x1),
                purpose=purpose,
                scroll=self.scroll,
                volume_id=self.volume_id,
                source_uri=self.uri,
                pyramid_level=self.level,
            )
        out = np.full((z1 - z0, y1 - y0, x1 - x0), fill_value, dtype=self.dtype)
        sz0, sy0, sx0 = max(0, z0), max(0, y0), max(0, x0)
        sz1, sy1, sx1 = min(self.shape[0], z1), min(self.shape[1], y1), min(self.shape[2], x1)
        if sz1 > sz0 and sy1 > sy0 and sx1 > sx0:
            dz0, dy0, dx0 = sz0 - z0, sy0 - y0, sx0 - x0
            dz1, dy1, dx1 = dz0 + (sz1 - sz0), dy0 + (sy1 - sy0), dx0 + (sx1 - sx0)
            if self.array.ndim == 4:
                out[dz0:dz1, dy0:dy1, dx0:dx1] = np.asarray(self.array[0, sz0:sz1, sy0:sy1, sx0:sx1])
            else:
                out[dz0:dz1, dy0:dy1, dx0:dx1] = np.asarray(self.array[sz0:sz1, sy0:sy1, sx0:sx1])
        return out


def read_ome_zarr_crop(
    uri: str | Path,
    bbox_zyx: Sequence[int],
    *,
    level: int = 0,
    purpose: str = "eval_inspection",
    scroll: str | None = None,
    volume_id: str | None = None,
    firewall: ComplianceFirewall | None = None,
    fill_value: int | float = 0,
) -> np.ndarray:
    """Convenience one-shot streaming crop reader."""
    vol = OmeZarrVolume(uri, level=level, scroll=scroll, volume_id=volume_id, firewall=firewall)
    return vol.read_bbox(bbox_zyx, purpose=purpose, fill_value=fill_value)


def _downsample_3d(arr: np.ndarray, *, mode: str) -> np.ndarray:
    t = torch.from_numpy(arr[None, None].astype(np.float32, copy=False))
    if mode == "nearest":
        out = t[:, :, ::2, ::2, ::2]
        return out[0, 0].numpy().astype(arr.dtype, copy=False)
    # Trim odd trailing voxel cleanly or use ceil_mode avg_pool3d
    pad_d = arr.shape[0] % 2
    pad_h = arr.shape[1] % 2
    pad_w = arr.shape[2] % 2
    if pad_d or pad_h or pad_w:
        t = F.pad(t, (0, pad_w, 0, pad_h, 0, pad_d), mode="replicate")
    pooled = F.avg_pool3d(t, kernel_size=2, stride=2)
    out = pooled[0, 0].numpy()
    if np.issubdtype(arr.dtype, np.integer):
        out = np.rint(out).clip(np.iinfo(arr.dtype).min, np.iinfo(arr.dtype).max)
    return out.astype(arr.dtype, copy=False)


def write_ome_zarr_pyramid(
    out_path: str | Path,
    volume: np.ndarray,
    *,
    voxel_size_um: float | tuple[float, float, float] = 9.0,
    chunks: tuple[int, int, int] = (64, 64, 64),
    num_levels: int = 4,
    downsample_mode: str = "mean",
    extra_attrs: dict[str, Any] | None = None,
    overwrite: bool = True,
) -> Path:
    """Write a 3D ZYX numpy array as an OME-NGFF 0.4 Zarr pyramid (v2 format for VC3D/Napari)."""
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D ZYX array, got shape {volume.shape}")
    if downsample_mode not in {"mean", "nearest"}:
        raise ValueError(f"Unsupported downsample_mode {downsample_mode!r}")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "w-"
    root = zarr.open_group(str(out), mode=mode, zarr_format=2)

    if isinstance(voxel_size_um, (int, float)):
        base_scale = (float(voxel_size_um), float(voxel_size_um), float(voxel_size_um))
    else:
        base_scale = tuple(float(v) for v in voxel_size_um)

    datasets_meta = []
    cur = np.asarray(volume)
    for lvl in range(max(1, int(num_levels))):
        c_lvl = tuple(min(int(c), int(s)) for c, s in zip(chunks, cur.shape))
        arr = root.create_array(
            str(lvl),
            shape=cur.shape,
            chunks=c_lvl,
            dtype=cur.dtype,
            fill_value=0,
        )
        arr[:] = cur
        scale = [s * (2**lvl) for s in base_scale]
        datasets_meta.append(
            {
                "path": str(lvl),
                "coordinateTransformations": [{"type": "scale", "scale": scale}],
            }
        )
        if min(cur.shape) < 2 or lvl == num_levels - 1:
            break
        cur = _downsample_3d(cur, mode=downsample_mode)

    root.attrs["multiscales"] = [
        {
            "version": "0.4",
            "name": out.stem,
            "axes": [
                {"name": "z", "type": "space", "unit": "micrometer"},
                {"name": "y", "type": "space", "unit": "micrometer"},
                {"name": "x", "type": "space", "unit": "micrometer"},
            ],
            "datasets": datasets_meta,
        }
    ]
    if extra_attrs:
        for k, v in extra_attrs.items():
            root.attrs[k] = v
    return out
