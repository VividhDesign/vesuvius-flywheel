"""Fast zero-copy Parquet 3D target rasterizers (`stos_ink_labels.parquet` & `pherc1667_two_faced.parquet`).

Provides vectorized polyline-to-voxel rasterization for:
- Source 1 ink/no_ink/verso/air scribbles (`stos_ink_labels.parquet`)
- Head A surface occupancy & Head B recto/verso + unit normal fields (`pherc1667_two_faced.parquet`)
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from vesuvius_flywheel.compliance.firewall import ComplianceFirewall


def _unpack_point_list_column(col: pa.ChunkedArray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack `list<fixed_size_list<float>[3]>` into flat `(M, 3)` array, `(N+1,)` offsets, `(N,)` valid mask."""
    arr = col.combine_chunks()
    n_rows = len(arr)
    offsets = np.asarray(arr.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
    is_valid = ~np.asarray(arr.is_null().to_numpy(zero_copy_only=False), dtype=bool)
    values = arr.values
    if len(values) == 0:
        return np.empty((0, 3), dtype=np.float32), offsets, is_valid
    if pa.types.is_fixed_size_list(values.type):
        flat_vals = np.asarray(values.values.to_numpy(zero_copy_only=False), dtype=np.float32)
        pts = flat_vals.reshape(-1, int(values.type.list_size))
    else:
        # Fallback for variable-length inner lists
        inner = values.combine_chunks() if hasattr(values, "combine_chunks") else values
        flat_vals = np.asarray(inner.values.to_numpy(zero_copy_only=False), dtype=np.float32)
        pts = flat_vals.reshape(-1, 3)
    return pts, offsets, is_valid


def _row_bounds(pts: np.ndarray, offsets: np.ndarray, is_valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-row `(N, 3)` min and max bounding boxes in O(M) without Python loops over points."""
    n_rows = len(offsets) - 1
    mins = np.full((n_rows, 3), np.inf, dtype=np.float32)
    maxs = np.full((n_rows, 3), -np.inf, dtype=np.float32)
    counts = np.diff(offsets)
    nonempty = is_valid & (counts > 0)
    idx_rows = np.nonzero(nonempty)[0]
    if len(idx_rows) == 0 or len(pts) == 0:
        return mins, maxs
    starts = offsets[idx_rows]
    if np.all(counts[~nonempty] == 0):
        mins[idx_rows] = np.minimum.reduceat(pts, starts, axis=0)
        maxs[idx_rows] = np.maximum.reduceat(pts, starts, axis=0)
    else:
        for r in idx_rows:
            s, e = int(offsets[r]), int(offsets[r + 1])
            seg = pts[s:e]
            mins[r] = seg.min(axis=0)
            maxs[r] = seg.max(axis=0)
    return mins, maxs


def _rasterize_points_mask(
    pts_zyx: np.ndarray,
    origin_zyx: tuple[int, int, int],
    shape_zyx: tuple[int, int, int],
    scale_inv: float,
    *,
    dilate_radius: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(z, y, x)` integer voxel indices inside `shape_zyx`."""
    if len(pts_zyx) == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.int64)
    oz, oy, ox = origin_zyx
    d, h, w = shape_zyx
    scaled = np.rint(pts_zyx * float(scale_inv)).astype(np.int64) - np.array([oz, oy, ox], dtype=np.int64)
    inb = (
        (scaled[:, 0] >= 0)
        & (scaled[:, 0] < d)
        & (scaled[:, 1] >= 0)
        & (scaled[:, 1] < h)
        & (scaled[:, 2] >= 0)
        & (scaled[:, 2] < w)
    )
    vox = scaled[inb]
    if dilate_radius > 0 and len(vox) > 0:
        r = int(dilate_radius)
        offs = np.array(
            [[dz, dy, dx] for dz in range(-r, r + 1) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dz * dz + dy * dy + dx * dx <= r * r],
            dtype=np.int64,
        )
        vox = (vox[:, None, :] + offs[None, :, :]).reshape(-1, 3)
        inb2 = (
            (vox[:, 0] >= 0) & (vox[:, 0] < d) & (vox[:, 1] >= 0) & (vox[:, 1] < h) & (vox[:, 2] >= 0) & (vox[:, 2] < w)
        )
        vox = vox[inb2]
    return np.nonzero(inb)[0], vox


class StosParquetIndex:
    """Fast spatially-indexed rasterizer for `stos_ink_labels.parquet`."""

    POSITIVE_LABELS = frozenset({"ink"})
    NEGATIVE_LABELS = frozenset({"no_ink", "verso", "verso_fibre", "air"})

    def __init__(self, parquet_path: str | Path, *, firewall: ComplianceFirewall | None = None) -> None:
        self.parquet_path = Path(parquet_path)
        self.firewall = firewall
        table = pq.read_table(str(self.parquet_path), columns=["scroll", "label", "grown", "points_zyx"])
        self.scrolls = np.asarray(table["scroll"].to_pylist(), dtype=object)
        self.labels = np.asarray(table["label"].to_pylist(), dtype=object)
        self.grown = np.asarray(table["grown"].to_numpy(zero_copy_only=False), dtype=bool)
        self.pts, self.offsets, valid_mask = _unpack_point_list_column(table["points_zyx"])
        self.mins, self.maxs = _row_bounds(self.pts, self.offsets, valid_mask)
        self.scroll_rows: dict[str, np.ndarray] = {}
        for idx, sc in enumerate(self.scrolls):
            self.scroll_rows.setdefault(str(sc), []).append(idx)  # type: ignore[arg-type]
        self.scroll_rows = {k: np.asarray(v, dtype=np.int64) for k, v in self.scroll_rows.items()}

    def rasterize_bbox(
        self,
        *,
        scroll: str,
        volume_id: str,
        bbox_zyx: tuple[int, int, int, int, int, int],
        pyramid_level: int = 0,
        include_grown: bool = True,
        dilate_radius: int = 0,
        purpose: str = "train",
    ) -> dict[str, Any]:
        """Rasterize ink/non-ink targets in `bbox_zyx` (at `pyramid_level` voxel coords)."""
        z0, y0, x0, z1, y1, x1 = (int(v) for v in bbox_zyx)
        if self.firewall is not None:
            self.firewall.check_bbox(
                bbox_zyx=(z0, y0, x0, z1, y1, x1),
                purpose=purpose,
                scroll=scroll,
                volume_id=volume_id,
                pyramid_level=pyramid_level,
                note=f"stos_rasterize:{self.parquet_path.name}",
            )

        scale = float(2 ** int(pyramid_level))
        scale_inv = 1.0 / scale
        d, h, w = z1 - z0, y1 - y0, x1 - x0
        ink_target = np.zeros((d, h, w), dtype=np.float32)
        ink_mask = np.zeros((d, h, w), dtype=np.float32)

        row_ids = self.scroll_rows.get(scroll)
        if row_ids is None or len(row_ids) == 0:
            return {"ink_target": ink_target, "ink_mask": ink_mask, "n_pos_pts": 0, "n_neg_pts": 0}

        # Filter spatially in level-0 coords (margin of 1 level-0 voxel for rounding)
        margin = scale + 1.0
        lo0 = np.array([z0 * scale - margin, y0 * scale - margin, x0 * scale - margin], dtype=np.float32)
        hi0 = np.array([z1 * scale + margin, y1 * scale + margin, x1 * scale + margin], dtype=np.float32)
        r_min = self.mins[row_ids]
        r_max = self.maxs[row_ids]
        hit = np.all(r_max >= lo0, axis=1) & np.all(r_min <= hi0, axis=1)
        if not include_grown:
            hit &= ~self.grown[row_ids]
        cand_rows = row_ids[hit]

        neg_pts_list: list[np.ndarray] = []
        pos_pts_list: list[np.ndarray] = []
        for r in cand_rows:
            s, e = int(self.offsets[r]), int(self.offsets[r + 1])
            seg = self.pts[s:e]
            lbl = str(self.labels[r]).strip().lower()
            if lbl in self.POSITIVE_LABELS:
                pos_pts_list.append(seg)
            elif lbl in self.NEGATIVE_LABELS:
                neg_pts_list.append(seg)

        n_neg = 0
        n_pos = 0
        if neg_pts_list:
            neg_cat = np.concatenate(neg_pts_list, axis=0)
            if self.firewall is not None:
                self.firewall.check_points_zyx(neg_cat, purpose=purpose, scroll=scroll, volume_id=volume_id)
            _, vox_neg = _rasterize_points_mask(
                neg_cat, (z0, y0, x0), (d, h, w), scale_inv, dilate_radius=dilate_radius
            )
            if len(vox_neg) > 0:
                ink_mask[vox_neg[:, 0], vox_neg[:, 1], vox_neg[:, 2]] = 1.0
                ink_target[vox_neg[:, 0], vox_neg[:, 1], vox_neg[:, 2]] = 0.0
                n_neg = int(len(vox_neg))
        if pos_pts_list:
            pos_cat = np.concatenate(pos_pts_list, axis=0)
            if self.firewall is not None:
                self.firewall.check_points_zyx(pos_cat, purpose=purpose, scroll=scroll, volume_id=volume_id)
            _, vox_pos = _rasterize_points_mask(
                pos_cat, (z0, y0, x0), (d, h, w), scale_inv, dilate_radius=dilate_radius
            )
            if len(vox_pos) > 0:
                ink_mask[vox_pos[:, 0], vox_pos[:, 1], vox_pos[:, 2]] = 1.0
                ink_target[vox_pos[:, 0], vox_pos[:, 1], vox_pos[:, 2]] = 1.0
                n_pos = int(len(vox_pos))

        return {"ink_target": ink_target, "ink_mask": ink_mask, "n_pos_pts": n_pos, "n_neg_pts": n_neg}

    def find_balanced_crops(
        self,
        *,
        scroll: str,
        crop_shape_zyx: tuple[int, int, int],
        pyramid_level: int = 0,
        min_pos_pts: int = 100,
        min_neg_pts: int = 100,
        max_crops: int = 12,
        include_grown: bool = True,
    ) -> list[dict[str, Any]]:
        """Discover non-overlapping `crop_shape_zyx` bboxes with high both-class scribble counts."""
        row_ids = self.scroll_rows.get(scroll)
        if row_ids is None or len(row_ids) == 0:
            return []
        scale = float(2 ** int(pyramid_level))
        cd, ch, cw = (int(v) for v in crop_shape_zyx)
        bins: dict[tuple[int, int, int], list[int]] = defaultdict(lambda: [0, 0])  # [pos, neg]
        for r in row_ids:
            if not include_grown and self.grown[r]:
                continue
            s, e = int(self.offsets[r]), int(self.offsets[r + 1])
            if e <= s:
                continue
            lbl = str(self.labels[r]).strip().lower()
            is_pos = lbl in self.POSITIVE_LABELS
            is_neg = lbl in self.NEGATIVE_LABELS
            if not (is_pos or is_neg):
                continue
            mid = 0.5 * (self.mins[r] + self.maxs[r]) / scale
            bz, by, bx = int(mid[0] // cd), int(mid[1] // ch), int(mid[2] // cw)
            if is_pos:
                bins[(bz, by, bx)][0] += e - s
            else:
                bins[(bz, by, bx)][1] += e - s

        ranked = []
        for (bz, by, bx), (npos, nneg) in bins.items():
            if npos >= min_pos_pts and nneg >= min_neg_pts:
                score = min(npos, nneg) + 0.1 * (npos + nneg)
                bbox = (bz * cd, by * ch, bx * cw, (bz + 1) * cd, (by + 1) * ch, (bx + 1) * cw)
                ranked.append({"score": float(score), "bbox_zyx": bbox, "est_pos_pts": npos, "est_neg_pts": nneg})
        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:max_crops]


class TwoFacedParquetIndex:
    """Fast spatially-indexed rasterizer for `pherc1667_two_faced.parquet` (Head A + Head B)."""

    SURFACE_POS_LABELS = frozenset({"recto", "verso", "boundary", "recto_fibre", "verso_fibre"})
    SURFACE_NEG_LABELS = frozenset({"air"})
    RECTO_LABELS = frozenset({"recto", "recto_fibre"})
    VERSO_LABELS = frozenset({"verso", "verso_fibre"})

    def __init__(self, parquet_path: str | Path, *, firewall: ComplianceFirewall | None = None) -> None:
        self.parquet_path = Path(parquet_path)
        self.firewall = firewall
        table = pq.read_table(str(self.parquet_path), columns=["group", "label", "points_zyx", "normals_zyx"])
        self.groups = np.asarray(table["group"].to_pylist(), dtype=object)
        self.labels = np.asarray(table["label"].to_pylist(), dtype=object)
        self.pts, self.pts_offsets, pts_valid = _unpack_point_list_column(table["points_zyx"])
        self.normals, self.nrm_offsets, self.nrm_valid = _unpack_point_list_column(table["normals_zyx"])
        self.mins, self.maxs = _row_bounds(self.pts, self.pts_offsets, pts_valid)

    def rasterize_bbox(
        self,
        *,
        bbox_zyx: tuple[int, int, int, int, int, int],
        volume_id: str = "20251217075048",
        pyramid_level: int = 0,
        purpose: str = "train",
    ) -> dict[str, Any]:
        """Rasterize Head A (`surface`) + Head B (`recto`, `verso`, `normals_zyx`) in `bbox_zyx`."""
        z0, y0, x0, z1, y1, x1 = (int(v) for v in bbox_zyx)
        if self.firewall is not None:
            self.firewall.check_bbox(
                bbox_zyx=(z0, y0, x0, z1, y1, x1),
                purpose=purpose,
                scroll="PHerc1667",
                volume_id=volume_id,
                pyramid_level=pyramid_level,
                note=f"two_faced_rasterize:{self.parquet_path.name}",
            )

        scale = float(2 ** int(pyramid_level))
        scale_inv = 1.0 / scale
        margin = scale + 1.0
        lo0 = np.array([z0 * scale - margin, y0 * scale - margin, x0 * scale - margin], dtype=np.float32)
        hi0 = np.array([z1 * scale + margin, y1 * scale + margin, x1 * scale + margin], dtype=np.float32)
        hit = np.all(self.maxs >= lo0, axis=1) & np.all(self.mins <= hi0, axis=1)
        cand_rows = np.nonzero(hit)[0]

        d, h, w = z1 - z0, y1 - y0, x1 - x0
        surface_target = np.zeros((d, h, w), dtype=np.float32)
        surface_mask = np.zeros((d, h, w), dtype=np.float32)
        recto_target = np.zeros((d, h, w), dtype=np.float32)
        verso_target = np.zeros((d, h, w), dtype=np.float32)
        rv_mask = np.zeros((d, h, w), dtype=np.float32)
        normal_accum = np.zeros((3, d, h, w), dtype=np.float32)
        normal_count = np.zeros((d, h, w), dtype=np.float32)

        for r in cand_rows:
            s, e = int(self.pts_offsets[r]), int(self.pts_offsets[r + 1])
            seg = self.pts[s:e]
            in_idx, vox = _rasterize_points_mask(seg, (z0, y0, x0), (d, h, w), scale_inv, dilate_radius=0)
            if len(vox) == 0:
                continue
            vz, vy, vx = vox[:, 0], vox[:, 1], vox[:, 2]
            lbl = str(self.labels[r]).strip().lower()
            if lbl in self.SURFACE_POS_LABELS:
                surface_target[vz, vy, vx] = 1.0
                surface_mask[vz, vy, vx] = 1.0
            elif lbl in self.SURFACE_NEG_LABELS:
                surface_target[vz, vy, vx] = 0.0
                surface_mask[vz, vy, vx] = 1.0

            if lbl in self.RECTO_LABELS:
                recto_target[vz, vy, vx] = 1.0
                verso_target[vz, vy, vx] = 0.0
                rv_mask[vz, vy, vx] = 1.0
            elif lbl in self.VERSO_LABELS:
                recto_target[vz, vy, vx] = 0.0
                verso_target[vz, vy, vx] = 1.0
                rv_mask[vz, vy, vx] = 1.0

            if bool(self.nrm_valid[r]):
                ns, ne = int(self.nrm_offsets[r]), int(self.nrm_offsets[r + 1])
                if ne - ns == e - s:
                    nseg = self.normals[ns:ne][in_idx]
                    normal_accum[0, vz, vy, vx] += nseg[:, 0]
                    normal_accum[1, vz, vy, vx] += nseg[:, 1]
                    normal_accum[2, vz, vy, vx] += nseg[:, 2]
                    normal_count[vz, vy, vx] += 1.0

        normal_mask = (normal_count > 0).astype(np.float32)[None]
        normal_target = np.zeros((3, d, h, w), dtype=np.float32)
        valid_n = normal_count > 0
        if np.any(valid_n):
            raw_n = normal_accum[:, valid_n]
            nrm = np.linalg.norm(raw_n, axis=0, keepdims=True)
            good = (nrm[0] > 1e-6)
            unit_n = np.zeros_like(raw_n)
            unit_n[:, good] = raw_n[:, good] / nrm[:, good]
            normal_target[:, valid_n] = unit_n
            normal_mask[0, valid_n] = good.astype(np.float32)

        return {
            "surface_target": surface_target,
            "surface_mask": surface_mask,
            "recto_target": recto_target,
            "verso_target": verso_target,
            "rv_mask": rv_mask,
            "normal_target": normal_target,
            "normal_mask": normal_mask,
            "n_matched_rows": int(len(cand_rows)),
        }
