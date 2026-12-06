"""Z-split-safe 3D dataset, Leave-One-Scroll-Out (LOSO) splitter, and Parquet label ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from vesuvius_flywheel.compliance.firewall import ComplianceFirewall
from vesuvius_flywheel.ink3d.augment import TrainingAugmentPipeline3d, local_3d_quantile_normalize
from vesuvius_flywheel.io.ome_zarr import OmeZarrVolume


@dataclass(frozen=True)
class SubvolumeSampleSpec:
    """Metadata and Zarr sources for a single 3D training/validation subvolume crop."""

    scroll: str
    volume_id: str
    ct_zarr: str
    bbox_zyx: tuple[int, int, int, int, int, int]
    voxel_size_um: float
    pyramid_level: int = 0
    ink_zarr: str | None = None
    supervision_zarr: str | None = None
    surface_zarr: str | None = None
    recto_zarr: str | None = None
    verso_zarr: str | None = None
    normal_zarr: str | None = None


def build_loso_splits(
    samples: Sequence[SubvolumeSampleSpec],
    *,
    val_scroll: str | None = None,
) -> dict[str, tuple[list[SubvolumeSampleSpec], list[SubvolumeSampleSpec]]]:
    """Build Leave-One-Scroll-Out (LOSO) `(train, val)` splits preventing scroll leakage."""
    scrolls = sorted({s.scroll for s in samples})
    if val_scroll is not None:
        if val_scroll not in scrolls:
            raise ValueError(f"val_scroll {val_scroll!r} not in sample scrolls {scrolls}")
        return {
            val_scroll: (
                [s for s in samples if s.scroll != val_scroll],
                [s for s in samples if s.scroll == val_scroll],
            )
        }
    return {
        held: (
            [s for s in samples if s.scroll != held],
            [s for s in samples if s.scroll == held],
        )
        for held in scrolls
    }


def load_stos_parquet_scribbles(
    parquet_path: str | Path,
    *,
    scroll: str | None = None,
    firewall: ComplianceFirewall | None = None,
    volume_id: str | None = None,
    include_grown: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Load `stos_ink_labels.parquet` polylines and enforce Z-split compliance on every point."""
    table = pq.read_table(str(parquet_path))
    if scroll is not None and "scroll" in table.column_names:
        import pyarrow.compute as pc

        table = table.filter(pc.equal(table["scroll"], scroll))
    if not include_grown and "grown" in table.column_names:
        import pyarrow.compute as pc

        table = table.filter(pc.equal(table["grown"], False))

    pts_list = table["points_zyx"].to_pylist()
    labels_raw = table["label"].to_pylist()
    all_pts: list[np.ndarray] = []
    all_lbl: list[np.ndarray] = []
    for pts, lbl in zip(pts_list, labels_raw):
        arr = np.asarray(pts, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
            continue
        is_ink = 1 if str(lbl).strip().lower() == "ink" else 0
        all_pts.append(arr)
        all_lbl.append(np.full(len(arr), is_ink, dtype=np.int64))
    if not all_pts:
        return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.int64)
    pts_cat = np.concatenate(all_pts, axis=0)
    lbl_cat = np.concatenate(all_lbl, axis=0)
    if firewall is not None:
        firewall.check_points_zyx(
            pts_cat,
            purpose="train",
            scroll=scroll,
            volume_id=volume_id,
            note=f"stos_parquet:{Path(parquet_path).name}",
        )
    return pts_cat, lbl_cat


class ZSplitSafeVolumeDataset(Dataset):
    """Compliance-firewalled 3D training dataset reading OME-Zarr subvolumes.

    Every sample bbox is validated at initialization AND on every `__getitem__` call
    via `ComplianceFirewall.check_bbox(..., purpose=self.purpose)`.
    """

    def __init__(
        self,
        specs: Sequence[SubvolumeSampleSpec],
        *,
        firewall: ComplianceFirewall,
        purpose: str = "train",
        augment: bool = True,
        seed: int = 42,
        crop_shape_zyx: tuple[int, int, int] | None = None,
    ) -> None:
        self.specs = list(specs)
        self.firewall = firewall
        self.purpose = purpose
        self.augment_pipeline = TrainingAugmentPipeline3d(seed=seed) if augment else None
        self.crop_shape_zyx = crop_shape_zyx
        self._vol_cache: dict[tuple[str, int], OmeZarrVolume] = {}

        # Eager firewall check on all configured training specs before any epoch starts
        for sp in self.specs:
            self.firewall.check_bbox(
                bbox_zyx=sp.bbox_zyx,
                purpose=self.purpose,
                scroll=sp.scroll,
                volume_id=sp.volume_id,
                source_uri=sp.ct_zarr,
                pyramid_level=sp.pyramid_level,
                note="dataset_init",
            )

    def _open_cached(self, uri: str, level: int, scroll: str, vid: str) -> OmeZarrVolume:
        key = (uri, level)
        vol = self._vol_cache.get(key)
        if vol is None:
            vol = OmeZarrVolume(
                uri,
                level=level,
                scroll=scroll,
                volume_id=vid,
                firewall=self.firewall,
            )
            self._vol_cache[key] = vol
        return vol

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sp = self.specs[index]
        # Re-verify every crop on read (defense-in-depth against mutated specs)
        self.firewall.check_bbox(
            bbox_zyx=sp.bbox_zyx,
            purpose=self.purpose,
            scroll=sp.scroll,
            volume_id=sp.volume_id,
            source_uri=sp.ct_zarr,
            pyramid_level=sp.pyramid_level,
            note="dataset_getitem",
        )
        ct_vol = self._open_cached(sp.ct_zarr, sp.pyramid_level, sp.scroll, sp.volume_id)
        ct = ct_vol.read_bbox(sp.bbox_zyx, purpose=self.purpose)
        ct_t = torch.from_numpy(ct[None].astype(np.float32, copy=False))

        targets: dict[str, torch.Tensor] = {}
        d, h, w = ct.shape
        if sp.ink_zarr:
            ink = self._open_cached(sp.ink_zarr, sp.pyramid_level, sp.scroll, sp.volume_id).read_bbox(
                sp.bbox_zyx, purpose=self.purpose
            )
            targets["ink_target"] = torch.from_numpy((ink[None] > 0).astype(np.float32))
        else:
            targets["ink_target"] = torch.zeros((1, d, h, w), dtype=torch.float32)

        if sp.supervision_zarr:
            sup = self._open_cached(sp.supervision_zarr, sp.pyramid_level, sp.scroll, sp.volume_id).read_bbox(
                sp.bbox_zyx, purpose=self.purpose
            )
            targets["ink_mask"] = torch.from_numpy((sup[None] > 0).astype(np.float32))
        else:
            targets["ink_mask"] = torch.ones((1, d, h, w), dtype=torch.float32)

        for key, zpath in (
            ("surface_target", sp.surface_zarr),
            ("recto_target", sp.recto_zarr),
            ("verso_target", sp.verso_zarr),
        ):
            if zpath:
                arr = self._open_cached(zpath, sp.pyramid_level, sp.scroll, sp.volume_id).read_bbox(
                    sp.bbox_zyx, purpose=self.purpose
                )
                targets[key] = torch.from_numpy((arr[None] > 0).astype(np.float32))

        if self.augment_pipeline is not None:
            ct_norm, targets = self.augment_pipeline(ct_t, targets)
        else:
            ct_norm = local_3d_quantile_normalize(ct_t)

        return {
            "ct": ct_norm,
            "spacing_um": torch.tensor(sp.voxel_size_um, dtype=torch.float32),
            "scroll": sp.scroll,
            "volume_id": sp.volume_id,
            **targets,
        }


class InMemoryZSplitSafeDataset(Dataset):
    """Fast in-memory subvolume dataset enforcing ComplianceFirewall on every crop."""

    def __init__(
        self,
        samples: Sequence[dict[str, Any]],
        *,
        firewall: ComplianceFirewall,
        purpose: str = "train",
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.firewall = firewall
        self.purpose = purpose
        self.augment_pipeline = TrainingAugmentPipeline3d(seed=seed) if augment else None
        known_keys = (
            "ink_target",
            "ink_mask",
            "surface_target",
            "surface_mask",
            "recto_target",
            "verso_target",
            "rv_mask",
            "normal_target",
            "normal_mask",
        )
        present = {k for s in self.samples for k in known_keys if s.get(k) is not None}
        self._target_keys = [k for k in known_keys if k in present]
        for s in self.samples:
            self.firewall.check_bbox(
                bbox_zyx=s["bbox_zyx"],
                purpose=self.purpose,
                scroll=s["scroll"],
                volume_id=s["volume_id"],
                pyramid_level=int(s.get("pyramid_level", 0)),
                note="in_memory_init",
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        self.firewall.check_bbox(
            bbox_zyx=s["bbox_zyx"],
            purpose=self.purpose,
            scroll=s["scroll"],
            volume_id=s["volume_id"],
            pyramid_level=int(s.get("pyramid_level", 0)),
            note="in_memory_getitem",
        )
        ct_t = torch.as_tensor(s["ct"], dtype=torch.float32)
        if ct_t.ndim == 3:
            ct_t = ct_t.unsqueeze(0)
        _, d, h, w = ct_t.shape
        targets: dict[str, torch.Tensor] = {}
        for k in self._target_keys:
            if s.get(k) is not None:
                t = torch.as_tensor(s[k], dtype=torch.float32)
                if t.ndim == 3:
                    t = t.unsqueeze(0)
                targets[k] = t
            elif k == "normal_target":
                nt = torch.zeros((3, d, h, w), dtype=torch.float32)
                nt[0] = 1.0  # unit vector dummy to keep normalize() finite with normal_mask=0
                targets[k] = nt
            else:
                targets[k] = torch.zeros((1, d, h, w), dtype=torch.float32)
        if self.augment_pipeline is not None:
            ct_norm, targets = self.augment_pipeline(ct_t, targets)
        else:
            ct_norm = local_3d_quantile_normalize(ct_t)
        return {
            "ct": ct_norm,
            "spacing_um": torch.tensor(float(s["voxel_size_um"]), dtype=torch.float32),
            "scroll": s["scroll"],
            "volume_id": s["volume_id"],
            **targets,
        }
