"""Vesuvius Challenge Open-Data catalog & prize registry loader."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np


def _default_catalog_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "catalog"


@dataclass(frozen=True)
class VolumeRecord:
    """Metadata and S3 origins for one CT scan volume."""

    scroll: str
    volume_id: str
    pixel_size_um: float | None
    energy_keV: float | None
    s3_uri: str | None
    shape_zyx: tuple[int, int, int] | None = None
    chunks_zyx: tuple[int, int, int] | None = None
    representations: dict[str, list[str]] = field(default_factory=dict)


class OpenDataCatalog:
    """Query interface over the local Vesuvius Open-Data catalog and prize registries."""

    def __init__(self, catalog_dir: Path | str | None = None) -> None:
        self.catalog_dir = Path(catalog_dir) if catalog_dir else _default_catalog_dir()
        self.metadata = json.loads((self.catalog_dir / "metadata.min.json").read_text(encoding="utf-8"))
        self.grand_prize = json.loads(
            (self.catalog_dir / "grand_prize_2027_registry.json").read_text(encoding="utf-8")
        )
        self.first_letters = json.loads(
            (self.catalog_dir / "first_letters_2027_registry.json").read_text(encoding="utf-8")
        )
        p4_path = self.catalog_dir / "paris4_volumes.json"
        self.paris4_volumes = json.loads(p4_path.read_text(encoding="utf-8")) if p4_path.exists() else {}

    @property
    def samples(self) -> dict[str, Any]:
        return self.metadata["samples"]

    def list_scrolls(self) -> list[str]:
        return sorted(self.samples.keys())

    def get_volume(self, scroll: str, volume_id: str) -> VolumeRecord:
        if scroll not in self.samples:
            raise KeyError(f"Unknown scroll {scroll!r}")
        vols = self.samples[scroll].get("volumes", {})
        if volume_id not in vols:
            raise KeyError(f"Scroll {scroll!r} has no volume {volume_id!r}")
        v = vols[volume_id]
        props = v.get("properties", {})
        reps: dict[str, list[str]] = {}
        zarr_uri: str | None = None
        for d in v.get("data", []):
            dtype = str(d.get("type", "unknown"))
            for orig in d.get("origins", []):
                uri = f"s3://vesuvius-challenge-open-data/{orig['path'].rstrip('/')}"
                reps.setdefault(dtype, []).append(uri)
                if dtype == "ome-zarr" and zarr_uri is None:
                    zarr_uri = uri
        shape = None
        chunks = None
        if scroll in self.grand_prize and self.grand_prize[scroll]["volume_id"] == volume_id:
            shape = tuple(self.grand_prize[scroll]["shape_zyx"])
            chunks = tuple(self.grand_prize[scroll]["chunks_zyx"])
        elif scroll in self.first_letters and self.first_letters[scroll]["volume_id"] == volume_id:
            s_val = self.first_letters[scroll].get("shape_zyx")
            c_val = self.first_letters[scroll].get("chunks_zyx")
            if s_val:
                shape = tuple(s_val)
            if c_val:
                chunks = tuple(c_val)
        elif scroll == "PHercParis4" and volume_id in self.paris4_volumes:
            s_val = self.paris4_volumes[volume_id].get("shape_zyx")
            if isinstance(s_val, list):
                shape = tuple(s_val)
        return VolumeRecord(
            scroll=scroll,
            volume_id=volume_id,
            pixel_size_um=props.get("pixel_size_um"),
            energy_keV=props.get("energy_keV"),
            s3_uri=zarr_uri,
            shape_zyx=shape,
            chunks_zyx=chunks,
            representations=reps,
        )

    def get_segments(self, scroll: str) -> list[dict[str, Any]]:
        if scroll not in self.samples:
            raise KeyError(f"Unknown scroll {scroll!r}")
        segs = self.samples[scroll].get("segments", {})
        out: list[dict[str, Any]] = []
        for seg_id, seg in segs.items():
            out.append({"segment_id": seg_id, **seg})
        return out

    def get_transform_matrix(self, scroll: str, from_volume_id: str, to_volume_id: str) -> np.ndarray | None:
        s = self.samples.get(scroll, {})
        vtx = s.get("sample", {}).get("properties", {}).get("volume_transforms") or []
        for group in vtx:
            if str(group.get("from_volume_id")) == str(from_volume_id):
                for tx in group.get("transforms", []):
                    if str(tx.get("to_volume_id")) == str(to_volume_id) and "matrix" in tx:
                        mat = np.asarray(tx["matrix"], dtype=np.float64)
                        if mat.shape == (3, 4):
                            return mat
        return None

    def grand_prize_volumes(self) -> list[VolumeRecord]:
        return [self.get_volume(s, info["volume_id"]) for s, info in sorted(self.grand_prize.items())]

    def first_letters_volumes(self) -> list[VolumeRecord]:
        return [self.get_volume(s, info["volume_id"]) for s, info in sorted(self.first_letters.items())]
