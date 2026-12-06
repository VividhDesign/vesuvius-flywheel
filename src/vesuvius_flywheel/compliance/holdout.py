"""Spatial holdout polygon/box guards (train/predict overlap) and publication embargo locks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


class SpatialOverlapError(RuntimeError):
    """Raised when a prediction region overlaps a training annotation polygon/box."""


class EmbargoViolationError(RuntimeError):
    """Raised when attempting to publish embargoed text discovery assets prematurely."""


@dataclass(frozen=True)
class SpatialRegion3D:
    """Axis-aligned 3D bounding box (or optional 2D YX polygon) in level-0 scroll space."""

    scroll: str
    volume_id: str
    z0: float
    y0: float
    x0: float
    z1: float
    y1: float
    x1: float
    label: str = ""
    polygon_yx: tuple[tuple[float, float], ...] | None = None

    def overlaps(self, other: "SpatialRegion3D", *, margin_vox: float = 0.0) -> bool:
        if self.scroll != other.scroll:
            return False
        if self.volume_id and other.volume_id and self.volume_id != other.volume_id:
            return False
        z_ov = (self.z0 - margin_vox) < other.z1 and (self.z1 + margin_vox) > other.z0
        y_ov = (self.y0 - margin_vox) < other.y1 and (self.y1 + margin_vox) > other.y0
        x_ov = (self.x0 - margin_vox) < other.x1 and (self.x1 + margin_vox) > other.x0
        if not (z_ov and y_ov and x_ov):
            return False
        if self.polygon_yx is not None and other.polygon_yx is not None:
            return _polygons_intersect(self.polygon_yx, other.polygon_yx)
        return True


def _segments_intersect(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> bool:
    def ccw(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        return float((p3[1] - p1[1]) * (p2[0] - p1[0]) - (p2[1] - p1[1]) * (p3[0] - p1[0]))

    d1 = ccw(a1, a2, b1)
    d2 = ccw(a1, a2, b2)
    d3 = ccw(b1, b2, a1)
    d4 = ccw(b1, b2, a2)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def _point_in_polygon(pt: np.ndarray, poly: np.ndarray) -> bool:
    y, x = float(pt[0]), float(pt[1])
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        yi, xi = float(poly[i, 0]), float(poly[i, 1])
        yj, xj = float(poly[j, 0]), float(poly[j, 1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _polygons_intersect(poly_a: Sequence[tuple[float, float]], poly_b: Sequence[tuple[float, float]]) -> bool:
    a = np.asarray(poly_a, dtype=np.float64)
    b = np.asarray(poly_b, dtype=np.float64)
    if len(a) < 3 or len(b) < 3:
        return True
    if any(_point_in_polygon(p, b) for p in a) or any(_point_in_polygon(p, a) for p in b):
        return True
    for i in range(len(a)):
        a1, a2 = a[i], a[(i + 1) % len(a)]
        for j in range(len(b)):
            b1, b2 = b[j], b[(j + 1) % len(b)]
            if _segments_intersect(a1, a2, b1, b2):
                return True
    return False


class SpatialHoldoutGuard:
    """Prevents train/predict overlap across First Letters, Title, and Grand Prize tracks."""

    def __init__(self, training_regions: Iterable[SpatialRegion3D] = (), *, margin_vox: float = 32.0) -> None:
        self.training_regions: list[SpatialRegion3D] = list(training_regions)
        self.margin_vox = float(margin_vox)

    def register_training_region(self, region: SpatialRegion3D) -> None:
        self.training_regions.append(region)

    def assert_no_overlap(self, candidate: SpatialRegion3D) -> None:
        for train_region in self.training_regions:
            if train_region.overlaps(candidate, margin_vox=self.margin_vox):
                raise SpatialOverlapError(
                    f"Predict region {candidate.label or candidate} on {candidate.scroll}/{candidate.volume_id} "
                    f"overlaps training region {train_region.label or train_region} (margin={self.margin_vox} vox)."
                )

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([asdict(r) for r in self.training_regions], indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Path | str, *, margin_vox: float = 32.0) -> "SpatialHoldoutGuard":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        regions = []
        for item in raw:
            poly = item.get("polygon_yx")
            regions.append(
                SpatialRegion3D(
                    scroll=item["scroll"],
                    volume_id=item["volume_id"],
                    z0=float(item["z0"]),
                    y0=float(item["y0"]),
                    x0=float(item["x0"]),
                    z1=float(item["z1"]),
                    y1=float(item["y1"]),
                    x1=float(item["x1"]),
                    label=item.get("label", ""),
                    polygon_yx=tuple((float(pt[0]), float(pt[1])) for pt in poly) if poly else None,
                )
            )
        return cls(regions, margin_vox=margin_vox)


class EmbargoGuard:
    """Prevents accidental public export of embargoed First Letters / Title / Grand Prize text."""

    EMBARGOED_TRACKS: frozenset[str] = frozenset({"first_letters", "paris4_title", "grand_prize"})

    def __init__(self, award_announced: dict[str, bool] | None = None) -> None:
        self.award_announced = dict(award_announced or {})

    def assert_export_allowed(self, *, track: str, destination_visibility: str) -> None:
        vis = destination_visibility.strip().lower()
        if vis not in {"private", "public"}:
            raise ValueError(f"destination_visibility must be 'private' or 'public', got {destination_visibility!r}")
        if vis == "private":
            return
        if track in self.EMBARGOED_TRACKS and not self.award_announced.get(track, False):
            raise EmbargoViolationError(
                f"EMBARGO LOCK: Refusing public export for track={track!r} before official prize announcement! "
                "Keep text discoveries private and export only open-source tooling for Monthly Progress Prizes."
            )

    @staticmethod
    def write_private_metadata(path: Path | str, *, track: str, summary: dict) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embargo_status": "PRIVATE_DO_NOT_POST",
            "track": track,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            **summary,
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p
