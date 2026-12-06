"""Automated compliance firewall enforcing 3D Ink Detection Prize Z-split rules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


class ComplianceViolationError(RuntimeError):
    """Raised immediately when an operation touches a reserved 3D Ink Prize evaluation region."""


DINOVOL_EXEMPT_REPOS: frozenset[str] = frozenset(
    {
        "scrollprize/dinovol_v2_ps8_with_paris4_352500",
        "scrollprize/dinovol_v2_ps6_step032350",
        "scrollprize/dinovol_v2_ps8_supcon3class_step362500",
    }
)

FORBIDDEN_PURPOSES: frozenset[str] = frozenset(
    {
        "train",
        "training",
        "finetune",
        "ssl",
        "pseudo_label",
        "distillation",
        "teacher_inference",
        "normalization_stat",
        "hand_label",
    }
)

ALLOWED_PURPOSES: frozenset[str] = frozenset(
    {
        "eval_inspection",
        "inference_eval",
        "submission_predict",
    }
)


def _default_data_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "catalog"


@dataclass(frozen=True)
class GrandPrizeVolumeRule:
    """Reserved-Z rule for one of the 13 eligible 2027 Grand Prize 8-9 um volumes."""

    scroll: str
    volume_id: str
    z_max: int
    pixel_size_um: float
    s3_uri: str
    shape_zyx: tuple[int, int, int]
    other_volumes: dict[str, float] = field(default_factory=dict)
    volume_transforms: list[dict[str, Any]] = field(default_factory=list)

    @property
    def reserved_z_cutoff(self) -> float:
        """Exact (2/3) * z_max threshold in level-0 coordinates; z >= cutoff is reserved."""
        return (2.0 * float(self.z_max)) / 3.0

    @property
    def max_allowed_z_exclusive(self) -> int:
        """Largest integer stop z_stop such that all voxels z < z_stop satisfy z < (2/3)*z_max."""
        return int(np.ceil(self.reserved_z_cutoff))


@dataclass(frozen=True)
class ProvenanceEntry:
    """Auditable record of a volume/region read during training or distillation."""

    timestamp_utc: str
    scroll: str
    volume_id: str
    purpose: str
    bbox_zyx: tuple[int, int, int, int, int, int]
    pyramid_level: int
    level0_z_range: tuple[float, float]
    gp_cutoff_z: float | None
    compliant: bool
    note: str = ""


class ComplianceFirewall:
    """Enforces the 3D Ink Prize Z >= (2/3)*z_max holdout across all 13 Grand Prize volumes.

    Any attempt to sample crops, generate pseudo-labels, run teacher models, or compute
    normalization statistics touching the highest-Z third of any of the 13 Grand Prize
    8-9 um volumes (or any unregistered/overlapping scan of those scrolls) raises a fatal
    ``ComplianceViolationError``.
    """

    def __init__(
        self,
        registry_path: Path | str | None = None,
        metadata_path: Path | str | None = None,
        *,
        strict_unregistered_cross_scan: bool = True,
    ) -> None:
        data_dir = _default_data_dir()
        self.registry_path = Path(registry_path) if registry_path else data_dir / "grand_prize_2027_registry.json"
        self.metadata_path = Path(metadata_path) if metadata_path else data_dir / "metadata.min.json"
        self.strict_unregistered_cross_scan = bool(strict_unregistered_cross_scan)
        self.rules: dict[str, GrandPrizeVolumeRule] = {}
        self.volume_to_scroll: dict[str, str] = {}
        self._provenance: list[ProvenanceEntry] = []
        self._load_registry()

    def _load_registry(self) -> None:
        if not self.registry_path.is_file():
            raise FileNotFoundError(
                f"Grand Prize 2027 registry missing at {self.registry_path}. "
                "Cannot run safely without all 13 GP volume z_max limits."
            )
        raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        if len(raw) != 13:
            raise ValueError(f"Expected 13 Grand Prize volumes in {self.registry_path}, got {len(raw)}")
        for scroll, entry in raw.items():
            shape = tuple(int(v) for v in entry["shape_zyx"])
            z_max = int(entry["z_max"])
            if z_max != shape[0] or z_max <= 0:
                raise ValueError(f"Invalid z_max={z_max} vs shape={shape} for {scroll}")
            rule = GrandPrizeVolumeRule(
                scroll=str(scroll),
                volume_id=str(entry["volume_id"]),
                z_max=z_max,
                pixel_size_um=float(entry["pixel_size_um"]),
                s3_uri=str(entry["s3_uri"]),
                shape_zyx=(shape[0], shape[1], shape[2]),
                other_volumes={str(k): float(v) for k, v in (entry.get("other_volumes") or {}).items()},
                volume_transforms=list(entry.get("volume_transforms") or []),
            )
            self.rules[rule.scroll] = rule
            self.volume_to_scroll[rule.volume_id] = rule.scroll
            for other_vid in rule.other_volumes:
                self.volume_to_scroll[other_vid] = rule.scroll

    @staticmethod
    def infer_scroll_and_volume(identifier: str | Path) -> tuple[str | None, str | None]:
        """Extract scroll name and 14-digit volume timestamp ID from a path, URL, or label."""
        text = str(identifier)
        scroll_match = re.search(r"(PHerc(?:Paris\d+(?:Fr\d+)?|MANB?p?|MAN5|\d+[A-Za-z]*))", text)
        vol_match = re.search(r"(\d{14})", text)
        scroll = scroll_match.group(1) if scroll_match else None
        vol_id = vol_match.group(1) if vol_match else None
        return scroll, vol_id

    def _resolve_rule(
        self,
        *,
        scroll: str | None = None,
        volume_id: str | None = None,
        source_uri: str | Path | None = None,
    ) -> tuple[GrandPrizeVolumeRule | None, str | None, str | None]:
        inferred_scroll, inferred_vid = (
            self.infer_scroll_and_volume(source_uri) if source_uri is not None else (None, None)
        )
        eff_scroll = scroll or inferred_scroll
        eff_vid = volume_id or inferred_vid
        if eff_scroll is None and eff_vid is not None:
            eff_scroll = self.volume_to_scroll.get(eff_vid)
        if eff_scroll is not None and eff_scroll in self.rules:
            return self.rules[eff_scroll], eff_scroll, eff_vid
        return None, eff_scroll, eff_vid

    @staticmethod
    def _find_transform_matrix(rule: GrandPrizeVolumeRule, from_vid: str) -> np.ndarray | None:
        for group in rule.volume_transforms:
            if str(group.get("from_volume_id")) == str(from_vid):
                for tx in group.get("transforms", []):
                    if str(tx.get("to_volume_id")) == rule.volume_id and "matrix" in tx:
                        mat = np.asarray(tx["matrix"], dtype=np.float64)
                        if mat.shape == (3, 4):
                            return mat
        return None

    @staticmethod
    def _validate_purpose(purpose: str) -> str:
        norm = purpose.strip().lower()
        if norm not in FORBIDDEN_PURPOSES and norm not in ALLOWED_PURPOSES:
            expected = sorted(FORBIDDEN_PURPOSES | ALLOWED_PURPOSES)
            raise ValueError(f"Unknown compliance purpose {purpose!r}; expected one of {expected}")
        return norm

    def check_bbox(
        self,
        *,
        bbox_zyx: Sequence[int | float],
        purpose: str,
        scroll: str | None = None,
        volume_id: str | None = None,
        source_uri: str | Path | None = None,
        pyramid_level: int = 0,
        note: str = "",
    ) -> ProvenanceEntry:
        """Assert that a ZYX bounding box `[z0, y0, x0, z1, y1, x1]` is legal for `purpose`.

        For any forbidden purpose (training, pseudo-labeling, teacher inference, normalization
        statistics, hand labeling), raises ``ComplianceViolationError`` if any voxel touches
        ``z >= (2/3) * z_max`` on any of the 13 Grand Prize volumes, or if the bbox comes
        from an unregistered cross-resolution scan of one of those 13 scrolls.
        """
        norm_purpose = self._validate_purpose(purpose)
        if len(bbox_zyx) != 6:
            raise ValueError(f"bbox_zyx must have 6 values [z0, y0, x0, z1, y1, x1], got {bbox_zyx!r}")
        z0, y0, x0, z1, y1, x2 = (float(v) for v in bbox_zyx)
        if z1 <= z0 or y1 <= y0 or x2 <= x0:
            raise ValueError(f"bbox_zyx must be non-empty along all axes, got {bbox_zyx!r}")
        if pyramid_level < 0:
            raise ValueError(f"pyramid_level must be >= 0, got {pyramid_level}")

        scale = float(2**pyramid_level)
        l0_z0 = z0 * scale
        # Largest integer voxel index covered at level 0 inside half-open [z0, z1) at pyramid_level.
        l0_z_max_touched = z1 * scale - 1.0

        rule, eff_scroll, eff_vid = self._resolve_rule(
            scroll=scroll, volume_id=volume_id, source_uri=source_uri
        )
        now = datetime.now(timezone.utc).isoformat()

        if rule is None:
            entry = ProvenanceEntry(
                timestamp_utc=now,
                scroll=eff_scroll or "unknown",
                volume_id=eff_vid or "unknown",
                purpose=norm_purpose,
                bbox_zyx=(int(z0), int(y0), int(x0), int(z1), int(y1), int(x2)),
                pyramid_level=int(pyramid_level),
                level0_z_range=(l0_z0, l0_z_max_touched),
                gp_cutoff_z=None,
                compliant=True,
                note=note or "non-GP volume",
            )
            if norm_purpose in FORBIDDEN_PURPOSES:
                self._provenance.append(entry)
            return entry

        cutoff = rule.reserved_z_cutoff
        if norm_purpose in ALLOWED_PURPOSES:
            entry = ProvenanceEntry(
                timestamp_utc=now,
                scroll=rule.scroll,
                volume_id=eff_vid or rule.volume_id,
                purpose=norm_purpose,
                bbox_zyx=(int(z0), int(y0), int(x0), int(z1), int(y1), int(x2)),
                pyramid_level=int(pyramid_level),
                level0_z_range=(l0_z0, l0_z_max_touched),
                gp_cutoff_z=cutoff,
                compliant=True,
                note=note or "evaluation-only inspection permitted",
            )
            return entry

        # Determine level-0 Z extent in the Grand Prize volume's coordinate system.
        if eff_vid is not None and eff_vid != rule.volume_id:
            matrix = self._find_transform_matrix(rule, eff_vid)
            if matrix is None:
                if self.strict_unregistered_cross_scan:
                    raise ComplianceViolationError(
                        f"COMPLIANCE BLOCKED [{norm_purpose}]: scroll {rule.scroll} uses secondary scan "
                        f"{eff_vid} without a registered transform into Grand Prize volume {rule.volume_id} "
                        f"(cutoff z >= {cutoff:.2f}). Cross-scan physical overlap cannot be disproven."
                    )
                mapped_z_max = float("inf")
            else:
                corners_zyx = np.array(
                    [
                        [l0_z0, y0 * scale, x0 * scale],
                        [l0_z0, y0 * scale, (x2 * scale) - 1.0],
                        [l0_z0, (y1 * scale) - 1.0, x0 * scale],
                        [l0_z0, (y1 * scale) - 1.0, (x2 * scale) - 1.0],
                        [l0_z_max_touched, y0 * scale, x0 * scale],
                        [l0_z_max_touched, y0 * scale, (x2 * scale) - 1.0],
                        [l0_z_max_touched, (y1 * scale) - 1.0, x0 * scale],
                        [l0_z_max_touched, (y1 * scale) - 1.0, (x2 * scale) - 1.0],
                    ],
                    dtype=np.float64,
                )
                # Catalog transforms operate in XYZ homogeneous coordinates.
                corners_xyz1 = np.concatenate([corners_zyx[:, ::-1], np.ones((8, 1))], axis=1)
                mapped_xyz = corners_xyz1 @ matrix.T
                mapped_z_max = float(mapped_xyz[:, 2].max())
                l0_z_max_touched = mapped_z_max
                l0_z0 = float(mapped_xyz[:, 2].min())
        else:
            mapped_z_max = l0_z_max_touched

        if mapped_z_max >= cutoff or l0_z0 >= cutoff:
            raise ComplianceViolationError(
                f"COMPLIANCE VIOLATION [{norm_purpose}]: {rule.scroll} (GP volume {rule.volume_id}, "
                f"z_max={rule.z_max}, cutoff=(2/3)*z_max={cutoff:.2f}) touched reserved Z range "
                f"[{l0_z0:.2f}, {mapped_z_max:.2f}] from bbox={tuple(bbox_zyx)} at level={pyramid_level}."
            )

        entry = ProvenanceEntry(
            timestamp_utc=now,
            scroll=rule.scroll,
            volume_id=eff_vid or rule.volume_id,
            purpose=norm_purpose,
            bbox_zyx=(int(z0), int(y0), int(x0), int(z1), int(y1), int(x2)),
            pyramid_level=int(pyramid_level),
            level0_z_range=(l0_z0, mapped_z_max),
            gp_cutoff_z=cutoff,
            compliant=True,
            note=note,
        )
        self._provenance.append(entry)
        return entry

    def check_points_zyx(
        self,
        points_zyx: np.ndarray,
        *,
        purpose: str,
        scroll: str | None = None,
        volume_id: str | None = None,
        source_uri: str | Path | None = None,
        pyramid_level: int = 0,
        note: str = "",
    ) -> ProvenanceEntry | None:
        """Validate an array of 3D `[z, y, x]` points (e.g., scribbles or tifxyz vertices)."""
        pts = np.asarray(points_zyx, dtype=np.float64)
        if pts.size == 0:
            return None
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected points_zyx shape (N, 3), got {pts.shape}")
        finite = pts[np.isfinite(pts).all(axis=1)]
        if len(finite) == 0:
            return None
        z_min = float(finite[:, 0].min())
        y_min = float(finite[:, 1].min())
        x_min = float(finite[:, 2].min())
        z_max = float(finite[:, 0].max())
        y_max = float(finite[:, 1].max())
        x_max = float(finite[:, 2].max())
        # Construct tight half-open bbox covering all points: +1 ensures exact point coordinate is tested.
        return self.check_bbox(
            bbox_zyx=(z_min, y_min, x_min, z_max + 1.0, y_max + 1.0, x_max + 1.0),
            purpose=purpose,
            scroll=scroll,
            volume_id=volume_id,
            source_uri=source_uri,
            pyramid_level=pyramid_level,
            note=note or f"points(N={len(finite)})",
        )

    def filter_allowed_z_stop(
        self,
        *,
        scroll: str | None = None,
        volume_id: str | None = None,
        source_uri: str | Path | None = None,
        z_max_volume: int,
        pyramid_level: int = 0,
    ) -> int:
        """Return the safe exclusive Z upper bound for training/distillation on a volume."""
        rule, _, eff_vid = self._resolve_rule(scroll=scroll, volume_id=volume_id, source_uri=source_uri)
        if rule is None:
            return int(z_max_volume)
        if eff_vid is not None and eff_vid != rule.volume_id:
            if self._find_transform_matrix(rule, eff_vid) is None and self.strict_unregistered_cross_scan:
                raise ComplianceViolationError(
                    f"Cannot determine safe Z range for secondary scan {eff_vid} of GP scroll {rule.scroll}."
                )
        scale = 2**pyramid_level
        safe_l0_exclusive = int(np.floor(rule.reserved_z_cutoff))
        # Ensure (z_stop * scale - 1) < reserved_z_cutoff
        safe_level_stop = safe_l0_exclusive // scale
        if safe_level_stop * scale - 1 >= rule.reserved_z_cutoff:
            safe_level_stop -= 1
        return max(0, min(int(z_max_volume), safe_level_stop))

    @staticmethod
    def verify_pretrained_checkpoint(
        repo_or_path: str | Path,
        *,
        trained_on_reserved_regions: bool = False,
    ) -> None:
        """Verify checkpoint compliance under the DINOVOL exemption rule."""
        name = str(repo_or_path).strip()
        if not trained_on_reserved_regions:
            return
        if name in DINOVOL_EXEMPT_REPOS or "dinovol" in name.lower() and name.startswith("scrollprize/dinovol"):
            return
        raise ComplianceViolationError(
            f"Checkpoint {name!r} was trained on reserved GP regions and is NOT an exempted DINOVOL checkpoint."
        )

    @property
    def provenance(self) -> tuple[ProvenanceEntry, ...]:
        return tuple(self._provenance)

    def export_provenance_report(self, out_path: Path | str) -> Path:
        """Write an auditable training-region provenance report required for submission."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "grand_prize_volumes_guarded": {
                scroll: {
                    "volume_id": rule.volume_id,
                    "z_max": rule.z_max,
                    "reserved_z_cutoff": rule.reserved_z_cutoff,
                    "max_allowed_z_exclusive": rule.max_allowed_z_exclusive,
                }
                for scroll, rule in sorted(self.rules.items())
            },
            "dinovol_exempt_repos": sorted(DINOVOL_EXEMPT_REPOS),
            "recorded_training_regions": [asdict(item) for item in self._provenance],
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out
