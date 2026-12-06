"""PHerc. Paris. 4 (Scroll 1) 2026 ESRF ultra-high-res target planner & Hypothesis C search zones."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from vesuvius_flywheel.compliance.holdout import SpatialHoldoutGuard, SpatialRegion3D
from vesuvius_flywheel.io.catalog import OpenDataCatalog


@dataclass(frozen=True)
class TitleSearchZone:
    zone_id: str
    hypothesis: str
    target_volume_id: str
    pixel_size_um: float
    s3_uri: str
    search_side: str  # "recto" | "verso" | "both"
    rationale: str
    recommended_bbox_zyx: tuple[int, int, int, int, int, int]


def build_paris4_title_search_plan(
    catalog: OpenDataCatalog | None = None,
    *,
    exclude_labeled_regions: SpatialHoldoutGuard | None = None,
    out_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate the systematic Title search plan targeting 2026 ESRF 2.4 um & 1.129 um volumes."""
    cat = catalog or OpenDataCatalog()
    vol_2p4 = cat.get_volume("PHercParis4", "20260411134726")
    vol_1p1 = cat.get_volume("PHercParis4", "20260608103018")
    if vol_2p4.s3_uri is None or vol_1p1.s3_uri is None:
        raise RuntimeError("PHercParis4 2026 ESRF volumes missing from catalog")

    shape_2p4 = vol_2p4.shape_zyx or (75784, 32693, 32693)
    shape_1p1 = vol_1p1.shape_zyx or (59969, 36006, 32354)
    cz2, cy2, cx2 = shape_2p4[0] // 2, shape_2p4[1] // 2, shape_2p4[2] // 2
    cz1, cy1, cx1 = shape_1p1[0] // 2, shape_1p1[1] // 2, shape_1p1[2] // 2

    zones = [
        TitleSearchZone(
            zone_id="final_column_lower_margin",
            hypothesis="Hypothesis C (subscriptio survived lower in margin below missing top rows)",
            target_volume_id=vol_1p1.volume_id,
            pixel_size_um=1.129,
            s3_uri=vol_1p1.s3_uri,
            search_side="recto",
            rationale="Ultra-high-res 1.129 um inspection of end-sheet & final column lower margin.",
            recommended_bbox_zyx=(max(0, cz1 - 4096), max(0, cy1 - 2048), max(0, cx1 - 2048), cz1, cy1 + 2048, cx1 + 2048),
        ),
        TitleSearchZone(
            zone_id="innermost_umbilicus_core",
            hypothesis="Hypothesis C (title rolled at very end of scroll near umbilicus core)",
            target_volume_id=vol_2p4.volume_id,
            pixel_size_um=2.4,
            s3_uri=vol_2p4.s3_uri,
            search_side="recto",
            rationale="Follow umbilicus JSON + spiral-dataset into innermost core wraps.",
            recommended_bbox_zyx=(max(0, cz2 - 2048), max(0, cy2 - 2048), max(0, cx2 - 2048), cz2 + 2048, cy2 + 2048, cx2 + 2048),
        ),
        TitleSearchZone(
            zone_id="outer_winding_recto_initial_title",
            hypothesis="Hypothesis C (initial title on outer windings)",
            target_volume_id=vol_2p4.volume_id,
            pixel_size_um=2.4,
            s3_uri=vol_2p4.s3_uri,
            search_side="recto",
            rationale="Inspect outermost intact turns for initial title / protokollon.",
            recommended_bbox_zyx=(max(0, cz2 - 4096), 0, 0, cz2 + 4096, 8192, 8192),
        ),
        TitleSearchZone(
            zone_id="outer_winding_verso_endorsement",
            hypothesis="Hypothesis C (title written on verso of outer sheet)",
            target_volume_id=vol_1p1.volume_id,
            pixel_size_um=1.129,
            s3_uri=vol_1p1.s3_uri,
            search_side="verso",
            rationale="Ancient scrolls frequently carry an external title endorsement on the outer verso.",
            recommended_bbox_zyx=(max(0, cz1 - 4096), 0, 0, cz1 + 4096, 8192, 8192),
        ),
        TitleSearchZone(
            zone_id="exterior_damage_sillybos",
            hypothesis="Hypothesis C (folded sillybos / title tag tucked in exterior damage)",
            target_volume_id=vol_2p4.volume_id,
            pixel_size_um=2.4,
            s3_uri=vol_2p4.s3_uri,
            search_side="both",
            rationale="Anomaly probe across detached exterior flakes and end-cap creases.",
            recommended_bbox_zyx=(0, 0, 0, min(8192, shape_2p4[0]), min(8192, shape_2p4[1]), min(8192, shape_2p4[2])),
        ),
    ]

    filtered: list[dict[str, Any]] = []
    for z in zones:
        entry = asdict(z)
        if exclude_labeled_regions is not None:
            reg = SpatialRegion3D(
                scroll="PHercParis4",
                volume_id=z.target_volume_id,
                z0=z.recommended_bbox_zyx[0],
                y0=z.recommended_bbox_zyx[1],
                x0=z.recommended_bbox_zyx[2],
                z1=z.recommended_bbox_zyx[3],
                y1=z.recommended_bbox_zyx[4],
                x1=z.recommended_bbox_zyx[5],
                label=z.zone_id,
            )
            try:
                exclude_labeled_regions.assert_no_overlap(reg)
                entry["holdout_clear"] = True
            except Exception as exc:
                entry["holdout_clear"] = False
                entry["holdout_note"] = str(exc)
        else:
            entry["holdout_clear"] = True
        filtered.append(entry)

    plan = {
        "scroll": "PHercParis4",
        "esrf_volumes": {
            "2.4um": {"volume_id": vol_2p4.volume_id, "s3_uri": vol_2p4.s3_uri, "shape_zyx": list(shape_2p4)},
            "1.129um": {"volume_id": vol_1p1.volume_id, "s3_uri": vol_1p1.s3_uri, "shape_zyx": list(shape_1p1)},
        },
        "total_existing_segments": len(cat.get_segments("PHercParis4")),
        "zones": filtered,
    }
    if out_json_path is not None:
        p = Path(out_json_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan
