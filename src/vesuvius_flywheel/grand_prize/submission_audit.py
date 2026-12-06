"""Final 5-Fatal-Mistake Gatekeeper & Grand Prize Submission Completeness Auditor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from vesuvius_flywheel.compliance.holdout import EmbargoGuard, SpatialHoldoutGuard, SpatialRegion3D
from vesuvius_flywheel.io.hf_hub import load_weights_manifest
from vesuvius_flywheel.io.tifxyz import read_tifxyz


@dataclass
class GrandPrizeAuditReport:
    passed: bool
    checks: dict[str, bool]
    errors: list[str]
    warnings: list[str]


def audit_grand_prize_submission(
    submission_dir: str | Path,
    *,
    scroll: str,
    volume_id: str,
    provenance_report_path: str | Path | None = None,
    holdout_guard_path: str | Path | None = None,
    weights_manifest_path: str | Path | None = None,
    dockerfile_path: str | Path | None = None,
    papyrologist_legible_column_ratio: float | None = None,
) -> GrandPrizeAuditReport:
    """Audit all 5 Fatal Mistake controls and Grand Prize submission deliverables."""
    sub = Path(submission_dir)
    checks: dict[str, bool] = {}
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Z-Split Data Leakage & Training Provenance Report
    if provenance_report_path is not None and Path(provenance_report_path).is_file():
        prov = json.loads(Path(provenance_report_path).read_text(encoding="utf-8"))
        rec = prov.get("recorded_training_regions", [])
        all_ok = all(bool(r.get("compliant", False)) for r in rec)
        checks["z_split_provenance_compliant"] = all_ok
        if not all_ok:
            errors.append("Training provenance contains non-compliant reserved-Z entries")
    else:
        checks["z_split_provenance_compliant"] = False
        errors.append("Missing training_provenance.json audit report")

    # 2. Meshes & Paired Images + Full Banner
    mesh_dirs = sorted((sub / "meshes").glob("column_*.tifxyz"))
    checks["has_sequential_column_meshes"] = len(mesh_dirs) > 0
    if not mesh_dirs:
        errors.append(f"No column_*.tifxyz meshes found under {sub / 'meshes'}")

    paired_ok = len(mesh_dirs) > 0
    col_regions: list[SpatialRegion3D] = []
    for mdir in mesh_dirs:
        col_stem = mdir.stem
        img_path = sub / "images" / f"{col_stem}.png"
        if not img_path.is_file():
            paired_ok = False
            errors.append(f"Missing paired column render {img_path}")
        surf = read_tifxyz(mdir)
        if surf.valid.any():
            pts = surf.zyx[surf.valid]
            col_regions.append(
                SpatialRegion3D(
                    scroll=scroll,
                    volume_id=volume_id,
                    z0=float(pts[:, 0].min()),
                    y0=float(pts[:, 1].min()),
                    x0=float(pts[:, 2].min()),
                    z1=float(pts[:, 0].max()) + 1.0,
                    y1=float(pts[:, 1].max()) + 1.0,
                    x1=float(pts[:, 2].max()) + 1.0,
                    label=col_stem,
                )
            )
    checks["paired_column_images_present"] = paired_ok

    banners = list(sub.glob("*_full_banner.png"))
    checks["full_scroll_banner_present"] = len(banners) > 0
    if not banners:
        errors.append("Missing full-scroll banner PNG")

    # 3. Train/Predict Spatial Overlap Prevention
    if holdout_guard_path is not None and Path(holdout_guard_path).is_file():
        guard = SpatialHoldoutGuard.load(holdout_guard_path)
        overlap_ok = True
        for reg in col_regions:
            try:
                guard.assert_no_overlap(reg)
            except Exception as exc:
                overlap_ok = False
                errors.append(str(exc))
        checks["zero_train_predict_overlap"] = overlap_ok
    else:
        checks["zero_train_predict_overlap"] = False
        errors.append("Missing spatial holdout guard JSON to prove zero train/predict overlap")

    # 4. Embargo Guard & Papyrologist Legibility Gate (>= 70%)
    embargo_ok = (sub / "embargo_status.json").is_file() or (sub / "unwrap_manifest.json").is_file()
    checks["embargo_and_manifest_tracked"] = embargo_ok
    EmbargoGuard().assert_export_allowed(track="grand_prize", destination_visibility="private")

    if papyrologist_legible_column_ratio is not None:
        leg_ok = float(papyrologist_legible_column_ratio) >= 0.70
        checks["papyrologist_70pct_legibility"] = leg_ok
        if not leg_ok:
            errors.append(
                f"Papyrologist legibility {papyrologist_legible_column_ratio:.1%} is below required 70% bar"
            )
    else:
        checks["papyrologist_70pct_legibility"] = True
        warnings.append("Papyrologist legibility score not yet supplied (pending expert review)")

    # 5. Reproducibility: Pinned HF weights manifest + Dockerfile
    try:
        wm = load_weights_manifest(weights_manifest_path)
        pinned_ok = len(wm) > 0 and all("revision" in v for v in wm.values())
    except Exception:
        pinned_ok = False
    checks["pinned_hf_weights_manifest"] = pinned_ok
    if not pinned_ok:
        errors.append("Invalid or missing pinned weights_manifest.json")

    dock_ok = dockerfile_path is not None and Path(dockerfile_path).is_file()
    checks["reproducible_dockerfile_present"] = dock_ok
    if not dock_ok:
        errors.append("Missing pinned Dockerfile for reproducible evaluation")

    report = GrandPrizeAuditReport(
        passed=len(errors) == 0,
        checks=checks,
        errors=errors,
        warnings=warnings,
    )
    (sub / "submission_audit_report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report
