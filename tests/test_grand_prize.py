"""Tests for Genre 5: 2027 Grand Prize target selector, unwrap/banner, triage, and 5-mistake audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vesuvius_flywheel.compliance import ComplianceFirewall, SpatialHoldoutGuard, SpatialRegion3D
from vesuvius_flywheel.grand_prize import (
    TRIAGE_DISPUTED,
    TRIAGE_UNANIMOUS_INK,
    audit_grand_prize_submission,
    build_consensus_triage_maps,
    build_spiral_fit_manifest,
    export_grand_prize_columns_and_banner,
    select_grand_prize_targets,
)
from vesuvius_flywheel.io.tifxyz import TifxyzSurface

DOCKERFILE = Path(__file__).resolve().parents[1] / "Dockerfile"


def test_grand_prize_13_scroll_selector():
    ranked = select_grand_prize_targets(
        observed_metrics={"PHerc0800": {"ink_snr": 9.5, "layer_separation_clarity": 0.9, "severe_crushing_fraction": 0.1}}
    )
    assert len(ranked) == 13
    assert ranked[0].scroll == "PHerc0800"
    assert ranked[0].effort_allocation_pct == 80.0 and ranked[0].role == "primary_80"
    assert ranked[1].effort_allocation_pct == 20.0 and ranked[1].role == "hedge_20"
    assert all(r.effort_allocation_pct == 0.0 for r in ranked[2:])


def test_spiral_manifest_unwrap_banner_triage_and_audit(tmp_path):
    spiral_man = build_spiral_fit_manifest(
        "PHerc0800",
        "20250521135224",
        umbilicus_path="/data/umbilicus.json",
        lasagna_manifest_path="/data/lasagna.json",
        out_path=tmp_path / "spiral-inputs.json",
    )
    assert spiral_man["schema_version"] == 1
    assert spiral_man["scroll"]["base_shape_zyx"] == [24298, 9867, 9867]

    # Export two columns + full banner
    yy, xx = np.meshgrid(np.arange(32, dtype=np.float32), np.arange(32, dtype=np.float32), indexing="ij")
    col1 = TifxyzSurface(xyz=np.stack([xx + 8.0, yy + 8.0, np.full((32, 32), 16.0)], axis=-1))
    col2 = TifxyzSurface(xyz=np.stack([xx + 48.0, yy + 8.0, np.full((32, 32), 20.0)], axis=-1))
    ct_vol = np.random.default_rng(0).uniform(40, 180, size=(32, 96, 96)).astype(np.float32)
    ink_vol = np.zeros((32, 96, 96), dtype=np.float32)
    ink_vol[16, 12:36, 12:36] = 0.9
    ink_vol[20, 12:36, 52:76] = 0.9

    sub_dir = tmp_path / "gp_submission"
    unwrap_rep = export_grand_prize_columns_and_banner(
        out_dir=sub_dir,
        scroll="PHerc0800",
        volume_id="20250521135224",
        column_surfaces=[col1, col2],
        ct_volume_zyx=ct_vol,
        ink_3d_prob_zyx=ink_vol,
        voxel_size_um=8.64,
    )
    assert unwrap_rep["num_columns"] == 2
    assert (sub_dir / "PHerc0800_20250521135224_full_banner.png").is_file()

    # Consensus triage map (<2% disputed pixels when models mostly agree)
    m_ink3d = [np.zeros((32, 32), dtype=np.float32)]
    m_ink9 = [np.zeros((32, 32), dtype=np.float32), np.zeros((32, 32), dtype=np.float32)]
    m_hecate = [np.zeros((32, 32), dtype=np.float32)]
    for m in (*m_ink3d, *m_ink9, *m_hecate):
        m[10:15, 10:15] = 0.9
    m_hecate[0][20, 20] = 0.8  # single disputed pixel
    triage = build_consensus_triage_maps(
        {"ink3d": m_ink3d, "ink_9um": m_ink9, "hecate": m_hecate},
        surface_zyx_hw3=col1.zyx,
        column_name="column_01",
        out_dir=sub_dir / "triage",
    )
    assert triage.disputed_fraction < 0.02
    assert triage.triage_map_hw[12, 12] == TRIAGE_UNANIMOUS_INK
    assert triage.triage_map_hw[20, 20] == TRIAGE_DISPUTED
    assert len(triage.disputed_priority_queue) == 1

    # 5-Fatal-Mistake Submission Audit
    fw = ComplianceFirewall()
    fw.check_bbox(bbox_zyx=(0, 0, 0, 128, 128, 128), purpose="train", scroll="PHerc0800", volume_id="20250521135224")
    prov_path = fw.export_provenance_report(tmp_path / "prov.json")
    holdout = SpatialHoldoutGuard([SpatialRegion3D("PHerc0800", "20250521135224", 500, 500, 500, 600, 600, 600)])
    holdout_path = holdout.save(tmp_path / "holdout.json")

    audit_ok = audit_grand_prize_submission(
        sub_dir,
        scroll="PHerc0800",
        volume_id="20250521135224",
        provenance_report_path=prov_path,
        holdout_guard_path=holdout_path,
        dockerfile_path=DOCKERFILE,
        papyrologist_legible_column_ratio=0.82,
    )
    assert audit_ok.passed, audit_ok.errors

    # Fail audit if papyrologist legibility < 70%
    audit_low = audit_grand_prize_submission(
        sub_dir,
        scroll="PHerc0800",
        volume_id="20250521135224",
        provenance_report_path=prov_path,
        holdout_guard_path=holdout_path,
        dockerfile_path=DOCKERFILE,
        papyrologist_legible_column_ratio=0.55,
    )
    assert not audit_low.passed
