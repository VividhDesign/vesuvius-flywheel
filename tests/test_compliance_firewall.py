"""Hard compliance firewall tests across all 13 Grand Prize 8-9 um volumes."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vesuvius_flywheel.compliance import (
    CHECKPOINT_STATUS,
    DINOVOL_EXEMPT_REPOS,
    TRAIN_Z_MARGIN_VOXELS,
    ComplianceFirewall,
    ComplianceViolationError,
    EmbargoGuard,
    EmbargoViolationError,
    SpatialHoldoutGuard,
    SpatialOverlapError,
    SpatialRegion3D,
)


def test_all_13_grand_prize_volumes_loaded():
    fw = ComplianceFirewall()
    assert len(fw.rules) == 13
    expected = {
        "PHerc0125",
        "PHerc0191",
        "PHerc0211",
        "PHerc0257",
        "PHerc0268",
        "PHerc0358",
        "PHerc0800",
        "PHerc0813",
        "PHerc0826",
        "PHerc1203",
        "PHerc1218",
        "PHerc1447",
        "PHerc1545",
    }
    assert set(fw.rules.keys()) == expected
    for scroll, rule in fw.rules.items():
        assert 8.0 <= rule.pixel_size_um <= 9.5
        assert rule.z_max == rule.shape_zyx[0]
        assert np.isclose(rule.reserved_z_cutoff, (2.0 * rule.z_max) / 3.0)


@pytest.mark.parametrize(
    "purpose",
    ["train", "pseudo_label", "teacher_inference", "normalization_stat", "hand_label"],
)
def test_firewall_blocks_reserved_third_for_all_13_gp_volumes(purpose: str):
    fw = ComplianceFirewall()
    for scroll, rule in fw.rules.items():
        limit = rule.max_allowed_z_exclusive
        assert rule.reserved_z_min_inclusive == (2 * rule.z_max) // 3
        assert limit == rule.reserved_z_min_inclusive - TRAIN_Z_MARGIN_VOXELS
        # Last legal crop ends just below the training limit
        entry = fw.check_bbox(
            bbox_zyx=(max(0, limit - 64), 0, 0, limit, 64, 64),
            purpose=purpose,
            scroll=scroll,
            volume_id=rule.volume_id,
        )
        assert entry.compliant
        assert entry.level0_z_range[1] < limit

        # One slice into the safety margin is already blocked
        with pytest.raises(ComplianceViolationError, match="safety margin"):
            fw.check_bbox(
                bbox_zyx=(limit - 32, 0, 0, limit + 1, 64, 64),
                purpose=purpose,
                scroll=scroll,
                volume_id=rule.volume_id,
            )

        # Touching the first reserved slice, floor(2 * z_max / 3), is blocked
        bad_z_voxel = rule.reserved_z_min_inclusive
        with pytest.raises(ComplianceViolationError, match="reserved top third"):
            fw.check_bbox(
                bbox_zyx=(bad_z_voxel - 32, 0, 0, bad_z_voxel + 1, 64, 64),
                purpose=purpose,
                scroll=scroll,
                volume_id=rule.volume_id,
            )


def test_safety_margin_is_open_for_evaluation_only():
    fw = ComplianceFirewall()
    rule = fw.rules["PHerc1447"]  # z_max=24297 -> reserved from 16198, training limit 15942
    assert (rule.reserved_z_min_inclusive, rule.max_allowed_z_exclusive) == (16198, 15942)
    margin_bbox = (16000, 0, 0, 16064, 64, 64)
    entry = fw.check_bbox(bbox_zyx=margin_bbox, purpose="eval_inspection", scroll="PHerc1447", volume_id=rule.volume_id)
    assert entry.compliant
    with pytest.raises(ComplianceViolationError):
        fw.check_bbox(bbox_zyx=margin_bbox, purpose="train", scroll="PHerc1447", volume_id=rule.volume_id)


def test_firewall_blocks_pyramid_level_touching_reserved_z():
    fw = ComplianceFirewall()
    rule = fw.rules["PHerc0826"]  # z_max=16920 -> reserved from 11280, training limit 11280 - 256 = 11024
    assert rule.max_allowed_z_exclusive == 11024
    # At level 2 (scale=4), z_stop=2757 -> l0_z_max_touched = 2757*4 - 1 = 11027 >= 11024 -> blocked
    with pytest.raises(ComplianceViolationError):
        fw.check_bbox(
            bbox_zyx=(2700, 0, 0, 2757, 64, 64),
            purpose="train",
            source_uri=rule.s3_uri,
            pyramid_level=2,
        )
    # At level 2, z_stop=2756 -> l0_z_max_touched = 11023 < 11024 -> allowed
    entry = fw.check_bbox(
        bbox_zyx=(2692, 0, 0, 2756, 64, 64),
        purpose="train",
        source_uri=rule.s3_uri,
        pyramid_level=2,
    )
    assert entry.level0_z_range[1] == 11023.0
    # filter_allowed_z_stop agrees with check_bbox at every pyramid level
    for level in range(6):
        stop = fw.filter_allowed_z_stop(source_uri=rule.s3_uri, z_max_volume=rule.z_max, pyramid_level=level)
        assert (stop + 1) * 2**level > rule.max_allowed_z_exclusive >= stop * 2**level
        fw.check_bbox(bbox_zyx=(stop - 1, 0, 0, stop, 8, 8), purpose="train", source_uri=rule.s3_uri, pyramid_level=level)
        with pytest.raises(ComplianceViolationError):
            fw.check_bbox(bbox_zyx=(stop, 0, 0, stop + 1, 8, 8), purpose="train", source_uri=rule.s3_uri, pyramid_level=level)


def test_firewall_blocks_unregistered_cross_scan_on_gp_scroll():
    fw = ComplianceFirewall()
    # PHerc1203 has secondary 2.403um scan 20260319130212 with no registered affine transform
    with pytest.raises(ComplianceViolationError):
        fw.check_bbox(
            bbox_zyx=(0, 0, 0, 128, 128, 128),
            purpose="train",
            scroll="PHerc1203",
            volume_id="20260319130212",
        )


def test_firewall_allows_eval_inspection_and_dinovol_exemption():
    fw = ComplianceFirewall()
    rule = fw.rules["PHerc1545"]
    entry = fw.check_bbox(
        bbox_zyx=(rule.z_max - 128, 100, 100, rule.z_max, 228, 228),
        purpose="eval_inspection",
        scroll="PHerc1545",
        volume_id=rule.volume_id,
    )
    assert entry.compliant
    # Eval inspection must NOT enter training provenance
    assert len(fw.provenance) == 0

    for repo in DINOVOL_EXEMPT_REPOS:
        fw.verify_pretrained_checkpoint(repo, trained_on_reserved_regions=True)
    with pytest.raises(ComplianceViolationError):
        fw.verify_pretrained_checkpoint("custom/my_model_trained_on_top_third", trained_on_reserved_regions=True)


def test_checkpoint_gate_fails_closed():
    gate = ComplianceFirewall.verify_pretrained_checkpoint
    cleared = [k for k, (status, _) in CHECKPOINT_STATUS.items() if status == "cleared"]
    assert {"scrollprize/stos", "scrollprize/ink_9um"} <= set(cleared)
    assert CHECKPOINT_STATUS["scrollprize/hecate"][0] == "blocked"
    for purpose in ("teacher_inference", "pseudo_label", "distillation", "train", "finetune"):
        for repo in cleared:
            gate(repo, purpose=purpose)
        with pytest.raises(ComplianceViolationError, match="hecate"):
            gate("scrollprize/hecate", purpose=purpose)
        with pytest.raises(ComplianceViolationError, match="unknown"):
            gate("someone/unvetted_ink_model", purpose=purpose)
    # The default purpose is training-type, so a caller that forgets to say gets blocked
    with pytest.raises(ComplianceViolationError):
        gate("scrollprize/hecate")
    # Inspection is allowed; its outputs must not feed training
    gate("scrollprize/hecate", purpose="eval_inspection")
    gate("someone/unvetted_ink_model", purpose="eval_inspection")
    with pytest.raises(ValueError):
        gate("scrollprize/stos", purpose="not_a_purpose")


def test_hecate_teacher_refuses_training_use_before_any_download(tmp_path):
    from vesuvius_flywheel.ink3d.teachers import HecateTeacher

    with pytest.raises(ComplianceViolationError):
        HecateTeacher.from_pinned(cache_dir=tmp_path)
    assert not any(tmp_path.iterdir())


def test_firewall_points_and_provenance_report(tmp_path):
    fw = ComplianceFirewall()
    rule = fw.rules["PHerc0125"]
    pts_bad = np.array([[100.0, 200.0, 300.0], [rule.reserved_z_cutoff, 200.0, 300.0]])
    with pytest.raises(ComplianceViolationError):
        fw.check_points_zyx(pts_bad, purpose="pseudo_label", scroll="PHerc0125", volume_id=rule.volume_id)

    pts_ok = np.array([[100.0, 200.0, 300.0], [1000.0, 200.0, 300.0]])
    fw.check_points_zyx(pts_ok, purpose="train", scroll="PHerc0125", volume_id=rule.volume_id)
    report = fw.export_provenance_report(tmp_path / "provenance.json")
    assert report.is_file()
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["train_z_margin_voxels"] == TRAIN_Z_MARGIN_VOXELS
    assert payload["grand_prize_volumes_guarded"]["PHerc0125"]["max_allowed_z_exclusive"] == 13893 - 256
    assert payload["checkpoint_status"]["scrollprize/hecate"]["status"] == "blocked"


def test_spatial_holdout_and_embargo_guards(tmp_path):
    train_reg = SpatialRegion3D(
        scroll="PHerc0800",
        volume_id="20250521135224",
        z0=100,
        y0=100,
        x0=100,
        z1=300,
        y1=300,
        x1=300,
        label="train_patch_1",
        polygon_yx=((100, 100), (100, 300), (300, 300), (300, 100)),
    )
    guard = SpatialHoldoutGuard([train_reg], margin_vox=16.0)
    pred_overlap = SpatialRegion3D(
        scroll="PHerc0800",
        volume_id="20250521135224",
        z0=250,
        y0=250,
        x0=250,
        z1=450,
        y1=450,
        x1=450,
        label="pred_1",
        polygon_yx=((250, 250), (250, 450), (450, 450), (450, 250)),
    )
    with pytest.raises(SpatialOverlapError):
        guard.assert_no_overlap(pred_overlap)

    pred_disjoint = SpatialRegion3D(
        scroll="PHerc0800",
        volume_id="20250521135224",
        z0=500,
        y0=500,
        x0=500,
        z1=700,
        y1=700,
        x1=700,
        label="pred_2",
    )
    guard.assert_no_overlap(pred_disjoint)
    saved = guard.save(tmp_path / "holdout.json")
    loaded = SpatialHoldoutGuard.load(saved, margin_vox=16.0)
    with pytest.raises(SpatialOverlapError):
        loaded.assert_no_overlap(pred_overlap)

    embargo = EmbargoGuard()
    embargo.assert_export_allowed(track="progress_prize", destination_visibility="public")
    embargo.assert_export_allowed(track="first_letters", destination_visibility="private")
    with pytest.raises(EmbargoViolationError):
        embargo.assert_export_allowed(track="first_letters", destination_visibility="public")
