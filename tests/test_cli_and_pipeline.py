"""CLI and pipeline safety/wiring tests for real-data commands."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

from vesuvius_flywheel.cli import main
from vesuvius_flywheel.compliance import ComplianceViolationError


def test_cli_lists_all_real_and_planning_commands():
    runner = CliRunner()
    res = runner.invoke(main, ["--help"])
    assert res.exit_code == 0
    for cmd in (
        "verify-compliance",
        "triage-first-letters",
        "triage-first-letters-live",
        "plan-paris4-title",
        "probe-paris4-real",
        "select-grand-prize",
        "bench-progress",
        "distill-real",
        "train-ink3d",
        "infer-ink3d",
        "score-ink",
    ):
        assert cmd in res.output


def test_infer_ink3d_cli_enforces_gp_firewall_on_reserved_z(tmp_path: Path):
    ckpt = tmp_path / "dummy.pt"
    ckpt.write_bytes(b"dummy")
    runner = CliRunner()
    # PHerc0125 GP volume has z_max=20840 -> cutoff 13893. Passing --purpose train in Z=[14000,14032) must fail!
    res = runner.invoke(
        main,
        [
            "infer-ink3d",
            "--checkpoint",
            str(ckpt),
            "--scroll",
            "PHerc0125",
            "--volume-id",
            "20250821151825",
            "--level",
            "0",
            "--bbox",
            "14000",
            "0",
            "0",
            "14032",
            "32",
            "32",
            "--purpose",
            "train",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert res.exit_code != 0
    assert isinstance(res.exception, ComplianceViolationError)
    assert "COMPLIANCE VIOLATION" in str(res.exception)


def test_distill_real_cli_delegates_to_pipeline(tmp_path: Path):
    runner = CliRunner()
    with patch("vesuvius_flywheel.pipeline.run_real_distillation", return_value={"ok": True}) as mock_fn:
        res = runner.invoke(
            main,
            [
                "distill-real",
                "--scroll",
                "PHerc0139",
                "--crop-h",
                "128",
                "--crop-w",
                "128",
                "--no-stos",
                "--out",
                str(tmp_path),
            ],
        )
    assert res.exit_code == 0, res.output
    mock_fn.assert_called_once()
    assert mock_fn.call_args.kwargs["crop_hw"] == (128, 128)
    assert mock_fn.call_args.kwargs["include_stos"] is False
    assert mock_fn.call_args.kwargs["include_hecate"] is False  # Hecate is reference-only and off by default
