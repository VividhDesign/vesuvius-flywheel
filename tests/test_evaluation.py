"""Tests for the human-label ink scorer (evaluation.ink_labels) and the score-ink CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

from vesuvius_flywheel.cli import main
from vesuvius_flywheel.evaluation import metrics_from_counts, score_maps, to_u8

H, W, INK_COLS = 96, 128, 42


def _toy() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    labels = np.zeros((H, W), np.uint8)
    labels[:, :INK_COLS] = 255
    mask = np.full((H, W), 255, np.uint8)
    mask[:4] = 0
    ink = labels > 127
    perfect = np.where(ink, 255, 0).astype(np.uint8)
    preds = {
        "perfect": perfect,
        "constant": np.full((H, W), 128, np.uint8),
        "inverted": 255 - perfect,
    }
    return labels, mask, preds


def _reference(score: np.ndarray, ink: np.ndarray) -> tuple[float, float]:
    """Slow, independent AUC (pair counting, ties 1/2) and step-wise AP (one step per distinct score)."""
    s = score.astype(np.int64)
    pos, neg = s[ink], s[~ink]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    auc = (gt + 0.5 * eq) / (len(pos) * len(neg))
    ap, prev_recall = 0.0, 0.0
    for t in np.unique(s)[::-1]:
        hit = s >= t
        tp = (hit & ink).sum()
        recall = tp / ink.sum()
        ap += (recall - prev_recall) * tp / hit.sum()
        prev_recall = recall
    return float(auc), float(ap)


def test_toy_maps_give_known_scores():
    labels, mask, preds = _toy()
    res = score_maps(labels, mask, preds, tile=32, boot=200)
    share = INK_COLS / W
    assert res["mask_px"] == (H - 4) * W
    assert res["ink_share"] == pytest.approx(share)
    assert res["n_tiles"] == 12

    p = res["results"]["perfect"]
    assert (p["auc"], p["ap"], p["bg_at_80_recall"]) == (1.0, 1.0, 0.0)
    assert p["auc_ci"] == (1.0, 1.0)

    c = res["results"]["constant"]
    assert c["auc"] == pytest.approx(0.5)
    assert c["ap"] == pytest.approx(share)  # a map with no information scores the ink share
    assert c["bg_at_80_recall"] == pytest.approx(0.8)
    assert c["minus_perfect"]["auc_ci"][1] < 0  # paired difference is clearly negative

    assert res["results"]["inverted"]["auc"] == pytest.approx(0.0)
    assert "minus_perfect" in res["results"]["inverted"]
    assert "minus_perfect" not in p


def _noisy_case(seed: int = 1):
    rng = np.random.default_rng(seed)
    labels = (rng.random((80, 120)) < 0.3).astype(np.uint8) * 255
    mask = (rng.random((80, 120)) < 0.9).astype(np.uint8)
    prob = np.clip(0.35 * (labels > 127) + rng.normal(0.35, 0.2, (80, 120)), 0, 1).astype(np.float32)
    return labels, mask, prob


def test_metrics_match_an_independent_reference():
    labels, mask, prob = _noisy_case()
    score = to_u8(prob)
    valid, ink = mask > 0, labels > 127
    pos = np.bincount(score[valid & ink], minlength=256)
    neg = np.bincount(score[valid & ~ink], minlength=256)
    auc, ap, _ = metrics_from_counts(pos, neg)
    ref_auc, ref_ap = _reference(score[valid], ink[valid])
    assert auc == pytest.approx(ref_auc, abs=1e-9)
    assert ap == pytest.approx(ref_ap, abs=1e-9)


def test_metrics_match_sklearn():
    skm = pytest.importorskip("sklearn.metrics")
    labels, mask, prob = _noisy_case(seed=2)
    res = score_maps(labels, mask, {"noisy": prob}, tile=40, boot=50)
    valid = mask > 0
    y, s = labels[valid] > 127, to_u8(prob)[valid]
    r = res["results"]["noisy"]
    assert r["auc"] == pytest.approx(skm.roc_auc_score(y, s), abs=1e-9)
    assert r["ap"] == pytest.approx(skm.average_precision_score(y, s), abs=1e-9)
    assert r["auc_ci"][0] <= r["auc"] <= r["auc_ci"][1]


def test_bg_at_80_interpolates_between_thresholds():
    pos = np.zeros(256)
    neg = np.zeros(256)
    pos[200], pos[100] = 6, 4  # 60% of ink at score 200, the rest at 100
    neg[200], neg[100], neg[0] = 1, 4, 5
    _, _, bg80 = metrics_from_counts(pos, neg)
    # recall 0.6 -> 1.0 while background 0.1 -> 0.5; recall 0.8 is half way
    assert bg80 == pytest.approx(0.3)


def test_degenerate_inputs():
    assert all(np.isnan(metrics_from_counts(np.zeros(256), np.ones(256))))
    assert to_u8(np.array([0, 65535], np.uint16)).tolist() == [0, 255]
    assert to_u8(np.array([0.0, 0.5, 1.0], np.float32)).tolist() == [0, 128, 255]
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        to_u8(np.array([0.0, 2.0], np.float32))
    labels, mask, preds = _toy()
    with pytest.raises(ValueError, match="shape"):
        score_maps(labels, mask, {"bad": preds["perfect"][:, :-1]})
    with pytest.raises(ValueError, match="empty"):
        score_maps(labels, np.zeros_like(mask), preds)
    with pytest.raises(ValueError, match="no prediction"):
        score_maps(labels, mask, {})


def test_score_ink_cli(tmp_path: Path):
    labels, mask, preds = _toy()
    paths = {}
    for name, arr in {"labels": labels, "mask": mask, **preds}.items():
        paths[name] = tmp_path / f"{name}.png"
        Image.fromarray(arr).save(paths[name])
    out = tmp_path / "reports" / "score.json"
    runner = CliRunner()
    res = runner.invoke(
        main,
        [
            "score-ink",
            str(paths["labels"]),
            str(paths["mask"]),
            f"perfect={paths['perfect']}",
            f"constant={paths['constant']}",
            "--tile",
            "32",
            "--boot",
            "100",
            "--json-out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "AUC 1.000" in res.output and "vs perfect" in res.output
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["results"]["constant"]["auc"] == pytest.approx(0.5)

    bad = runner.invoke(main, ["score-ink", str(paths["labels"]), str(paths["mask"]), str(paths["perfect"])])
    assert bad.exit_code == 2 and "NAME=PATH" in bad.output
