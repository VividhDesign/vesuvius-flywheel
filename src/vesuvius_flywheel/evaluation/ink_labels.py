"""Score 2D ink maps against human ink labels, such as the PHerc1447 set (w058, w060).

Labels: Hugging Face dataset ``YoussefMoNader/ink-8um-pherc1447-surfaces`` (CC BY-NC 4.0).
Download them at run time; do not commit them. Rule from its README: inside the certainty
mask (non-zero), label > 127 = ink. Predictions: uint8 = prob x 255 (uint16 and float maps
in [0, 1] are converted).

The two labelled surfaces sit at about z 11000-14500 of the 24297-slice PHerc1447 volume,
below the training limit (15942) and the reserved third (from 16198). Keep them held out as
a benchmark.

Metrics:
  AUC    ROC area, ties count 1/2 (same as sklearn ``roc_auc_score``)
  AP     average precision, step-wise (same as sklearn ``average_precision_score``)
  BG@80  share of background pixels marked as ink at the threshold that finds 80% of the
         ink (lower is better)
  CIs    tile bootstrap: whole tiles are resampled, because neighbouring pixels are not
         independent. Every map after the first also gets a paired CI of its difference
         from the first map (same tiles in every draw).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

ArrayOrPath = np.ndarray | str | Path


def load_gray(path: str | Path) -> np.ndarray:
    """Load a PNG/TIFF as a 2D array (first channel if it has several)."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = max(Image.MAX_IMAGE_PIXELS or 0, 400_000_000)  # label renders are large
    with Image.open(path) as im:
        a = np.asarray(im)
    return a[..., 0] if a.ndim == 3 else a


def _as_array(x: ArrayOrPath) -> np.ndarray:
    return load_gray(x) if isinstance(x, (str, Path)) else np.asarray(x)


def to_u8(a: np.ndarray) -> np.ndarray:
    """uint8 stays; uint16 keeps its top byte; float in [0, 1] becomes round(p * 255)."""
    a = np.asarray(a)
    if a.dtype == np.uint8:
        return a
    if a.dtype == np.uint16:
        return (a >> 8).astype(np.uint8)
    f = a.astype(np.float32)
    if f.size and (float(np.nanmin(f)) < -1e-6 or float(np.nanmax(f)) > 1 + 1e-6):
        raise ValueError("float predictions must be in [0, 1]")
    return np.clip(np.rint(np.nan_to_num(f, nan=0.0) * 255), 0, 255).astype(np.uint8)


def metrics_from_counts(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float, float]:
    """(AUC, AP, BG@80) from counts of ink / background pixels per score 0..255.

    Returns NaNs when there is no ink or no background (possible in a bootstrap draw).
    """
    pos = np.asarray(pos, dtype=np.float64)[::-1]  # threshold from high to low
    neg = np.asarray(neg, dtype=np.float64)[::-1]
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    n_pos, n_neg = tp[-1], fp[-1]
    if n_pos <= 0 or n_neg <= 0:
        return float("nan"), float("nan"), float("nan")
    tpr = np.r_[0.0, tp / n_pos]
    fpr = np.r_[0.0, fp / n_neg]
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    seen = (pos + neg) > 0
    prec = tp[seen] / (tp[seen] + fp[seen])
    rec = tp[seen] / n_pos
    ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    i = int(np.argmax(tpr >= 0.8))
    if tpr[i] == 0.8 or i == 0:
        bg80 = float(fpr[i])
    else:  # straight line between the two thresholds around 80% recall
        f = (0.8 - tpr[i - 1]) / (tpr[i] - tpr[i - 1])
        bg80 = float(fpr[i - 1] + f * (fpr[i] - fpr[i - 1]))
    return auc, ap, bg80


def tile_histograms(score: np.ndarray, ink: np.ndarray, mask: np.ndarray, tile: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-tile 256-bin ink and background counts, for tiles with at least one masked pixel."""
    h, w = score.shape
    ntx = (w + tile - 1) // tile
    tid = (np.arange(h, dtype=np.int64) // tile)[:, None] * ntx + (np.arange(w, dtype=np.int64) // tile)[None, :]
    idx = tid[mask] * 256 + score[mask]
    lab = ink[mask]
    nt = int(tid.max()) + 1
    pos = np.bincount(idx[lab], minlength=nt * 256).reshape(nt, 256)
    tot = np.bincount(idx, minlength=nt * 256).reshape(nt, 256)
    used = tot.sum(1) > 0
    return pos[used], (tot - pos)[used]


def _ci(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def score_maps(
    labels: ArrayOrPath,
    mask: ArrayOrPath,
    preds: Mapping[str, ArrayOrPath],
    *,
    tile: int = 512,
    boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Score each prediction map against the labels. Maps are loaded one at a time if given as paths."""
    if not preds:
        raise ValueError("no prediction maps given")
    lab = _as_array(labels)
    valid = _as_array(mask) > 0
    if valid.shape != lab.shape:
        raise ValueError(f"mask shape {valid.shape} != labels shape {lab.shape}")
    ink = lab > 127
    n_in = int(valid.sum())
    if n_in == 0:
        raise ValueError("mask is empty")
    out: dict[str, Any] = {
        "render_shape": list(lab.shape),
        "mask_px": n_in,
        "ink_share": float(ink[valid].mean()),
        "tile": int(tile),
        "boot": int(boot),
        "seed": int(seed),
        "results": {},
    }
    rng = np.random.default_rng(seed)
    draws: np.ndarray | None = None
    base: tuple[str, np.ndarray] | None = None
    for name, pred in preds.items():
        score = to_u8(_as_array(pred))
        if score.shape != lab.shape:
            raise ValueError(f"{name}: shape {score.shape} != labels {lab.shape}")
        pos = np.bincount(score[valid & ink], minlength=256)
        neg = np.bincount(score[valid & ~ink], minlength=256)
        auc, ap, bg80 = metrics_from_counts(pos, neg)
        tp, tn = tile_histograms(score, ink, valid, tile)
        if draws is None:
            nt = len(tp)
            draws = np.stack([np.bincount(rng.integers(0, nt, nt), minlength=nt) for _ in range(boot)]).astype(np.float64)
            out["n_tiles"] = nt
        bs = np.array([metrics_from_counts(p, n) for p, n in zip(draws @ tp, draws @ tn)])
        r: dict[str, Any] = {
            "auc": auc,
            "ap": ap,
            "bg_at_80_recall": bg80,
            "auc_ci": _ci(bs[:, 0]),
            "ap_ci": _ci(bs[:, 1]),
            "bg80_ci": _ci(bs[:, 2]),
        }
        if base is None:
            base = (name, bs)
        else:
            d = bs - base[1]
            r["minus_" + base[0]] = {"auc_ci": _ci(d[:, 0]), "ap_ci": _ci(d[:, 1]), "bg80_ci": _ci(d[:, 2])}
        out["results"][name] = r
    return out


def format_report(res: Mapping[str, Any]) -> str:
    """Plain-text table of a ``score_maps`` result."""
    lines = [
        f"mask {res['mask_px']:,} px, ink share {res['ink_share']:.3f} (= AP of a random map); "
        f"bootstrap {res['boot']} draws of {res.get('n_tiles', '?')} tiles of {res['tile']} px"
    ]
    for name, r in res["results"].items():
        lines.append(
            f"{name:<14} AUC {r['auc']:.3f} [{r['auc_ci'][0]:.3f}-{r['auc_ci'][1]:.3f}]  "
            f"AP {r['ap']:.3f} [{r['ap_ci'][0]:.3f}-{r['ap_ci'][1]:.3f}]  "
            f"BG@80 {r['bg_at_80_recall']:.1%} [{r['bg80_ci'][0]:.1%}-{r['bg80_ci'][1]:.1%}]"
        )
        for key, d in r.items():
            if key.startswith("minus_"):
                lines.append(
                    f"{'':<14} vs {key[6:]}: dAUC [{d['auc_ci'][0]:+.3f} {d['auc_ci'][1]:+.3f}]  "
                    f"dAP [{d['ap_ci'][0]:+.3f} {d['ap_ci'][1]:+.3f}]  "
                    f"dBG@80 [{d['bg80_ci'][0]:+.1%} {d['bg80_ci'][1]:+.1%}]"
                )
    return "\n".join(lines)
