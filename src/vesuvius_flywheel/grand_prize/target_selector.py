"""Quantitative 13-scroll Grand Prize target selector & 80/20 effort allocator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from vesuvius_flywheel.io.catalog import OpenDataCatalog


@dataclass(frozen=True)
class GrandPrizeScoreEntry:
    rank: int
    scroll: str
    volume_id: str
    pixel_size_um: float
    ink_snr: float
    layer_separation_clarity: float
    severe_crushing_fraction: float
    score: float
    effort_allocation_pct: float
    role: str  # "primary_80" | "hedge_20" | "monitor"
    s3_uri: str | None


def compute_scroll_ink_snr_and_crushing(
    ink_prob_3d: np.ndarray,
    ct_3d: np.ndarray | None = None,
) -> dict[str, float]:
    """Estimate volumetric Ink SNR & severe crushing fraction from 3D ink predictions + CT."""
    p = np.asarray(ink_prob_3d, dtype=np.float32)
    fg = p[p >= 0.5]
    bg = p[p < 0.2]
    if len(fg) >= 10 and len(bg) >= 10:
        snr = float((fg.mean() - bg.mean()) / max(float(bg.std()), 1e-3))
    else:
        snr = float(p.max() - p.mean())
    snr = float(np.clip(snr, 0.0, 20.0))

    if ct_3d is not None:
        ct = np.asarray(ct_3d, dtype=np.float32)
        # Severe crushing proxy: voxels with low local gradient energy inside papyrus density band
        gz, gy, gx = np.gradient(ct)
        grad_mag = np.sqrt(gz * gz + gy * gy + gx * gx)
        papyrus = ct > np.percentile(ct, 35.0)
        if np.any(papyrus):
            low_grad = grad_mag < np.percentile(grad_mag[papyrus], 25.0)
            crushing = float((papyrus & low_grad).sum()) / max(1, int(papyrus.sum()))
        else:
            crushing = 0.2
    else:
        crushing = 0.2
    return {"ink_snr": snr, "severe_crushing_fraction": float(np.clip(crushing, 0.0, 0.95))}


def select_grand_prize_targets(
    catalog: OpenDataCatalog | None = None,
    *,
    observed_metrics: Mapping[str, Mapping[str, float]] | None = None,
    out_json_path: str | Path | None = None,
) -> list[GrandPrizeScoreEntry]:
    """Score all 13 Grand Prize volumes using:
    ``Score = Ink SNR * Layer Separation Clarity * (1 - Severe Crushing Fraction)``
    and allocate 80% effort to #1 and 20% to #2 as a hedge.
    """
    cat = catalog or OpenDataCatalog()
    rows: list[dict[str, Any]] = []
    for scroll, info in cat.grand_prize.items():
        vid = info["volume_id"]
        vol_rec = cat.get_volume(scroll, vid)
        reps = set(vol_rec.representations.keys())
        m = dict((observed_metrics or {}).get(scroll, {}))
        ink_snr = float(m.get("ink_snr", 2.0 + (0.6 if len(cat.get_segments(scroll)) > 0 else 0.0)))
        clarity = float(
            m.get(
                "layer_separation_clarity",
                0.70 + (0.12 if "lasagna" in reps else 0.0) + (0.08 if "umbilicus" in reps else 0.0),
            )
        )
        crushing = float(m.get("severe_crushing_fraction", 0.25 if vol_rec.pixel_size_um and vol_rec.pixel_size_um <= 8.7 else 0.30))
        crushing = float(np.clip(crushing, 0.0, 0.99))
        score = float(ink_snr * clarity * (1.0 - crushing))
        rows.append(
            {
                "scroll": scroll,
                "volume_id": vid,
                "pixel_size_um": float(vol_rec.pixel_size_um or 9.0),
                "ink_snr": ink_snr,
                "layer_separation_clarity": clarity,
                "severe_crushing_fraction": crushing,
                "score": score,
                "s3_uri": vol_rec.s3_uri,
            }
        )

    rows.sort(key=lambda r: (-r["score"], r["scroll"]))
    ranked: list[GrandPrizeScoreEntry] = []
    for idx, r in enumerate(rows):
        if idx == 0:
            alloc, role = 80.0, "primary_80"
        elif idx == 1:
            alloc, role = 20.0, "hedge_20"
        else:
            alloc, role = 0.0, "monitor"
        ranked.append(
            GrandPrizeScoreEntry(
                rank=idx + 1,
                effort_allocation_pct=alloc,
                role=role,
                **r,
            )
        )

    if out_json_path is not None:
        p = Path(out_json_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([asdict(x) for x in ranked], indent=2), encoding="utf-8")
    return ranked
