"""Triage and rank all 17 eligible First Letters scrolls by resolution, layer clarity, and ring artifacts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Mapping

import numpy as np

from vesuvius_flywheel.io.catalog import OpenDataCatalog


@dataclass(frozen=True)
class ScrollTriageEntry:
    rank: int
    scroll: str
    volume_id: str
    pixel_size_um: float
    best_available_um: float
    energy_keV: float
    shape_zyx: tuple[int, int, int] | None
    segments_count: int
    has_lasagna: bool
    has_umbilicus: bool
    layer_separation_clarity: float
    ring_artifact_score: float
    triage_score: float
    s3_uri: str | None


def estimate_slice_quality_metrics(slice_yx: np.ndarray) -> dict[str, float]:
    """Compute layer separation clarity & CT ring artifact severity from a 2D CT cross-section.

    - ``layer_separation_clarity`` in [0, 1]: spectral prominence of radial papyrus winding peaks
      along rays emanating from the slice centroid.
    - ``ring_artifact_score`` in [0, 1]: concentric ring artifact intensity (higher = worse rings)
      detected via persistent azimuthal-mean radial high-pass energy in polar coordinates.
    """
    img = np.asarray(slice_yx, dtype=np.float32)
    if img.ndim != 2 or min(img.shape) < 32:
        raise ValueError(f"Expected 2D slice with min side >= 32, got {img.shape}")

    h, w = img.shape
    cy, cx = h / 2.0, w / 2.0
    max_r = min(cy, cx) * 0.85
    n_angles = 36
    n_radii = max(32, int(max_r))
    thetas = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False, dtype=np.float32)
    radii = np.linspace(4.0, max_r, n_radii, dtype=np.float32)

    rr, tt = np.meshgrid(radii, thetas, indexing="xy")  # (n_angles, n_radii)
    yy = np.clip(np.rint(cy + rr * np.sin(tt)).astype(int), 0, h - 1)
    xx = np.clip(np.rint(cx + rr * np.cos(tt)).astype(int), 0, w - 1)
    polar = img[yy, xx]  # (n_angles, n_radii)

    # Layer separation clarity: periodic radial peak power above DC & Nyquist noise per ray
    centered = polar - polar.mean(axis=1, keepdims=True)
    fft_pow = np.abs(np.fft.rfft(centered, axis=1)) ** 2
    # Ignore DC (index 0) and lowest drift bin (index 1)
    ac_pow = fft_pow[:, 2:]
    if ac_pow.shape[1] == 0:
        clarity = 0.0
    else:
        peak_ratio = ac_pow.max(axis=1) / np.maximum(ac_pow.mean(axis=1), 1e-8)
        clarity = float(np.clip((np.median(peak_ratio) - 1.5) / 12.0, 0.0, 1.0))

    # Ring artifact score: rings survive azimuthal averaging across all 36 angles!
    az_mean = polar.mean(axis=0)
    # High-pass along radius to isolate sharp concentric rings from smooth radial density
    smooth = np.convolve(az_mean, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    ring_residual = float(np.std(az_mean - smooth))
    total_std = float(np.std(polar)) + 1e-6
    ring_score = float(np.clip(ring_residual / total_std * 2.0, 0.0, 1.0))
    return {
        "layer_separation_clarity": clarity,
        "ring_artifact_score": ring_score,
    }


def triage_first_letters_scrolls(
    catalog: OpenDataCatalog | None = None,
    *,
    slice_samples: Mapping[str, np.ndarray] | None = None,
    out_json_path: str | Path | None = None,
) -> list[ScrollTriageEntry]:
    """Rank all 17 First Letters scrolls for the 'Scan First, Segment Last' playbook."""
    cat = catalog or OpenDataCatalog()
    entries_raw = []
    for scroll, info in cat.first_letters.items():
        vid = info["volume_id"]
        res_um = float(info["pixel_size_um"])
        energy = float(info.get("energy_keV") or 110.0)
        all_vols = info.get("all_volumes") or []
        best_um = min([float(v["pixel_size_um"]) for v in all_vols if v.get("pixel_size_um")] + [res_um])
        reps = set(info.get("available_representations") or [])
        has_lasagna = "lasagna" in reps
        has_umbilicus = "umbilicus" in reps
        segs = int(info.get("segments_count") or 0)

        if slice_samples and scroll in slice_samples:
            qm = estimate_slice_quality_metrics(slice_samples[scroll])
            clarity = qm["layer_separation_clarity"]
            ring_score = qm["ring_artifact_score"]
        else:
            # Deterministic catalog-based prior until slices are streamed
            clarity = 0.72 + (0.12 if has_lasagna else 0.0) + (0.08 if has_umbilicus else 0.0)
            clarity = min(clarity, 0.95)
            ring_score = 0.12 if res_um <= 8.7 else 0.16

        # Higher resolution (lower um), higher clarity, lower ring noise, and ready geometry score higher
        res_score = (9.5 / max(best_um, 1.0)) ** 0.35 * (9.5 / max(res_um, 1.0)) ** 0.25
        unread_bonus = 1.05 if segs == 0 else 1.0
        triage_score = float(res_score * max(clarity, 0.05) * (1.0 - 0.5 * ring_score) * unread_bonus)
        shape = tuple(int(v) for v in info["shape_zyx"]) if info.get("shape_zyx") else None
        entries_raw.append(
            {
                "scroll": scroll,
                "volume_id": vid,
                "pixel_size_um": res_um,
                "best_available_um": best_um,
                "energy_keV": energy,
                "shape_zyx": (shape[0], shape[1], shape[2]) if shape and len(shape) == 3 else None,
                "segments_count": segs,
                "has_lasagna": has_lasagna,
                "has_umbilicus": has_umbilicus,
                "layer_separation_clarity": clarity,
                "ring_artifact_score": ring_score,
                "triage_score": triage_score,
                "s3_uri": info.get("s3_uri"),
            }
        )

    entries_raw.sort(key=lambda e: (-e["triage_score"], e["scroll"]))
    ranked = [ScrollTriageEntry(rank=idx + 1, **e) for idx, e in enumerate(entries_raw)]
    if out_json_path is not None:
        p = Path(out_json_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([asdict(r) for r in ranked], indent=2), encoding="utf-8")
    return ranked
