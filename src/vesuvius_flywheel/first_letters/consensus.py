"""Multi-architecture consensus verification & raw CT physical crackle check."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import laplace


@dataclass(frozen=True)
class HotspotVerificationResult:
    verified: bool
    agreement_fraction: float
    agreed_ink_pixels: int
    ct_crackle_modulation_ratio: float
    per_model_positive_pixels: dict[str, int]
    consensus_map_hw: np.ndarray
    reason: str


def verify_hotspot_multi_architecture(
    *,
    ink_3d_sampled_hw: np.ndarray,
    ink_9um_multiwindow_hw: np.ndarray,
    hecate_slab_hw: np.ndarray,
    ct_surface_slice_hw: np.ndarray,
    ink_threshold: float = 0.55,
    min_agreed_pixels: int = 25,
    min_crackle_modulation_ratio: float = 1.05,
) -> HotspotVerificationResult:
    """Verify genuine ink via 3-architecture agreement + raw CT crackle/brightness modulation.

    Prevents model hallucination by requiring agreement across:
    1) Zero-segmentation 3D volumetric model (`RectoConstrainedHybrid3DNet`)
    2) Multi-depth 2.5D reader ensemble (`ink_9um` / `reader_v3`)
    3) Volumetric slab model (`Hecate`)
    AND verifying elevated local CT Laplacian crackle / intensity contrast at agreed ink pixels.
    """
    m1 = np.asarray(ink_3d_sampled_hw, dtype=np.float32)
    m2 = np.asarray(ink_9um_multiwindow_hw, dtype=np.float32)
    m3 = np.asarray(hecate_slab_hw, dtype=np.float32)
    ct = np.asarray(ct_surface_slice_hw, dtype=np.float32)
    if not (m1.shape == m2.shape == m3.shape == ct.shape):
        raise ValueError(f"Shape mismatch among models/CT: {m1.shape}, {m2.shape}, {m3.shape}, {ct.shape}")

    p1 = m1 >= float(ink_threshold)
    p2 = m2 >= float(ink_threshold)
    p3 = m3 >= float(ink_threshold)
    agreed = p1 & p2 & p3
    any_pos = p1 | p2 | p3
    agreement_frac = float(agreed.sum()) / max(1, int(any_pos.sum()))

    # Physical CT crackle/brightness modulation: local |Laplacian(CT)| at ink vs surrounding bare papyrus
    ct_norm = (ct - ct.mean()) / max(float(ct.std()), 1e-6)
    crackle_energy = np.abs(laplace(ct_norm)) + 0.5 * np.abs(ct_norm)
    if np.any(agreed) and np.any(~any_pos):
        ink_mod = float(crackle_energy[agreed].mean())
        bg_mod = float(crackle_energy[~any_pos].mean())
        mod_ratio = ink_mod / max(bg_mod, 1e-6)
    elif np.any(agreed):
        mod_ratio = 1.0
    else:
        mod_ratio = 0.0

    consensus_map = np.where(agreed, (m1 + m2 + m3) / 3.0, 0.0).astype(np.float32)
    agreed_count = int(agreed.sum())
    verified = (agreed_count >= int(min_agreed_pixels)) and (mod_ratio >= float(min_crackle_modulation_ratio))
    reasons = []
    if agreed_count < int(min_agreed_pixels):
        reasons.append(f"agreed_pixels={agreed_count}<{min_agreed_pixels}")
    if mod_ratio < float(min_crackle_modulation_ratio):
        reasons.append(f"ct_crackle_ratio={mod_ratio:.3f}<{min_crackle_modulation_ratio}")
    reason = "verified_3arch_plus_ct_crackle" if verified else ";".join(reasons)

    return HotspotVerificationResult(
        verified=verified,
        agreement_fraction=agreement_frac,
        agreed_ink_pixels=agreed_count,
        ct_crackle_modulation_ratio=mod_ratio,
        per_model_positive_pixels={
            "model_3d_volumetric": int(p1.sum()),
            "model_2p5d_ink9um": int(p2.sum()),
            "model_hecate_slab": int(p3.sum()),
        },
        consensus_map_hw=consensus_map,
        reason=reason,
    )
