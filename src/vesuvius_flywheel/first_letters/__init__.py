"""Genre 3: First Letters Prizes — Scan First, Segment Last playbook."""

from vesuvius_flywheel.first_letters.consensus import HotspotVerificationResult, verify_hotspot_multi_architecture
from vesuvius_flywheel.first_letters.hotspots import HotspotPatch, detect_ink_hotspots
from vesuvius_flywheel.first_letters.package import build_first_letters_submission
from vesuvius_flywheel.first_letters.triage import ScrollTriageEntry, estimate_slice_quality_metrics, triage_first_letters_scrolls

__all__ = [
    "HotspotPatch",
    "HotspotVerificationResult",
    "ScrollTriageEntry",
    "build_first_letters_submission",
    "detect_ink_hotspots",
    "estimate_slice_quality_metrics",
    "triage_first_letters_scrolls",
    "verify_hotspot_multi_architecture",
]
