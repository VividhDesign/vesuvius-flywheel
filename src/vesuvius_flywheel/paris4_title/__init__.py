"""Genre 4: PHerc. Paris. 4 Title Prize — Unsupervised DINOVOL, micro-topography, and shallow-RF probes."""

from vesuvius_flywheel.paris4_title.anomaly_probe import (
    DinovolAnomalyResult,
    MicroTopographyResult,
    compute_micro_topography_maps,
    run_dinovol_unsupervised_anomaly,
)
from vesuvius_flywheel.paris4_title.depth_contrastive import (
    ShallowTitleProbe3D,
    scan_subslice_depth_divergence,
    train_shallow_contrastive_probe,
)
from vesuvius_flywheel.paris4_title.search_regions import TitleSearchZone, build_paris4_title_search_plan

__all__ = [
    "DinovolAnomalyResult",
    "MicroTopographyResult",
    "ShallowTitleProbe3D",
    "TitleSearchZone",
    "build_paris4_title_search_plan",
    "compute_micro_topography_maps",
    "run_dinovol_unsupervised_anomaly",
    "scan_subslice_depth_divergence",
    "train_shallow_contrastive_probe",
]
