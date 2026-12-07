"""Hard compliance firewall, Z-split assertions, spatial holdouts, and embargo guards."""

from vesuvius_flywheel.compliance.firewall import (
    ALLOWED_PURPOSES,
    CHECKPOINT_STATUS,
    DINOVOL_EXEMPT_REPOS,
    FORBIDDEN_PURPOSES,
    TRAIN_Z_MARGIN_VOXELS,
    ComplianceFirewall,
    ComplianceViolationError,
    GrandPrizeVolumeRule,
    ProvenanceEntry,
)
from vesuvius_flywheel.compliance.holdout import (
    EmbargoGuard,
    EmbargoViolationError,
    SpatialHoldoutGuard,
    SpatialOverlapError,
    SpatialRegion3D,
)

__all__ = [
    "ALLOWED_PURPOSES",
    "CHECKPOINT_STATUS",
    "ComplianceFirewall",
    "ComplianceViolationError",
    "DINOVOL_EXEMPT_REPOS",
    "EmbargoGuard",
    "EmbargoViolationError",
    "FORBIDDEN_PURPOSES",
    "GrandPrizeVolumeRule",
    "ProvenanceEntry",
    "SpatialHoldoutGuard",
    "SpatialOverlapError",
    "SpatialRegion3D",
    "TRAIN_Z_MARGIN_VOXELS",
]
