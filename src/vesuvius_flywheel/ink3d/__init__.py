"""Genre 1: Recto-Constrained Hybrid 3D Ink Detection Network, losses, augmentations, training, and inference."""

from vesuvius_flywheel.ink3d.dinovol_adapter import (
    DINOVOL_V2_PARIS4_CONFIG,
    DINOVOL_V2_TINY_CONFIG,
    DinovolContextStream,
    LoRALinear,
)
from vesuvius_flywheel.ink3d.local_stream import CrossScaleGatedFusion, HighResLocalEncoder3d, SpacingFiLM3d
from vesuvius_flywheel.ink3d.losses import (
    MaskedFocalTverskyLoss,
    MaskedSoftClDice3DLoss,
    MultiTaskRectoInkLoss,
    soft_skel_3d,
)
from vesuvius_flywheel.ink3d.model import RectoConstrainedHybrid3DNet, RectoInkOutput

__all__ = [
    "CrossScaleGatedFusion",
    "DINOVOL_V2_PARIS4_CONFIG",
    "DINOVOL_V2_TINY_CONFIG",
    "DinovolContextStream",
    "HighResLocalEncoder3d",
    "LoRALinear",
    "MaskedFocalTverskyLoss",
    "MaskedSoftClDice3DLoss",
    "MultiTaskRectoInkLoss",
    "RectoConstrainedHybrid3DNet",
    "RectoInkOutput",
    "SpacingFiLM3d",
    "soft_skel_3d",
]
