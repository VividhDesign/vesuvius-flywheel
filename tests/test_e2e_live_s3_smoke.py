"""Live read-only S3 OME-Zarr streaming & full 215.9M DINOVOL architecture verification."""

from __future__ import annotations

import numpy as np
import torch

from vesuvius_flywheel.compliance import ComplianceFirewall
from vesuvius_flywheel.ink3d.augment import local_3d_quantile_normalize
from vesuvius_flywheel.ink3d.dinovol_adapter import DINOVOL_V2_PARIS4_CONFIG, DinovolContextStream
from vesuvius_flywheel.io import OpenDataCatalog, read_ome_zarr_crop


def test_full_215m_dinovol_v2_architecture_instantiation():
    """Verify the exact 215.9M scrollprize/dinovol_v2_ps8_with_paris4_352500 architecture builds cleanly."""
    stream = DinovolContextStream(
        backbone_config=DINOVOL_V2_PARIS4_CONFIG,
        checkpoint_path=None,
        freeze_backbone=True,
        lora_last_n_blocks=4,
        lora_rank=8,
    )
    total_params = sum(p.numel() for p in stream.backbone.parameters())
    trainable_params = sum(p.numel() for p in stream.backbone.parameters() if p.requires_grad)
    # 215.9M backbone + lightweight LoRA adapters on last 4 blocks
    assert 215_000_000 <= total_params <= 220_000_000
    assert 0 < trainable_params < 1_000_000


def test_live_s3_compliant_chunk_stream():
    """Stream a tiny 32x32x32 safe subvolume chunk directly from S3 under ComplianceFirewall."""
    cat = OpenDataCatalog()
    fw = ComplianceFirewall()
    rec = cat.get_volume("PHerc0125", "20250821151825")
    assert rec.s3_uri is not None
    crop = read_ome_zarr_crop(
        rec.s3_uri,
        (500, 900, 900, 532, 932, 932),
        level=2,
        scroll="PHerc0125",
        volume_id="20250821151825",
        purpose="train",
        firewall=fw,
    )
    assert crop.shape == (32, 32, 32)
    assert float(crop.max()) > 0.0
    norm = local_3d_quantile_normalize(crop)
    assert norm.shape == (32, 32, 32)
    assert torch.isfinite(norm).all()
