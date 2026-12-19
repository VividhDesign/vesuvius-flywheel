"""End-to-end tests for Genre 1: Recto-Constrained Hybrid 3D Network, losses, augmentations, training, and inference."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vesuvius_flywheel.compliance import ComplianceFirewall, ComplianceViolationError
from vesuvius_flywheel.ink3d.augment import (
    TrainingAugmentPipeline3d,
    additive_ct_ring_streak_noise,
    elastic_3d_warp,
    local_3d_quantile_normalize,
    random_cdf_histogram_shift,
)
from vesuvius_flywheel.ink3d.dataset import InMemoryZSplitSafeDataset, SubvolumeSampleSpec, build_loso_splits
from vesuvius_flywheel.ink3d.dinovol_adapter import DINOVOL_V2_TINY_CONFIG, LoRALinear
from vesuvius_flywheel.ink3d.infer import infer_and_export, infer_subvolume_tiled
from vesuvius_flywheel.ink3d.losses import MaskedFocalTverskyLoss, MaskedSoftClDice3DLoss, MultiTaskRectoInkLoss, soft_skel_3d
from vesuvius_flywheel.ink3d.model import RectoConstrainedHybrid3DNet
from vesuvius_flywheel.ink3d.train import TrainConfig, train_model


def test_recto_constrained_hybrid_3d_forward_backward_and_lora():
    model = RectoConstrainedHybrid3DNet(
        dinovol_config=DINOVOL_V2_TINY_CONFIG,
        freeze_dinovol=True,
        lora_last_n_blocks=2,
        lora_rank=4,
        local_widths=(16, 32, 64, 96),
        recto_gate_power=1.0,
    )
    # Check LoRA injected only into last 2 blocks while base weights remain frozen
    lora_modules = [m for m in model.context_stream.modules() if isinstance(m, LoRALinear)]
    assert len(lora_modules) >= 2
    for m in lora_modules:
        assert not m.base.weight.requires_grad
        assert m.lora_a.requires_grad
        assert m.lora_b.requires_grad

    x = torch.randn(1, 1, 32, 32, 32)
    spacing = torch.tensor([8.64], dtype=torch.float32)
    out = model(x, spacing)
    assert out.surface_logits.shape == (1, 1, 32, 32, 32)
    assert out.recto_verso_logits.shape == (1, 2, 32, 32, 32)
    assert out.normal_field.shape == (1, 3, 32, 32, 32)
    assert out.ink_logits.shape == (1, 1, 32, 32, 32)
    # Normal vectors must be unit-norm
    norms = out.normal_field.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
    # Recto gating guarantees ink_prob <= recto_prob
    p_recto = torch.sigmoid(out.recto_verso_logits[:, :1])
    assert bool((out.ink_prob <= p_recto + 1e-6).all())

    loss_fn = MultiTaskRectoInkLoss(skel_iters=2)
    ink_t = (torch.rand(1, 1, 32, 32, 32) > 0.85).float()
    surf_t = (torch.rand(1, 1, 32, 32, 32) > 0.5).float()
    recto_t = (torch.rand(1, 1, 32, 32, 32) > 0.7).float()
    verso_t = (torch.rand(1, 1, 32, 32, 32) > 0.7).float()
    norm_t = torch.nn.functional.normalize(torch.randn(1, 3, 32, 32, 32), dim=1)
    loss, metrics = loss_fn(
        out,
        ink_target=ink_t,
        surface_target=surf_t,
        recto_target=recto_t,
        verso_target=verso_t,
        normal_target=norm_t,
    )
    assert torch.isfinite(loss)
    assert "loss/ink_cldice" in metrics
    loss.backward()


def test_losses_3d_cldice_and_tversky():
    target = torch.zeros((1, 1, 16, 16, 16), dtype=torch.float32)
    target[:, :, 8, 2:14, 7:9] = 1.0
    perfect_prob = target * 0.99 + (1.0 - target) * 0.01
    bad_prob = 1.0 - perfect_prob
    cldice = MaskedSoftClDice3DLoss(skel_iters=2)
    tversky = MaskedFocalTverskyLoss()
    assert float(cldice(perfect_prob, target).item()) < float(cldice(bad_prob, target).item())
    assert float(tversky(perfect_prob, target).item()) < float(tversky(bad_prob, target).item())
    skel = soft_skel_3d(target, iterations=2)
    assert skel.shape == target.shape and float(skel.sum().item()) > 0.0


def test_ct_augmentations_and_local_quantile_norm():
    rng = np.random.default_rng(7)
    raw = torch.rand(1, 32, 32, 32) * 200.0 + 20.0
    norm = local_3d_quantile_normalize(raw)
    assert torch.isfinite(norm).all()
    assert abs(float(norm.mean().item())) < 1e-4

    shifted = random_cdf_histogram_shift(norm, rng)
    noisy = additive_ct_ring_streak_noise(shifted, rng, ring_prob=1.0, streak_prob=1.0)
    assert noisy.shape == norm.shape

    mask = torch.zeros(1, 32, 32, 32)
    mask[:, 10:20, 10:20, 10:20] = 1.0
    nrm = torch.zeros(3, 32, 32, 32)
    nrm[0] = 1.0
    w_img, w_tgts = elastic_3d_warp(noisy, {"ink_target": mask, "normal_target": nrm}, rng)
    assert w_img.shape == noisy.shape
    assert torch.allclose(w_tgts["normal_target"].norm(dim=0), torch.ones(32, 32, 32), atol=1e-4)

    pipe = TrainingAugmentPipeline3d(seed=12)
    out_img, out_tgts = pipe(raw, {"ink_target": mask, "normal_target": nrm})
    assert out_img.shape == raw.shape
    assert set(out_tgts.keys()) == {"ink_target", "normal_target"}


def test_loso_splits_and_compliant_training_and_8x_tta_inference(tmp_path):
    specs = [
        SubvolumeSampleSpec("PHerc0139", "20260102150214", "s3://a", (0, 0, 0, 32, 32, 32), 2.4),
        SubvolumeSampleSpec("PHerc1667", "20251217075048", "s3://b", (0, 0, 0, 32, 32, 32), 2.4),
        SubvolumeSampleSpec("PHerc0814", "20260309142202", "s3://c", (0, 0, 0, 32, 32, 32), 2.4),
    ]
    loso = build_loso_splits(specs)
    assert len(loso) == 3
    tr, va = loso["PHerc1667"]
    assert all(s.scroll != "PHerc1667" for s in tr)
    assert len(va) == 1 and va[0].scroll == "PHerc1667"

    fw = ComplianceFirewall()
    # Confirm reserved Z crop raises immediately in dataset constructor
    with pytest.raises(ComplianceViolationError):
        InMemoryZSplitSafeDataset(
            [
                {
                    "scroll": "PHerc0826",
                    "volume_id": "20250821151701",
                    "bbox_zyx": (11270, 0, 0, 11302, 32, 32),
                    "voxel_size_um": 9.362,
                    "ct": np.zeros((32, 32, 32), dtype=np.float32),
                    "ink_target": np.zeros((32, 32, 32), dtype=np.float32),
                }
            ],
            firewall=fw,
            purpose="train",
        )

    def _make_sample(scroll: str, vid: str, z0: int) -> dict:
        ct = np.random.default_rng(z0).normal(0.0, 1.0, size=(32, 32, 32)).astype(np.float32)
        ink = np.zeros((32, 32, 32), dtype=np.float32)
        ink[16, 8:24, 15:17] = 1.0
        recto = np.zeros((32, 32, 32), dtype=np.float32)
        recto[15:18, :, :] = 1.0
        return {
            "scroll": scroll,
            "volume_id": vid,
            "bbox_zyx": (z0, 0, 0, z0 + 32, 32, 32),
            "voxel_size_um": 9.362,
            "ct": ct,
            "ink_target": ink,
            "ink_mask": np.ones((32, 32, 32), dtype=np.float32),
            "surface_target": recto,
            "recto_target": recto,
        }

    train_ds = InMemoryZSplitSafeDataset(
        [_make_sample("PHerc0139", "20250728140407", 100), _make_sample("PHerc0826", "20250821151701", 100)],
        firewall=fw,
        purpose="train",
        augment=False,
    )
    val_ds = InMemoryZSplitSafeDataset(
        [_make_sample("PHerc0125", "20250821151825", 100)],
        firewall=fw,
        purpose="train",
        augment=False,
    )
    model = RectoConstrainedHybrid3DNet(
        dinovol_config=DINOVOL_V2_TINY_CONFIG,
        freeze_dinovol=True,
        lora_last_n_blocks=1,
        local_widths=(16, 32, 64, 96),
    )
    summary = train_model(
        model,
        train_ds,
        val_ds,
        cfg=TrainConfig(output_dir=tmp_path / "run", epochs=1, batch_size=2),
        firewall=fw,
        loss_fn=MultiTaskRectoInkLoss(skel_iters=2),
        device=torch.device("cpu"),
    )
    assert len(summary["history"]) == 1
    assert (tmp_path / "run" / "training_provenance.json").is_file()

    # Test 50%-stride Hann-window blended 8x TTA inference + OME-Zarr export
    raw_vol = np.random.default_rng(1).uniform(0, 255, size=(40, 40, 40)).astype(np.float32)
    ink_prob, recto_prob = infer_subvolume_tiled(
        model,
        raw_vol,
        spacing_um=9.362,
        tile_size=(32, 32, 32),
        stride=(16, 16, 16),
        enable_tta=True,
        device="cpu",
    )
    assert ink_prob.shape == (40, 40, 40)
    assert recto_prob.shape == (40, 40, 40)
    assert np.all((ink_prob >= 0.0) & (ink_prob <= 1.0))

    res = infer_and_export(
        model,
        raw_vol,
        tmp_path / "pred_ink.ome.zarr",
        spacing_um=9.362,
        tile_size=(32, 32, 32),
        enable_tta=False,
        device="cpu",
    )
    assert (tmp_path / "pred_ink.ome.zarr" / "0").exists()
    assert 0.0 <= res["ink_prob_max"] <= 1.0


def test_default_local_widths_groupnorm():
    model = RectoConstrainedHybrid3DNet(
        dinovol_config=DINOVOL_V2_TINY_CONFIG,
        freeze_dinovol=True,
        lora_last_n_blocks=1,
        lora_rank=4,
    )
    x = torch.randn(1, 1, 16, 16, 16)
    out = model(x, torch.tensor([9.0], dtype=torch.float32))
    assert out.ink_prob.shape == (1, 1, 16, 16, 16)
    assert torch.isfinite(out.ink_prob).all()


def test_infer_subvolume_tiled_batched_parity():
    model = RectoConstrainedHybrid3DNet(
        dinovol_config=DINOVOL_V2_TINY_CONFIG,
        freeze_dinovol=True,
        lora_last_n_blocks=1,
        lora_rank=4,
        local_widths=(16, 32, 64, 96),
    )
    raw_vol = np.random.default_rng(7).uniform(0, 255, size=(24, 24, 24)).astype(np.float32)
    for tta in (False, True):
        p1, r1 = infer_subvolume_tiled(
            model, raw_vol, spacing_um=9.0, tile_size=(16, 16, 16), stride=(8, 8, 8),
            enable_tta=tta, batch_size=1, device="cpu",
        )
        p4, r4 = infer_subvolume_tiled(
            model, raw_vol, spacing_um=9.0, tile_size=(16, 16, 16), stride=(8, 8, 8),
            enable_tta=tta, batch_size=4, device="cpu",
        )
        assert np.allclose(p1, p4, atol=1e-4)
        assert np.allclose(r1, r4, atol=1e-4)
