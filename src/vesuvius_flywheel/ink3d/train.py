"""Training loop for RectoConstrainedHybrid3DNet with AMP, LOSO validation, and provenance logging."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from vesuvius_flywheel.compliance.firewall import ComplianceFirewall
from vesuvius_flywheel.ink3d.losses import MultiTaskRectoInkLoss
from vesuvius_flywheel.ink3d.model import RectoConstrainedHybrid3DNet


@dataclass
class TrainConfig:
    output_dir: Path
    epochs: int = 10
    batch_size: int = 2
    lr_backbone_lora: float = 1e-4
    lr_heads: float = 3e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 100
    grad_accum_steps: int = 1
    grad_clip: float = 1.0
    amp_dtype: str = "bfloat16"
    num_workers: int = 0
    seed: int = 42


def select_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _compute_dice(probs: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    pred = (probs >= 0.5).float()
    tgt = (target >= 0.5).float()
    if mask is not None:
        m = (mask > 0).float()
        pred = pred * m
        tgt = tgt * m
    inter = float((pred * tgt).sum().item())
    denom = float(pred.sum().item() + tgt.sum().item())
    return 1.0 if denom == 0.0 else (2.0 * inter) / denom


def _build_optimizer_and_scheduler(
    model: RectoConstrainedHybrid3DNet,
    cfg: TrainConfig,
    total_steps: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    lora_params = []
    other_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "context_stream" in name:
            lora_params.append(p)
        else:
            other_params.append(p)
    groups = []
    if lora_params:
        groups.append({"params": lora_params, "lr": cfg.lr_backbone_lora})
    if other_params:
        groups.append({"params": other_params, "lr": cfg.lr_heads})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)

    warmup = min(cfg.warmup_steps, max(1, total_steps // 6)) if cfg.warmup_steps > 0 else 0

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        denom = max(1, total_steps - warmup)
        progress = min(1.0, float(step - warmup) / float(denom))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def train_model(
    model: RectoConstrainedHybrid3DNet,
    train_dataset: Dataset,
    val_dataset: Dataset | None,
    *,
    cfg: TrainConfig,
    firewall: ComplianceFirewall,
    loss_fn: MultiTaskRectoInkLoss | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train RectoConstrainedHybrid3DNet end-to-end with compliance provenance export."""
    torch.manual_seed(cfg.seed)
    dev = device or select_device()
    model = model.to(dev)
    criterion = (loss_fn or MultiTaskRectoInkLoss()).to(dev)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    val_loader = (
        DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)
        if val_dataset is not None and len(val_dataset) > 0
        else None
    )

    total_steps = max(1, cfg.epochs * max(1, len(train_loader) // max(1, cfg.grad_accum_steps)))
    optimizer, scheduler = _build_optimizer_and_scheduler(model, cfg, total_steps)
    use_amp = dev.type == "cuda"
    amp_dt = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16

    arch_meta = {
        "local_widths": [int(b.block.dw.in_channels) if hasattr(b, "block") else 0 for b in model.dec_blocks] if hasattr(model, "dec_blocks") else None,
        "freeze_dinovol": True,
        "lora_last_n_blocks": int(getattr(model.context_stream, "lora_blocks", 0)),
    }
    if hasattr(model, "local_stream") and hasattr(model.local_stream, "widths"):
        arch_meta["local_widths"] = list(model.local_stream.widths)

    best_val_dice = -1.0
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        steps_in_epoch = 0
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(train_loader):
            ct = batch["ct"].to(dev)
            spacing = batch["spacing_um"].to(dev)
            ink_t = batch["ink_target"].to(dev)
            ink_m = batch.get("ink_mask")
            if ink_m is not None:
                ink_m = ink_m.to(dev)
            surf_t = batch.get("surface_target")
            if surf_t is not None:
                surf_t = surf_t.to(dev)
            surf_m = batch.get("surface_mask")
            if surf_m is not None:
                surf_m = surf_m.to(dev)
            recto_t = batch.get("recto_target")
            if recto_t is not None:
                recto_t = recto_t.to(dev)
            verso_t = batch.get("verso_target")
            if verso_t is not None:
                verso_t = verso_t.to(dev)
            rv_m = batch.get("rv_mask")
            if rv_m is not None:
                rv_m = rv_m.to(dev)
            norm_t = batch.get("normal_target")
            if norm_t is not None:
                norm_t = norm_t.to(dev)
            norm_m = batch.get("normal_mask")
            if norm_m is not None:
                norm_m = norm_m.to(dev)

            with torch.autocast(device_type=dev.type, dtype=amp_dt, enabled=use_amp):
                out = model(ct, spacing)
                loss, _ = criterion(
                    out,
                    ink_target=ink_t,
                    ink_mask=ink_m,
                    surface_target=surf_t,
                    surface_mask=surf_m,
                    recto_target=recto_t,
                    verso_target=verso_t,
                    rv_mask=rv_m,
                    normal_target=norm_t,
                    normal_mask=norm_m,
                )
                scaled_loss = loss / float(cfg.grad_accum_steps)

            scaled_loss.backward()
            running_loss += float(loss.detach().item())
            steps_in_epoch += 1

            if (batch_idx + 1) % cfg.grad_accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        epoch_stats: dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": running_loss / max(1, steps_in_epoch),
        }

        if val_loader is not None:
            model.eval()
            val_loss_sum = 0.0
            val_dice_sum = 0.0
            n_val = 0
            with torch.no_grad():
                for batch in val_loader:
                    ct = batch["ct"].to(dev)
                    spacing = batch["spacing_um"].to(dev)
                    ink_t = batch["ink_target"].to(dev)
                    ink_m = batch.get("ink_mask")
                    if ink_m is not None:
                        ink_m = ink_m.to(dev)
                    out = model(ct, spacing)
                    v_loss, _ = criterion(out, ink_target=ink_t, ink_mask=ink_m)
                    val_loss_sum += float(v_loss.item())
                    val_dice_sum += _compute_dice(out.ink_prob, ink_t, ink_m)
                    n_val += 1
            epoch_stats["val_loss"] = val_loss_sum / max(1, n_val)
            epoch_stats["val_dice"] = val_dice_sum / max(1, n_val)
            if epoch_stats["val_dice"] >= best_val_dice:
                best_val_dice = epoch_stats["val_dice"]
                torch.save({"model": model.state_dict(), "epoch": epoch, "stats": epoch_stats, "arch": arch_meta}, out_dir / "best.pt")
        else:
            torch.save({"model": model.state_dict(), "epoch": epoch, "stats": epoch_stats, "arch": arch_meta}, out_dir / "latest.pt")

        history.append(epoch_stats)

    torch.save({"model": model.state_dict(), "epoch": cfg.epochs, "history": history, "arch": arch_meta}, out_dir / "final.pt")
    provenance_path = firewall.export_provenance_report(out_dir / "training_provenance.json")
    summary = {
        "best_val_dice": best_val_dice,
        "history": history,
        "provenance_report": str(provenance_path),
        "config": {**asdict(cfg), "output_dir": str(cfg.output_dir)},
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
