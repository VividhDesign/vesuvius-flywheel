"""Loss functions for Genre 1: Masked BCE, Focal Tversky, 3D clDice, and Multi-Task Geometric Supervision."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from vesuvius_flywheel.ink3d.model import RectoInkOutput


def _soft_erode_3d(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool3d(-img, kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0))
    p2 = -F.max_pool3d(-img, kernel_size=(1, 3, 1), stride=1, padding=(0, 1, 0))
    p3 = -F.max_pool3d(-img, kernel_size=(1, 1, 3), stride=1, padding=(0, 0, 1))
    return torch.minimum(torch.minimum(p1, p2), p3)


def _soft_dilate_3d(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool3d(img, kernel_size=3, stride=1, padding=1)


def _soft_open_3d(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate_3d(_soft_erode_3d(img))


def soft_skel_3d(img: torch.Tensor, iterations: int = 3) -> torch.Tensor:
    """Differentiable 3D soft-skeletonization (Shit et al., CVPR 2021 extended to 3D)."""
    img1 = _soft_open_3d(img)
    skel = F.relu(img - img1)
    cur = img
    for _ in range(max(1, int(iterations)) - 1):
        cur = _soft_erode_3d(cur)
        img1 = _soft_open_3d(cur)
        delta = F.relu(cur - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def masked_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    pos_weight: float | None = None,
) -> torch.Tensor:
    t = target.to(dtype=logits.dtype)
    pw = None
    if pos_weight is not None:
        pw = torch.tensor([float(pos_weight)], dtype=logits.dtype, device=logits.device)
    loss = F.binary_cross_entropy_with_logits(logits, t, pos_weight=pw, reduction="none")
    if mask is None:
        return loss.mean()
    m = mask.to(dtype=logits.dtype)
    denom = m.sum().clamp(min=1.0)
    return (loss * m).sum() / denom


class MaskedFocalTverskyLoss(nn.Module):
    """Masked Focal Tversky loss emphasizing thin ink stroke precision/recall balance."""

    def __init__(self, alpha: float = 0.35, beta: float = 0.65, gamma: float = 1.33, smooth: float = 1e-4) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.smooth = float(smooth)

    def forward(
        self,
        probs: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p = probs.float().clamp(1e-6, 1.0 - 1e-6)
        t = target.float()
        if mask is not None:
            m = mask.float()
            p = p * m
            t = t * m
            valid_neg = (1.0 - t) * m
        else:
            valid_neg = 1.0 - t
        tp = (p * t).sum(dim=(1, 2, 3, 4))
        fp = (p * valid_neg).sum(dim=(1, 2, 3, 4))
        fn = ((1.0 - p) * t).sum(dim=(1, 2, 3, 4))
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        loss = (1.0 - tversky) ** self.gamma
        return loss.mean()


class MaskedSoftClDice3DLoss(nn.Module):
    """3D centerline topology loss rewarding continuous connected words & letter strokes."""

    def __init__(self, skel_iters: int = 3, smooth: float = 1e-4) -> None:
        super().__init__()
        self.skel_iters = int(skel_iters)
        self.smooth = float(smooth)

    def forward(
        self,
        probs: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p = probs.float().clamp(0.0, 1.0)
        t = target.float().clamp(0.0, 1.0)
        if mask is not None:
            m = mask.float()
            p = p * m
            t = t * m
        skel_pred = soft_skel_3d(p, iterations=self.skel_iters)
        skel_true = soft_skel_3d(t, iterations=self.skel_iters)
        tprec = ((skel_pred * t).sum(dim=(1, 2, 3, 4)) + self.smooth) / (
            skel_pred.sum(dim=(1, 2, 3, 4)) + self.smooth
        )
        tsens = ((skel_true * p).sum(dim=(1, 2, 3, 4)) + self.smooth) / (
            skel_true.sum(dim=(1, 2, 3, 4)) + self.smooth
        )
        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + self.smooth)
        return (1.0 - cl_dice).mean()


class MultiTaskRectoInkLoss(nn.Module):
    """Coupled multi-task objective for Heads A (Surface), B (Recto/Verso + Normals), and C (Ink)."""

    def __init__(
        self,
        *,
        bce_weight: float = 1.0,
        tversky_weight: float = 1.0,
        cldice_weight: float = 0.5,
        surface_weight: float = 0.5,
        recto_verso_weight: float = 0.5,
        normal_weight: float = 0.25,
        off_recto_penalty_weight: float = 0.25,
        skel_iters: int = 3,
    ) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.tversky_weight = float(tversky_weight)
        self.cldice_weight = float(cldice_weight)
        self.surface_weight = float(surface_weight)
        self.recto_verso_weight = float(recto_verso_weight)
        self.normal_weight = float(normal_weight)
        self.off_recto_penalty_weight = float(off_recto_penalty_weight)
        self.tversky = MaskedFocalTverskyLoss()
        self.cldice = MaskedSoftClDice3DLoss(skel_iters=skel_iters)

    def forward(
        self,
        outputs: RectoInkOutput,
        *,
        ink_target: torch.Tensor,
        ink_mask: torch.Tensor | None = None,
        surface_target: torch.Tensor | None = None,
        surface_mask: torch.Tensor | None = None,
        recto_target: torch.Tensor | None = None,
        verso_target: torch.Tensor | None = None,
        rv_mask: torch.Tensor | None = None,
        normal_target: torch.Tensor | None = None,
        normal_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bce = masked_bce_with_logits(outputs.ink_logits, ink_target, ink_mask)
        tversky = self.tversky(outputs.ink_prob, ink_target, ink_mask)
        cldice = self.cldice(outputs.ink_prob, ink_target, ink_mask)
        total = self.bce_weight * bce + self.tversky_weight * tversky + self.cldice_weight * cldice

        metrics: dict[str, float] = {
            "loss/ink_bce": float(bce.detach().item()),
            "loss/ink_tversky": float(tversky.detach().item()),
            "loss/ink_cldice": float(cldice.detach().item()),
        }

        if surface_target is not None:
            surf_bce = masked_bce_with_logits(outputs.surface_logits, surface_target, surface_mask)
            surf_tv = self.tversky(torch.sigmoid(outputs.surface_logits), surface_target, surface_mask)
            surf_loss = 0.5 * (surf_bce + surf_tv)
            total = total + self.surface_weight * surf_loss
            metrics["loss/surface"] = float(surf_loss.detach().item())

        if recto_target is not None or verso_target is not None:
            rv_loss = outputs.ink_logits.new_zeros(())
            n_terms = 0
            if recto_target is not None:
                rv_loss = rv_loss + masked_bce_with_logits(outputs.recto_verso_logits[:, :1], recto_target, rv_mask)
                n_terms += 1
            if verso_target is not None:
                rv_loss = rv_loss + masked_bce_with_logits(outputs.recto_verso_logits[:, 1:2], verso_target, rv_mask)
                n_terms += 1
            rv_loss = rv_loss / max(1, n_terms)
            total = total + self.recto_verso_weight * rv_loss
            metrics["loss/recto_verso"] = float(rv_loss.detach().item())

            if recto_target is not None and self.off_recto_penalty_weight > 0.0:
                off_recto = (1.0 - recto_target.float())
                if rv_mask is not None:
                    off_recto = off_recto * rv_mask.float()
                denom = off_recto.sum().clamp(min=1.0)
                leakage = (torch.sigmoid(outputs.ink_logits_raw) * off_recto).sum() / denom
                total = total + self.off_recto_penalty_weight * leakage
                metrics["loss/off_recto_leakage"] = float(leakage.detach().item())

        if normal_target is not None:
            n_tgt = F.normalize(normal_target.float(), dim=1, eps=1e-6)
            cos = (outputs.normal_field.float() * n_tgt).sum(dim=1, keepdim=True)
            n_loss_vox = 1.0 - cos
            if normal_mask is not None:
                nm = normal_mask.float()
                n_loss = (n_loss_vox * nm).sum() / nm.sum().clamp(min=1.0)
            else:
                n_loss = n_loss_vox.mean()
            total = total + self.normal_weight * n_loss
            metrics["loss/normal_cos"] = float(n_loss.detach().item())

        metrics["loss/total"] = float(total.detach().item())
        return total, metrics
