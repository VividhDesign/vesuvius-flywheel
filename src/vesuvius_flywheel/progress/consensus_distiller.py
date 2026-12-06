"""Dec 2026 Deliverable: villa 3D Consensus Distillation & Label-Harvesting Engine.

Converts multi-checkpoint 2.5D predictions (ink_9um / Hecate / reader_v3) + tifxyz meshes
+ stos 2.4um scribbles + Napari hand labels into clean, Z-split-safe 3D OME-Zarr datasets
at high throughput using vectorized PyTorch streaming.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from vesuvius_flywheel.compliance.firewall import ComplianceFirewall
from vesuvius_flywheel.io.ome_zarr import write_ome_zarr_pyramid
from vesuvius_flywheel.io.tifxyz import TifxyzSurface

IGNORE_INDEX = 255


def rescale_ink9um_prediction(prob_map: np.ndarray) -> np.ndarray:
    """Rescale `scrollprize/ink_9um` BCE-label-smoothed (0.5) output: `(p - 0.25) / 0.5`."""
    arr = np.asarray(prob_map, dtype=np.float32)
    return np.clip((arr - 0.25) / 0.5, 0.0, 1.0)


def align_2p4um_to_9p6um_grid(volume_2p4um: np.ndarray) -> np.ndarray:
    """Pool a 2.4 um subvolume 4x4x4 to the aligned ~9.6 um level-2 grid (`4j + 1.5`)."""
    t = torch.from_numpy(np.asarray(volume_2p4um, dtype=np.float32))[None, None]
    d, h, w = t.shape[2:]
    d4, h4, w4 = (d // 4) * 4, (h // 4) * 4, (w // 4) * 4
    if d4 == 0 or h4 == 0 or w4 == 0:
        raise ValueError(f"Volume shape {volume_2p4um.shape} too small for 4x4x4 pooling")
    pooled = F.avg_pool3d(t[:, :, :d4, :h4, :w4], kernel_size=4, stride=4)
    return pooled[0, 0].numpy()


def compute_multi_teacher_consensus(
    teacher_probs: Sequence[np.ndarray],
    *,
    ink_threshold: float = 0.65,
    bg_threshold: float = 0.20,
    min_pos_agreement: float = 1.0,
    min_neg_agreement: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Filter multi-seed/multi-depth teacher predictions into high-precision consensus labels.

    Single 2.5D runs typically over-predict ink 2.5x-3.7x. Requiring unanimous (or near-unanimous)
    agreement for ink AND confident background, while assigning disputed voxels to
    ``IGNORE_INDEX=255``, boosts distillation precision without losing confident strokes.
    """
    if not teacher_probs:
        raise ValueError("teacher_probs must contain at least one probability map")
    stack = np.stack([np.asarray(p, dtype=np.float32) for p in teacher_probs], axis=0)
    n_teachers = stack.shape[0]
    pos_frac = (stack >= float(ink_threshold)).mean(axis=0)
    neg_frac = (stack <= float(bg_threshold)).mean(axis=0)

    labels = np.full(stack.shape[1:], IGNORE_INDEX, dtype=np.uint8)
    bg_mask = neg_frac >= float(min_neg_agreement)
    ink_mask = pos_frac >= float(min_pos_agreement)
    # Confident ink wins if thresholds overlap, though ink_threshold > bg_threshold prevents it
    labels[bg_mask] = 0
    labels[ink_mask] = 1
    supervision_mask = (labels != IGNORE_INDEX).astype(np.uint8)

    single_pos = float((stack[0] >= float(ink_threshold)).mean())
    consensus_pos = float(ink_mask.mean())
    disputed_frac = float((labels == IGNORE_INDEX).mean())
    stats = {
        "n_teachers": float(n_teachers),
        "single_teacher_pos_fraction": single_pos,
        "consensus_pos_fraction": consensus_pos,
        "overprediction_suppression_ratio": single_pos / max(consensus_pos, 1e-8),
        "disputed_ignore_fraction": disputed_frac,
    }
    return labels, supervision_mask, stats


@dataclass
class ConsensusDistillationReport:
    scroll: str
    volume_id: str
    output_zarr_dir: str
    volume_shape_zyx: tuple[int, int, int]
    origin_zyx: tuple[int, int, int]
    consensus_stats: dict[str, float]
    projected_ink_voxels: int
    projected_bg_voxels: int
    ignored_disputed_voxels: int
    elapsed_seconds: float
    throughput_mvox_per_sec: float


class ConsensusLabelDistiller:
    """High-speed PyTorch/NumPy distiller projecting 2.5D consensus + 3D scribbles into OME-Zarr."""

    def __init__(self, firewall: ComplianceFirewall, *, device: torch.device | str | None = None) -> None:
        self.firewall = firewall
        self.device = torch.device(device) if device else torch.device("cpu")

    def backproject_surface_consensus_vectorized(
        self,
        *,
        surface: TifxyzSurface,
        consensus_2d: np.ndarray,
        origin_zyx: tuple[int, int, int],
        subvolume_shape_zyx: tuple[int, int, int],
        scroll: str,
        volume_id: str,
        pyramid_level: int = 0,
        normal_half_thickness: float = 1.0,
        stos_3d_probs: np.ndarray | None = None,
        stos_threshold: float = 0.8,
        hand_labels_3d: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized back-projection of 2D consensus labels onto a local 3D grid.

        Returns `(ink_labels_3d, supervision_mask_3d, surface_occupancy_3d)` where
        disputed voxels hold `IGNORE_INDEX=255` in `ink_labels_3d` and `0` in `supervision_mask_3d`.
        """
        oz, oy, ox = (int(v) for v in origin_zyx)
        d, h, w = (int(v) for v in subvolume_shape_zyx)
        self.firewall.check_bbox(
            bbox_zyx=(oz, oy, ox, oz + d, oy + h, ox + w),
            purpose="pseudo_label",
            scroll=scroll,
            volume_id=volume_id,
            pyramid_level=pyramid_level,
            note="consensus_distiller_backproject",
        )

        if consensus_2d.shape != surface.shape:
            raise ValueError(
                f"consensus_2d shape {consensus_2d.shape} does not match surface shape {surface.shape}"
            )

        normals_zyx = surface.compute_normals_xyz()[..., ::-1]
        valid = surface.valid
        pts_zyx = surface.zyx[valid]
        nrms_zyx = normals_zyx[valid]
        vals = consensus_2d[valid]

        # Enforce compliance on all mesh points too
        self.firewall.check_points_zyx(
            pts_zyx,
            purpose="pseudo_label",
            scroll=scroll,
            volume_id=volume_id,
            pyramid_level=pyramid_level,
            note="consensus_distiller_surface_pts",
        )

        # Sample along [-half_thickness, +half_thickness] at 0.5-voxel steps
        n_steps = max(1, int(round(2.0 * normal_half_thickness / 0.5)) + 1)
        offsets = torch.linspace(
            -float(normal_half_thickness),
            float(normal_half_thickness),
            n_steps,
            device=self.device,
            dtype=torch.float32,
        )
        pts_t = torch.from_numpy(pts_zyx.astype(np.float32)).to(self.device)  # (N, 3)
        nrm_t = torch.from_numpy(nrms_zyx.astype(np.float32)).to(self.device)  # (N, 3)
        val_t = torch.from_numpy(vals.astype(np.int64)).to(self.device)        # (N,)

        # Broadcast all normal offsets in one vectorized kernel: (N, S, 3)
        swept = pts_t[:, None, :] + offsets[None, :, None] * nrm_t[:, None, :]
        origin_t = torch.tensor([oz, oy, ox], dtype=torch.float32, device=self.device)
        vox = torch.round(swept - origin_t).long().reshape(-1, 3)
        lbl = val_t[:, None].expand(-1, n_steps).reshape(-1)

        inb = (
            (vox[:, 0] >= 0)
            & (vox[:, 0] < d)
            & (vox[:, 1] >= 0)
            & (vox[:, 1] < h)
            & (vox[:, 2] >= 0)
            & (vox[:, 2] < w)
        )
        vox = vox[inb]
        lbl = lbl[inb]

        ink_3d = torch.full((d, h, w), IGNORE_INDEX, dtype=torch.uint8, device=self.device)
        surf_3d = torch.zeros((d, h, w), dtype=torch.uint8, device=self.device)

        if vox.numel() > 0:
            flat_idx = (vox[:, 0] * h + vox[:, 1]) * w + vox[:, 2]
            surf_3d.view(-1)[flat_idx] = 1
            # Priority: background (0) first, then ink (1), while IGNORE_INDEX stays ignored if disputed
            bg_mask = lbl == 0
            ink_mask = lbl == 1
            if bg_mask.any():
                ink_3d.view(-1)[flat_idx[bg_mask]] = 0
            if ink_mask.any():
                ink_3d.view(-1)[flat_idx[ink_mask]] = 1

        # Fuse Source 1 (stos 3D confident ink) if provided
        if stos_3d_probs is not None:
            stos_t = torch.from_numpy(np.asarray(stos_3d_probs, dtype=np.float32)).to(self.device)
            if stos_t.shape != (d, h, w):
                raise ValueError(f"stos_3d_probs shape {tuple(stos_t.shape)} != {(d, h, w)}")
            # Only reinforce ink on papyrus surface or very high confidence
            stos_ink = (stos_t >= float(stos_threshold)) & (surf_3d > 0)
            ink_3d[stos_ink] = 1

        # Fuse Source 3 (Napari hand labels: 0=bg, 1=ink, 255=ignore) taking highest precedence
        if hand_labels_3d is not None:
            hl_t = torch.from_numpy(np.asarray(hand_labels_3d, dtype=np.uint8)).to(self.device)
            if hl_t.shape != (d, h, w):
                raise ValueError(f"hand_labels_3d shape {tuple(hl_t.shape)} != {(d, h, w)}")
            valid_hl = hl_t != IGNORE_INDEX
            ink_3d[valid_hl] = hl_t[valid_hl]
            surf_3d[hl_t == 1] = 1

        sup_3d = (ink_3d != IGNORE_INDEX).to(torch.uint8)
        return ink_3d.cpu().numpy(), sup_3d.cpu().numpy(), surf_3d.cpu().numpy()

    def distill_to_ome_zarr(
        self,
        *,
        out_dir: str | Path,
        surface: TifxyzSurface,
        teacher_probs_2d: Sequence[np.ndarray],
        origin_zyx: tuple[int, int, int],
        subvolume_shape_zyx: tuple[int, int, int],
        scroll: str,
        volume_id: str,
        voxel_size_um: float = 9.0,
        pyramid_level: int = 0,
        ink_threshold: float = 0.65,
        bg_threshold: float = 0.20,
        min_pos_agreement: float = 1.0,
        stos_3d_probs: np.ndarray | None = None,
        hand_labels_3d: np.ndarray | None = None,
    ) -> ConsensusDistillationReport:
        """Full distillation pipeline writing OME-Zarr targets + Napari/VC3D overlay manifest."""
        t0 = time.perf_counter()
        consensus_2d, _, c_stats = compute_multi_teacher_consensus(
            teacher_probs_2d,
            ink_threshold=ink_threshold,
            bg_threshold=bg_threshold,
            min_pos_agreement=min_pos_agreement,
        )
        ink_3d, sup_3d, surf_3d = self.backproject_surface_consensus_vectorized(
            surface=surface,
            consensus_2d=consensus_2d,
            origin_zyx=origin_zyx,
            subvolume_shape_zyx=subvolume_shape_zyx,
            scroll=scroll,
            volume_id=volume_id,
            pyramid_level=pyramid_level,
            stos_3d_probs=stos_3d_probs,
            hand_labels_3d=hand_labels_3d,
        )

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_ome_zarr_pyramid(
            out / "ink_labels.zarr",
            ink_3d,
            voxel_size_um=voxel_size_um,
            downsample_mode="nearest",
            extra_attrs={"scroll": scroll, "volume_id": volume_id, "ignore_index": IGNORE_INDEX},
        )
        write_ome_zarr_pyramid(
            out / "supervision_mask.zarr",
            sup_3d,
            voxel_size_um=voxel_size_um,
            downsample_mode="nearest",
        )
        write_ome_zarr_pyramid(
            out / "surface_occupancy.zarr",
            surf_3d,
            voxel_size_um=voxel_size_um,
            downsample_mode="nearest",
        )
        # Napari/VC3D semantic overlay: 0=unsupervised, 1=confident_bg, 2=consensus_ink, 3=disputed_on_sheet
        napari_overlay = np.zeros_like(ink_3d, dtype=np.uint8)
        napari_overlay[(surf_3d > 0) & (ink_3d == IGNORE_INDEX)] = 3
        napari_overlay[ink_3d == 0] = 1
        napari_overlay[ink_3d == 1] = 2
        write_ome_zarr_pyramid(
            out / "napari_vc3d_overlay.zarr",
            napari_overlay,
            voxel_size_um=voxel_size_um,
            downsample_mode="nearest",
            extra_attrs={
                "palette_legend": {"0": "unsupervised", "1": "background", "2": "consensus_ink", "3": "disputed_sheet"}
            },
        )

        elapsed = max(time.perf_counter() - t0, 1e-6)
        total_vox = float(np.prod(subvolume_shape_zyx))
        report = ConsensusDistillationReport(
            scroll=scroll,
            volume_id=volume_id,
            output_zarr_dir=str(out),
            volume_shape_zyx=tuple(int(v) for v in subvolume_shape_zyx),
            origin_zyx=tuple(int(v) for v in origin_zyx),
            consensus_stats=c_stats,
            projected_ink_voxels=int((ink_3d == 1).sum()),
            projected_bg_voxels=int((ink_3d == 0).sum()),
            ignored_disputed_voxels=int(((surf_3d > 0) & (ink_3d == IGNORE_INDEX)).sum()),
            elapsed_seconds=elapsed,
            throughput_mvox_per_sec=(total_vox / 1e6) / elapsed,
        )
        (out / "distillation_report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        return report
