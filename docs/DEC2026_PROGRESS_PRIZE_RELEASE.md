# Dec 2026 Monthly Progress Prize Release: `villa` 3D Consensus Distillation & Label-Harvesting Engine

## Problem Solved
Single 2.5D ink checkpoints (e.g. `scrollprize/ink_9um`) systematically over-predict ink across fiber texture and surface warps. Meanwhile, naive Python point-by-point mesh-to-voxel loops cannot scale across tens of thousands of `tifxyz` segments and multi-resolution OME-Zarr cubes, and ad-hoc scripts risk touching the held-out upper Z-third ($z \ge \frac{2}{3} z_{\max}$) of the 13 2027 Grand Prize volumes.

## Open-Source Deliverable
`vesuvius-flywheel` ships a native `OME-Zarr` + `tifxyz` vectorized multi-teacher consensus engine (`ConsensusLabelDistiller` + `distill-real` + pure-PyTorch adapters for `scrollprize/ink_9um`, `scrollprize/hecate`, and `scrollprize/stos`) guarded by `ComplianceFirewall`:

1. **Multi-Seed / Multi-Depth / Multi-Architecture Consensus**: Runs `ink_9um` (`seed42` + `seed43`) across multiple Z windows alongside `hecate_9.6um` and 3D `stos-25.57m-linear-fs4`, assigning agreed ink (`1`), agreed background (`0`), and disputed voxels to `IGNORE_INDEX=255` with zero cross-contamination.
2. **Vectorized Normal-Swept 3D Back-Projection & Napari/VC3D Overlays**: Broadcasts surface normals across $[-1, +1]$ voxels directly onto 3D OME-Zarr pyramids (`ink_labels.zarr`, `supervision_mask.zarr`, `surface_occupancy.zarr`, and semantic `napari_vc3d_overlay.zarr`) plus zero-jump validation (`detect_sheet_jumps`).
3. **Hard 13-Scroll GP Compliance Firewall**: Automatically verifies every read/write `bbox_zyx`, mesh vertex, and Parquet polyline against `z < (2/3) * z_max` for all 13 Grand Prize volumes (`data/catalog/grand_prize_2027_registry.json`) and exports an audit JSON (`distillation_provenance.json`).

## Reproducible Benchmarks (Measured on Live S3 Data & Official Checkpoints)

### 1. Live S3 Segment Distillation (`PHerc0139`, segment `20250831000000` / `w040`, volume `20250728140407` at `9.362 µm`)
Command:
```bash
vesuvius-flywheel distill-real --scroll PHerc0139 --segment-id 20250831000000 --crop-h 384 --crop-w 384 --out runs/dec2026_progress_real
```
Observed results (`runs/dec2026_progress_real/distill_real_summary.json`):
- **Teachers fused**: `ink9um_s42_z0/z5/z11` + `ink9um_s43_z2/z9` + `hecate_9p6um_2d` + `stos_3d`
- **Noise suppression**: Single-teacher positive fraction `0.3895` -> consensus positive fraction `0.1086` (**3.59× over-prediction suppression**)
- **Cross-architecture agreement with `hecate_9.6um`**: Jumps from **27.02%** (`single ink_9um`) to **80.55%** (`consensus`)
- **Vectorized vs naive sequential back-projection**: `0.4737 s` -> `0.0521 s` (**9.09× compute speedup**), end-to-end 3D OME-Zarr pyramid export at **44.67 MVox/s** (`47,424` ink voxels, `67,141` background voxels, `324,571` disputed voxels safely masked as `255`)
- **Sheet-jump sanity check**: `0 / 147,456` vertices flagged

### 2. Synthetic Ground-Truth Precision & Companion Tools (`vesuvius-flywheel bench-progress`)
- **Dec 2026 Distiller**: Precision `0.711 -> 0.997`, **11.57×** vectorized speedup (`0.0891 s -> 0.0077 s`)
- **Jan/Feb 2027 Sheet-Jump Detector**: Flagged `564` jump vertices across injected intercolumnium break + `6`-voxel normal jump
- **Mar/Apr 2027 Multi-Sheet Optimizer**: Resolved `144 -> 0` sheet crossings in `0.0785 s` (`764.7 steps/s` on CPU)

## Before & After Figures

### Consensus Noise Suppression on `PHerc0139` `w040` (`9.362 µm`)
Visible horizontal/vertical papyrus fibers remain crisp under the semantic overlay (green = consensus ink, blue = background, amber = `ignore_index=255`):
![Before/After 2D Consensus](figures/fig1_before_after_consensus.png)

### 3D Cross-Section Back-Projection (`XZ` Slice `y=4282`)
Single-sheet locking onto the curved papyrus layer in raw 3D CT with zero bleeding across air gaps or neighboring turns:
![3D Cross Section Backprojection](figures/fig2_3d_cross_section.png)

### Downstream Verification: Recto-Constrained Hybrid 3D Network (`DINOVOL v2`)
Trained with `train-ink3d` on streamed `9.6 µm` level-2 S3 crops + `stos_ink_labels.parquet` + `pherc1667_two_faced.parquet` (10 epochs on Apple M5 Pro MPS, Leave-One-Scroll-Out validation on held-out `PHerc0814` reaching `best_val_dice = 0.3170`), and inferred with 8× dihedral TTA on `PHerc0139/20260102150214`:
![LOSO Validation PHerc0814](figures/fig_loso_validation.png)
![Recto-Gated 3D Ink Overlay PHerc0139](figures/fig_infer_preview.png)
