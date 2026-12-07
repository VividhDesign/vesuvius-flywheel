# Dec 2026 Monthly Progress Prize Release: `villa` 3D Consensus Distillation & Label-Harvesting Engine

## Problem Solved
Single 2.5D ink checkpoints (e.g. `scrollprize/ink_9um`) systematically over-predict ink across fiber texture and surface warps. Meanwhile, naive Python point-by-point mesh-to-voxel loops cannot scale across tens of thousands of `tifxyz` segments and multi-resolution OME-Zarr cubes, and ad-hoc scripts risk touching the held-out upper Z-third ($z \ge \frac{2}{3} z_{\max}$) of the 13 2027 Grand Prize volumes.

## Open-Source Deliverable
`vesuvius-flywheel` ships a native `OME-Zarr` + `tifxyz` vectorized multi-teacher consensus engine (`ConsensusLabelDistiller` + `distill-real` + pure-PyTorch adapters for `scrollprize/ink_9um` and `scrollprize/stos`, plus a reference-only adapter for `scrollprize/hecate`) guarded by `ComplianceFirewall`:

1. **Multi-Seed / Multi-Depth Consensus + 3D `stos`**: Runs `ink_9um` (`seed42` + `seed43`) across multiple Z windows, and 3D `stos-25.57m-linear-fs4` on the raw CT, assigning agreed ink (`1`), agreed background (`0`), and disputed voxels to `IGNORE_INDEX=255` with zero cross-contamination. `hecate_9.6um` is **not** a teacher: its model card does not name the scrolls behind its training, so it cannot be shown to avoid the 3D Ink reserved regions. With `--with-hecate` it appears only as a reference panel and an independent agreement number.
2. **Vectorized Normal-Swept 3D Back-Projection & Napari/VC3D Overlays**: Broadcasts surface normals across $[-1, +1]$ voxels directly onto 3D OME-Zarr pyramids (`ink_labels.zarr`, `supervision_mask.zarr`, `surface_occupancy.zarr`, and semantic `napari_vc3d_overlay.zarr`) plus zero-jump validation (`detect_sheet_jumps`).
3. **Hard 13-Scroll GP Compliance Firewall**: Automatically verifies every read/write `bbox_zyx`, mesh vertex, and Parquet polyline against `z < floor(2 * z_max / 3) - 256` (the reserved top third plus a 256-voxel safety margin) for all 13 Grand Prize volumes (`data/catalog/grand_prize_2027_registry.json`), refuses any teacher checkpoint not marked `cleared`, and exports an audit JSON (`distillation_provenance.json`).
4. **Human-Label Benchmark (`score-ink`)**: Scores 2D ink maps against the PHerc1447 human ink labels (surfaces w058 and w060, about z 11000–14500 of 24297, below the 15942 training limit) with AUC, AP, background-at-80%-recall and tile-bootstrap 95% CIs.

## Reproducible Benchmarks (Measured on Live S3 Data & Official Checkpoints)

### 1. Live S3 Segment Distillation (`PHerc0139`, segment `20250831000000` / `w040`, volume `20250728140407` at `9.362 µm`)
Command (cleared teachers only; `--with-hecate` adds Hecate as a reference panel):
```bash
vesuvius-flywheel distill-real --scroll PHerc0139 --segment-id 20250831000000 --crop-h 384 --crop-w 384 --with-hecate --out runs/dec2026_progress_real
```
Observed results (`runs/dec2026_progress_real/distill_real_summary.json`, measured Dec 7, 2026; two runs gave identical labels):
- **How the labels are made**: five `ink_9um` maps (`ink9um_s42_z0/z5/z11` + `ink9um_s43_z2/z9`) vote per pixel. A pixel is ink if at least 4 of the 5 give it ≥ 0.65, background if at least 4 give it ≤ 0.20, and ignored (`255`) otherwise. `stos_3d` can add ink only where it is ≥ 0.8 sure on the sheet; on this crop its output stays near zero (right panel of the 3D figure), so these labels come from `ink_9um`. `scrollprize/hecate` is reference-only.
- **Fewer pixels labelled ink**: single-teacher positive fraction `0.3895` -> consensus positive fraction `0.1764` (2.21× fewer); 66% of pixels are left as ignore. This shows the labels are more conservative, not that they are more accurate: this crop has no human labels.
- **Independent check against `hecate`** (not part of the vote): of the pixels labelled ink, the share that Hecate also scores ≥ 0.35 rises from `27.0%` (single `ink_9um`) to `51.9%` (consensus). An earlier draft reported `80.55%`, but Hecate was then one of the voting teachers, so that number was partly circular.
- **Vectorized vs naive back-projection**: `0.39–0.41 s` -> `0.025–0.027 s`, about 15× (14.8× and 15.6× in two runs on an Apple M5 Pro; a small, noisy micro-benchmark). 3D OME-Zarr export at about 110 MVox/s (`77,384` ink voxels, `71,967` background voxels, `289,785` disputed voxels set to `255`).
- **Sheet-jump check**: `0 / 147,456` vertices flagged.

### 2. Synthetic Ground-Truth Precision & Companion Tools (`vesuvius-flywheel bench-progress`)
- **Dec 2026 Distiller**: Precision `0.711 -> 0.997`, **11.57×** vectorized speedup (`0.0891 s -> 0.0077 s`)
- **Jan/Feb 2027 Sheet-Jump Detector**: Flagged `564` jump vertices across injected intercolumnium break + `6`-voxel normal jump
- **Mar/Apr 2027 Multi-Sheet Optimizer**: Resolved `144 -> 0` sheet crossings in `0.0785 s` (`764.7 steps/s` on CPU)

## Before & After Figures

### Consensus Noise Suppression on `PHerc0139` `w040` (`9.362 µm`)
Panels: the CT layer, one `ink_9um` map, Hecate (reference only, not in the labels), and the consensus overlay (green = ink, blue = background, amber = `ignore_index=255`):
![Before/After 2D Consensus](figures/fig1_before_after_consensus.png)

### 3D Cross-Section Back-Projection (`XZ` Slice `y=4282`)
Labels are written only within ±1 voxel of the surface along its normals, so they stay on one papyrus layer and cannot reach neighbouring turns. Right panel: `stos` 3D probabilities on the same slice (near zero here):
![3D Cross Section Backprojection](figures/fig2_3d_cross_section.png)

### Downstream Verification: Recto-Constrained Hybrid 3D Network (`DINOVOL v2`)
Trained with `train-ink3d` on streamed `9.6 µm` level-2 S3 crops + `stos_ink_labels.parquet` + `pherc1667_two_faced.parquet` (10 epochs on Apple M5 Pro MPS, Leave-One-Scroll-Out validation on held-out `PHerc0814` reaching `best_val_dice = 0.3170` on only 2 validation crops of 64³, too few to compare models; the PHerc1447 human-label benchmark is the main metric), and inferred with 8× dihedral TTA on `PHerc0139/20260102150214`:
![LOSO Validation PHerc0814](figures/fig_loso_validation.png)
![Recto-Gated 3D Ink Overlay PHerc0139](figures/fig_infer_preview.png)
