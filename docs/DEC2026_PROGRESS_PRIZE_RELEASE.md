# Dec 2026 Progress Prize: open 3D ink training for 8–9 µm scans, kept out of the 3D Ink reserved regions, and scored on human labels

## Problem Solved
The 3D Ink Detection Prize is judged on 8–9 µm scans. The public 3D ink model, `scrollprize/stos`, was trained only on 2.4 µm scans (zoom augmentation 0.7–1.4×, so about 1.7–3.4 µm per voxel). Run as published on the 8.64 µm PHerc1447 scan, it scores at chance against the human ink labels. On its own training scroll it still works at 4.8 µm but breaks down at 9.6 µm (results below). Three things are missing for anyone who wants to train a 3D ink model for that prize:

1. **Training data at the test resolution** that never touches the reserved top third of the 13 listed volumes.
2. **A model and training loop** that work on 8–9 µm crops of at most 2.5 mm.
3. **A measure on human labels.** The only human-labelled 8–9 µm ink surfaces are 2D maps (PHerc1447 w058/w060), and 3D models cannot be scored against them directly.

## Open-Source Deliverable
`vesuvius-flywheel` (MIT) provides all three. It reads OME-Zarr volumes from the open-data bucket and tifxyz surfaces, and every read for training, labelling or teacher inference passes through `ComplianceFirewall`:

1. **Training-set builder (`distill-real`, `ConsensusLabelDistiller`)**: cleared teachers (`scrollprize/ink_9um` seeds 42/43 over several z windows, plus 3D `scrollprize/stos`) vote per pixel. Ink is kept only where they agree, background only where they agree, and everything else is set to `IGNORE_INDEX=255`. The labels are back-projected ±1 voxel along the surface normals into OME-Zarr (`ink_labels.zarr`, `supervision_mask.zarr`, `surface_occupancy.zarr`, plus a napari/VC3D overlay), with a sheet-jump check (`detect_sheet_jumps`). `scrollprize/hecate` is **not** a teacher: its model card does not name its training scrolls. With `--with-hecate` it is only a reference panel.
2. **3D model (`train-ink3d`, `infer-ink3d`)**: Recto-Constrained Hybrid 3D Net. It pairs the exempt `scrollprize/dinovol_v2_ps8_with_paris4_352500` backbone (frozen or LoRA) with a native-resolution ConvNeXt-3D stream and separate surface, recto/verso and ink heads. It trains on level-2 (9.6 µm) crops of the 2.4 µm scans plus the MIT `stos` and PHerc1667 two-faced label sets, with leave-one-scroll-out validation and per-crop normalisation only.
3. **Reserved-region firewall**: every read/write `bbox_zyx`, mesh vertex and Parquet polyline is checked against `z < floor(2 * z_max / 3) - 256` (the reserved top third plus a 256-voxel margin) for all 13 volumes in `data/catalog/grand_prize_2027_registry.json`. Teacher checkpoints must be marked `cleared` (the gate fails closed), and an audit JSON lists every training region with coordinates (`training_provenance.json`, `distillation_provenance.json`). That JSON is the list of training volumes and regions the 3D Ink Prize asks for.
4. **3D -> surface bridge (`bridge-ink3d`)**: runs a 3D model on the CT crops behind a tifxyz surface and samples its output along the surface normals at every render pixel. It uses 24 offsets, -11.5 to +11.5 voxels, matching the released surface layers (checked on w058: correlation 1.000 with layer 12). The output is 2D maps on the label grid (`max`, `mean`, `max_mid`) and a coverage mask. Each crop is firewall-checked as `teacher_inference` before it is read.
5. **Human-label scoring (`score-ink`)**: AUC, AP, background marked as ink at 80% ink recall, tile-bootstrap 95% CIs and paired differences. It is scored on the PHerc1447 human labels (w058 and w060, about z 11000–14500 of 24297, below the 15942 training limit). With `--coverage` it scores only the pixels a 3D run covered, with the 2D baselines on the same pixels.

Items 4–5 are how the model is measured. They are not the product.

## Results on PHerc1447 human labels (8.64 µm, volume `20250521151220`)

32 tiles of 256 px per surface, drawn from the label mask with seed 0. Every map is scored on the same pixels (where the 3D runs have coverage). The 95% CIs are tile bootstraps (1000 draws). A random map has AUC 0.5 and AP equal to the ink share.

| Map | Input | w058 AUC | w058 AP | w060 AUC | w060 AP |
|---|---|---|---|---|---|
| random | none | 0.50 | 0.22 | 0.50 | 0.33 |
| `v8in` (published; never saw PHerc1447) | 2D: 24 layers rendered from the mesh | 0.864 [0.819–0.900] | 0.684 [0.570–0.774] | 0.803 [0.760–0.843] | 0.722 [0.649–0.790] |
| `loo` (published; fine-tuned on the other two windings) | 2D: same | 0.839 [0.789–0.886] | 0.640 [0.519–0.730] | 0.793 [0.754–0.830] | 0.704 [0.631–0.769] |
| `stos` as published, max over ±11.5 voxels | 3D CT crops | 0.506 [0.447–0.560] | 0.212 [0.143–0.294] | 0.540 [0.493–0.586] | 0.344 [0.283–0.401] |
| `best.pt` (first run), max over ±11.5 voxels | 3D CT crops | pending | pending | pending | pending |

The `mean` and `max_mid` reductions give the same picture for `stos`: AUC 0.50 / 0.49 on w058 and 0.54 / 0.54 on w060.

**Is it the voxel size alone?** On 16 tiles of 128 px in the inkiest part of w058 (262k pixels, 55% ink), we upsampled the 8.64 µm CT ×3 with trilinear interpolation (to about 2.9 µm per voxel, inside the range `stos` was trained on), ran `stos`, and downsampled the output back. AUC went from 0.47–0.49 to 0.50–0.51; `v8in` gets 0.82 on the same pixels. So upsampling does not rescue it. At 8.64 µm the scan holds less fine detail than a 2.4 µm scan, and upsampling cannot put it back. A 3D ink model for this prize has to be trained on 8–9 µm data.

**Positive control: is our `stos` adapter right?** PHerc1667 is a 2.4 µm scan that `stos` was trained on. We took `stos`'s own seed labels there (2,735 points, 47% ink) in the 6 cells of 192³ voxels that hold the most of both classes. Then we scored the same points at three pyramid levels of the same scan, with the same physical field of view:

| Voxel size | Pooled AUC | AUC per crop (6 crops) |
|---|---|---|
| 2.4 µm (level 0; `stos`'s training resolution) | 0.999 | 1.00 in every crop |
| 4.8 µm (level 1) | 0.991 | 1.00 in every crop |
| 9.6 µm (level 2) | 0.622 | 0.05, 0.10, 0.45, 0.64, 0.94, 1.00 |

These points are in-sample for `stos`, so 0.999 is an upper bound, not a test score. What the table shows:
- Our crop reading, scaling and point mapping are correct.
- `stos` copes with voxels 2× coarser than it was trained on.
- At about 9.6 µm it becomes unreliable even on its own training scroll, and two crops come out inverted.

This matches its chance score on PHerc1447 at 8.64 µm.

Reproduce (labels and surfaces come from the HF dataset `YoussefMoNader/ink-8um-pherc1447-surfaces`, CC BY-NC 4.0: fetch them at run time, never commit them):
```bash
vesuvius-flywheel bridge-ink3d --surface w058/ --mask w058_mask.png --model stos --tiles 32 --seed 0 --out runs/bridge_1447/w058_stos_t32
vesuvius-flywheel bridge-ink3d --surface w058/ --mask w058_mask.png --model runs/ink3d_train_real/best.pt --tiles 32 --seed 0 --out runs/bridge_1447/w058_best_t32
vesuvius-flywheel score-ink w058_inklabels.png w058_mask.png v8in=w058_v8in.png loo=w058_loo_w058.png \
    stos_max=runs/bridge_1447/w058_stos_t32/max.png best_max=runs/bridge_1447/w058_best_t32/max.png \
    --coverage w058_coverage_common.png --tile 256 --json-out runs/bridge_1447/score_w058.json
# resampling test (×1 and ×3) and the PHerc1667 positive control
python -I scripts/stos_resample_test.py w058/ w058_inklabels.png w058_mask.png w058_v8in.png runs/stos_resample 1 3
python -I scripts/stos_positive_control.py data/datasets/stos_ink_labels.parquet runs/stos_control.json 6
```
`w058_coverage_common.png` is the logical AND of the runs' `coverage.png`, so every map is scored on the same pixels. Tiles are drawn from the label mask only (seed 0, 32 tiles of 256 px), never from the labels or predictions.

## Reproducible Benchmarks (Measured on Live S3 Data & Official Checkpoints)

### 1. Live S3 Segment Distillation (`PHerc0139`, segment `20250831000000` / `w040`, volume `20250728140407` at `9.362 µm`)
Command (cleared teachers only; `--with-hecate` adds Hecate as a reference panel):
```bash
vesuvius-flywheel distill-real --scroll PHerc0139 --segment-id 20250831000000 --crop-h 384 --crop-w 384 --with-hecate --out runs/dec2026_progress_real
```
Observed results (`runs/dec2026_progress_real/distill_real_summary.json`, measured Dec 7, 2026; two runs gave identical labels):
- **How the labels are made**: five `ink_9um` maps (`ink9um_s42_z0/z5/z11` + `ink9um_s43_z2/z9`) vote per pixel. A pixel is ink if at least 4 of the 5 give it ≥ 0.65, background if at least 4 give it ≤ 0.20, and ignored (`255`) otherwise. `stos_3d` can add ink only where it is ≥ 0.8 sure on the sheet. On this 9.362 µm crop its output stays near zero (right panel of the 3D figure), which fits the resolution mismatch above, so these labels come from `ink_9um`. `scrollprize/hecate` is reference-only.
- **Fewer pixels labelled ink**: single-teacher positive fraction `0.3895` -> consensus positive fraction `0.1764` (2.21× fewer); 66% of pixels are left as ignore. This shows the labels are more conservative, not that they are more accurate: this crop has no human labels.
- **Independent check against `hecate`** (not part of the vote): of the pixels labelled ink, the share that Hecate also scores ≥ 0.35 rises from `27.0%` (single `ink_9um`) to `51.9%` (consensus).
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

### Recto-Constrained Hybrid 3D Network (`DINOVOL v2`), first run
Trained with `train-ink3d` on streamed `9.6 µm` level-2 S3 crops of PHerc1667, PHerc0139, PHercParis4 and PHerc0814 (none of them a 3D Ink Prize volume) + `stos_ink_labels.parquet` + `pherc1667_two_faced.parquet` (both MIT). 11 training crops, 10 epochs on Apple M5 Pro MPS. Leave-one-scroll-out validation on held-out `PHerc0814` reached `best_val_dice = 0.3170` on only 2 validation crops of 64³, too few to compare models; the PHerc1447 human-label results above are the main metric. Inferred with 8× dihedral TTA on `PHerc0139/20260102150214`:
![LOSO Validation PHerc0814](figures/fig_loso_validation.png)
![Recto-Gated 3D Ink Overlay PHerc0139](figures/fig_infer_preview.png)

## Limits
- **The model is a first run, not v1.** `best.pt` was trained on 11 crops for 10 epochs. Its PHerc1447 numbers above are a starting point. The v1 model (more data, the 8–9 µm label set from the builder) is the goal for this month.
- **Sample size.** Each surface is scored on 32 tiles of 256 px. On w058 that is 1.87 M labelled pixels, 48% of its 3.86 M. The 95% CIs are tile bootstraps, and they are wide.
- **The 2D baselines are a reference, not a competitor.** `v8in` and `loo` read 24 layers rendered from the surface mesh. The 3D Ink Prize does not allow meshes at inference, so they show how much ink signal the CT holds, not what a 3D model must beat.
- **Labels.** The PHerc1447 labels are CC BY-NC 4.0. They are used only to score, never to train, and this repo does not redistribute them.
- **Provenance.** `best.pt`'s `training_provenance.json` was written before the 256-voxel margin was added. It is regenerated for every new model.
- **Consensus labels on PHerc0139 have no human ground truth.** Fewer ink pixels and more Hecate agreement show the labels are more conservative, not that they are right.
- **Speed (Apple M5 Pro, reading S3 over the internet).** About 30 s per 256-px tile for `stos`, mostly S3 reads; 140–330 s per tile for `best.pt`.
