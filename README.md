# Vesuvius Challenge 5-Track Compounding Flywheel

## Status (Dec 7, 2026)
Scored on the PHerc1447 human ink labels (8.64 µm; same pixels for every map; tile-bootstrap 95% CIs). Details: [Dec 2026 release](docs/DEC2026_PROGRESS_PRIZE_RELEASE.md).

| Map | w058 AUC | w060 AUC |
|---|---|---|
| random | 0.50 | 0.50 |
| `v8in` (published 2D; reads 24 mesh-rendered layers; reference only) | 0.864 [0.819–0.900] | 0.803 [0.760–0.843] |
| `stos` as published (3D, trained at 2.4 µm) | 0.506 [0.447–0.560] | 0.540 [0.493–0.586] |
| `best.pt` (this repo, first 3D run) | pending | pending |

- The public 3D model `stos` scores at chance here. It was trained on 2.4 µm scans only, and the 3D Ink Prize is judged on 8–9 µm scans. An open 3D ink model that works at 8–9 µm is the gap this repo is built to fill.
- `best.pt` is a first run on 11 training crops. The v1 model is in progress.

An end-to-end, compliance-firewalled, cloud-native engineering suite spanning all five Vesuvius Challenge prize tracks:

1. **3D Ink Detection Prize (`vesuvius_flywheel.ink3d`)**: Dual-stream **Recto-Constrained Hybrid 3D Network** combining the exempted 215.9M `scrollprize/dinovol_v2_ps8_with_paris4_352500` 3D EVA/RoPE backbone (frozen or last-4-block LoRA) with a native-resolution FiLM-conditioned ConvNeXt-3D local stream, cross-scale gating, and three coupled geometric heads (**Head A**: surface occupancy, **Head B**: recto/verso & 3D surface normals, **Head C**: tight-receptive-field recto-gated 3D ink), trained with Masked BCE + Focal Tversky + differentiable 3D `clDice` and inferred via 50% stride 3D Hann-window blending + 8× TTA.
2. **Monthly Progress Prizes (`vesuvius_flywheel.progress`)**:
   - **Dec 2026 (`distill-real`)**: `ConsensusLabelDistiller` — vectorized PyTorch consensus of multi-seed, multi-depth 2.5D `ink_9um` + 3D `stos` + Napari/Parquet label distiller into Z-split-safe 3D OME-Zarr + Napari/VC3D overlays (see [Dec 2026 Release Report](docs/DEC2026_PROGRESS_PRIZE_RELEASE.md)). `Hecate` can be shown as a reference panel (`--with-hecate`) but never joins the labels: its model card does not name the scrolls it was trained on.
   - **Human-label benchmark (`score-ink`)**: scores any 2D ink map against the PHerc1447 human ink labels (AUC, AP, background marked as ink at 80% ink recall, tile-bootstrap 95% CIs, paired differences between maps).
   - **3D -> surface bridge (`bridge-ink3d`)**: runs a 3D ink model (`stos` or a `train-ink3d` checkpoint) on the CT crops behind a tifxyz surface, samples its output along the surface normals at every render pixel (24 offsets, -11.5 to +11.5 voxels, the same as the released surface layers), and writes 2D maps on the label grid. So 3D models get scored on the same human labels as 2D ones. Every crop is firewall-checked as `teacher_inference` before it is read.
   - **Jan/Feb 2027**: `detect_sheet_jumps` — 3D ink & recto-normal discontinuity sheet-jump detector for VC3D & `lasagna`.
   - **Mar/Apr 2027**: `optimize_multisheet_stack` — GPU-accelerated vectorized multi-sheet surface optimizer with non-intersection barriers and 3D ink coherence.
3. **First Letters (`vesuvius_flywheel.first_letters`)**: Live S3 overview slice streaming across all 17 eligible scrolls (`triage-first-letters-live`), 4 cm² periodic Greek-line 3D hotspot detection, 3-architecture + CT crackle consensus verification, and embargoed private submission builder (`private_discoveries/`).
4. **PHerc. Paris. 4 Title (`vesuvius_flywheel.paris4_title`)**: Target planner (`plan-paris4-title`) and live ESRF `1.129 µm` / `2.4 µm` probing (`probe-paris4-real`) using 215.9M DINOVOL v2 PCA / k-means / LedoitWolf Mahalanobis anomaly detection, multi-scale curvature/roughness micro-topography probing, sub-slice Wasserstein scans, and shallow `≤ 5×5×5` contrastive probes.
5. **2027 Grand Prize (`vesuvius_flywheel.grand_prize`)**: Quantitative 13-scroll `Ink SNR × Separation × (1 - Crushing)` selector (80%/20% split), `fit_spiral.py` manifest builder, sequential `column_*.tifxyz` + full-scroll banner exporter, Consensus Triage Maps, and 5-Fatal-Mistake submission auditor.

## Hard Compliance & Embargo Firewalls

- `vesuvius_flywheel.compliance.ComplianceFirewall` embeds live `z_max` bounds queried from `s3://vesuvius-challenge-open-data/` for all 13 Grand Prize volumes (`data/catalog/grand_prize_2027_registry.json`) and raises `ComplianceViolationError` if any training crop, pseudo-label, teacher pass, normalization statistic, Parquet polyline, or unregistered secondary scan touches the reserved top third (from `z = floor(2 * z_max / 3)`) or the 256-voxel safety margin below it. Training-type use is allowed only for `z < floor(2 * z_max / 3) - 256` (e.g. PHerc1447: reserved from 16198, training limit 15942). The margin covers the gap of up to ~85 slices between array shape and data extent, and pyramid or smoothing reach past a crop's own edges.
- The checkpoint gate fails closed: a teacher, initialisation or component checkpoint is allowed for training-type use only if it is marked `cleared` in `CHECKPOINT_STATUS` (`stos`, `ink_9um`, `gambiarra`) or is the exempt DINOVOL. `scrollprize/hecate` is `blocked` (its training scrolls are not documented); unknown checkpoints are blocked; `purpose="eval_inspection"` loads them for inspection only.
- `SpatialHoldoutGuard` and `EmbargoGuard` keep First Letters / Title / Grand Prize text outputs strictly segregated inside git-ignored `private_discoveries/`.

## Quick Start & CLI Commands

```bash
source .venv/bin/activate

# 1. Verify all 13 GP Z-cutoffs & pinned HuggingFace SHA256 manifest
vesuvius-flywheel verify-compliance --out runs/compliance_provenance.json

# 2. Dec 2026 Progress Prize: live S3 multi-teacher distillation + OME-Zarr + figures
vesuvius-flywheel distill-real --scroll PHerc0139 --segment-id 20250831000000 --out runs/dec2026_progress_real
vesuvius-flywheel bench-progress --out runs/progress_benchmarks.json

# 3. Genre 1 (3D Ink): Train Recto-Constrained Hybrid 3D Net & run 8x TTA inference
vesuvius-flywheel train-ink3d --val-scroll PHerc0814 --epochs 10 --out runs/ink3d_train_real
vesuvius-flywheel infer-ink3d --checkpoint runs/ink3d_train_real/best.pt --scroll PHerc0139 --volume-id 20260102150214 --level 2 --bbox 3520 3904 2368 3584 3968 2432 --purpose eval_inspection --out runs/ink3d_infer_real

# 4. Planning, Live 17-Scroll Triage & Private Paris 4 Probing
vesuvius-flywheel triage-first-letters-live --level 5 --out runs/first_letters_live
vesuvius-flywheel select-grand-prize --out runs/grand_prize_targets.json
vesuvius-flywheel probe-paris4-real --volume-id 20260411134726 --level 1 --out private_discoveries/paris4_title_real

# 5. Human-label benchmark: download PHerc1447 w058/w060 labels at run time (HF dataset
#    YoussefMoNader/ink-8um-pherc1447-surfaces, CC BY-NC 4.0; never commit them), then:
vesuvius-flywheel score-ink w058_inklabels.png w058_mask.png baseline=w058_v8in.png mine=my_w058_pred.png --json-out runs/score_w058.json
#    3D models: bridge them onto the surface first (w058 tifxyz from the same HF dataset), then score
#    only the covered pixels, with the 2D baseline on the same pixels:
vesuvius-flywheel bridge-ink3d --surface w058/ --mask w058_mask.png --model stos --tiles 32 --out runs/bridge_w058
vesuvius-flywheel score-ink w058_inklabels.png w058_mask.png baseline=w058_v8in.png stos=runs/bridge_w058/max.png --coverage runs/bridge_w058/coverage.png --tile 256

# 6. Full test suite (59 tests; the cached-teacher test skips if checkpoints/ is empty)
pytest -v tests/
```

## Cloud H100 / 4× A100 Full-Scale Run

Full-scroll 256³ training (`2.5 mm` at 9 µm) is configured in [configs/ink3d_train_h100.yaml](configs/ink3d_train_h100.yaml) with container packaging in [Dockerfile](Dockerfile) and [configs/cloud_spot_launch.sh](configs/cloud_spot_launch.sh).

---

By [Vividh Yadav](https://vividhdesign.github.io/).
