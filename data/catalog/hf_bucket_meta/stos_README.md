---
license: mit
---

# stos 3D ink label dataset

Six-scroll 3D ink scribble and grown-region label dataset for the `vesuvius.ink_detection.stos` pipeline.

The matching pretrained checkpoint is at `https://huggingface.co/scrollprize/stos`.

## Files

| File | Size | Description |
|---|---:|---|
| `stos_ink_labels.parquet` | 294 MiB | 19,094 rows (5,613 unique seed scribbles plus dense grown ribbons and `PHerc1667` verso wall regions) |
| `manifest.json` | 1.7 KiB | Six-scroll training manifest pointing to public Vesuvius Challenge S3 Zarr volumes |
| `SHA256SUMS` | 0.3 KiB | SHA-256 checksums for all files in this folder |

## Scrolls and volumes

All coordinates use level-0 `zyx` voxels in the public masked Zarr volumes below.

| Scroll | Pitch | Scribbles (`ink` / neg) | Grown + verso voxels | Training weight | Public Zarr volume |
|---|---:|---:|---:|---:|---|
| `PHerc1667` | 2.399 µm | 1,349 / 2,680 | 145.51M | 0.44 | `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr` |
| `PHerc0139` | 2.399 µm | 111 / 684 | 29.57M | 0.40 | `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr` |
| `PHercParis4` | 2.400 µm | 162 / 568 | 10.21M | 0.08 | `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr` |
| `PHerc0814` | 2.399 µm | 11 / 24 | 1.29M | 0.04 | `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr` |
| `PHerc0009B` | 2.401 µm | 5 / 9 | 0.53M | 0.02 | `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/volumes/20250820154339-2.401um-0.3m-77keV-masked.zarr` |
| `PHerc0500P2` | 2.215 µm | 3 / 7 | 0.45M | 0.02 | `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/volumes/20250526151718-2.215um-0.4m-111keV-masked.zarr` |

## Label schema

`stos_ink_labels.parquet` stores one row per scribble or grown region.

| Column | Type | Description |
|---|---|---|
| `scroll` | `string` | Scroll name matching `manifest.json` |
| `scribble_id` | `string` | Unique identifier per scribble or region (`scribble:*` for seed scribbles, `grown-scribble:*` for grown ribbons, `verso:*` for `PHerc1667` verso walls) |
| `label` | `string` | `ink` (positive) or `no_ink`, `verso`, `verso_fibre`, `air` (negative) |
| `grown` | `bool` | `false` for seed scribbles (9,263 rows), `true` for grown ribbons and verso wall regions (9,831 rows) |
| `parent_id` | `string` (nullable) | Parent `scribble_id` for grown ribbon rows, `null` for seed scribbles and verso wall rows |
| `points_zyx` | `list<list<float32>[3]>` | 3D `[z, y, x]` coordinates in level-0 voxels |

To keep only non-grown scribbles, filter `grown == false`:

```python
import pyarrow.compute as pc
import pyarrow.parquet as pq

table = pq.read_table("stos_ink_labels.parquet")
scribbles = table.filter(pc.equal(table["grown"], False))
```
