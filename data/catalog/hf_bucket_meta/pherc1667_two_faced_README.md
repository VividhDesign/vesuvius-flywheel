---
license: mit
---

# PHerc1667 two-faced dataset

`pherc1667_two_faced.parquet` stores `PHerc1667` papyrus boundaries, recto and verso face polylines, and reviewed 3D scribbles in one Parquet file (296,339 rows, one row per polyline).

## Coordinate system

All coordinates use level-0 `zyx` voxel coordinates of the `PHerc1667` masked volume (`2.399 µm` voxel pitch):

	https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr

Each boundary separates two adjacent winding turns `[W_k, W_{k+1}]`. The recto face belongs to the lower turn `W_k`, and the verso face belongs to the higher turn `W_{k+1}`.

## Schema

| Column | Type | Description |
|---|---|---|
| `group` | `string` | One of `boundary` (2,227 rows), `recto` (144,907 rows), `verso` (147,433 rows), or `scribble` (1,772 rows) |
| `label` | `string` | `boundary`, `recto`, `verso`, or scribble class (`verso_fibre`, `recto`, `verso`, `air`, `recto_fibre`) |
| `winding` | `int16` (nullable) | Winding turn `W_k` for `recto` (`-7..9`), `verso` (`-6..10`), and non-air `scribble` rows; `null` for `boundary` and `air` |
| `winding_pair` | `list<int16>` (nullable) | Adjacent turn pair `[W_k, W_{k+1}]` for `boundary` rows; `null` elsewhere |
| `points_zyx` | `list<list<float32>[3]>` | Ordered 3D polyline points `[z, y, x]` in level-0 voxels |
| `touching` | `list<bool>` (nullable) | Per-point touching-seam flag for `recto` and `verso` (`true` where two sheets touch with no air gap); `null` elsewhere |
| `normals_zyx` | `list<list<float32>[3]>` | Per-point surface normals `[nz, ny, nx]` for reviewed `scribble` rows (`NaN` where unreviewed); `null` elsewhere |

## Load example

```python
import pyarrow.compute as pc
import pyarrow.parquet as pq

table = pq.read_table("pherc1667_two_faced.parquet")
recto_w5 = table.filter(
	pc.and_(pc.equal(table["group"], "recto"), pc.equal(table["winding"], 5))
)
pts_col = recto_w5["points_zyx"].combine_chunks()
flat_points_zyx_N3 = pts_col.values.values.to_numpy().reshape(-1, 3)
offsets_M1 = pts_col.offsets.to_numpy()
```
