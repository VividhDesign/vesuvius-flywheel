"""Positive control for the stos adapter: same PHerc1667 labelled points, three resolutions.

usage: python -I scripts/stos_positive_control.py LABELS_PARQUET OUT_JSON [n_cells]
Level 0 = 2.399 um (stos's training resolution), level 1 = 4.8 um, level 2 = 9.6 um.
The points are stos's own seed scribbles (in-sample), so level 0 is an upper bound; the
question is whether the adapter works there and what happens to the same points at 9.6 um.
"""
import json
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from vesuvius_flywheel.compliance import ComplianceFirewall
from vesuvius_flywheel.evaluation.surface_bridge import stos_predictor
from vesuvius_flywheel.io import OmeZarrVolume, OpenDataCatalog

labels_p, out_p = sys.argv[1:3]
n_cells = int(sys.argv[3]) if len(sys.argv) > 3 else 6
CELL = 192  # level-0 voxels
SIDE = {0: 192, 1: 128, 2: 96}  # crop side at each level, centred on the cell

t = pq.read_table(labels_p).to_pydict()
pts, ys = [], []
for s, lab, g, p in zip(t["scroll"], t["label"], t["grown"], t["points_zyx"]):
    if s == "PHerc1667" and not g and lab in ("ink", "no_ink"):
        a = np.asarray(p, dtype=np.float64)
        pts.append(a)
        ys.append(np.full(len(a), lab == "ink"))
P = np.concatenate(pts)
Y = np.concatenate(ys)
cell = np.floor(P / CELL).astype(int)
keys, inv = np.unique(cell, axis=0, return_inverse=True)
inv = inv.ravel()
n_ink = np.bincount(inv, weights=Y, minlength=len(keys))
n_no = np.bincount(inv, weights=~Y, minlength=len(keys))
order = np.argsort(-np.minimum(n_ink, n_no))[:n_cells]
print(f"{len(P)} seed points ({Y.mean():.2f} ink); using {len(order)} cells:", flush=True)

vr = OpenDataCatalog().get_volume("PHerc1667", "20251217075048")
fw = ComplianceFirewall()
vols = {lv: OmeZarrVolume(vr.s3_uri, level=lv, scroll="PHerc1667", volume_id="20251217075048", firewall=fw) for lv in SIDE}
dev = "mps" if torch.backends.mps.is_available() else "cpu"
pred = stos_predictor(device=dev, step=64)


def auc(score, y):
    from scipy.stats import rankdata

    r = rankdata(score)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


rows = {lv: ([], []) for lv in SIDE}
per_cell = []
for k in order:
    sel = inv == k
    centre = (keys[k] + 0.5) * CELL
    rec = {"cell_zyx": [int(v) for v in keys[k] * CELL], "ink_pts": int(n_ink[k]), "no_ink_pts": int(n_no[k])}
    for lv, side in SIDE.items():
        f = 2**lv
        c = (centre - (f - 1) / 2) / f
        lo = np.round(c - side / 2).astype(int)
        bbox = [*lo, *(lo + side)]
        t0 = time.perf_counter()
        crop = vols[lv].read_bbox(bbox, purpose="teacher_inference")
        t1 = time.perf_counter()
        prob = pred(crop)
        q = np.round((P[sel] - (f - 1) / 2) / f).astype(int) - lo
        ok = np.all((q >= 0) & (q < side), axis=1)
        s = prob[q[ok, 0], q[ok, 1], q[ok, 2]]
        y = Y[sel][ok]
        rows[lv][0].append(s)
        rows[lv][1].append(y)
        a = auc(s, y) if 0 < y.sum() < len(y) else None
        rec[f"L{lv}_auc"] = a
        rec[f"L{lv}_ink_mean"] = float(s[y].mean()) if y.any() else None
        rec[f"L{lv}_noink_mean"] = float(s[~y].mean()) if (~y).any() else None
        print(f"cell {rec['cell_zyx']} L{lv}: read {t1 - t0:.1f}s model {time.perf_counter() - t1:.1f}s "
              f"AUC {a if a is None else round(a, 3)} ink {rec[f'L{lv}_ink_mean']:.3f} no_ink {rec[f'L{lv}_noink_mean']:.3f}", flush=True)
    per_cell.append(rec)

summary = {"um": {0: 2.399, 1: 4.798, 2: 9.596}, "cells": per_cell, "pooled": {}}
for lv, (ss, yy) in rows.items():
    s, y = np.concatenate(ss), np.concatenate(yy)
    summary["pooled"][f"L{lv}"] = {"points": int(len(y)), "ink_share": float(y.mean()), "auc": auc(s, y)}
print(json.dumps(summary["pooled"], indent=1))
with open(out_p, "w") as fh:
    json.dump(summary, fh, indent=1)
