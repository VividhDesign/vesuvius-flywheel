"""Does stos work on 8.64 um PHerc1447 once the CT is resampled to its ~2.4 um training pitch?

usage: python -I scripts/stos_resample_test.py SURFACE_DIR LABELS MASK V8IN OUT_DIR [factor ...]
Runs stos on 128-px tiles inside the 4 inkiest 256-px tiles of the w058 stos run, once per
upsampling factor (1 = as-is), and scores each on the same pixels next to v8in.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vesuvius_flywheel.compliance import ComplianceFirewall
from vesuvius_flywheel.io import OpenDataCatalog
from vesuvius_flywheel.evaluation.surface_bridge import bridge_surface, parse_volume_ref, stos_predictor
from vesuvius_flywheel.io import OmeZarrVolume
from vesuvius_flywheel.io.tifxyz import read_tifxyz

Image.MAX_IMAGE_PIXELS = None
surface_dir, labels_p, mask_p, v8_p, out_dir = sys.argv[1:6]
factors = [float(f) for f in sys.argv[6:]] or [1.0, 3.0]
out = Path(out_dir)
out.mkdir(parents=True, exist_ok=True)

lab = np.asarray(Image.open(labels_p))
lab = (lab[..., 0] if lab.ndim == 3 else lab) > 0


def gray(a):
    a = np.asarray(a)
    return a[..., 0] if a.ndim == 3 else a


mask = gray(Image.open(mask_p)) > 0
v8 = gray(Image.open(v8_p)).astype(float)
big = [(3328, 2048), (3328, 1792), (3072, 4096), (3072, 2816)]  # inkiest 256 tiles of w058_stos_t32
tiles = [(y + dy, x + dx) for y, x in big for dy in (0, 128) for dx in (0, 128)]

surf = read_tifxyz(Path(surface_dir))
scroll, volume_id = parse_volume_ref(str(surf.extra_meta["volume"]))
vr = OpenDataCatalog().get_volume(scroll, volume_id)
fw = ComplianceFirewall()
vol = OmeZarrVolume(vr.s3_uri, level=0, scroll=scroll, volume_id=volume_id, firewall=fw)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
base = stos_predictor(device=dev, step=64)

# cache crops so each factor sees identical CT
cache: dict[tuple, np.ndarray] = {}


class CachedVolume:
    shape = vol.shape

    def read_bbox(self, bbox_zyx, *, purpose, fill_value=0):
        key = tuple(int(v) for v in bbox_zyx)
        if key not in cache:
            cache[key] = vol.read_bbox(bbox_zyx, purpose=purpose)
        return cache[key]


def resampled(factor):
    if factor == 1.0:
        return base

    def run(crop):
        t = torch.from_numpy(np.ascontiguousarray(crop)).float()[None, None]
        up = F.interpolate(t, scale_factor=factor, mode="trilinear", align_corners=False)[0, 0]
        up_u8 = up.round().clamp(0, 255).to(torch.uint8).numpy()
        p = torch.from_numpy(base(up_u8))[None, None]
        return F.interpolate(p, size=crop.shape, mode="area")[0, 0].numpy()

    return run


def auc(score, y):
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i : j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


results = {}
cov_all = None
for f in factors:
    t0 = time.perf_counter()
    res = bridge_surface(surf, CachedVolume(), resampled(f), tiles=tiles, tile=128, firewall=fw, scroll=scroll,
                         volume_id=volume_id, source_uri=vr.s3_uri, log=lambda m: print(m, flush=True))
    cov = res["coverage"] & mask
    cov_all = cov if cov_all is None else cov_all & cov
    for name, m in res["maps"].items():
        Image.fromarray(m).save(out / f"f{f:g}_{name}.png")
    results[f] = res["maps"]
    print(f"factor {f:g}: {time.perf_counter() - t0:.0f} s", flush=True)

y = lab[cov_all]
rows = {"v8in": auc(v8[cov_all], y)}
for f, maps in results.items():
    for name, m in maps.items():
        rows[f"stos_x{f:g}_{name}"] = auc(m[cov_all].astype(float), y)
summary = {"pixels": int(cov_all.sum()), "ink_share": float(y.mean()), "auc": rows}
print(json.dumps(summary, indent=1))
(out / "summary.json").write_text(json.dumps(summary, indent=1))
