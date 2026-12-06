"""Zero-dependency Pillow/NumPy scientific visualization helpers for Progress Prize & audits."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw


def _to_u8_gray(arr: np.ndarray, *, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if lo is None:
        lo = float(np.percentile(a, 1.0)) if a.size else 0.0
    if hi is None:
        hi = float(np.percentile(a, 99.5)) if a.size else 1.0
    span = max(hi - lo, 1e-6)
    u = np.clip((a - lo) / span, 0.0, 1.0)
    return np.clip(np.rint(u * 255.0), 0, 255).astype(np.uint8)


def _apply_heat_colormap(prob: np.ndarray) -> np.ndarray:
    """Map `[0, 1]` scalar array to RGB uint8 (dark indigo -> amber -> bright gold/cyan)."""
    p = np.clip(np.asarray(prob, dtype=np.float32), 0.0, 1.0)
    r = np.clip(2.0 * p, 0.0, 1.0)
    g = np.clip(2.0 * p - 0.55, 0.0, 1.0)
    b = np.clip(1.0 - 2.0 * np.abs(p - 0.35), 0.05, 0.9) * (1.0 - 0.5 * p)
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def save_panel_figure(
    panels: Sequence[tuple[str, np.ndarray]],
    out_path: str | Path,
    *,
    panel_width: int = 360,
    footer_note: str | None = None,
) -> Path:
    """Compose labeled side-by-side RGB/grayscale panels cleanly into one PNG."""
    rendered: list[Image.Image] = []
    max_h = 0
    header_h = 34
    pad = 12
    for title, arr in panels:
        a = np.asarray(arr)
        if a.ndim == 2:
            if a.dtype == np.uint8 and a.max() <= 255 and a.min() >= 0:
                u8 = a
            else:
                u8 = _to_u8_gray(a, lo=0.0, hi=1.0) if (a.min() >= 0.0 and a.max() <= 1.05) else _to_u8_gray(a)
            img = Image.fromarray(np.stack([u8, u8, u8], axis=-1), mode="RGB")
        elif a.ndim == 3 and a.shape[-1] == 3:
            img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8) if a.dtype == np.uint8 else _to_u8_gray(a, lo=0.0, hi=1.0), mode="RGB")
        else:
            raise ValueError(f"Unsupported panel image shape {a.shape}")
        scale = panel_width / max(1, img.width)
        target_h = max(32, int(round(img.height * scale)))
        img = img.resize((panel_width, target_h), Image.Resampling.BILINEAR)
        max_h = max(max_h, target_h)
        rendered.append((title, img))  # type: ignore[arg-type]

    footer_h = 28 if footer_note else 0
    total_w = len(rendered) * panel_width + (len(rendered) + 1) * pad
    total_h = header_h + max_h + pad + footer_h
    canvas = Image.new("RGB", (total_w, total_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    x = pad
    for title, img in rendered:  # type: ignore[misc]
        draw.text((x + 4, 9), str(title), fill=(235, 240, 248))
        canvas.paste(img, (x, header_h))
        x += panel_width + pad

    if footer_note:
        draw.text((pad, header_h + max_h + 6), footer_note, fill=(175, 185, 205))

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(p)
    return p


def overlay_mask_on_ct(
    ct_2d: np.ndarray,
    *,
    mask_pos: np.ndarray | None = None,
    mask_disputed: np.ndarray | None = None,
    mask_bg: np.ndarray | None = None,
) -> np.ndarray:
    """Create crisp Napari-style RGBA-blended semantic overlay on raw CT grayscale."""
    g = _to_u8_gray(ct_2d).astype(np.float32)
    rgb = np.stack([g, g, g], axis=-1)
    if mask_bg is not None:
        m = np.asarray(mask_bg, dtype=bool)
        rgb[m] = 0.78 * rgb[m] + 0.22 * np.array([60.0, 160.0, 240.0], dtype=np.float32)
    if mask_disputed is not None:
        m = np.asarray(mask_disputed, dtype=bool)
        rgb[m] = 0.45 * rgb[m] + 0.55 * np.array([255.0, 175.0, 40.0], dtype=np.float32)
    if mask_pos is not None:
        m = np.asarray(mask_pos, dtype=bool)
        rgb[m] = 0.25 * rgb[m] + 0.75 * np.array([60.0, 255.0, 140.0], dtype=np.float32)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def heat_panel(prob_2d: np.ndarray) -> np.ndarray:
    return _apply_heat_colormap(prob_2d)
