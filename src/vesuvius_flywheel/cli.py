"""Unified CLI entrypoint (`vesuvius-flywheel`) for all 5 Vesuvius Challenge prize tracks."""

from __future__ import annotations

import json
from pathlib import Path

import click

from vesuvius_flywheel.compliance import ComplianceFirewall
from vesuvius_flywheel.first_letters import triage_first_letters_scrolls
from vesuvius_flywheel.grand_prize import select_grand_prize_targets
from vesuvius_flywheel.io import OpenDataCatalog, load_weights_manifest
from vesuvius_flywheel.paris4_title import build_paris4_title_search_plan
from vesuvius_flywheel.progress import run_all_progress_benchmarks


@click.group()
def main() -> None:
    """Vesuvius Challenge 5-Track Compounding Engineering Flywheel CLI."""


@main.command("verify-compliance")
@click.option("--out", type=click.Path(path_type=Path), default=None, help="Optional JSON provenance report path.")
def verify_compliance_cmd(out: Path | None) -> None:
    """Verify the 13 Grand Prize Z-split firewall limits and pinned HF weight manifest."""
    fw = ComplianceFirewall()
    manifest = load_weights_manifest()
    summary = {
        "grand_prize_volumes_guarded": len(fw.rules),
        "cutoffs": {
            k: {
                "z_max": r.z_max,
                "reserved_z_cutoff": r.reserved_z_cutoff,
                "reserved_z_min_inclusive": r.reserved_z_min_inclusive,
                "train_z_limit_exclusive": r.max_allowed_z_exclusive,
            }
            for k, r in sorted(fw.rules.items())
        },
        "pinned_hf_repos": sorted(manifest.keys()),
    }
    if out is not None:
        fw.export_provenance_report(out)
    click.echo(json.dumps(summary, indent=2))


@main.command("triage-first-letters")
@click.option("--out", type=click.Path(path_type=Path), default=None)
def triage_first_letters_cmd(out: Path | None) -> None:
    """Rank all 17 First Letters eligible scrolls by resolution, clarity, and artifacts."""
    entries = triage_first_letters_scrolls(OpenDataCatalog(), out_json_path=out)
    for e in entries:
        click.echo(
            f"#{e.rank:2d} {e.scroll:12s} | res={e.pixel_size_um}um (best={e.best_available_um}um) "
            f"| clarity={e.layer_separation_clarity:.2f} | ring={e.ring_artifact_score:.2f} | score={e.triage_score:.3f}"
        )


@main.command("plan-paris4-title")
@click.option("--out", type=click.Path(path_type=Path), default=None)
def plan_paris4_title_cmd(out: Path | None) -> None:
    """Generate the PHerc. Paris. 4 2026 ESRF (1.129um/2.4um) Title search plan."""
    plan = build_paris4_title_search_plan(OpenDataCatalog(), out_json_path=out)
    click.echo(json.dumps(plan, indent=2))


@main.command("select-grand-prize")
@click.option("--out", type=click.Path(path_type=Path), default=None)
def select_grand_prize_cmd(out: Path | None) -> None:
    """Rank all 13 Grand Prize volumes with 80%/20% effort allocation."""
    ranked = select_grand_prize_targets(OpenDataCatalog(), out_json_path=out)
    for r in ranked:
        click.echo(
            f"#{r.rank:2d} {r.scroll:10s} | res={r.pixel_size_um}um | score={r.score:.3f} "
            f"| alloc={r.effort_allocation_pct:4.0f}% ({r.role})"
        )


@main.command("bench-progress")
@click.option("--out", type=click.Path(path_type=Path), default=None)
def bench_progress_cmd(out: Path | None) -> None:
    """Run reproducible benchmarks for all 3 Genre 2 Monthly Progress Prize tools."""
    res = run_all_progress_benchmarks(out_json_path=out)
    click.echo(json.dumps(res, indent=2))


@main.command("distill-real")
@click.option("--scroll", default="PHerc0139", show_default=True)
@click.option("--segment-id", default=None, help="Specific segment ID on S3 (defaults to first 9.362um pair).")
@click.option("--crop-h", type=int, default=512, show_default=True)
@click.option("--crop-w", type=int, default=512, show_default=True)
@click.option("--no-stos", is_flag=True, help="Skip raw 3D StosTeacher volume inference.")
@click.option(
    "--with-hecate",
    is_flag=True,
    help="Add Hecate as a reference panel and agreement number only. It never joins the labels "
    "(blocked for 3D Ink training use).",
)
@click.option("--out", type=click.Path(path_type=Path), default=Path("runs/dec2026_progress_real"), show_default=True)
@click.option("--device", default=None)
def distill_real_cmd(
    scroll: str,
    segment_id: str | None,
    crop_h: int,
    crop_w: int,
    no_stos: bool,
    with_hecate: bool,
    out: Path,
    device: str | None,
) -> None:
    """Distill live S3 segment surface volume + tifxyz mesh using cleared teachers (ink_9um seeds + stos)."""
    from vesuvius_flywheel.pipeline import run_real_distillation

    summary = run_real_distillation(
        out_dir=out,
        scroll=scroll,
        segment_id=segment_id,
        crop_hw=(crop_h, crop_w),
        include_stos=not no_stos,
        include_hecate=with_hecate,
        device=device,
    )
    click.echo(json.dumps(summary, indent=2))


@main.command("train-ink3d")
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=Path("configs/ink3d_train_h100.yaml"), show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("runs/ink3d_train_real"), show_default=True)
@click.option("--val-scroll", default="PHerc0814", show_default=True)
@click.option("--crop-size", type=int, nargs=3, default=(64, 64, 64), show_default=True)
@click.option("--crops-per-scroll", type=int, default=3, show_default=True)
@click.option("--epochs", type=int, default=None)
@click.option("--batch-size", type=int, default=None)
@click.option("--local-widths", type=int, nargs=4, default=None, help="Override U-Net stage widths (e.g. 16 32 64 96).")
@click.option("--device", default=None)
def train_ink3d_cmd(
    config_path: Path,
    out: Path,
    val_scroll: str,
    crop_size: tuple[int, int, int],
    crops_per_scroll: int,
    epochs: int | None,
    batch_size: int | None,
    local_widths: tuple[int, int, int, int] | None,
    device: str | None,
) -> None:
    """Train RectoConstrainedHybrid3DNet initialized with real DINOVOL v2 on live S3+Parquet crops."""
    from vesuvius_flywheel.pipeline import run_real_ink3d_training

    summary = run_real_ink3d_training(
        config_path=config_path,
        out_dir=out,
        val_scroll=val_scroll,
        crop_size_zyx=crop_size,
        crops_per_scroll=crops_per_scroll,
        epochs=epochs,
        batch_size=batch_size,
        local_widths=local_widths,
        device=device,
    )
    click.echo(json.dumps(summary, indent=2))


@main.command("infer-ink3d")
@click.option("--checkpoint", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--scroll", required=True)
@click.option("--volume-id", required=True)
@click.option("--level", type=int, default=2, show_default=True)
@click.option("--bbox", type=int, nargs=6, default=None, metavar="Z0 Y0 X0 Z1 Y1 X1")
@click.option("--z-range", type=int, nargs=2, default=None, metavar="Z0 Z1", help="Z bounds paired with center 64x64 XY if --bbox omitted.")
@click.option("--purpose", default="eval_inspection", show_default=True)
@click.option("--tile-size", type=int, nargs=3, default=(64, 64, 64), show_default=True)
@click.option("--no-tta", is_flag=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("runs/ink3d_infer_real"), show_default=True)
@click.option("--device", default=None)
def infer_ink3d_cmd(
    checkpoint: Path,
    scroll: str,
    volume_id: str,
    level: int,
    bbox: tuple[int, int, int, int, int, int] | None,
    z_range: tuple[int, int] | None,
    purpose: str,
    tile_size: tuple[int, int, int],
    no_tta: bool,
    out: Path,
    device: str | None,
) -> None:
    """Run firewall-checked 3D Hann-blended (+8x TTA) volumetric ink inference on S3 OME-Zarr."""
    from vesuvius_flywheel.pipeline import run_ink3d_inference

    if bbox is None:
        if z_range is None:
            raise click.UsageError("Specify either --bbox Z0 Y0 X0 Z1 Y1 X1 or --z-range Z0 Z1")
        cat = OpenDataCatalog()
        vr = cat.get_volume(scroll, volume_id)
        from vesuvius_flywheel.io import OmeZarrVolume

        oz = OmeZarrVolume(vr.s3_uri, level=level, scroll=scroll, volume_id=volume_id)  # type: ignore[arg-type]
        _, h, w = oz.shape
        cy, cx = h // 2, w // 2
        bbox = (int(z_range[0]), max(0, cy - 32), max(0, cx - 32), int(z_range[1]), min(h, cy + 32), min(w, cx + 32))

    report = run_ink3d_inference(
        checkpoint_path=checkpoint,
        scroll=scroll,
        volume_id=volume_id,
        bbox_zyx=bbox,
        out_dir=out,
        pyramid_level=level,
        purpose=purpose,
        tile_size=tile_size,
        enable_tta=not no_tta,
        device=device,
    )
    click.echo(json.dumps(report, indent=2))


@main.command("triage-first-letters-live")
@click.option("--level", type=int, default=5, show_default=True)
@click.option("--screen-checkpoint", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--out", type=click.Path(path_type=Path), default=Path("runs/first_letters_live"), show_default=True)
@click.option("--device", default=None)
def triage_first_letters_live_cmd(
    level: int,
    screen_checkpoint: Path | None,
    out: Path,
    device: str | None,
) -> None:
    """Stream real mid-Z overview CT slices across all 17 First Letters scrolls for live triage."""
    from vesuvius_flywheel.pipeline import run_live_first_letters_triage

    res = run_live_first_letters_triage(
        out_dir=out,
        level=level,
        screen_checkpoint=screen_checkpoint,
        device=device,
    )
    click.echo(json.dumps(res, indent=2))


@main.command("probe-paris4-real")
@click.option("--volume-id", default="20260411134726", show_default=True)
@click.option("--level", type=int, default=1, show_default=True)
@click.option("--crop-size", type=int, nargs=3, default=(64, 64, 64), show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=Path("private_discoveries/paris4_title_real"), show_default=True)
@click.option("--device", default=None)
def probe_paris4_real_cmd(
    volume_id: str,
    level: int,
    crop_size: tuple[int, int, int],
    out: Path,
    device: str | None,
) -> None:
    """Stream non-heldout PHercParis4 ESRF CT crop and run DINOVOL anomaly + micro-topography probes (private)."""
    from vesuvius_flywheel.pipeline import run_real_paris4_probe

    report = run_real_paris4_probe(
        out_dir=out,
        volume_id=volume_id,
        pyramid_level=level,
        crop_zyx=crop_size,
        device=device,
    )
    click.echo(json.dumps(report, indent=2))


@main.command("score-ink")
@click.argument("labels", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("mask", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("preds", nargs=-1, required=True, metavar="NAME=PATH...")
@click.option("--tile", type=int, default=512, show_default=True, help="Bootstrap tile size in pixels.")
@click.option("--boot", type=int, default=1000, show_default=True, help="Bootstrap draws.")
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--json-out", type=click.Path(dir_okay=False, path_type=Path), default=None)
@click.option(
    "--coverage",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Score only where this map is non-zero as well (e.g. coverage.png from bridge-ink3d).",
)
def score_ink_cmd(
    labels: Path, mask: Path, preds: tuple[str, ...], tile: int, boot: int, seed: int, json_out: Path | None, coverage: Path | None
) -> None:
    """Score 2D ink maps against human ink labels (AUC, AP, BG@80, tile-bootstrap CIs).

    Each prediction is NAME=PATH; the first one is the baseline for the paired differences.
    All maps are scored on the same pixels, so the paired differences stay fair.
    """
    from vesuvius_flywheel.evaluation import format_report, load_gray, score_maps

    maps: dict[str, Path] = {}
    for spec in preds:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise click.BadParameter(f"expected NAME=PATH, got {spec!r}", param_hint="PREDS")
        if name in maps:
            raise click.BadParameter(f"duplicate name {name!r}", param_hint="PREDS")
        if not Path(path).is_file():
            raise click.BadParameter(f"no such file: {path}", param_hint="PREDS")
        maps[name] = Path(path)
    eval_mask: Path | object = mask
    if coverage is not None:
        m, c = load_gray(mask), load_gray(coverage)
        if m.shape != c.shape:
            raise click.BadParameter(f"coverage shape {c.shape} != mask shape {m.shape}", param_hint="--coverage")
        eval_mask = (m > 0) & (c > 0)
    res = score_maps(labels, eval_mask, maps, tile=tile, boot=boot, seed=seed)
    if coverage is not None:
        res["coverage"] = str(coverage)
    click.echo(format_report(res))
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        click.echo(f"wrote {json_out}")


@main.command("bridge-ink3d")
@click.option("--surface", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True, help="tifxyz directory (x/y/z.tif + meta.json).")
@click.option("--model", "model_spec", default="stos", show_default=True, help="'stos' or the path of a train-ink3d checkpoint.")
@click.option("--mask", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None, help="Only pick tiles inside this render-size mask.")
@click.option("--tiles", "n_tiles", type=int, default=8, show_default=True, help="Random tiles to run (0 = every tile).")
@click.option("--tile-size", type=int, default=256, show_default=True, help="Tile side in render pixels.")
@click.option("--min-fill", type=float, default=0.5, show_default=True, help="Smallest share of a tile inside --mask.")
@click.option("--margin", type=int, default=32, show_default=True, help="Voxels of context around each crop.")
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--scroll", default=None, help="Defaults to the volume named in meta.json.")
@click.option("--volume-id", default=None)
@click.option("--step", type=int, default=64, show_default=True, help="stos sliding-window step.")
@click.option("--tta/--no-tta", default=False, show_default=True, help="8x flip/rot TTA (checkpoint models only).")
@click.option("--save-stacks", is_flag=True, help="Also save each tile's per-offset probabilities (npz).")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=Path("checkpoints"), show_default=True)
@click.option("--device", default=None)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def bridge_ink3d_cmd(
    surface: Path,
    model_spec: str,
    mask: Path | None,
    n_tiles: int,
    tile_size: int,
    min_fill: float,
    margin: int,
    seed: int,
    scroll: str | None,
    volume_id: str | None,
    step: int,
    tta: bool,
    save_stacks: bool,
    cache_dir: Path,
    device: str | None,
    out: Path,
) -> None:
    """Run a 3D ink model under a rendered surface and write 2D maps that score-ink can score.

    Each tile's crop is firewall-checked as teacher_inference before it is read. Outputs in OUT:
    max.png / mean.png / max_mid.png (offset reductions), coverage.png and bridge_report.json.
    Score with: score-ink LABELS MASK NAME=OUT/max.png ... --coverage OUT/coverage.png
    """
    import time

    import numpy as np
    from PIL import Image

    from vesuvius_flywheel.evaluation import load_gray
    from vesuvius_flywheel.evaluation.surface_bridge import (
        DEFAULT_OFFSETS,
        DEFAULT_WINDOWS,
        bridge_surface,
        choose_tiles,
        hybrid_predictor,
        parse_volume_ref,
        render_size,
        stos_predictor,
        tile_records_json,
    )
    from vesuvius_flywheel.ink3d.train import select_device
    from vesuvius_flywheel.io import OmeZarrVolume
    from vesuvius_flywheel.io.tifxyz import read_tifxyz

    surf = read_tifxyz(surface)
    if scroll is None or volume_id is None:
        ref = surf.extra_meta.get("volume")
        if not ref:
            raise click.UsageError("meta.json names no volume; pass --scroll and --volume-id")
        scroll, volume_id = parse_volume_ref(str(ref))
    vr = OpenDataCatalog().get_volume(scroll, volume_id)
    if vr.s3_uri is None:
        raise click.UsageError(f"No S3 OME-Zarr URI for {scroll}/{volume_id}")
    canvas = render_size(surf)
    mask_arr = None
    if mask is not None:
        mask_arr = load_gray(mask) > 0
        if mask_arr.shape != canvas:
            raise click.BadParameter(f"mask shape {mask_arr.shape} != render size {canvas}", param_hint="--mask")
    tiles = choose_tiles(canvas, tile_size, n_tiles or None, mask=mask_arr, min_fill=min_fill, seed=seed)
    if not tiles:
        raise click.UsageError("no tiles to run (check --mask and --min-fill)")

    dev = str(select_device(device))
    if model_spec == "stos":
        predictor = stos_predictor(cache_dir=str(cache_dir), device=dev, step=step)
    else:
        if not Path(model_spec).is_file():
            raise click.BadParameter(f"not 'stos' and no such checkpoint: {model_spec}", param_hint="--model")
        predictor = hybrid_predictor(model_spec, spacing_um=float(vr.pixel_size_um or 9.0), cache_dir=str(cache_dir), device=dev, tta=tta)

    fw = ComplianceFirewall()
    vol = OmeZarrVolume(vr.s3_uri, level=0, scroll=scroll, volume_id=volume_id, firewall=fw)
    out.mkdir(parents=True, exist_ok=True)
    stacks_dir = out / "stacks"
    on_tile = None
    if save_stacks:
        stacks_dir.mkdir(exist_ok=True)

        def on_tile(rec, stack):  # type: ignore[no-redef]
            np.savez_compressed(stacks_dir / f"tile_y{rec.y0}_x{rec.x0}.npz", stack=stack.astype(np.float16), offsets=DEFAULT_OFFSETS)

    t0 = time.perf_counter()
    res = bridge_surface(
        surf,
        vol,
        predictor,
        tiles=tiles,
        tile=tile_size,
        firewall=fw,
        scroll=scroll,
        volume_id=volume_id,
        source_uri=vr.s3_uri,
        margin=margin,
        canvas_hw=canvas,
        on_tile=on_tile,
        log=click.echo,
    )
    wall = time.perf_counter() - t0
    for name, arr in res["maps"].items():
        Image.fromarray(arr).save(out / f"{name}.png")
    Image.fromarray(res["coverage"].astype(np.uint8) * 255).save(out / "coverage.png")
    report = {
        "surface": surf.uuid,
        "scroll": scroll,
        "volume_id": volume_id,
        "model": model_spec,
        "device": dev,
        "render_shape": list(canvas),
        "tile_size": tile_size,
        "tiles_requested": len(tiles),
        "seed": seed,
        "margin": margin,
        "offsets": [float(o) for o in DEFAULT_OFFSETS],
        "windows": {k: list(v) for k, v in DEFAULT_WINDOWS.items()},
        "covered_px": int(res["coverage"].sum()),
        "wall_s": round(wall, 1),
        "tiles": tile_records_json(res["tiles"]),
        "provenance_report": str(fw.export_provenance_report(out / "bridge_provenance.json")),
    }
    (out / "bridge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    click.echo(f"covered {report['covered_px']:,} px in {len(res['tiles'])} crops, {wall:.0f} s; wrote {out}")


if __name__ == "__main__":
    main()
