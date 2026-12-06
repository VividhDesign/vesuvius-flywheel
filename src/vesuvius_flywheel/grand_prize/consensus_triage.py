"""Multi-model multi-depth Consensus Triage Maps for Grand Prize active human refinement."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

TRIAGE_UNANIMOUS_BG = 0
TRIAGE_DISPUTED = 1
TRIAGE_UNANIMOUS_INK = 2


@dataclass
class ConsensusTriageResult:
    triage_map_hw: np.ndarray        # uint8: 0=bg, 1=disputed, 2=unanimous_ink
    ensemble_prob_hw: np.ndarray     # float32 mean probability
    disagreement_var_hw: np.ndarray  # float32 across-model variance
    unanimous_ink_fraction: float
    disputed_fraction: float
    unanimous_bg_fraction: float
    disputed_priority_queue: list[dict[str, Any]]


def build_consensus_triage_maps(
    model_depth_predictions: Mapping[str, Sequence[np.ndarray]],
    *,
    surface_zyx_hw3: np.ndarray | None = None,
    column_name: str = "column_01",
    ink_threshold: float = 0.55,
    bg_threshold: float = 0.25,
    max_queue_items: int = 100,
    out_dir: str | Path | None = None,
) -> ConsensusTriageResult:
    """Fuse multi-architecture, multi-depth predictions into Consensus Triage Maps.

    - Unanimous Ink (`triage == 2`): ready directly for papyrological transcription.
    - Unanimous Background (`triage == 0`): bare papyrus / intercolumnia.
    - Disputed Pixels (`triage == 1`, target <1-2%): sorted by across-model variance
      into a prioritized queue for targeted mesh re-flattening or depth-offset adjustment.
    """
    per_model_means: list[np.ndarray] = []
    all_maps: list[np.ndarray] = []
    for name, depth_list in model_depth_predictions.items():
        if not depth_list:
            raise ValueError(f"Model {name!r} has empty depth predictions")
        d_stack = np.stack([np.asarray(m, dtype=np.float32) for m in depth_list], axis=0)
        # Depth max-projection per model family (handles slight +/- depth offset shifts)
        per_model_means.append(d_stack.max(axis=0))
        all_maps.extend(d_stack)

    model_stack = np.stack(per_model_means, axis=0)  # (M, H, W)
    mean_prob = np.stack(all_maps, axis=0).mean(axis=0).astype(np.float32)
    var_map = model_stack.var(axis=0).astype(np.float32)

    all_ink = np.all(model_stack >= float(ink_threshold), axis=0)
    all_bg = np.all(model_stack <= float(bg_threshold), axis=0)

    triage = np.full(mean_prob.shape, TRIAGE_DISPUTED, dtype=np.uint8)
    triage[all_bg] = TRIAGE_UNANIMOUS_BG
    triage[all_ink] = TRIAGE_UNANIMOUS_INK

    # Build prioritized refinement queue for disputed pixels
    dy, dx = np.where(triage == TRIAGE_DISPUTED)
    queue: list[dict[str, Any]] = []
    if len(dy) > 0:
        scores = var_map[dy, dx]
        order = np.argsort(-scores)[: int(max_queue_items)]
        for idx in order:
            r, c = int(dy[idx]), int(dx[idx])
            item: dict[str, Any] = {
                "column": column_name,
                "row_u": r,
                "col_v": c,
                "variance": float(var_map[r, c]),
                "mean_prob": float(mean_prob[r, c]),
                "action": "adjust_depth_offset_or_refit_mesh",
            }
            if surface_zyx_hw3 is not None:
                zyx = surface_zyx_hw3[r, c]
                item["zyx"] = [float(zyx[0]), float(zyx[1]), float(zyx[2])]
            queue.append(item)

    res = ConsensusTriageResult(
        triage_map_hw=triage,
        ensemble_prob_hw=mean_prob,
        disagreement_var_hw=var_map,
        unanimous_ink_fraction=float((triage == TRIAGE_UNANIMOUS_INK).mean()),
        disputed_fraction=float((triage == TRIAGE_DISPUTED).mean()),
        unanimous_bg_fraction=float((triage == TRIAGE_UNANIMOUS_BG).mean()),
        disputed_priority_queue=queue,
    )
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        payload = {
            "column_name": column_name,
            "unanimous_ink_fraction": res.unanimous_ink_fraction,
            "disputed_fraction": res.disputed_fraction,
            "unanimous_bg_fraction": res.unanimous_bg_fraction,
            "disputed_priority_queue": queue,
        }
        (out / f"{column_name}_triage.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return res
