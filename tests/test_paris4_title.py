"""Tests for Genre 4: PHerc. Paris. 4 Title Prize anomaly probing & shallow contrastive probes."""

from __future__ import annotations

import numpy as np

from vesuvius_flywheel.paris4_title import (
    ShallowTitleProbe3D,
    build_paris4_title_search_plan,
    compute_micro_topography_maps,
    run_dinovol_unsupervised_anomaly,
    scan_subslice_depth_divergence,
    train_shallow_contrastive_probe,
)


def test_paris4_search_plan_targets_2026_esrf_volumes(tmp_path):
    plan = build_paris4_title_search_plan(out_json_path=tmp_path / "p4_plan.json")
    assert plan["scroll"] == "PHercParis4"
    assert plan["esrf_volumes"]["2.4um"]["volume_id"] == "20260411134726"
    assert plan["esrf_volumes"]["1.129um"]["volume_id"] == "20260608103018"
    assert len(plan["zones"]) == 5
    assert (tmp_path / "p4_plan.json").is_file()


def test_dinovol_mahalanobis_and_micro_topography():
    rng = np.random.default_rng(9)
    # 16-dim DINOVOL patch embeddings on 24x24 grid; inject title anomaly at [8:14, 8:16]
    emb = rng.normal(0.0, 0.25, size=(16, 24, 24)).astype(np.float32)
    emb[:4, 8:14, 8:16] += 2.5
    bare_mask = np.ones((24, 24), dtype=bool)
    bare_mask[6:16, 6:18] = False

    anom = run_dinovol_unsupervised_anomaly(emb, bare_papyrus_mask=bare_mask, n_pca_components=4, n_clusters=2)
    assert anom.pca_rgb.shape == (24, 24, 3)
    assert anom.mahalanobis_map[8:14, 8:16].mean() > anom.mahalanobis_map[bare_mask].mean() * 2.0

    # Micro-topography Hypothesis B: surface embossing + roughness without density contrast
    height = rng.normal(0.0, 0.05, size=(32, 32)).astype(np.float32)
    height[10:18, 10:22] += 0.8 + rng.normal(0.0, 0.2, size=(8, 12)).astype(np.float32)
    bare_hm = np.ones((32, 32), dtype=bool)
    bare_hm[8:20, 8:24] = False
    topo = compute_micro_topography_maps(height, sigmas=(1.0, 2.0), bare_papyrus_mask=bare_hm)
    assert topo.combined_anomaly_score[10:18, 10:22].mean() > topo.combined_anomaly_score[bare_hm].mean()


def test_subslice_depth_divergence_and_shallow_probe():
    rng = np.random.default_rng(11)
    slab = rng.normal(0.0, 0.2, size=(9, 24, 24)).astype(np.float32)
    cand = np.zeros((24, 24), dtype=bool)
    cand[8:16, 8:16] = True
    bare = ~cand
    # Faint title ink sits strictly in sub-slice index 6 (~+3.0 um)
    slab[6, cand] += 1.5
    div = scan_subslice_depth_divergence(slab, cand, bare, depth_step_um=1.5)
    assert div["peak_slice_index"] == 6

    vol = rng.normal(0.0, 0.2, size=(16, 16, 16)).astype(np.float32)
    lbl = np.zeros((16, 16, 16), dtype=np.float32)
    lbl[8, 4:12, 4:12] = 1.0
    vol[8, 4:12, 4:12] += 2.0
    model, losses = train_shallow_contrastive_probe([vol], [lbl], steps=15, device="cpu")
    assert isinstance(model, ShallowTitleProbe3D)
    assert losses[-1] < losses[0]
