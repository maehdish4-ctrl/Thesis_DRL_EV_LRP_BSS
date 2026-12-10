"""Unit tests for Layer 1 Mode 4 instance generator & TOU schedule (Task T02)."""

import ast
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from src.config import get_config
from src.instance_gen import (
    CLASS_DEMAND_SHARES,
    build_tou_schedule,
    cyclical_tou_encoding,
    generate_instance,
)


def test_cyclical_tou_encoding_and_schedule_eq_3_14() -> None:
    """Verify Eq. 3-14 periodicity, bounds, tau=0 zero vector, and 3-tier TOU pricing."""
    cfg = get_config("small", seed=42)
    H = cfg.horizon_macro_steps
    assert H == 120

    phi_endpoints = cyclical_tou_encoding(np.array([0, H]), H)
    assert phi_endpoints.dtype == np.float32
    assert math.isclose(float(phi_endpoints[0]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(phi_endpoints[0]), float(phi_endpoints[1]), abs_tol=1e-6)

    with pytest.raises(ValueError, match="positive"):
        cyclical_tou_encoding(np.array([0]), 0)

    bundle = build_tou_schedule(cfg)
    tou_feat = bundle["tou_feat"]
    buy = bundle["tou_buy_price"]
    sell = bundle["tou_sell_price"]

    assert tou_feat.shape == (120, 2) and tou_feat.dtype == np.float32
    assert buy.shape == (120,) and buy.dtype == np.float32
    assert sell.shape == (120,) and sell.dtype == np.float32
    assert np.isfinite(tou_feat).all() and np.isfinite(buy).all() and np.isfinite(sell).all()

    assert (tou_feat[:, 0] >= 0.0).all() and (tou_feat[:, 0] <= 1.0 + 1e-6).all()
    assert (tou_feat[:, 1] >= 0.0).all() and (tou_feat[:, 1] <= 1.0 + 1e-6).all()
    assert np.allclose(tou_feat[0], np.array([0.0, 0.0], dtype=np.float32), atol=1e-6)

    # Check valley (00:00 -> tau=0), mid (08:00 -> tau=40), peak (12:00 -> tau=60, 19:00 -> tau=95)
    assert math.isclose(float(buy[0]), 0.07, abs_tol=1e-6)
    assert math.isclose(float(buy[40]), 0.14, abs_tol=1e-6)
    assert math.isclose(float(buy[60]), 0.24, abs_tol=1e-6)
    assert math.isclose(float(buy[95]), 0.24, abs_tol=1e-6)
    assert np.allclose(sell, 0.85 * buy, atol=1e-6)


@pytest.mark.parametrize("preset", ["toy", "small", "medium", "large"])
def test_generate_instance_contracts_all_presets(preset: str) -> None:
    """Verify tensor shapes, dtypes, domain invariants, and zero NaN/Inf across all 4 presets."""
    cfg = get_config(preset, seed=42)
    inst = generate_instance(cfg, seed=42)

    n_ccs = cfg.scale.n_ccs
    n_bss = cfg.scale.n_bss
    n_total = cfg.n_total_nodes
    n_vans = cfg.scale.n_vans
    H = cfg.horizon_macro_steps
    k = min(cfg.scale.knn_k, n_total - 1)

    assert inst["n_ccs"] == n_ccs
    assert inst["n_bss"] == n_bss
    assert inst["n_vans"] == n_vans

    # Shape & dtype contracts
    assert inst["coords_ccs"].shape == (n_ccs, 2) and inst["coords_ccs"].dtype == np.float32
    assert inst["coords_bss"].shape == (n_bss, 2) and inst["coords_bss"].dtype == np.float32
    assert inst["coords_all"].shape == (n_total, 2) and inst["coords_all"].dtype == np.float32
    assert inst["dist_matrix"].shape == (n_total, n_total) and inst["dist_matrix"].dtype == np.float32
    assert inst["grade_matrix"].shape == (n_total, n_total) and inst["grade_matrix"].dtype == np.float32
    assert inst["zone_coverage_mask"].shape == (n_bss, n_bss)
    assert inst["zone_coverage_mask"].dtype == bool
    assert inst["ccs_amortized_capex"].shape == (n_ccs,)
    assert inst["ccs_amortized_capex"].dtype == np.float32
    assert inst["bss_amortized_capex"].shape == (n_bss,)
    assert inst["bss_amortized_capex"].dtype == np.float32
    assert inst["bss_capacity_tiers"].shape == (n_bss,)
    assert inst["bss_capacity_tiers"].dtype == np.int32
    assert inst["bss_slot_capacity"].shape == (n_bss, 4) and inst["bss_slot_capacity"].dtype == np.int32
    assert inst["bss_init_full"].shape == (n_bss, 4) and inst["bss_init_full"].dtype == np.int32
    assert inst["bss_init_empty"].shape == (n_bss, 4) and inst["bss_init_empty"].dtype == np.int32
    assert inst["pool_4state"].shape == (n_ccs, 4, 4) and inst["pool_4state"].dtype == np.int32
    assert inst["ccs_pool_total"].shape == (n_ccs, 4) and inst["ccs_pool_total"].dtype == np.int32
    assert inst["tou_feat"].shape == (H, 2) and inst["tou_feat"].dtype == np.float32
    assert inst["tou_buy_price"].shape == (H,) and inst["tou_buy_price"].dtype == np.float32
    assert inst["tou_sell_price"].shape == (H,) and inst["tou_sell_price"].dtype == np.float32
    assert inst["demand_mean"].shape == (n_bss, 4, H) and inst["demand_mean"].dtype == np.float32
    assert inst["demand_std"].shape == (n_bss, 4, H) and inst["demand_std"].dtype == np.float32
    assert inst["knn_mask"].shape == (n_total, k) and inst["knn_mask"].dtype == np.int64
    assert inst["van_origin_ccs"].shape == (n_vans,) and inst["van_origin_ccs"].dtype == np.int32

    for val in inst.values():
        if isinstance(val, np.ndarray):
            assert np.isfinite(val).all(), "Non-finite value detected in generated instance"

    # Distance & grade geometry invariants
    dist = inst["dist_matrix"]
    euclid = cdist(inst["coords_all"], inst["coords_all"], metric="euclidean")
    off_diag = ~np.eye(n_total, dtype=bool)
    assert np.allclose(np.diag(dist), 0.0, atol=1e-6)
    assert (dist[off_diag] > 0.0).all()
    ratios = dist[off_diag] / np.maximum(euclid[off_diag], 1e-6)
    assert (ratios >= 1.08 - 1e-5).all() and (ratios <= 1.28 + 1e-5).all()

    grade = inst["grade_matrix"]
    assert np.allclose(np.diag(grade), 0.0, atol=1e-6)
    assert (grade >= -0.05 - 1e-6).all() and (grade <= 0.05 + 1e-6).all()
    assert (grade * grade.T <= 1e-9).all()

    # Spec 1B zone capture & Spec 2A/2B CapEx tiers
    zmask = inst["zone_coverage_mask"]
    assert np.diag(zmask).all()
    assert np.array_equal(zmask, dist[n_ccs:, n_ccs:] <= 5.0)
    assert np.isin(inst["bss_capacity_tiers"], [0, 1]).all()
    expected_total_slots = np.array(cfg.scale.bss_slot_tiers, dtype=np.int32)[
        inst["bss_capacity_tiers"]
    ]
    assert np.array_equal(inst["bss_slot_capacity"].sum(axis=-1), expected_total_slots)
    expected_bss_capex = 50.0 * (1.0 + 0.45 * inst["bss_capacity_tiers"])
    assert np.allclose(inst["bss_amortized_capex"], expected_bss_capex, atol=1e-5)
    assert (inst["ccs_amortized_capex"] >= 450.0 * 0.90 - 1e-4).all()
    assert (inst["ccs_amortized_capex"] <= 450.0 * 1.15 + 1e-4).all()

    # Spec 7B incompatible 4-class inventory & shares
    assert (inst["bss_init_full"] >= 1).all()
    assert (inst["bss_init_empty"] >= 0).all()
    assert np.array_equal(inst["bss_init_full"] + inst["bss_init_empty"], inst["bss_slot_capacity"])
    assert (inst["pool_4state"] >= 0).all()
    assert np.array_equal(inst["pool_4state"].sum(axis=-1), inst["ccs_pool_total"])

    dem_total = inst["demand_mean"].sum(axis=1, keepdims=True)
    shares_obs = inst["demand_mean"] / np.maximum(dem_total, 1e-8)
    expected_shares = np.array(CLASS_DEMAND_SHARES, dtype=np.float32)[None, :, None]
    assert np.allclose(shares_obs, np.broadcast_to(expected_shares, shares_obs.shape), atol=1e-5)

    # Sparse kNN indices: distinct non-self neighbors sorted by distance
    knn = inst["knn_mask"]
    assert (knn >= 0).all() and (knn < n_total).all()
    for node_idx in range(n_total):
        row = knn[node_idx]
        assert node_idx not in row
        assert np.unique(row).size == k
        row_dists = dist[node_idx, row]
        assert np.all(np.diff(row_dists) >= -1e-6)

    # Origin CCS lock
    assert np.array_equal(inst["van_origin_ccs"], np.arange(n_vans, dtype=np.int32) % n_ccs)


def test_generate_instance_determinism() -> None:
    """Identical seeds must yield bit-exact instances; distinct seeds must differ."""
    cfg = get_config("small", seed=42)
    inst_a = generate_instance(cfg, seed=42)
    inst_b = generate_instance(cfg, seed=42)
    inst_c = generate_instance(cfg, seed=43)

    for key, val in inst_a.items():
        if isinstance(val, np.ndarray):
            assert np.array_equal(val, inst_b[key]), f"Non-deterministic array for key '{key}'"
        else:
            assert val == inst_b[key]

    assert not np.array_equal(inst_a["coords_bss"], inst_c["coords_bss"])


def test_zero_torch_dependency_instance_gen() -> None:
    """Layer 1 instance_gen.py must never import torch (AST and fresh-process checks)."""
    src_path = pathlib.Path(__file__).resolve().parents[1] / "src" / "instance_gen.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "torch" for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] != "torch"

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, src.instance_gen; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected torch import or failure: {proc.stderr}"
