"""Unit tests for Layer 2 uncertainty bounds, 4-state pool, and PID controller (Task T04)."""

import ast
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from src.config import get_config
from src.instance_gen import cyclical_tou_encoding, generate_instance
from src.uncertainty_physics import (
    PIDLagrangianController,
    analytical_ccs_safety_stock,
    analytical_reorder_point,
    apply_budgeted_uncertainty,
    step_ccs_four_state_pool,
)


def test_budgeted_uncertainty_eq_3_9() -> None:
    """Verify exact Bertsimas-Sim U_Gamma worst-case perturbation allocation (Eq. 3-9)."""
    nominal = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float32)
    delta_max = np.array([1.0, 4.0, 2.0, 3.0], dtype=np.float32)

    out = apply_budgeted_uncertainty(nominal, delta_max, gamma_budget=2.5)
    assert out.shape == (4,) and out.dtype == np.float32
    assert np.isfinite(out).all()
    assert np.allclose(out, np.array([10.0, 14.0, 11.0, 13.0], dtype=np.float32), atol=1e-6)

    out_zero = apply_budgeted_uncertainty(nominal, delta_max, gamma_budget=0.0)
    assert np.allclose(out_zero, nominal, atol=1e-6)

    out_full = apply_budgeted_uncertainty(nominal, delta_max, gamma_budget=10.0)
    assert np.allclose(out_full, nominal + delta_max, atol=1e-6)

    with pytest.raises(ValueError, match="Shape mismatch"):
        apply_budgeted_uncertainty(nominal, np.ones((2, 2), dtype=np.float32), gamma_budget=1.0)


def test_5a_analytical_reorder_point_eq_3_10() -> None:
    """Test 5a (Notebook) / Test 3 (Spec): Analytical chance reorder point r* = 27.5232."""
    r_star = analytical_reorder_point(mu=20.0, sigma=4.0, epsilon=0.03)
    assert math.isfinite(r_star)
    assert abs(r_star - 27.5232) < 1e-4
    assert abs(r_star - 27.52) < 1e-2

    for bad_eps in (0.0, -0.05, 0.5, 0.8):
        with pytest.raises(ValueError, match="epsilon"):
            analytical_reorder_point(mu=20.0, sigma=4.0, epsilon=bad_eps)

    with pytest.raises(ValueError, match="sigma"):
        analytical_reorder_point(mu=20.0, sigma=-1.0, epsilon=0.03)


def test_analytical_ccs_safety_stock_eq_3_11() -> None:
    """Verify Eq. 3-11 max(chance_bound, (1 + beta) * mu_lead) activates both branches."""
    mu_lead = np.array([20.0, 20.0], dtype=np.float32)
    # First entry: small sigma -> (1 + 0.15)*20 = 23.0 dominates (20 + 1.8808*0.5 = 20.94)
    # Second entry: larger sigma -> 20 + 1.8808*4 = 27.5232 dominates (23.0)
    sigma_lead = np.array([0.5, 4.0], dtype=np.float32)

    r_safe = analytical_ccs_safety_stock(mu_lead, sigma_lead, epsilon=0.03, beta_backup_margin=0.15)
    assert r_safe.shape == (2,) and r_safe.dtype == np.float32
    assert np.isfinite(r_safe).all()
    assert math.isclose(float(r_safe[0]), 23.0, abs_tol=1e-4)
    assert math.isclose(float(r_safe[1]), 27.5232, abs_tol=1e-4)


@pytest.mark.parametrize("preset", ["toy", "small", "medium", "large"])
def test_1_four_state_pool_mass_conservation_and_cyclic_phi_eq_3_12_3_13(preset: str) -> None:
    """Test 1: 4-state (F, W, C, D) exact integer mass conservation over 120 macro steps + phi_tau."""
    cfg = get_config(preset, seed=42)
    inst = generate_instance(cfg, seed=42)
    pool = inst["pool_4state"]
    tou_feat = inst["tou_feat"]

    assert pool.shape == (cfg.scale.n_ccs, 4, 4) and pool.dtype == np.int32
    assert tou_feat.shape == (cfg.horizon_macro_steps, 2) and tou_feat.dtype == np.float32

    init_totals = pool.sum(axis=-1)
    cur_pool = pool.copy()
    for step_idx in range(cfg.horizon_macro_steps):
        req_w_to_c = np.full((cfg.scale.n_ccs, 4), 2, dtype=np.int32)
        req_f_to_d = np.full((cfg.scale.n_ccs, 4), 1, dtype=np.int32)
        cur_pool = step_ccs_four_state_pool(cur_pool, req_w_to_c, req_f_to_d)
        assert cur_pool.dtype == np.int32
        assert (cur_pool >= 0).all(), f"Negative state count at macro step {step_idx}"
        assert np.array_equal(cur_pool.sum(axis=-1), init_totals), (
            f"Mass conservation violated at macro step {step_idx}"
        )

    # Verify extreme over-requests and negative requests clip safely without violating conservation
    extreme_pool = step_ccs_four_state_pool(
        cur_pool,
        req_w_to_c=np.full((cfg.scale.n_ccs, 4), 999, dtype=np.int32),
        req_f_to_d=np.full((cfg.scale.n_ccs, 4), -5, dtype=np.int32),
    )
    assert (extreme_pool >= 0).all()
    assert np.array_equal(extreme_pool.sum(axis=-1), init_totals)

    phi_endpoints = cyclical_tou_encoding(
        np.array([0, cfg.horizon_macro_steps]), cfg.horizon_macro_steps
    )
    assert (tou_feat[:, 0] >= 0.0).all() and (tou_feat[:, 0] <= 1.0 + 1e-6).all()
    assert math.isclose(float(phi_endpoints[0]), float(phi_endpoints[1]), abs_tol=1e-6)


def test_four_state_pool_validation_errors() -> None:
    """Verify shape and dtype guards on step_ccs_four_state_pool."""
    zeros_req = np.zeros((2, 4), dtype=np.int32)
    with pytest.raises(ValueError, match="Expected pool_4state shape"):
        step_ccs_four_state_pool(np.zeros((2, 4, 3), dtype=np.int32), zeros_req, zeros_req)
    with pytest.raises(TypeError, match="Expected pool_4state dtype int32"):
        step_ccs_four_state_pool(np.zeros((2, 4, 4), dtype=np.int64), zeros_req, zeros_req)


def test_5b_pid_lagrangian_monotonic_and_anti_windup_eq_3_30() -> None:
    """Test 5b (PID): Monotonic dual multipliers [0.0091, 0.0176, 0.0287] and anti-windup."""
    cfg = get_config("small", seed=42)
    pid = PIDLagrangianController(cfg)

    lam1 = pid.step(0.22)
    lam2 = pid.step(0.28)
    lam3 = pid.step(0.35)

    assert math.isclose(lam1, 0.0091, abs_tol=1e-6)
    assert math.isclose(lam2, 0.0176, abs_tol=1e-6)
    assert math.isclose(lam3, 0.0287, abs_tol=1e-6)
    assert 0.0 < lam1 < lam2 < lam3

    # Anti-windup recovery below sigma_limit = 0.15 drives integral back to 0.0
    for _ in range(10):
        lam_rec = pid.step(0.05)
        assert lam_rec >= 0.0
    assert pid.integral == 0.0
    assert lam_rec == 0.0

    # Reset restores exact initial state
    pid.reset()
    assert pid.integral == 0.0 and pid.prev_err == 0.0
    assert math.isclose(pid.step(0.22), lam1, abs_tol=1e-9)


def test_zero_torch_dependency_uncertainty_physics_full() -> None:
    """Layer 2 uncertainty_physics.py must remain 100% PyTorch-free."""
    src_path = pathlib.Path(__file__).resolve().parents[1] / "src" / "uncertainty_physics.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "torch" for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] != "torch"

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from src.uncertainty_physics import ("
                "analytical_reorder_point, analytical_ccs_safety_stock, "
                "apply_budgeted_uncertainty, step_ccs_four_state_pool, PIDLagrangianController"
                "); assert 'torch' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected torch import or failure: {proc.stderr}"
