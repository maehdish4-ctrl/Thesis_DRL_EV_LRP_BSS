"""Unit tests for Layer 2 nonlinear EV physics & correlated shocks (Task T03)."""

import ast
import math
import pathlib
import subprocess
import sys

import numpy as np

from src.config import get_config
from src.instance_gen import generate_instance
from src.uncertainty_physics import (
    compute_arc_energy_kwh,
    sample_correlated_travel_and_energy,
)


def test_compute_arc_energy_exact_equations_3_1_to_3_5() -> None:
    """Verify exact analytical agreement with Eq. 3-1..3-5 on a flat arc."""
    cfg = get_config("small", seed=42)
    d_km = np.array([10.0], dtype=np.float32)
    grade = np.array([0.0], dtype=np.float32)
    speed = np.array([36.0], dtype=np.float32)
    payload = np.array([1800.0], dtype=np.float32)

    e_kwh = compute_arc_energy_kwh(d_km, grade, speed, payload, cfg)
    assert e_kwh.shape == (1,) and e_kwh.dtype == np.float32
    assert np.isfinite(e_kwh).all()

    # Hand-derived Eq. 3-1..3-5:
    m_tot = 2800.0 + 1800.0
    v_ms = 36.0 / 3.6
    f_trac = m_tot * 9.81 * 0.012 + 0.5 * 1.225 * 0.38 * 4.2 * (v_ms**2)
    e_mech = (f_trac * 10000.0) / 3.6e6
    expected = max(e_mech / 0.88 + 2.5 * (10.0 / 36.0), 0.0)
    assert math.isclose(float(e_kwh[0]), expected, rel_tol=0.0, abs_tol=1e-5)


def test_payload_grade_regen_and_nonnegative_clamp() -> None:
    """Verify payload monotonicity, downhill regen eta_reg=0.60 branch, and >= 0 clamp."""
    cfg = get_config("small", seed=42)

    # Payload monotonicity on flat & uphill
    d = np.array([8.0, 8.0], dtype=np.float32)
    g = np.array([0.0, 0.04], dtype=np.float32)
    v = np.array([36.0, 36.0], dtype=np.float32)
    e_empty = compute_arc_energy_kwh(d, g, v, np.array([0.0, 0.0], dtype=np.float32), cfg)
    e_heavy = compute_arc_energy_kwh(d, g, v, np.array([3000.0, 3000.0], dtype=np.float32), cfg)
    assert (e_heavy > e_empty).all()

    # Grade ordering & active regen branch (where E_mech < 0 but E_bat + E_aux > 0)
    grades = np.array([0.05, 0.0, -0.02, -0.05, -0.15], dtype=np.float32)
    n = grades.size
    e_grades = compute_arc_energy_kwh(
        np.full(n, 5.0, dtype=np.float32),
        grades,
        np.full(n, 36.0, dtype=np.float32),
        np.full(n, 1000.0, dtype=np.float32),
        cfg,
    )
    assert np.isfinite(e_grades).all()
    assert (e_grades >= 0.0).all()
    assert e_grades[0] > e_grades[1] > e_grades[2] > e_grades[3]
    # Extreme -0.15 downhill clamps cleanly to 0.0 without negative energy
    assert float(e_grades[4]) == 0.0

    # Verify exact eta_reg=0.60 branch at grade=-0.02 where regen is partial and net > 0
    m_tot = 2800.0 + 1000.0
    sin_t = -0.02
    cos_t = math.sqrt(1.0 - sin_t**2)
    f_trac = m_tot * 9.81 * (0.012 * cos_t + sin_t) + 0.5 * 1.225 * 0.38 * 4.2 * 100.0
    assert f_trac < 0.0
    e_mech = (f_trac * 5000.0) / 3.6e6
    expected_regen = max(e_mech * 0.60 + 2.5 * (5.0 / 36.0), 0.0)
    assert expected_regen > 0.0
    assert math.isclose(float(e_grades[2]), expected_regen, abs_tol=1e-5)

    # Zero-distance arc produces 0.0 and no NaN/Inf
    e_zero = compute_arc_energy_kwh(
        np.array([0.0], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        np.array([36.0], dtype=np.float32),
        np.array([500.0], dtype=np.float32),
        cfg,
    )
    assert float(e_zero[0]) == 0.0


def test_correlated_travel_energy_rush_peaks_and_gamma() -> None:
    """Verify Eq. 3-6..3-8b shapes, rush-hour peaks, rho=0.75 correlation, and U_Gamma."""
    cfg = get_config("small", seed=42)
    inst = generate_instance(cfg, seed=42)
    dist = inst["dist_matrix"]
    grade = inst["grade_matrix"]
    payload = np.full_like(dist, 1800.0)

    # Shape, dtype, non-negativity, finiteness under both nominal & worst-case U_Gamma
    for wc in (False, True):
        rng = np.random.default_rng(42)
        t_min, e_soc = sample_correlated_travel_and_energy(
            dist, grade, payload, macro_step=90, cfg=cfg, rng=rng, apply_worst_case_gamma=wc
        )
        assert t_min.shape == dist.shape and t_min.dtype == np.float32
        assert e_soc.shape == dist.shape and e_soc.dtype == np.float32
        assert np.isfinite(t_min).all() and np.isfinite(e_soc).all()
        assert (t_min >= 0.0).all() and (e_soc >= 0.0).all()

    # Same seed determinism + U_Gamma increases travel times
    t_nom, e_nom = sample_correlated_travel_and_energy(
        dist, grade, payload, macro_step=90, cfg=cfg, rng=np.random.default_rng(42), apply_worst_case_gamma=False
    )
    t_nom_2, e_nom_2 = sample_correlated_travel_and_energy(
        dist, grade, payload, macro_step=90, cfg=cfg, rng=np.random.default_rng(42), apply_worst_case_gamma=False
    )
    assert np.array_equal(t_nom, t_nom_2) and np.array_equal(e_nom, e_nom_2)

    t_wc, _ = sample_correlated_travel_and_energy(
        dist, grade, payload, macro_step=90, cfg=cfg, rng=np.random.default_rng(42), apply_worst_case_gamma=True
    )
    assert (t_wc >= t_nom - 1e-6).all()
    assert float(t_wc.sum()) > float(t_nom.sum())

    # Rush-hour ordering: evening peak (step 90 -> 18.0h) > morning peak (step 42 -> 8.4h) > 03:00 (step 15)
    flat_d = np.full(2000, 10.0, dtype=np.float32)
    flat_g = np.zeros(2000, dtype=np.float32)
    flat_p = np.full(2000, 1000.0, dtype=np.float32)
    t_night, _ = sample_correlated_travel_and_energy(
        flat_d, flat_g, flat_p, macro_step=15, cfg=cfg, rng=np.random.default_rng(42)
    )
    t_morn, _ = sample_correlated_travel_and_energy(
        flat_d, flat_g, flat_p, macro_step=42, cfg=cfg, rng=np.random.default_rng(42)
    )
    t_even, _ = sample_correlated_travel_and_energy(
        flat_d, flat_g, flat_p, macro_step=90, cfg=cfg, rng=np.random.default_rng(42)
    )
    assert float(t_even.mean()) > float(t_morn.mean()) > float(t_night.mean())

    # Positive correlation (rho=0.75) and shock clipping bounds [0.75, 1.45]
    n_samp = 4000
    d_arr = np.full(n_samp, 10.0, dtype=np.float32)
    g_arr = np.zeros(n_samp, dtype=np.float32)
    p_arr = np.full(n_samp, 1200.0, dtype=np.float32)
    t_samp, e_samp = sample_correlated_travel_and_energy(
        d_arr, g_arr, p_arr, macro_step=0, cfg=cfg, rng=np.random.default_rng(42)
    )
    t_nom_0 = (10.0 / cfg.physics.base_speed_kmh) * 60.0
    t_mult = t_samp / t_nom_0
    assert (t_mult >= 0.75 - 1e-5).all() and (t_mult <= 1.45 + 1e-5).all()
    corr = float(np.corrcoef(t_samp, e_samp)[0, 1])
    assert corr > 0.45, f"Expected strong positive traffic-energy correlation, got {corr:.3f}"


def test_zero_torch_dependency_physics() -> None:
    """Layer 2 uncertainty_physics.py must never import torch."""
    src_path = pathlib.Path(__file__).resolve().parents[1] / "src" / "uncertainty_physics.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "torch" for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] != "torch"

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, src.uncertainty_physics; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected torch import or failure: {proc.stderr}"
