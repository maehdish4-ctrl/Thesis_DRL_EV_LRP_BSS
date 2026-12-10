"""Unit tests for Layer 1 frozen configuration and presets (Task T01)."""

import ast
import pathlib
import subprocess
import sys
from dataclasses import FrozenInstanceError

import pytest

from src.config import (
    PRESETS,
    BatterySpec,
    MaskingAndControlSpec,
    NetworkScaleSpec,
    PhysicsSpec,
    ThesisConfig,
    UncertaintySpec,
    get_config,
)


def test_locked_specs_are_frozen() -> None:
    """All locked spec dataclasses must raise FrozenInstanceError on mutation."""
    cfg = get_config("small", seed=42)

    with pytest.raises(FrozenInstanceError):
        cfg.battery.charge_rate_kw = 99.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.physics.van_curb_mass_kg = 1000.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.uncertainty.epsilon_stockout = 0.10  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.control.alpha_energy_safety = 1.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.scale.n_bss = 999  # type: ignore[misc]


def test_locked_constants_match_chapter3() -> None:
    """All locked constants across Table 3-1 must match exact thesis values."""
    b = BatterySpec()
    assert b.classes_kwh == (40.0, 55.0, 82.0, 100.0)
    assert b.pack_mass_kg == (280.0, 360.0, 500.0, 600.0)
    assert b.state_names == ("F", "W", "C", "D")
    assert b.num_classes == 4
    assert b.num_states == 4
    assert b.soc_operating_min == 0.20
    assert b.soc_operating_max == 0.80
    assert b.return_soc_mean == 0.45
    assert b.return_soc_std == 0.15
    assert b.charge_rate_kw == 50.0
    assert b.discharge_rate_kw == 40.0
    assert b.charge_efficiency == 0.92
    assert b.discharge_efficiency == 0.90
    assert b.beta_backup_margin == 0.15

    p = PhysicsSpec()
    assert p.van_curb_mass_kg == 2800.0
    assert p.van_battery_kwh == 100.0
    assert p.gravity_m_s2 == 9.81
    assert p.rolling_resistance_coeff == 0.012
    assert p.air_density_kg_m3 == 1.225
    assert p.drag_coeff == 0.38
    assert p.frontal_area_m2 == 4.2
    assert p.drivetrain_efficiency == 0.88
    assert p.regen_efficiency == 0.60
    assert p.base_speed_kmh == 36.0
    assert p.hvac_aux_kw == 2.5
    assert p.swap_service_time_min == 3.0

    u = UncertaintySpec()
    assert u.epsilon_stockout == 0.03
    assert u.gamma_budget_demand == 3.0
    assert u.gamma_budget_travel == 2.5
    assert u.demand_dev_ratio == 0.25
    assert u.travel_dev_ratio == 0.30
    assert u.rho_traffic_energy == 0.75

    c = MaskingAndControlSpec()
    assert c.alpha_energy_safety == 1.20
    assert c.van_soc_min == 0.10
    assert c.invalid_logit_mask == -1e8
    assert c.enable_self_swap is True
    assert c.gamma_discount == 1.0
    assert c.horizon_hours == 24.0
    assert c.macro_step_minutes == 12.0
    assert c.horizon_macro_steps == 120
    assert c.pid_kp == 0.10
    assert c.pid_ki == 0.02
    assert c.pid_kd == 0.01
    assert c.workload_sigma_limit == 0.15


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("toy", (2, 6, 2, 6, 16, 12.0, 6, 8)),
        ("small", (3, 20, 2, 10, 28, 18.0, 12, 23)),
        ("medium", (5, 50, 4, 12, 40, 25.0, 14, 55)),
        ("large", (8, 100, 6, 12, 52, 32.0, 16, 108)),
    ],
)
def test_presets_match_table_3_4(
    name: str, expected: tuple[int, int, int, int, int, float, int, int]
) -> None:
    """All four Table 3-4 presets must match exact node, fleet, capacity, and kNN dimensions."""
    n_ccs, n_bss, n_vans, q_van, pool_init, box_km, knn_k, n_total = expected
    spec = PRESETS[name]
    assert isinstance(spec, NetworkScaleSpec)
    assert spec.preset_name == name
    assert spec.n_ccs == n_ccs
    assert spec.n_bss == n_bss
    assert spec.n_vans == n_vans
    assert spec.van_pack_capacity == q_van
    assert spec.ccs_init_pool_per_class == pool_init
    assert spec.city_box_km == box_km
    assert spec.knn_k == knn_k
    assert spec.bss_slot_tiers == (12, 24)
    assert spec.zone_capture_radius_km == 5.0
    assert spec.ccs_amortized_capex_daily == 450.0
    assert spec.bss_amortized_capex_daily == 50.0

    cfg = get_config(name, seed=42)
    assert cfg.n_total_nodes == n_total
    assert cfg.horizon_macro_steps == 120


def test_get_config_validation_and_independence() -> None:
    """get_config must reject unknown presets and return independent ThesisConfig instances."""
    cfg_a = get_config("small", seed=42)
    cfg_b = get_config("small", seed=100)
    assert isinstance(cfg_a, ThesisConfig)
    assert cfg_a is not cfg_b
    assert cfg_a.seed == 42
    assert cfg_b.seed == 100

    with pytest.raises(ValueError, match="Unknown preset"):
        get_config("nonexistent")


def test_zero_torch_dependency() -> None:
    """Layer 1 config modules must never import torch (AST and fresh-process checks)."""
    src_dir = pathlib.Path(__file__).resolve().parents[1] / "src"
    for filename in ("__init__.py", "config.py"):
        tree = ast.parse((src_dir / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] != "torch" for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] != "torch"

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, src.config; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected torch import or failure: {proc.stderr}"
