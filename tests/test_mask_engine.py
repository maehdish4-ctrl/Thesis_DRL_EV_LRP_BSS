"""Unit tests for Layer 3 6-rule feasibility & 5A self-swap mask engine (Task T05)."""

import ast
import pathlib
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from src.config import get_config
from src.instance_gen import generate_instance
from src.mask_engine import (
    apply_logit_mask,
    compute_action_mask,
    compute_energy_survival_and_self_swap,
)


def _make_base_routing_state(inst: dict) -> dict:
    """Create a clean routing-phase (stage_I=0) state dictionary for mask unit tests."""
    n_bss = inst["n_bss"]
    n_vans = inst["n_vans"]
    return {
        "stage_I": 0,
        "active_van": 0,
        "macro_step": 0,
        "pool_4state": inst["pool_4state"].copy(),
        "bss_full": inst["bss_init_full"].copy(),
        "bss_empty": inst["bss_init_empty"].copy(),
        "bss_visited_subtour": np.zeros(n_bss, dtype=bool),
        "van_origin_ccs": inst["van_origin_ccs"].copy(),
        "van_node": inst["van_origin_ccs"].copy(),
        "van_soc": np.ones(n_vans, dtype=np.float32),
        "van_full": np.array([[2, 2, 1, 1]] + [[0, 0, 0, 0]] * (n_vans - 1), dtype=np.int32),
        "van_empty": np.zeros((n_vans, 4), dtype=np.int32),
        "van_clock_min": np.zeros(n_vans, dtype=np.float32),
        "van_steps_since_ccs": np.zeros(n_vans, dtype=np.int32),
    }


def test_3_energy_survival_alpha_120_and_binary_self_swap_5a() -> None:
    """Test 3 (Notebook) / Test 4 (Spec): alpha=1.20 boundary & 5A self-swap mask."""
    cfg = get_config("small", seed=42)
    e_to_target = np.array([0.15, 0.30, 0.45, 0.30], dtype=np.float32)
    e_to_origin = np.array([0.15, 0.25, 0.20, 0.25], dtype=np.float32)
    bss_has_full = np.array([True, True, True, False], dtype=bool)

    feasible, self_swap = compute_energy_survival_and_self_swap(
        van_soc=0.55,
        e_to_target=e_to_target,
        e_target_to_origin=e_to_origin,
        bss_has_full_pack=bss_has_full,
        cfg=cfg,
    )
    assert feasible.dtype == bool and self_swap.dtype == bool
    assert np.array_equal(feasible, np.array([True, True, False, False]))
    assert np.array_equal(self_swap, np.array([False, True, False, False]))

    # Ablation 1 (enable_self_swap=False): BSS 1 loses feasibility when 5A is disabled
    cfg_no_5a = replace(cfg, control=replace(cfg.control, enable_self_swap=False))
    feas_no_5a, swap_no_5a = compute_energy_survival_and_self_swap(
        van_soc=0.55,
        e_to_target=e_to_target,
        e_target_to_origin=e_to_origin,
        bss_has_full_pack=bss_has_full,
        cfg=cfg_no_5a,
    )
    assert np.array_equal(feas_no_5a, np.array([True, False, False, False]))
    assert np.array_equal(swap_no_5a, np.array([False, False, False, False]))


def test_apply_logit_mask_eq_3_21() -> None:
    """Verify Eq. 3-21 invalid logit replacement with M = -1e8."""
    logits = np.array([[1.5, -2.0, 3.2], [0.1, 4.4, -0.5]], dtype=np.float32)
    mask = np.array([[True, False, True], [False, True, False]], dtype=bool)
    masked = apply_logit_mask(logits, mask, invalid_value=-1e8)

    assert masked.shape == logits.shape and masked.dtype == np.float32
    assert np.isfinite(masked).all()
    assert masked[0, 0] == pytest.approx(1.5)
    assert masked[0, 1] == pytest.approx(-1e8)
    assert masked[1, 0] == pytest.approx(-1e8)
    assert masked[1, 1] == pytest.approx(4.4)

    with pytest.raises(ValueError, match="Shape mismatch"):
        apply_logit_mask(logits, np.ones((2, 2), dtype=bool))


def test_siting_phase_rule_5_and_fallbacks() -> None:
    """Rule 5 (stage_I=1) blocks all BSSs and applies R_safe filter with non-empty fallbacks."""
    cfg = get_config("small", seed=42)
    inst = generate_instance(cfg, seed=42)
    n_ccs = inst["n_ccs"]
    n_total = cfg.n_total_nodes

    state = _make_base_routing_state(inst)
    state["stage_I"] = 1

    valid_mask, self_swap = compute_action_mask(state, inst, cfg)
    assert valid_mask.shape == (n_total,) and valid_mask.dtype == bool
    assert self_swap.shape == (n_total,) and self_swap.dtype == bool
    assert not np.any(valid_mask[n_ccs:])
    assert np.any(valid_mask[:n_ccs])
    assert not np.any(self_swap)

    # Low ready stock fallback (> 0)
    state["pool_4state"][:, :, 0] = 0
    state["pool_4state"][1, 0, 0] = 1
    valid_low, _ = compute_action_mask(state, inst, cfg)
    assert np.array_equal(valid_low[:n_ccs], np.array([False, True, False]))

    # Zero ready stock fallback (all CCSs allowed to avoid empty mask)
    state["pool_4state"][:, :, 0] = 0
    valid_zero, _ = compute_action_mask(state, inst, cfg)
    assert np.array_equal(valid_zero[:n_ccs], np.ones(n_ccs, dtype=bool))


def test_routing_rules_1_to_4_and_deadlock_fallback() -> None:
    """Verify M_N (Eq. 3-16), M_D (Eq. 3-17), M_M (Eq. 3-18), Anti-Self-Loop & deadlock fallback."""
    cfg = get_config("small", seed=42)
    inst = generate_instance(cfg, seed=42)
    n_ccs = inst["n_ccs"]
    n_bss = inst["n_bss"]
    n_total = cfg.n_total_nodes

    state = _make_base_routing_state(inst)
    origin_ccs = int(state["van_origin_ccs"][0])

    # Initial routing step from origin_ccs: Anti-Self-Loop blocks origin_ccs, M_D blocks other CCSs
    valid_mask, self_swap = compute_action_mask(state, inst, cfg)
    assert valid_mask.shape == (n_total,) and valid_mask.dtype == bool
    assert not np.any(valid_mask[:n_ccs])
    assert np.any(valid_mask[n_ccs:])
    assert np.all(valid_mask[np.where(self_swap)[0]])

    # After >= 1 urban visit, origin_ccs becomes valid (M_D still blocks non-origin CCSs)
    state_after = _make_base_routing_state(inst)
    state_after["van_node"][0] = n_ccs
    state_after["van_steps_since_ccs"][0] = 1
    valid_after, _ = compute_action_mask(state_after, inst, cfg)
    assert valid_after[origin_ccs]
    for ccs_i in range(n_ccs):
        if ccs_i != origin_ccs:
            assert not valid_after[ccs_i]

    # Rule 1 (M_N): visited BSSs are masked
    state_vis = _make_base_routing_state(inst)
    state_vis["bss_visited_subtour"][0] = True
    valid_vis, _ = compute_action_mask(state_vis, inst, cfg)
    assert not valid_vis[n_ccs]

    # Rule 1 (M_N): time-window expired blocks all BSSs and triggers deadlock fallback to origin_ccs
    state_tw = _make_base_routing_state(inst)
    state_tw["van_clock_min"][0] = cfg.control.horizon_hours * 60.0 - 1.0
    valid_tw, _ = compute_action_mask(state_tw, inst, cfg)
    assert not np.any(valid_tw[n_ccs:])
    assert valid_tw[origin_ccs]  # Deadlock safety fallback

    # Rule 3 (M_M): zero compatible van_full or exceeding van_pack_capacity blocks all BSSs
    state_empty_van = _make_base_routing_state(inst)
    state_empty_van["van_full"][0] = 0
    valid_empty, _ = compute_action_mask(state_empty_van, inst, cfg)
    assert not np.any(valid_empty[n_ccs:]) and valid_empty[origin_ccs]

    state_overload = _make_base_routing_state(inst)
    state_overload["van_empty"][0, 0] = cfg.scale.van_pack_capacity
    valid_over, _ = compute_action_mask(state_overload, inst, cfg)
    assert not np.any(valid_over[n_ccs:]) and valid_over[origin_ccs]

    # Rule 1 (M_N): BSS with zero deficit is masked out
    state_full_bss = _make_base_routing_state(inst)
    state_full_bss["bss_full"] = inst["bss_slot_capacity"].copy()
    valid_full_bss, _ = compute_action_mask(state_full_bss, inst, cfg)
    assert np.array_equal(valid_full_bss[n_ccs:], np.zeros(n_bss, dtype=bool))
    assert valid_full_bss[origin_ccs]


def test_zero_torch_dependency_mask_engine() -> None:
    """Layer 3 mask_engine.py must never import torch."""
    src_path = pathlib.Path(__file__).resolve().parents[1] / "src" / "mask_engine.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "torch" for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] != "torch"

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, src.mask_engine; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected torch import or failure: {proc.stderr}"
