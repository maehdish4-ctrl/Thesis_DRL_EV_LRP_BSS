"""Deterministic tests for Chapter 4 baselines and ablations (T11)."""

from __future__ import annotations

import math

import pytest
import torch

from src.baselines import (
    EXPERIMENT_VARIANTS,
    DecoupledSitingRoutingPolicy,
    GreedyNearestNeighborPolicy,
    PureLagrangianPPOAgent,
    UniformQueryActorCritic,
    build_variant,
    evaluate_episode,
    make_ablation_config,
)
from src.graph_encoder import extract_obs_tensors

REQUIRED_KPIS = (
    "cum_cost",
    "empty_km",
    "total_km",
    "stockouts",
    "self_swaps",
    "max_sigma_t",
    "soc_violations",
    "constraint_violations",
    "steps",
)


def _assert_finite_kpis(kpis: dict[str, float]) -> None:
    for key in REQUIRED_KPIS:
        assert key in kpis, f"Missing KPI {key}"
        assert math.isfinite(kpis[key]), f"Non-finite KPI {key}={kpis[key]}"
    assert kpis["steps"] >= 1.0
    assert kpis["cum_cost"] >= 0.0
    assert kpis["empty_km"] >= 0.0
    assert kpis["total_km"] >= kpis["empty_km"]


@pytest.mark.parametrize("variant", EXPERIMENT_VARIANTS)
def test_all_variants_execute_deterministically_on_toy(variant: str) -> None:
    """Every baseline and ablation must run deterministically and return finite KPIs."""
    env_a, policy_a, _ = build_variant(variant=variant, preset="toy", seed=42, device="cpu")
    kpis_a = evaluate_episode(env_a, policy_a, seed=42, deterministic=True)

    env_b, policy_b, _ = build_variant(variant=variant, preset="toy", seed=42, device="cpu")
    kpis_b = evaluate_episode(env_b, policy_b, seed=42, deterministic=True)

    _assert_finite_kpis(kpis_a)
    for key in REQUIRED_KPIS:
        assert kpis_a[key] == pytest.approx(kpis_b[key], rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("variant", ("greedy", "decoupled", "proposed"))
def test_core_variants_execute_on_small_preset(variant: str) -> None:
    """Core Table 3-5 comparison policies must complete full 'small' episodes."""
    env, policy, _ = build_variant(variant=variant, preset="small", seed=42, device="cpu")
    kpis = evaluate_episode(env, policy, seed=42, deterministic=True)
    _assert_finite_kpis(kpis)
    assert kpis["soc_violations"] == 0.0
    assert kpis["constraint_violations"] == 0.0


def test_ablation_configuration_switches_and_flags() -> None:
    """Verify exact locked overrides for Ablations 1-5 and unknown variant error handling."""
    with pytest.raises(ValueError, match="Unknown variant"):
        make_ablation_config("nonexistent_variant", preset="toy", seed=42)

    # Ablation 1: Self-swap disabled (Rule 5A off)
    env1, policy1, cfg1 = build_variant("ablation_1_no_self_swap", preset="toy", seed=42, device="cpu")
    assert cfg1.control.enable_self_swap is False
    kpis1 = evaluate_episode(env1, policy1, seed=42, deterministic=True)
    assert kpis1["self_swaps"] == 0.0

    # Ablation 2: Uniform query ignores stage_I (invariant to 0 <-> 1 flip)
    env2, agent2, cfg2 = build_variant("ablation_2_uniform_query", preset="toy", seed=42, device="cpu")
    assert isinstance(agent2.policy, UniformQueryActorCritic)
    obs2 = env2.reset(seed=42)
    batch0 = extract_obs_tensors(obs2, env2.inst, cfg2, torch.device("cpu"))
    batch0["stage_I"] = torch.zeros_like(batch0["stage_I"])
    batch1 = dict(batch0)
    batch1["stage_I"] = torch.ones_like(batch0["stage_I"])
    agent2.policy.eval()
    with torch.no_grad():
        logits0, value0 = agent2.policy(batch0)
        logits1, value1 = agent2.policy(batch1)
    assert torch.allclose(logits0, logits1, atol=1e-6)
    assert torch.allclose(value0, value1, atol=1e-6)

    # Ablation 3: Deterministic demand / no R_safe safety buffer
    cfg3, env_kw3 = make_ablation_config("ablation_3_no_ugamma", preset="toy", seed=42)
    assert cfg3.battery.beta_backup_margin == 0.0
    assert cfg3.uncertainty.use_chance_safety_stock is False
    assert cfg3.uncertainty.gamma_budget_demand == 0.0
    assert cfg3.uncertainty.gamma_budget_travel == 0.0
    assert env_kw3["use_worst_case_gamma"] is False
    assert env_kw3["deterministic_demand"] is True

    # Ablation 4: Nominal mask alpha=1.00 vs true env energy bound alpha=1.20
    env4, _, cfg4 = build_variant("ablation_4_alpha_100", preset="toy", seed=42, device="cpu")
    assert cfg4.control.alpha_energy_safety == pytest.approx(1.00)
    assert env4.env_energy_bound_alpha == pytest.approx(1.20)

    # Ablation 5: PID gains zeroed -> lambda_pid remains 0 under violation
    env5, _, cfg5 = build_variant("ablation_5_no_pid", preset="toy", seed=42, device="cpu")
    assert cfg5.control.pid_kp == 0.0
    assert cfg5.control.pid_ki == 0.0
    assert cfg5.control.pid_kd == 0.0
    env5.reset(seed=42)
    assert env5.pid.step(0.35) == 0.0


def test_greedy_and_decoupled_policy_types_and_zero_violations() -> None:
    """Greedy and Decoupled baselines must strictly obey the 6-rule physical mask."""
    env_g, pol_g, _ = build_variant("greedy", preset="toy", seed=42, device="cpu")
    assert isinstance(pol_g, GreedyNearestNeighborPolicy)
    kpis_g = evaluate_episode(env_g, pol_g, seed=42, deterministic=True)
    assert kpis_g["constraint_violations"] == 0.0
    assert kpis_g["soc_violations"] == 0.0

    env_d, pol_d, _ = build_variant("decoupled", preset="toy", seed=42, device="cpu")
    assert isinstance(pol_d, DecoupledSitingRoutingPolicy)
    kpis_d = evaluate_episode(env_d, pol_d, seed=42, deterministic=True)
    assert kpis_d["constraint_violations"] == 0.0
    assert kpis_d["soc_violations"] == 0.0


def test_pure_lagrangian_ppo_rollout_and_2epoch_update() -> None:
    """PureLagrangianPPOAgent must train cleanly for 2 epochs with relaxed masking."""
    env, agent, _ = build_variant("pure_lagrangian_ppo", preset="toy", seed=42, device="cpu")
    assert isinstance(agent, PureLagrangianPPOAgent)

    rollout_stats = agent.collect_rollout(env, n_episodes=1, seed_start=42, reward_scale=1e-3)
    assert rollout_stats["num_steps"] >= 1.0
    assert math.isfinite(rollout_stats["mean_return"])
    assert math.isfinite(rollout_stats["mean_cost"])
    assert agent.last_rollout_violations >= 0

    stats = agent.update(ppo_epochs=2, mini_batch_size=16)
    for key, val in stats.items():
        assert math.isfinite(val), f"Non-finite PPO update stat {key}={val}"
