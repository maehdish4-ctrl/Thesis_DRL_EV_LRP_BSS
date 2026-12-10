"""Chapter 4 baselines (Table 3-5) and ablation switches (H1-H4) for 2E-CL-BSCS-LIRP."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from torch import nn

from src.config import ThesisConfig, get_config
from src.graph_encoder import EVBSSActorCritic
from src.mdp_env import EVBatterySwapSMDPEnv
from src.ppo_agent import MaskablePPOAgent

__all__ = [
    "EXPERIMENT_VARIANTS",
    "DecoupledSitingRoutingPolicy",
    "GreedyNearestNeighborPolicy",
    "PureLagrangianPPOAgent",
    "UniformQueryActorCritic",
    "build_variant",
    "evaluate_episode",
    "make_ablation_config",
]

EXPERIMENT_VARIANTS: tuple[str, ...] = (
    "proposed",
    "decoupled",
    "greedy",
    "pure_lagrangian_ppo",
    "ablation_1_no_self_swap",
    "ablation_2_uniform_query",
    "ablation_3_no_ugamma",
    "ablation_4_alpha_100",
    "ablation_5_no_pid",
)


class GreedyNearestNeighborPolicy:
    """Deterministic greedy baseline operating under the identical 6-rule physical mask."""

    def __init__(self, cfg: ThesisConfig) -> None:
        self.cfg = cfg

    def select_action(
        self,
        obs: dict[str, Any],
        inst: dict[str, Any],
        deterministic: bool = True,
    ) -> tuple[int, float, float, dict[str, Any]]:
        """Select cheapest CCS during siting or nearest valid BSS during routing."""
        _ = deterministic
        valid_mask = np.asarray(obs["valid_mask"], dtype=bool)
        valid_indices = np.flatnonzero(valid_mask)
        if valid_indices.size == 0:
            raise RuntimeError("No valid actions available for GreedyNearestNeighborPolicy.")
        if valid_indices.size == 1:
            return int(valid_indices[0]), 0.0, 0.0, {}

        n_ccs = int(inst["n_ccs"])
        dist_matrix = np.asarray(inst["dist_matrix"], dtype=np.float64)
        stage_i = int(obs["stage_I"])

        if stage_i == 1:
            capex = np.asarray(inst["ccs_amortized_capex"], dtype=np.float64)
            mean_bss_dist = np.mean(dist_matrix[:n_ccs, n_ccs:], axis=1)
            scores = capex[valid_indices] + 0.01 * mean_bss_dist[valid_indices]
            chosen = int(valid_indices[int(np.argmin(scores))])
            return chosen, 0.0, 0.0, {}

        active_van = int(obs["active_van"])
        cur_node = int(obs["van_node"][active_van])
        bss_candidates = valid_indices[valid_indices >= n_ccs]
        pool = bss_candidates if bss_candidates.size > 0 else valid_indices
        dists = dist_matrix[cur_node, pool]
        chosen = int(pool[int(np.argmin(dists))])
        return chosen, 0.0, 0.0, {}


class DecoupledSitingRoutingPolicy:
    """Two-stage decoupled baseline: greedy coverage-per-CapEx siting then min-cost routing."""

    def __init__(self, cfg: ThesisConfig) -> None:
        self.cfg = cfg

    def select_action(
        self,
        obs: dict[str, Any],
        inst: dict[str, Any],
        deterministic: bool = True,
    ) -> tuple[int, float, float, dict[str, Any]]:
        """Select highest coverage-per-cost CCS in Phase 1, then min travel-shortage arc."""
        _ = deterministic
        valid_mask = np.asarray(obs["valid_mask"], dtype=bool)
        valid_indices = np.flatnonzero(valid_mask)
        if valid_indices.size == 0:
            raise RuntimeError("No valid actions available for DecoupledSitingRoutingPolicy.")
        if valid_indices.size == 1:
            return int(valid_indices[0]), 0.0, 0.0, {}

        n_ccs = int(inst["n_ccs"])
        dist_matrix = np.asarray(inst["dist_matrix"], dtype=np.float64)
        stage_i = int(obs["stage_I"])

        if stage_i == 1:
            capex = np.asarray(inst["ccs_amortized_capex"], dtype=np.float64)
            r_zone = float(self.cfg.scale.zone_capture_radius_km)
            covered_counts = np.sum(
                dist_matrix[valid_indices, n_ccs:] <= r_zone,
                axis=1,
                dtype=np.float64,
            )
            inv_mean_dist = 1.0 / (1.0 + np.mean(dist_matrix[valid_indices, n_ccs:], axis=1))
            efficiency = (covered_counts + inv_mean_dist) / np.maximum(capex[valid_indices], 1.0)
            chosen = int(valid_indices[int(np.argmax(efficiency))])
            return chosen, 0.0, 0.0, {}

        active_van = int(obs["active_van"])
        cur_node = int(obs["van_node"][active_van])
        bss_full = np.asarray(obs["bss_full"], dtype=np.float64)
        slot_cap = np.asarray(inst["bss_slot_capacity"], dtype=np.float64)

        bss_candidates = valid_indices[valid_indices >= n_ccs]
        if bss_candidates.size == 0:
            chosen = int(valid_indices[int(np.argmin(dist_matrix[cur_node, valid_indices]))])
            return chosen, 0.0, 0.0, {}

        travel_cost = 1.13 * dist_matrix[cur_node, bss_candidates]
        bss_idx = bss_candidates - n_ccs
        shortage_est = np.sum(
            np.maximum(0.0, slot_cap[bss_idx] - bss_full[bss_idx]),
            axis=1,
        )
        # Prioritize closer stations with larger replenishment deficit.
        route_score = travel_cost - 0.5 * shortage_est
        chosen = int(bss_candidates[int(np.argmin(route_score))])
        return chosen, 0.0, 0.0, {}


class UniformQueryActorCritic(nn.Module):
    """Ablation 2 wrapper: fixes stage_I to 0.5 so actor ignores dual-phase switching."""

    def __init__(self, base_model: EVBSSActorCritic) -> None:
        super().__init__()
        self.base_model = base_model

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with phase switch neutralized to uniform midpoint 0.5."""
        uniform_batch = dict(batch)
        uniform_batch["stage_I"] = torch.full_like(batch["stage_I"], 0.5)
        return self.base_model(uniform_batch)


class _LagrangianRelaxedEnvWrapper:
    """Projects invalid actions onto valid SMDP actions while adding Lagrangian penalties."""

    def __init__(self, env: EVBatterySwapSMDPEnv, violation_penalty: float) -> None:
        self._env = env
        self.violation_penalty = float(violation_penalty)
        self._last_obs: dict[str, Any] | None = None
        self.rollout_violations: int = 0

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        self._last_obs = self._env.reset(seed=seed)
        return self._last_obs

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self._last_obs is None:
            raise RuntimeError("Wrapper must be reset before step().")
        true_valid = np.asarray(self._last_obs["valid_mask"], dtype=bool)
        executed = int(action)
        violated = not bool(true_valid[executed])
        if violated:
            self.rollout_violations += 1
            executed = _project_to_nearest_valid(self._last_obs, self._env.inst, true_valid)

        obs, reward, done, info = self._env.step(executed)
        self._last_obs = obs
        if violated:
            reward = float(reward) - self.violation_penalty
        return obs, reward, done, info

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)


def _project_to_nearest_valid(
    obs: dict[str, Any],
    inst: dict[str, Any],
    true_valid: np.ndarray,
) -> int:
    """Project an infeasible Pure-Lagrangian action to the nearest physically valid node."""
    valid_indices = np.flatnonzero(true_valid)
    if valid_indices.size == 0:
        raise RuntimeError("Environment has zero valid actions for fallback projection.")
    active_van = int(obs["active_van"])
    cur_node = int(obs["van_node"][active_van])
    dist_matrix = np.asarray(inst["dist_matrix"], dtype=np.float64)
    return int(valid_indices[int(np.argmin(dist_matrix[cur_node, valid_indices]))])


class PureLagrangianPPOAgent(MaskablePPOAgent):
    """Pure Lagrangian PPO baseline without 6-rule physical masking (only phase partition)."""

    def __init__(
        self,
        cfg: ThesisConfig,
        violation_penalty: float = 50.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(cfg, **kwargs)
        self.violation_penalty = float(violation_penalty)
        self.last_rollout_violations: int = 0

    @staticmethod
    def build_phase_only_mask(obs: dict[str, Any], inst: dict[str, Any]) -> np.ndarray:
        """Allow all phase-consistent nodes (with only self-loop excluded if alternatives exist)."""
        n_ccs = int(inst["n_ccs"])
        n_bss = int(inst["n_bss"])
        n_total = n_ccs + n_bss
        mask = np.zeros(n_total, dtype=bool)
        stage_i = int(obs["stage_I"])

        if stage_i == 1:
            mask[:n_ccs] = True
            return mask

        active_van = int(obs["active_van"])
        cur_node = int(obs["van_node"][active_van])
        origin_ccs = int(obs.get("van_origin_ccs", inst["van_origin_ccs"])[active_van])
        mask[n_ccs:] = True
        mask[origin_ccs] = True
        if np.sum(mask) > 1:
            mask[cur_node] = False
        return mask

    def select_action(
        self,
        obs: dict[str, Any],
        inst: dict[str, Any],
        deterministic: bool = False,
    ) -> tuple[int, float, float, dict[str, torch.Tensor]]:
        """Select action using relaxed phase-only mask instead of 6-rule feasibility mask."""
        relaxed_obs = dict(obs)
        relaxed_obs["valid_mask"] = self.build_phase_only_mask(obs, inst)
        return super().select_action(relaxed_obs, inst, deterministic=deterministic)

    def collect_rollout(
        self,
        env: EVBatterySwapSMDPEnv,
        n_episodes: int = 2,
        seed_start: int = 42,
        reward_scale: float = 1e-3,
    ) -> dict[str, float]:
        """Collect rollout while projecting infeasible samples and applying violation penalty."""
        proxy_env = _LagrangianRelaxedEnvWrapper(env, violation_penalty=self.violation_penalty)
        stats = super().collect_rollout(
            proxy_env,  # type: ignore[arg-type]
            n_episodes=n_episodes,
            seed_start=seed_start,
            reward_scale=reward_scale,
        )
        self.last_rollout_violations = proxy_env.rollout_violations
        return stats


def make_ablation_config(
    variant: str,
    preset: str = "small",
    seed: int = 42,
) -> tuple[ThesisConfig, dict[str, Any]]:
    """Create a locked ThesisConfig and environment kwargs for any Table 3-5 variant."""
    if variant not in EXPERIMENT_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}. Expected one of {EXPERIMENT_VARIANTS}.")

    cfg = get_config(preset=preset, seed=seed)
    env_kwargs: dict[str, Any] = {
        "use_worst_case_gamma": False,
        "env_energy_bound_alpha": None,
        "deterministic_demand": False,
    }

    if variant == "ablation_1_no_self_swap":
        cfg.control = replace(cfg.control, enable_self_swap=False)
    elif variant == "ablation_3_no_ugamma":
        cfg.battery = replace(cfg.battery, beta_backup_margin=0.0)
        cfg.uncertainty = replace(
            cfg.uncertainty,
            gamma_budget_demand=0.0,
            gamma_budget_travel=0.0,
            use_chance_safety_stock=False,
        )
        env_kwargs["use_worst_case_gamma"] = False
        env_kwargs["deterministic_demand"] = True
    elif variant == "ablation_4_alpha_100":
        cfg.control = replace(cfg.control, alpha_energy_safety=1.00)
        env_kwargs["env_energy_bound_alpha"] = 1.20
    elif variant == "ablation_5_no_pid":
        cfg.control = replace(cfg.control, pid_kp=0.0, pid_ki=0.0, pid_kd=0.0)

    return cfg, env_kwargs


def build_variant(
    variant: str,
    preset: str = "small",
    seed: int = 42,
    device: torch.device | str | None = None,
) -> tuple[EVBatterySwapSMDPEnv, Any, ThesisConfig]:
    """Instantiate paired environment and baseline/ablation policy for the named variant."""
    torch.manual_seed(seed)
    cfg, env_kwargs = make_ablation_config(variant=variant, preset=preset, seed=seed)
    env = EVBatterySwapSMDPEnv(cfg, **env_kwargs)

    if variant == "greedy":
        policy: Any = GreedyNearestNeighborPolicy(cfg)
    elif variant == "decoupled":
        policy = DecoupledSitingRoutingPolicy(cfg)
    elif variant == "pure_lagrangian_ppo":
        policy = PureLagrangianPPOAgent(cfg, device=device)
    elif variant == "ablation_2_uniform_query":
        agent = MaskablePPOAgent(cfg, device=device)
        agent.policy = UniformQueryActorCritic(agent.policy).to(agent.device)  # type: ignore[assignment]
        agent.optimizer = torch.optim.Adam(agent.policy.parameters(), lr=3e-4, eps=1e-5)
        policy = agent
    else:
        policy = MaskablePPOAgent(cfg, device=device)

    return env, policy, cfg


def evaluate_episode(
    env: EVBatterySwapSMDPEnv,
    policy: Any,
    seed: int = 1000,
    deterministic: bool = True,
) -> dict[str, float]:
    """Run one complete evaluation episode and return standardized thesis KPIs."""
    obs = env.reset(seed=seed)
    done = False
    cum_cost = 0.0
    empty_km = 0.0
    total_km = 0.0
    stockouts = 0.0
    self_swaps = 0.0
    max_sigma_t = 0.0
    soc_violations = 0.0
    constraint_violations = 0.0
    policy_inference_sec = 0.0
    completed = 1.0
    steps = 0

    while not done:
        t_inf0 = time.perf_counter()
        action, _, _, _ = policy.select_action(obs, env.inst, deterministic=deterministic)
        policy_inference_sec += max(0.0, time.perf_counter() - t_inf0)
        true_valid = np.asarray(obs["valid_mask"], dtype=bool)
        executed = int(action)
        if not bool(true_valid[executed]):
            constraint_violations += 1.0
            executed = _project_to_nearest_valid(obs, env.inst, true_valid)

        k = int(obs["active_van"])
        from_node = int(obs["van_node"][k])
        loaded_packs = int(np.sum(obs["van_full"][k]) + np.sum(obs["van_empty"][k]))
        arc_km = (
            float(env.inst["dist_matrix"][from_node, executed])
            if int(obs["stage_I"]) == 0
            else 0.0
        )

        try:
            obs, _, done, info = env.step(executed)
        except AssertionError as exc:
            if "Energy survival violated" in str(exc):
                soc_violations += 1.0
                completed = 0.0
                # Charge remaining unserved macro-clock costs + stranding penalty so an
                # aborted Ablation 4 trial never appears artificially cheaper than a full run.
                horizon_min = env.cfg.control.horizon_hours * 60.0
                rem_cost, rem_stockouts = env.advance_remaining_horizon(horizon_min)
                cum_cost += rem_cost + 500.0
                stockouts += float(rem_stockouts)
                break
            raise

        steps += 1
        total_km += arc_km
        if loaded_packs == 0:
            empty_km += arc_km
        cum_cost = float(info.get("cum_cost", cum_cost))
        stockouts = float(info.get("total_stockouts", stockouts))
        self_swaps = float(info.get("total_self_swaps", self_swaps))
        max_sigma_t = max(max_sigma_t, float(info.get("sigma_t", 0.0)))

    return {
        "cum_cost": cum_cost,
        "empty_km": empty_km,
        "total_km": total_km,
        "stockouts": stockouts,
        "self_swaps": self_swaps,
        "max_sigma_t": max_sigma_t,
        "soc_violations": soc_violations,
        "constraint_violations": constraint_violations,
        "policy_inference_sec": policy_inference_sec,
        "completed": completed,
        "steps": float(steps),
    }
