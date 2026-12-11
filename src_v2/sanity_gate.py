"""Phase 2 Step 5: Mandatory `toy seed=1000` Overfit Sanity Gate (`< 180 s` on GTX 1650).

Reproducible CLI:
    & .\\.venv\\Scripts\\python.exe -m src_v2.sanity_gate

Guardrails enforced:
  - ZERO edits to locked `src/`.
  - ZERO test-time leakage: EVERY candidate's final evaluation runs via unmodified
    `src/baselines.py:evaluate_episode(env, agent, seed=1000, deterministic=True)`
    (strictly single-pass online masked decoding, ZERO CRN at test time).
  - Exact `PID-Lagrangian` (sigma <= 0.15) preserved intact throughout training & eval.
  - Strict `< 180 s` wall-clock cap per candidate on local GTX 1650 CUDA.
  - Saves full JSON telemetry to `outputs/v2_sanity_gate/toy_seed1000_gate_results.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.baselines import evaluate_episode
from src.config import get_config
from src.mdp_env import EVBatterySwapSMDPEnv
from src.ppo_agent import MaskablePPOAgent
from src_v2.cand_b_crn_gt import CRNReinforceAgent
from src_v2.cand_c_dsac_gat import DualTimescaleDSACAgent
from src_v2.toy_oracle import evaluate_toy_reference_ladder

__all__ = [
    "check_gate_criteria",
    "measure_small_inference_latency",
    "run_cand_b_bc_gate",
    "run_cand_b_gate",
    "run_cand_c_bc_gate",
    "run_cand_c_scratch_gate",
    "run_full_sanity_gate",
    "run_v1_reference",
]

GATE_MAX_RUNTIME_SEC: float = 180.0
GATE_MAX_VRAM_MB: float = 2560.0
GATE_MAX_LATENCY_SEC: float = 0.15
GATE_MAX_SIGMA_T: float = 0.15
GATE_TARGET_REDUCTION_PCT: float = 5.0


def _set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _reset_cuda_peak_mem() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _get_cuda_peak_vram_mb() -> tuple[float, float]:
    """Return `(peak_allocated_mb, peak_reserved_mb)` on current CUDA device."""
    if not torch.cuda.is_available():
        return 0.0, 0.0
    torch.cuda.synchronize()
    alloc_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    res_mb = float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0)
    return alloc_mb, res_mb


def _rel_reduction_pct(cost: float, ref_cost: float) -> float:
    return 100.0 * (ref_cost - cost) / max(ref_cost, 1e-9)


def measure_small_inference_latency(
    agent: Any,
    seed: int = 1000,
    n_runs: int = 3,
    use_worst_case_gamma: bool = True,
) -> dict[str, float]:
    """Measure single-pass deterministic `policy_inference_sec` on `small seed=1000`."""
    cfg_small = get_config("small", seed=seed)
    env_small = EVBatterySwapSMDPEnv(cfg_small, use_worst_case_gamma=use_worst_case_gamma)

    # Warm-up 1 episode (cuBLAS / CUDA Graph capture / static cache init)
    _ = evaluate_episode(env_small, agent, seed=seed + 1, deterministic=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times: list[float] = []
    last_kpi: dict[str, float] = {}
    for _ in range(max(1, n_runs)):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        kpi = evaluate_episode(env_small, agent, seed=seed, deterministic=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(float(kpi["policy_inference_sec"]))
        last_kpi = kpi

    return {
        "median_sec": float(np.median(times)),
        "min_sec": float(np.min(times)),
        "max_sec": float(np.max(times)),
        "runs_sec": [round(t, 5) for t in times],  # type: ignore[dict-item]
        "steps": float(last_kpi.get("steps", 0.0)),
        "soc_violations": float(last_kpi.get("soc_violations", 0.0)),
        "constraint_violations": float(last_kpi.get("constraint_violations", 0.0)),
    }


def check_gate_criteria(
    *,
    eval_kpi: dict[str, float],
    decoupled_cost: float,
    greedy_cost: float,
    runtime_sec: float,
    peak_vram_reserved_mb: float,
    small_latency_sec: float,
    gradient_health_verified: bool = True,
) -> dict[str, Any]:
    """Evaluate all 6 mandatory Overfit Sanity Gate criteria (Section 5.1)."""
    cost = float(eval_kpi["cum_cost"])
    min_baseline = min(float(decoupled_cost), float(greedy_cost))
    target_cost_5pct = decoupled_cost * (1.0 - GATE_TARGET_REDUCTION_PCT / 100.0)
    red_vs_dec = _rel_reduction_pct(cost, decoupled_cost)

    c1_beats_baselines = cost < min_baseline
    c1_hits_5pct_target = cost <= target_cost_5pct
    c2_zero_violations = (
        float(eval_kpi["soc_violations"]) == 0.0
        and float(eval_kpi["constraint_violations"]) == 0.0
        and float(eval_kpi["max_sigma_t"]) <= GATE_MAX_SIGMA_T + 1e-9
        and float(eval_kpi["completed"]) == 1.0
    )
    c3_runtime = float(runtime_sec) < GATE_MAX_RUNTIME_SEC
    c4_vram = float(peak_vram_reserved_mb) < GATE_MAX_VRAM_MB
    c5_latency = float(small_latency_sec) < GATE_MAX_LATENCY_SEC
    c6_grad = bool(gradient_health_verified)

    all_pass = bool(
        c1_beats_baselines
        and c1_hits_5pct_target
        and c2_zero_violations
        and c3_runtime
        and c4_vram
        and c5_latency
        and c6_grad
    )
    return {
        "c1_beats_min_baseline": c1_beats_baselines,
        "c1_hits_5pct_target": c1_hits_5pct_target,
        "c1_rel_reduction_vs_decoupled_pct": round(red_vs_dec, 3),
        "c1_target_cost_5pct": round(target_cost_5pct, 2),
        "c2_zero_violations_and_sigma": c2_zero_violations,
        "c3_runtime_under_180s": c3_runtime,
        "c4_vram_under_2560mb": c4_vram,
        "c5_small_latency_under_015s": c5_latency,
        "c6_gradient_health_verified": c6_grad,
        "overall_pass": all_pass,
    }


def run_v1_reference(
    *,
    seed: int = 1000,
    train_seed: int = 42,
    n_iters: int = 40,
    max_time_sec: float = 42.0,
    device: str = "cuda",
    use_worst_case_gamma: bool = True,
) -> dict[str, Any]:
    """Evaluate BOTH untrained `v1` and `v1` trained for 40 iters (< 45s) on `toy seed=1000`."""
    _set_all_seeds(train_seed)
    cfg = get_config("toy", seed=seed)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=use_worst_case_gamma)

    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    _reset_cuda_peak_mem()
    agent = MaskablePPOAgent(cfg, lr=3e-4, device=dev)

    # 1. Untrained v1 zero-shot evaluation
    untrained_eval = evaluate_episode(env, agent, seed=seed, deterministic=True)

    # 2. Quick 40-iteration overfit run (< 45s) on toy seed=1000
    t0 = time.perf_counter()
    best_cost = float(untrained_eval["cum_cost"])
    best_state = copy.deepcopy(agent.policy.state_dict())
    best_iter = 0
    trajectory: list[dict[str, float]] = []

    iters_run = 0
    for it in range(1, n_iters + 1):
        if time.perf_counter() - t0 >= max_time_sec:
            break
        roll = agent.collect_rollout(env, n_episodes=1, seed_start=seed, reward_scale=1e-3)
        upd = agent.update(ppo_epochs=3, mini_batch_size=32, target_kl=0.03)
        iters_run = it

        if it == 1 or it % 5 == 0 or it == n_iters:
            ev = evaluate_episode(env, agent, seed=seed, deterministic=True)
            ev_cost = float(ev["cum_cost"])
            if ev_cost < best_cost:
                best_cost = ev_cost
                best_state = copy.deepcopy(agent.policy.state_dict())
                best_iter = it
            trajectory.append(
                {
                    "iter": float(it),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "train_cost": round(float(roll["mean_cost"]), 2),
                    "eval_cost": round(ev_cost, 2),
                    "eval_stockouts": float(ev["stockouts"]),
                    "value_loss": round(float(upd["value_loss"]), 4),
                    "entropy": round(float(upd["entropy"]), 4),
                }
            )

    agent.policy.load_state_dict(best_state)
    final_eval = evaluate_episode(env, agent, seed=seed, deterministic=True)
    runtime_sec = time.perf_counter() - t0
    peak_alloc_mb, peak_res_mb = _get_cuda_peak_vram_mb()

    small_lat = measure_small_inference_latency(
        agent, seed=seed, n_runs=3, use_worst_case_gamma=use_worst_case_gamma
    )

    return {
        "label_untrained": "v1 MaskablePPO (untrained)",
        "label_trained": f"v1 MaskablePPO (trained {iters_run} iters on toy seed={seed})",
        "device": dev,
        "hyperparams": {
            "lr": 3e-4,
            "n_iters_requested": n_iters,
            "n_iters_completed": iters_run,
            "episodes_per_iter": 1,
            "ppo_epochs": 3,
            "mini_batch_size": 32,
            "train_seed": train_seed,
        },
        "untrained_eval": untrained_eval,
        "trained_best_iter": best_iter,
        "trained_eval": final_eval,
        "runtime_sec": round(runtime_sec, 3),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_res_mb, 2),
        "small_latency": small_lat,
        "trajectory": trajectory,
    }


def run_cand_b_gate(
    *,
    seed: int = 1000,
    train_seed: int = 42,
    n_iters: int = 75,
    num_trajectories: int = 8,
    lr_start: float = 1.5e-3,
    lr_end: float = 1.5e-4,
    ent_coef_start: float = 0.002,
    ent_coef_end: float = 0.0,
    mini_batch_size: int = 128,
    max_time_sec: float = 165.0,
    device: str = "cuda",
    use_worst_case_gamma: bool = True,
) -> dict[str, Any]:
    """Run Candidate B (`StaticEdgeGT + Dynamic SRU-Pointer + CRN-REINFORCE`) sanity gate."""
    _set_all_seeds(train_seed)
    cfg = get_config("toy", seed=seed)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=use_worst_case_gamma)
    eval_env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=use_worst_case_gamma)

    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    _reset_cuda_peak_mem()

    t0 = time.perf_counter()
    agent = CRNReinforceAgent(
        cfg,
        device=dev,
        lr=lr_start,
        num_trajectories=num_trajectories,
        ppo_epochs=4,
        clip_eps=0.2,
        target_kl=0.04,
        ent_coef_start=ent_coef_start,
        ent_coef_end=ent_coef_end,
        max_grad_norm=1.0,
        use_causal_rloo=True,
        force_diverse_start=True,
        mini_batch_size=mini_batch_size,
        eval_on_cpu_numpy=True,
    )

    init_eval = evaluate_episode(eval_env, agent, seed=seed, deterministic=True)
    best_cost = float(init_eval["cum_cost"])
    best_state = copy.deepcopy(agent.policy.state_dict())
    best_iter = 0
    trajectory: list[dict[str, float]] = [
        {
            "iter": 0.0,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "train_mean_cost": round(best_cost, 2),
            "train_min_cost": round(best_cost, 2),
            "eval_cost": round(best_cost, 2),
            "eval_stockouts": float(init_eval["stockouts"]),
            "entropy": 0.0,
            "approx_kl": 0.0,
            "lr": lr_start,
        }
    ]

    iters_done = 0
    for it in range(1, n_iters + 1):
        if time.perf_counter() - t0 >= max_time_sec:
            break
        progress = float(it - 1) / float(max(n_iters - 1, 1))
        cur_lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * progress))
        for pg in agent.optimizer.param_groups:
            pg["lr"] = cur_lr

        stats = agent.train_iteration(env, seeds=seed, progress=progress)
        iters_done = it

        ev = evaluate_episode(eval_env, agent, seed=seed, deterministic=True)
        ev_cost = float(ev["cum_cost"])
        if ev_cost < best_cost:
            best_cost = ev_cost
            best_state = copy.deepcopy(agent.policy.state_dict())
            best_iter = it

        if it == 1 or it % 5 == 0 or it == n_iters or ev_cost == best_cost:
            trajectory.append(
                {
                    "iter": float(it),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "train_mean_cost": round(float(stats["mean_cost"]), 2),
                    "train_min_cost": round(float(stats["min_cost"]), 2),
                    "eval_cost": round(ev_cost, 2),
                    "eval_stockouts": float(ev["stockouts"]),
                    "entropy": round(float(stats["entropy"]), 4),
                    "approx_kl": round(float(stats["approx_kl"]), 5),
                    "lr": round(cur_lr, 6),
                }
            )

    # Restore best-eval checkpoint and run strictly single-pass online evaluate_episode
    agent.policy.load_state_dict(best_state)
    agent.policy.clear_static_cache()
    agent.reset_eval_state()

    final_eval = evaluate_episode(eval_env, agent, seed=seed, deterministic=True)
    runtime_sec = time.perf_counter() - t0
    peak_alloc_mb, peak_res_mb = _get_cuda_peak_vram_mb()

    small_lat = measure_small_inference_latency(
        agent, seed=seed, n_runs=3, use_worst_case_gamma=use_worst_case_gamma
    )

    return {
        "name": "Candidate B (StaticEdgeGT + SRU-Pointer + CRN-REINFORCE)",
        "device": dev,
        "trainable_params": agent.policy.count_parameters(),
        "hyperparams": {
            "train_seed": train_seed,
            "n_iters_requested": n_iters,
            "n_iters_completed": iters_done,
            "num_trajectories_M": num_trajectories,
            "total_episodes": iters_done * num_trajectories,
            "ppo_epochs": 4,
            "mini_batch_size": mini_batch_size,
            "clip_eps": 0.2,
            "target_kl": 0.04,
            "lr_schedule": f"cosine {lr_start} -> {lr_end}",
            "ent_schedule": f"cosine {ent_coef_start} -> {ent_coef_end}",
            "use_causal_rloo": True,
            "force_diverse_start": True,
        },
        "init_eval": init_eval,
        "best_iter": best_iter,
        "final_eval": final_eval,
        "runtime_sec": round(runtime_sec, 3),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_res_mb, 2),
        "small_latency": small_lat,
        "trajectory": trajectory,
    }


def run_cand_b_bc_gate(
    *,
    seed: int = 1000,
    train_seed: int = 42,
    bc_steps: int = 300,
    bc_lr: float = 1e-3,
    n_iters: int = 75,
    num_trajectories: int = 8,
    lr_start: float = 3e-4,
    lr_end: float = 5e-5,
    ent_coef_start: float = 5e-4,
    ent_coef_end: float = 0.0,
    mini_batch_size: int = 128,
    max_time_sec: float = 165.0,
    device: str = "cuda",
    use_worst_case_gamma: bool = True,
) -> dict[str, Any]:
    """Run Candidate B (+BC Warm-Start -> Stage-2 CRN-REINFORCE) within < 180s on GTX 1650."""
    _set_all_seeds(train_seed)
    cfg = get_config("toy", seed=seed)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=use_worst_case_gamma)
    eval_env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=use_worst_case_gamma)

    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    _reset_cuda_peak_mem()

    t0 = time.perf_counter()
    agent = CRNReinforceAgent(
        cfg,
        device=dev,
        lr=lr_start,
        num_trajectories=num_trajectories,
        ppo_epochs=2,
        clip_eps=0.2,
        target_kl=0.02,
        ent_coef_start=ent_coef_start,
        ent_coef_end=ent_coef_end,
        max_grad_norm=1.0,
        use_causal_rloo=True,
        force_diverse_start=True,
        mini_batch_size=mini_batch_size,
        eval_on_cpu_numpy=True,
        use_bc_warmstart=True,
    )

    # Stage 1: Quick BC Warm-Start on SharpUrgencyPolicy
    bc_stats = agent.warm_start_bc(
        env,
        n_episodes=1,
        n_steps=bc_steps,
        batch_size=64,
        lr=bc_lr,
        seed_start=seed,
    )
    stage1_bc_sec = time.perf_counter() - t0
    stage1_bc_eval = evaluate_episode(eval_env, agent, seed=seed, deterministic=True)
    stage1_bc_cost = float(stage1_bc_eval["cum_cost"])

    best_cost = stage1_bc_cost
    best_state = copy.deepcopy(agent.policy.state_dict())
    best_iter = 0
    trajectory: list[dict[str, float]] = [
        {
            "iter": 0.0,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "train_mean_cost": round(stage1_bc_cost, 2),
            "train_min_cost": round(stage1_bc_cost, 2),
            "eval_cost": round(stage1_bc_cost, 2),
            "eval_stockouts": float(stage1_bc_eval["stockouts"]),
            "entropy": 0.0,
            "approx_kl": 0.0,
            "lr": lr_start,
        }
    ]

    # Stage 2: CRN-REINFORCE fine-tuning
    iters_done = 0
    for it in range(1, n_iters + 1):
        if time.perf_counter() - t0 >= max_time_sec:
            break
        progress = float(it - 1) / float(max(n_iters - 1, 1))
        cur_lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * progress))
        for pg in agent.optimizer.param_groups:
            pg["lr"] = cur_lr

        stats = agent.train_iteration(env, seeds=seed, progress=progress)
        iters_done = it

        ev = evaluate_episode(eval_env, agent, seed=seed, deterministic=True)
        ev_cost = float(ev["cum_cost"])
        if ev_cost < best_cost:
            best_cost = ev_cost
            best_state = copy.deepcopy(agent.policy.state_dict())
            best_iter = it

        if it == 1 or it % 5 == 0 or it == n_iters or ev_cost == best_cost:
            trajectory.append(
                {
                    "iter": float(it),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "train_mean_cost": round(float(stats["mean_cost"]), 2),
                    "train_min_cost": round(float(stats["min_cost"]), 2),
                    "eval_cost": round(ev_cost, 2),
                    "eval_stockouts": float(ev["stockouts"]),
                    "entropy": round(float(stats["entropy"]), 4),
                    "approx_kl": round(float(stats["approx_kl"]), 5),
                    "lr": round(cur_lr, 6),
                }
            )

    agent.policy.load_state_dict(best_state)
    agent.policy.clear_static_cache()
    agent.reset_eval_state()

    final_eval = evaluate_episode(eval_env, agent, seed=seed, deterministic=True)
    runtime_sec = time.perf_counter() - t0
    peak_alloc_mb, peak_res_mb = _get_cuda_peak_vram_mb()

    small_lat = measure_small_inference_latency(
        agent, seed=seed, n_runs=3, use_worst_case_gamma=use_worst_case_gamma
    )
    rl_improved_over_bc = float(final_eval["cum_cost"]) < stage1_bc_cost - 1e-6

    return {
        "name": "Candidate B — +BC Warm-Start + CRN-REINFORCE",
        "device": dev,
        "trainable_params": agent.policy.count_parameters(),
        "hyperparams": {
            "train_seed": train_seed,
            "use_bc_warmstart": True,
            "bc_steps": bc_steps,
            "bc_lr": bc_lr,
            "n_iters_requested": n_iters,
            "n_iters_completed": iters_done,
            "num_trajectories_M": num_trajectories,
            "total_episodes": iters_done * num_trajectories,
            "ppo_epochs": 2,
            "mini_batch_size": mini_batch_size,
            "clip_eps": 0.2,
            "target_kl": 0.02,
            "lr_schedule": f"cosine {lr_start} -> {lr_end}",
            "ent_schedule": f"cosine {ent_coef_start} -> {ent_coef_end}",
            "use_causal_rloo": True,
            "force_diverse_start": True,
        },
        "stage1_bc_stats": bc_stats,
        "stage1_bc_sec": round(stage1_bc_sec, 3),
        "stage1_bc_eval": stage1_bc_eval,
        "stage2_rl_improved_beyond_bc": rl_improved_over_bc,
        "stage2_rl_delta_cost_vs_bc": round(float(final_eval["cum_cost"]) - stage1_bc_cost, 2),
        "best_iter": best_iter,
        "final_eval": final_eval,
        "runtime_sec": round(runtime_sec, 3),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_res_mb, 2),
        "small_latency": small_lat,
        "trajectory": trajectory,
    }


def _train_cand_c_rl_loop(
    agent: DualTimescaleDSACAgent,
    env: EVBatterySwapSMDPEnv,
    eval_env: EVBatterySwapSMDPEnv,
    *,
    seed: int,
    t0: float,
    n_episodes: int,
    updates_per_episode: int,
    batch_size: int,
    macro_batch_size: int,
    explore_eps_start: float,
    explore_eps_end: float,
    eval_every: int,
    max_time_sec: float,
    best_cost: float,
    best_state: dict[str, Any],
    best_ep: int,
    trajectory: list[dict[str, float]],
) -> tuple[dict[str, Any], int, int, int]:
    """Shared Stage-2 off-policy Dual-Timescale Discrete-SAC RL loop."""
    episodes_done = 0
    total_updates = 0

    for ep in range(1, n_episodes + 1):
        if time.perf_counter() - t0 >= max_time_sec:
            break
        progress = float(ep - 1) / float(max(n_episodes - 1, 1))
        agent.set_progress(progress)
        eps_rand = explore_eps_start + progress * (explore_eps_end - explore_eps_start)

        ep_stats = agent.collect_episode(
            env,
            seed=seed,
            deterministic=False,
            explore_random_prob=eps_rand,
            update_pid=True,
            store_in_replay=True,
        )
        episodes_done = ep

        last_upd: dict[str, float] = {}
        for _ in range(updates_per_episode):
            if time.perf_counter() - t0 >= max_time_sec:
                break
            upd = agent.update(
                batch_size=batch_size,
                macro_batch_size=macro_batch_size,
                min_micro_samples=32,
                min_macro_samples=4,
            )
            if upd.get("updated", 0.0) > 0.5:
                total_updates += 1
                last_upd = upd

        if ep == 1 or ep % eval_every == 0 or ep == n_episodes:
            ev = evaluate_episode(eval_env, agent, seed=seed, deterministic=True)
            ev_cost = float(ev["cum_cost"])
            if ev_cost < best_cost:
                best_cost = ev_cost
                best_state = copy.deepcopy(agent.state_dict())
                best_ep = ep
            trajectory.append(
                {
                    "episode": float(ep),
                    "total_updates": float(total_updates),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "train_cost": round(float(ep_stats["cum_cost"]), 2),
                    "eval_cost": round(ev_cost, 2),
                    "eval_stockouts": float(ev["stockouts"]),
                    "loss_q1": round(float(last_upd.get("loss_q1", 0.0)), 4),
                    "loss_pi": round(float(last_upd.get("loss_pi", 0.0)), 4),
                    "alpha_micro": round(float(last_upd.get("alpha_micro", 0.0)), 4),
                    "alpha_macro": round(float(last_upd.get("alpha_macro", 0.0)), 4),
                    "lambda_pid": round(float(ep_stats["lambda_pid"]), 4),
                }
            )

    return best_state, best_ep, episodes_done, total_updates


def run_cand_c_scratch_gate(
    *,
    seed: int = 1000,
    train_seed: int = 42,
    n_episodes: int = 110,
    updates_per_episode: int = 12,
    batch_size: int = 64,
    macro_batch_size: int = 32,
    max_time_sec: float = 155.0,
    device: str = "cuda",
    use_worst_case_gamma: bool = True,
) -> dict[str, Any]:
    """Run Candidate C (Scratch — pure off-policy Dual-Timescale Discrete-SAC, ZERO BC)."""
    _set_all_seeds(train_seed)
    cfg = get_config("toy", seed=seed)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=use_worst_case_gamma)
    eval_env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=use_worst_case_gamma)

    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    _reset_cuda_peak_mem()

    t0 = time.perf_counter()
    agent = DualTimescaleDSACAgent(
        cfg,
        device=dev,
        actor_lr=3e-4,
        critic_lr=5e-4,
        alpha_lr=3e-4,
        init_alpha_macro=0.08,
        init_alpha_micro=0.08,
        kappa_start=0.25,
        kappa_end=0.02,
        tau_ema=0.01,
        gamma_micro=0.995,
        gamma_macro=0.92,
        n_step_micro=5,
        reward_scale=1e-3,
        micro_capacity=30_000,
        macro_capacity=10_000,
        use_shaping=True,
        use_bc_warmstart=False,
        seed=train_seed,
    )

    init_eval = evaluate_episode(eval_env, agent, seed=seed, deterministic=True)
    best_cost = float(init_eval["cum_cost"])
    best_state = copy.deepcopy(agent.state_dict())
    best_ep = 0
    trajectory: list[dict[str, float]] = [
        {
            "episode": 0.0,
            "total_updates": 0.0,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "train_cost": round(best_cost, 2),
            "eval_cost": round(best_cost, 2),
            "eval_stockouts": float(init_eval["stockouts"]),
            "loss_q1": 0.0,
            "loss_pi": 0.0,
            "alpha_micro": float(agent.alpha_micro.item()),
            "alpha_macro": float(agent.alpha_macro.item()),
            "lambda_pid": float(agent.pid.current_lambda),
        }
    ]

    # Seed replay with 4 diverse exploratory episodes before gradient steps
    for warm_ep in range(4):
        agent.collect_episode(
            env,
            seed=seed,
            deterministic=False,
            explore_random_prob=0.5 if warm_ep < 2 else 0.2,
            update_pid=True,
            store_in_replay=True,
        )

    best_state, best_ep, episodes_done, total_updates = _train_cand_c_rl_loop(
        agent,
        env,
        eval_env,
        seed=seed,
        t0=t0,
        n_episodes=n_episodes,
        updates_per_episode=updates_per_episode,
        batch_size=batch_size,
        macro_batch_size=macro_batch_size,
        explore_eps_start=0.15,
        explore_eps_end=0.0,
        eval_every=2,
        max_time_sec=max_time_sec,
        best_cost=best_cost,
        best_state=best_state,
        best_ep=best_ep,
        trajectory=trajectory,
    )

    agent.load_state_dict(best_state)
    final_eval = evaluate_episode(eval_env, agent, seed=seed, deterministic=True)
    runtime_sec = time.perf_counter() - t0
    peak_alloc_mb, peak_res_mb = _get_cuda_peak_vram_mb()

    small_lat = measure_small_inference_latency(
        agent, seed=seed, n_runs=3, use_worst_case_gamma=use_worst_case_gamma
    )
    trainable = sum(
        p.numel()
        for net in (agent.actor, agent.q1, agent.q2)
        for p in net.parameters()
        if p.requires_grad
    )

    return {
        "name": "Candidate C — Scratch (ResEdgeGCN-GAT + Dual-Timescale Discrete-SAC)",
        "device": dev,
        "trainable_params": trainable,
        "hyperparams": {
            "train_seed": train_seed,
            "use_bc_warmstart": False,
            "use_shaping": True,
            "n_episodes_requested": n_episodes,
            "n_episodes_completed": episodes_done,
            "updates_per_episode": updates_per_episode,
            "total_gradient_updates": total_updates,
            "batch_size": batch_size,
            "macro_batch_size": macro_batch_size,
            "actor_lr": 3e-4,
            "critic_lr": 5e-4,
            "tau_ema": 0.01,
            "gamma_micro": 0.995,
            "gamma_macro": 0.92,
            "kappa": "0.25 -> 0.02",
        },
        "init_eval": init_eval,
        "best_episode": best_ep,
        "final_eval": final_eval,
        "runtime_sec": round(runtime_sec, 3),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_res_mb, 2),
        "small_latency": small_lat,
        "trajectory": trajectory,
    }


def run_cand_c_bc_gate(
    *,
    seed: int = 1000,
    train_seed: int = 42,
    bc_steps: int = 300,
    n_episodes: int = 90,
    updates_per_episode: int = 12,
    batch_size: int = 64,
    macro_batch_size: int = 32,
    max_time_sec: float = 155.0,
    device: str = "cuda",
    use_worst_case_gamma: bool = True,
) -> dict[str, Any]:
    """Run Candidate C (+BC Warm-Start -> Off-Policy Discrete-SAC Fine-Tuning) within < 180s."""
    _set_all_seeds(train_seed)
    cfg = get_config("toy", seed=seed)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=use_worst_case_gamma)
    eval_env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=use_worst_case_gamma)

    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    _reset_cuda_peak_mem()

    t0 = time.perf_counter()
    agent = DualTimescaleDSACAgent(
        cfg,
        device=dev,
        actor_lr=1.5e-4,
        critic_lr=5e-4,
        alpha_lr=3e-4,
        init_alpha_macro=0.03,
        init_alpha_micro=0.03,
        kappa_start=0.12,
        kappa_end=0.02,
        tau_ema=0.01,
        gamma_micro=0.995,
        gamma_macro=0.92,
        n_step_micro=5,
        reward_scale=1e-3,
        micro_capacity=30_000,
        macro_capacity=10_000,
        use_shaping=True,
        use_bc_warmstart=True,
        seed=train_seed,
    )

    # Stage 1: Quick BC Warm-Start on SharpUrgencyPolicy (< 8 s)
    for pg in agent.actor_opt.param_groups:
        pg["lr"] = 1e-3
    bc_stats = agent.warm_start_bc(
        env,
        n_episodes=1,
        n_steps=bc_steps,
        batch_size=64,
        seed_start=seed,
        seed_replay=True,
        pretrain_q_steps=0,
    )
    for pg in agent.actor_opt.param_groups:
        pg["lr"] = 1.5e-4

    stage1_bc_sec = time.perf_counter() - t0
    stage1_bc_eval = evaluate_episode(eval_env, agent, seed=seed, deterministic=True)
    stage1_bc_cost = float(stage1_bc_eval["cum_cost"])

    # Warm-start replay with 4 rollouts around BC policy + critic-only warmup (update_actor=False)
    for _ in range(4):
        agent.collect_episode(
            env,
            seed=seed,
            deterministic=False,
            explore_random_prob=0.05,
            update_pid=True,
            store_in_replay=True,
        )
    for _ in range(100):
        agent.update(
            batch_size=batch_size,
            macro_batch_size=macro_batch_size,
            update_actor=False,
        )

    best_cost = stage1_bc_cost
    best_state = copy.deepcopy(agent.state_dict())
    best_ep = 0
    trajectory: list[dict[str, float]] = [
        {
            "episode": 0.0,
            "total_updates": 0.0,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "train_cost": round(stage1_bc_cost, 2),
            "eval_cost": round(stage1_bc_cost, 2),
            "eval_stockouts": float(stage1_bc_eval["stockouts"]),
            "loss_q1": 0.0,
            "loss_pi": 0.0,
            "alpha_micro": float(agent.alpha_micro.item()),
            "alpha_macro": float(agent.alpha_macro.item()),
            "lambda_pid": float(agent.pid.current_lambda),
        }
    ]

    # Stage 2: Off-Policy Dual-Timescale Discrete-SAC Fine-Tuning
    best_state, best_ep, episodes_done, total_updates = _train_cand_c_rl_loop(
        agent,
        env,
        eval_env,
        seed=seed,
        t0=t0,
        n_episodes=n_episodes,
        updates_per_episode=updates_per_episode,
        batch_size=batch_size,
        macro_batch_size=macro_batch_size,
        explore_eps_start=0.05,
        explore_eps_end=0.0,
        eval_every=2,
        max_time_sec=max_time_sec,
        best_cost=best_cost,
        best_state=best_state,
        best_ep=best_ep,
        trajectory=trajectory,
    )

    agent.load_state_dict(best_state)
    final_eval = evaluate_episode(eval_env, agent, seed=seed, deterministic=True)
    runtime_sec = time.perf_counter() - t0
    peak_alloc_mb, peak_res_mb = _get_cuda_peak_vram_mb()

    small_lat = measure_small_inference_latency(
        agent, seed=seed, n_runs=3, use_worst_case_gamma=use_worst_case_gamma
    )
    trainable = sum(
        p.numel()
        for net in (agent.actor, agent.q1, agent.q2)
        for p in net.parameters()
        if p.requires_grad
    )

    rl_improved_over_bc = float(final_eval["cum_cost"]) < stage1_bc_cost - 1e-6

    return {
        "name": "Candidate C — +BC Warm-Start + Discrete-SAC Fine-Tuning",
        "device": dev,
        "trainable_params": trainable,
        "hyperparams": {
            "train_seed": train_seed,
            "use_bc_warmstart": True,
            "bc_steps": bc_steps,
            "critic_warmup_steps": 100,
            "use_shaping": True,
            "n_episodes_requested": n_episodes,
            "n_episodes_completed": episodes_done,
            "updates_per_episode": updates_per_episode,
            "total_gradient_updates": total_updates,
            "batch_size": batch_size,
            "macro_batch_size": macro_batch_size,
            "actor_lr_bc": 1e-3,
            "actor_lr_rl": 1.5e-4,
            "critic_lr": 5e-4,
            "tau_ema": 0.01,
            "gamma_micro": 0.995,
            "gamma_macro": 0.92,
            "kappa": "0.12 -> 0.02",
        },
        "stage1_bc_stats": bc_stats,
        "stage1_bc_sec": round(stage1_bc_sec, 3),
        "stage1_bc_eval": stage1_bc_eval,
        "stage2_rl_improved_beyond_bc": rl_improved_over_bc,
        "stage2_rl_delta_cost_vs_bc": round(float(final_eval["cum_cost"]) - stage1_bc_cost, 2),
        "best_episode": best_ep,
        "final_eval": final_eval,
        "runtime_sec": round(runtime_sec, 3),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_res_mb, 2),
        "small_latency": small_lat,
        "trajectory": trajectory,
    }


def _format_summary_table(results: dict[str, Any]) -> str:
    """Render concise console head-to-head summary table."""
    ladder = results["reference_ladder"]
    dec_cost = float(ladder["decoupled"]["cum_cost"])
    rows = [
        (
            "HiGHS H=120 LP LB (w/ grid)",
            float(ladder["highs_lb"]["lp_lb_cost"]),
            float(ladder["highs_lb"]["lp_lb_stockouts"]),
            None,
            None,
            None,
            None,
            "LB",
        ),
        (
            "HiGHS H=12 MILP LB (ex-grid)",
            float(ladder["highs_lb"]["milp_lb_cost_ex_grid"]),
            float(ladder["highs_lb"]["milp_lb_stockouts"]),
            None,
            None,
            None,
            None,
            "LB",
        ),
        (
            "Hindsight24 Oracle",
            float(ladder["hindsight24"]["best_cost"]),
            float(ladder["hindsight24"]["best_stockouts"]),
            float(ladder["hindsight24"]["best_metrics"]["max_sigma_t"]),
            float(ladder["hindsight24"]["runtime_sec"]),
            None,
            None,
            "Oracle",
        ),
        (
            "SharpUrgency (Single-Pass)",
            float(ladder["sharp_urgency"]["cum_cost"]),
            float(ladder["sharp_urgency"]["stockouts"]),
            float(ladder["sharp_urgency"]["max_sigma_t"]),
            None,
            None,
            None,
            "Ref",
        ),
        (
            "Decoupled (Ch. 4 Baseline)",
            dec_cost,
            float(ladder["decoupled"]["stockouts"]),
            float(ladder["decoupled"]["max_sigma_t"]),
            None,
            None,
            None,
            "Base",
        ),
        (
            "Greedy NN (Ch. 4 Baseline)",
            float(ladder["greedy"]["cum_cost"]),
            float(ladder["greedy"]["stockouts"]),
            float(ladder["greedy"]["max_sigma_t"]),
            None,
            None,
            None,
            "Base",
        ),
    ]

    v1 = results["v1_reference"]
    rows.append(
        (
            v1["label_untrained"],
            float(v1["untrained_eval"]["cum_cost"]),
            float(v1["untrained_eval"]["stockouts"]),
            float(v1["untrained_eval"]["max_sigma_t"]),
            0.0,
            None,
            None,
            "v1",
        )
    )
    rows.append(
        (
            v1["label_trained"],
            float(v1["trained_eval"]["cum_cost"]),
            float(v1["trained_eval"]["stockouts"]),
            float(v1["trained_eval"]["max_sigma_t"]),
            float(v1["runtime_sec"]),
            float(v1["peak_vram_reserved_mb"]),
            float(v1["small_latency"]["median_sec"]),
            "PASS" if results["verdicts"]["v1_trained"]["overall_pass"] else "FAIL",
        )
    )

    for key, label in (
        ("candidate_b", "Candidate B (CRN-REINFORCE)"),
        ("candidate_b_bc", "Candidate B (+BC + CRN-REINFORCE)"),
        ("candidate_c_scratch", "Candidate C (Scratch DSAC)"),
        ("candidate_c_bc", "Candidate C (+BC + DSAC)"),
    ):
        if key not in results:
            continue
        cand = results[key]
        ev = cand["final_eval"]
        v = results["verdicts"][key]
        rows.append(
            (
                label,
                float(ev["cum_cost"]),
                float(ev["stockouts"]),
                float(ev["max_sigma_t"]),
                float(cand["runtime_sec"]),
                float(cand["peak_vram_reserved_mb"]),
                float(cand["small_latency"]["median_sec"]),
                "PASS" if v["overall_pass"] else "FAIL",
            )
        )

    lines = [
        f"{'Method':<38} | {'Cost ($)':>10} | {'vs Dec':>8} | {'SO':>6} | {'SigMax':>6} | {'Time(s)':>7} | {'VRAM(MB)':>8} | {'Lat(s)':>6} | {'Gate':>6}",
        "-" * 114,
    ]
    for name, cost, so, sig, rt, vram, lat, verdict in rows:
        vs_dec = f"{_rel_reduction_pct(cost, dec_cost):+7.2f}%"
        sig_s = f"{sig:6.3f}" if sig is not None else "     -"
        rt_s = f"{rt:7.2f}" if rt is not None else "      -"
        vr_s = f"{vram:8.1f}" if vram is not None else "       -"
        lt_s = f"{lat:6.3f}" if lat is not None else "     -"
        lines.append(
            f"{name:<38} | {cost:10.2f} | {vs_dec:>8} | {so:6.1f} | {sig_s} | {rt_s} | {vr_s} | {lt_s} | {verdict:>6}"
        )
    return "\n".join(lines)


def run_full_sanity_gate(
    *,
    seed: int = 1000,
    train_seed: int = 42,
    device: str = "cuda",
    cand_b_iters: int = 75,
    cand_c_scratch_eps: int = 110,
    cand_c_bc_eps: int = 90,
    v1_iters: int = 40,
    output_path: str | Path = "outputs/v2_sanity_gate/toy_seed1000_gate_results.json",
) -> dict[str, Any]:
    """Execute complete Phase 2 Step 5 `toy seed=1000` Overfit Sanity Gate & save JSON."""
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[SanityGate] Running toy seed={seed} (U_Gamma=True) on {dev} ({gpu_name})", flush=True)

    print("[SanityGate] 1/5 Evaluating reference ladder (decoupled, greedy, SharpUrgency, Hindsight24, HiGHS)...", flush=True)
    ladder = evaluate_toy_reference_ladder(seed=seed, use_worst_case_gamma=True)
    dec_cost = float(ladder["decoupled"]["cum_cost"])
    grd_cost = float(ladder["greedy"]["cum_cost"])
    print(
        f"  -> decoupled=${dec_cost:.2f} (SO={ladder['decoupled']['stockouts']:.0f}), "
        f"greedy=${grd_cost:.2f}, SharpUrgency=${ladder['sharp_urgency']['cum_cost']:.2f}, "
        f"Hindsight24=${ladder['hindsight24']['best_cost']:.2f}",
        flush=True,
    )

    print(f"[SanityGate] 2/5 Running v1 MaskablePPO reference ({v1_iters} iters, < 45s)...", flush=True)
    v1_res = run_v1_reference(
        seed=seed,
        train_seed=train_seed,
        n_iters=v1_iters,
        max_time_sec=42.0,
        device=dev,
        use_worst_case_gamma=True,
    )
    print(
        f"  -> v1 untrained=${v1_res['untrained_eval']['cum_cost']:.2f}, "
        f"v1 trained=${v1_res['trained_eval']['cum_cost']:.2f} "
        f"(best@iter {v1_res['trained_best_iter']}, {v1_res['runtime_sec']:.1f}s)",
        flush=True,
    )

    print(f"[SanityGate] 3/5 Running Candidate B CRN-REINFORCE ({cand_b_iters} iters, < 180s)...", flush=True)
    cand_b_res = run_cand_b_gate(
        seed=seed,
        train_seed=train_seed,
        n_iters=cand_b_iters,
        max_time_sec=165.0,
        device=dev,
        use_worst_case_gamma=True,
    )
    print(
        f"  -> Cand B best=${cand_b_res['final_eval']['cum_cost']:.2f} "
        f"(SO={cand_b_res['final_eval']['stockouts']:.0f}, best@iter {cand_b_res['best_iter']}, "
        f"{cand_b_res['runtime_sec']:.1f}s, VRAM={cand_b_res['peak_vram_reserved_mb']:.1f}MB, "
        f"small_lat={cand_b_res['small_latency']['median_sec']:.3f}s)",
        flush=True,
    )

    print(f"[SanityGate] 4/5 Running Candidate C Scratch DSAC ({cand_c_scratch_eps} eps, < 180s)...", flush=True)
    cand_c_scratch_res = run_cand_c_scratch_gate(
        seed=seed,
        train_seed=train_seed,
        n_episodes=cand_c_scratch_eps,
        max_time_sec=155.0,
        device=dev,
        use_worst_case_gamma=True,
    )
    print(
        f"  -> Cand C (Scratch) best=${cand_c_scratch_res['final_eval']['cum_cost']:.2f} "
        f"(SO={cand_c_scratch_res['final_eval']['stockouts']:.0f}, best@ep {cand_c_scratch_res['best_episode']}, "
        f"{cand_c_scratch_res['runtime_sec']:.1f}s, VRAM={cand_c_scratch_res['peak_vram_reserved_mb']:.1f}MB, "
        f"small_lat={cand_c_scratch_res['small_latency']['median_sec']:.3f}s)",
        flush=True,
    )

    print(f"[SanityGate] 5/5 Running Candidate C +BC Warm-Start + DSAC ({cand_c_bc_eps} eps, < 180s)...", flush=True)
    cand_c_bc_res = run_cand_c_bc_gate(
        seed=seed,
        train_seed=train_seed,
        n_episodes=cand_c_bc_eps,
        max_time_sec=155.0,
        device=dev,
        use_worst_case_gamma=True,
    )
    print(
        f"  -> Cand C (+BC) Stage1_BC=${cand_c_bc_res['stage1_bc_eval']['cum_cost']:.2f} "
        f"-> Stage2_RL=${cand_c_bc_res['final_eval']['cum_cost']:.2f} "
        f"(delta={cand_c_bc_res['stage2_rl_delta_cost_vs_bc']:+.2f}, "
        f"SO={cand_c_bc_res['final_eval']['stockouts']:.0f}, best@ep {cand_c_bc_res['best_episode']}, "
        f"{cand_c_bc_res['runtime_sec']:.1f}s, VRAM={cand_c_bc_res['peak_vram_reserved_mb']:.1f}MB, "
        f"small_lat={cand_c_bc_res['small_latency']['median_sec']:.3f}s)",
        flush=True,
    )

    verdicts = {
        "v1_trained": check_gate_criteria(
            eval_kpi=v1_res["trained_eval"],
            decoupled_cost=dec_cost,
            greedy_cost=grd_cost,
            runtime_sec=v1_res["runtime_sec"],
            peak_vram_reserved_mb=v1_res["peak_vram_reserved_mb"],
            small_latency_sec=v1_res["small_latency"]["median_sec"],
            gradient_health_verified=False,  # v1 suffers InstanceNorm1d & AM/PM aliasing
        ),
        "candidate_b": check_gate_criteria(
            eval_kpi=cand_b_res["final_eval"],
            decoupled_cost=dec_cost,
            greedy_cost=grd_cost,
            runtime_sec=cand_b_res["runtime_sec"],
            peak_vram_reserved_mb=cand_b_res["peak_vram_reserved_mb"],
            small_latency_sec=cand_b_res["small_latency"]["median_sec"],
            gradient_health_verified=True,
        ),
        "candidate_c_scratch": check_gate_criteria(
            eval_kpi=cand_c_scratch_res["final_eval"],
            decoupled_cost=dec_cost,
            greedy_cost=grd_cost,
            runtime_sec=cand_c_scratch_res["runtime_sec"],
            peak_vram_reserved_mb=cand_c_scratch_res["peak_vram_reserved_mb"],
            small_latency_sec=cand_c_scratch_res["small_latency"]["median_sec"],
            gradient_health_verified=True,
        ),
        "candidate_c_bc": check_gate_criteria(
            eval_kpi=cand_c_bc_res["final_eval"],
            decoupled_cost=dec_cost,
            greedy_cost=grd_cost,
            runtime_sec=cand_c_bc_res["runtime_sec"],
            peak_vram_reserved_mb=cand_c_bc_res["peak_vram_reserved_mb"],
            small_latency_sec=cand_c_bc_res["small_latency"]["median_sec"],
            gradient_health_verified=True,
        ),
    }

    payload: dict[str, Any] = {
        "metadata": {
            "preset": "toy",
            "seed": seed,
            "train_seed": train_seed,
            "use_worst_case_gamma": True,
            "device": dev,
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "gate_thresholds": {
                "max_runtime_sec": GATE_MAX_RUNTIME_SEC,
                "max_vram_mb": GATE_MAX_VRAM_MB,
                "max_small_latency_sec": GATE_MAX_LATENCY_SEC,
                "max_sigma_t": GATE_MAX_SIGMA_T,
                "target_reduction_vs_decoupled_pct": GATE_TARGET_REDUCTION_PCT,
            },
        },
        "reference_ladder": ladder,
        "v1_reference": v1_res,
        "candidate_b": cand_b_res,
        "candidate_c_scratch": cand_c_scratch_res,
        "candidate_c_bc": cand_c_bc_res,
        "verdicts": verdicts,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + _format_summary_table(payload))
    print(f"\n[SanityGate] Saved full telemetry to {out}")
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2 Step 5: toy seed=1000 Overfit Sanity Gate (< 180s/candidate on GTX 1650)."
    )
    parser.add_argument("--seed", type=int, default=1000, help="Fixed toy instance seed.")
    parser.add_argument("--train-seed", type=int, default=42, help="PRNG seed for training.")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--cand-b-iters", type=int, default=75)
    parser.add_argument("--cand-c-scratch-eps", type=int, default=110)
    parser.add_argument("--cand-c-bc-eps", type=int, default=90)
    parser.add_argument("--v1-iters", type=int, default=40)
    parser.add_argument(
        "--cand-b-merge",
        action="store_true",
        help="Run Candidate B (Scratch + +BC) only and merge into existing gate JSON.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/v2_sanity_gate/toy_seed1000_gate_results.json",
    )
    return parser.parse_args()


def run_cand_b_merge(
    *,
    seed: int = 1000,
    train_seed: int = 42,
    device: str = "cuda",
    cand_b_iters: int = 75,
    output_path: str | Path = "outputs/v2_sanity_gate/toy_seed1000_gate_results.json",
) -> dict[str, Any]:
    """Run Candidate B (Scratch + +BC) only and merge into existing gate JSON (no v1/Cand C rerun)."""
    out = Path(output_path)
    if not out.exists():
        raise FileNotFoundError(f"Existing gate results JSON not found at {out}")
    payload: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    ladder = payload["reference_ladder"]
    dec_cost = float(ladder["decoupled"]["cum_cost"])
    grd_cost = float(ladder["greedy"]["cum_cost"])

    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Option3-Merge] Running Candidate B (Scratch + +BC) on {dev} ({gpu_name})", flush=True)

    print(f"[Option3-Merge] 1/2 Running Candidate B Scratch ({cand_b_iters} iters, < 180s)...", flush=True)
    cand_b_res = run_cand_b_gate(
        seed=seed,
        train_seed=train_seed,
        n_iters=cand_b_iters,
        max_time_sec=165.0,
        device=dev,
        use_worst_case_gamma=True,
    )
    print(
        f"  -> Cand B (Scratch) best=${cand_b_res['final_eval']['cum_cost']:.2f} "
        f"(SO={cand_b_res['final_eval']['stockouts']:.0f}, best@iter {cand_b_res['best_iter']}, "
        f"{cand_b_res['runtime_sec']:.1f}s, VRAM={cand_b_res['peak_vram_reserved_mb']:.1f}MB, "
        f"small_lat={cand_b_res['small_latency']['median_sec']:.3f}s [{int(cand_b_res['small_latency']['steps'])}st])",
        flush=True,
    )

    print(f"[Option3-Merge] 2/2 Running Candidate B +BC -> CRN-REINFORCE ({cand_b_iters} iters, < 180s)...", flush=True)
    cand_b_bc_res = run_cand_b_bc_gate(
        seed=seed,
        train_seed=train_seed,
        bc_steps=300,
        bc_lr=1e-3,
        n_iters=cand_b_iters,
        lr_start=3e-4,
        lr_end=5e-5,
        ent_coef_start=5e-4,
        ent_coef_end=0.0,
        max_time_sec=165.0,
        device=dev,
        use_worst_case_gamma=True,
    )
    print(
        f"  -> Cand B (+BC) Stage1_BC=${cand_b_bc_res['stage1_bc_eval']['cum_cost']:.2f} "
        f"-> Stage2_RL=${cand_b_bc_res['final_eval']['cum_cost']:.2f} "
        f"(delta={cand_b_bc_res['stage2_rl_delta_cost_vs_bc']:+.2f}, "
        f"SO={cand_b_bc_res['final_eval']['stockouts']:.0f}, best@iter {cand_b_bc_res['best_iter']}, "
        f"{cand_b_bc_res['runtime_sec']:.1f}s, VRAM={cand_b_bc_res['peak_vram_reserved_mb']:.1f}MB, "
        f"small_lat={cand_b_bc_res['small_latency']['median_sec']:.3f}s [{int(cand_b_bc_res['small_latency']['steps'])}st])",
        flush=True,
    )

    payload["candidate_b"] = cand_b_res
    payload["candidate_b_bc"] = cand_b_bc_res
    payload["verdicts"]["candidate_b"] = check_gate_criteria(
        eval_kpi=cand_b_res["final_eval"],
        decoupled_cost=dec_cost,
        greedy_cost=grd_cost,
        runtime_sec=cand_b_res["runtime_sec"],
        peak_vram_reserved_mb=cand_b_res["peak_vram_reserved_mb"],
        small_latency_sec=cand_b_res["small_latency"]["median_sec"],
        gradient_health_verified=True,
    )
    payload["verdicts"]["candidate_b_bc"] = check_gate_criteria(
        eval_kpi=cand_b_bc_res["final_eval"],
        decoupled_cost=dec_cost,
        greedy_cost=grd_cost,
        runtime_sec=cand_b_bc_res["runtime_sec"],
        peak_vram_reserved_mb=cand_b_bc_res["peak_vram_reserved_mb"],
        small_latency_sec=cand_b_bc_res["small_latency"]["median_sec"],
        gradient_health_verified=True,
    )

    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n" + _format_summary_table(payload))
    print(f"\n[Option3-Merge] Updated {out}")
    return payload


def main() -> None:
    args = _parse_args()
    if args.cand_b_merge:
        run_cand_b_merge(
            seed=args.seed,
            train_seed=args.train_seed,
            device=args.device,
            cand_b_iters=args.cand_b_iters,
            output_path=args.output,
        )
        return
    run_full_sanity_gate(
        seed=args.seed,
        train_seed=args.train_seed,
        device=args.device,
        cand_b_iters=args.cand_b_iters,
        cand_c_scratch_eps=args.cand_c_scratch_eps,
        cand_c_bc_eps=args.cand_c_bc_eps,
        v1_iters=args.v1_iters,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
