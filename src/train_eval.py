"""Chapter 4 training, OOD evaluation, GPU telemetry, and statistical runner for 2E-CL-BSCS-LIRP."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
from scipy import stats

from src.baselines import build_variant, evaluate_episode, make_ablation_config
from src.mdp_env import EVBatterySwapSMDPEnv
from src.ppo_agent import MaskablePPOAgent

__all__ = [
    "DEFAULT_ALPHA_SIG",
    "DEFAULT_N_TEST",
    "DEFAULT_TEST_SEED_START",
    "SENSITIVITY_GRID",
    "TRAINING_SEEDS",
    "build_arg_parser",
    "compute_relative_cost_reduction",
    "evaluate_policy",
    "log_gpu_memory_and_latency",
    "main",
    "run_sensitivity_sweep",
    "run_statistical_tests",
    "run_training",
    "save_artifacts",
]

TRAINING_SEEDS: tuple[int, ...] = (42, 100, 2026)
DEFAULT_TEST_SEED_START: int = 1000
DEFAULT_N_TEST: int = 30
DEFAULT_ALPHA_SIG: float = 0.01

SENSITIVITY_GRID: dict[str, tuple[float, ...]] = {
    "alpha": (1.0, 1.1, 1.2, 1.3),
    "epsilon": (0.01, 0.03, 0.05),
    "gamma_demand": (0.0, 1.5, 3.0, 4.5),
    "gamma_travel": (0.0, 1.25, 2.5, 3.75),
}

_T = TypeVar("_T")


def compute_relative_cost_reduction(baseline_cost: float, proposed_cost: float) -> float:
    """Compute Relative Cost Reduction (%) = (C_baseline - C_proposed) / C_baseline * 100."""
    base = float(baseline_cost)
    prop = float(proposed_cost)
    if not (math.isfinite(base) and math.isfinite(prop)):
        raise ValueError(f"Costs must be finite, got baseline={base}, proposed={prop}.")
    if base <= 0.0:
        raise ValueError(f"baseline_cost must be strictly positive, got {base}.")
    return float(((base - prop) / base) * 100.0)


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def log_gpu_memory_and_latency(
    fn: Callable[[], _T],
    device: torch.device | str | None = None,
) -> tuple[_T, dict[str, float]]:
    """Execute `fn()` while measuring wall-clock latency (sec) and peak CUDA VRAM (MB)."""
    dev = _resolve_device(device)
    use_cuda = dev.type == "cuda" and torch.cuda.is_available()

    if use_cuda:
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    result = fn()
    if use_cuda:
        torch.cuda.synchronize(dev)
        gpu_mem_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2)
    else:
        gpu_mem_mb = 0.0
    t1 = time.perf_counter()

    telemetry = {
        "inference_sec": float(max(0.0, t1 - t0)),
        "gpu_mem_mb": gpu_mem_mb,
    }
    return result, telemetry


def run_training(
    variant: str = "proposed",
    preset: str = "small",
    seed: int = 42,
    n_iterations: int = 2,
    episodes_per_iter: int = 1,
    ppo_epochs: int = 3,
    mini_batch_size: int = 32,
    reward_scale: float = 1e-3,
    device: torch.device | str | None = None,
    checkpoint_dir: str | None = None,
) -> tuple[Any, list[dict[str, float]]]:
    """Train a PPO-based variant on EVBatterySwapSMDPEnv; return heuristics unchanged."""
    env, policy, _ = build_variant(variant=variant, preset=preset, seed=seed, device=device)
    if not isinstance(policy, MaskablePPOAgent):
        return policy, []

    if checkpoint_dir is not None:
        policy.checkpoint_dir = str(checkpoint_dir)

    history: list[dict[str, float]] = []
    for it in range(n_iterations):
        rollout_stats = policy.collect_rollout(
            env,
            n_episodes=episodes_per_iter,
            seed_start=seed + it * episodes_per_iter,
            reward_scale=reward_scale,
        )
        update_stats = policy.update(ppo_epochs=ppo_epochs, mini_batch_size=mini_batch_size)
        history.append({"iteration": float(it + 1), **rollout_stats, **update_stats})

    if checkpoint_dir is not None:
        policy.save_checkpoint(
            filename=f"{variant}_{preset}_seed{seed}.pt",
            extra={
                "variant": variant,
                "preset": preset,
                "seed": seed,
                "n_iterations": n_iterations,
            },
        )
    return policy, history


def evaluate_policy(
    policy: Any,
    variant: str = "proposed",
    preset: str = "small",
    n_test: int = DEFAULT_N_TEST,
    seed_start: int = DEFAULT_TEST_SEED_START,
    use_worst_case_gamma: bool = False,
    deterministic: bool = True,
    alpha_override: float | None = None,
    epsilon_override: float | None = None,
    gamma_demand_override: float | None = None,
    gamma_travel_override: float | None = None,
    disallowed_seeds: set[int] | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate a policy over `n_test` out-of-sample seeds and log VRAM/latency telemetry."""
    if n_test < 1:
        raise ValueError(f"n_test must be >= 1, got {n_test}.")
    eval_seeds = [seed_start + idx for idx in range(n_test)]
    if disallowed_seeds:
        overlap = sorted(set(eval_seeds) & set(disallowed_seeds))
        if overlap:
            raise ValueError(
                f"Evaluation seeds overlap training seeds: {overlap}. "
                "Use strictly disjoint out-of-sample seeds (e.g., seed_start >= 1000)."
            )

    cfg, env_kwargs = make_ablation_config(variant=variant, preset=preset, seed=seed_start)
    if alpha_override is not None:
        cfg.control = replace(cfg.control, alpha_energy_safety=float(alpha_override))
    if any(
        val is not None
        for val in (epsilon_override, gamma_demand_override, gamma_travel_override)
    ):
        cfg.uncertainty = replace(
            cfg.uncertainty,
            epsilon_stockout=(
                float(epsilon_override)
                if epsilon_override is not None
                else cfg.uncertainty.epsilon_stockout
            ),
            gamma_budget_demand=(
                float(gamma_demand_override)
                if gamma_demand_override is not None
                else cfg.uncertainty.gamma_budget_demand
            ),
            gamma_budget_travel=(
                float(gamma_travel_override)
                if gamma_travel_override is not None
                else cfg.uncertainty.gamma_budget_travel
            ),
        )
    env_kwargs["use_worst_case_gamma"] = bool(use_worst_case_gamma)

    env = EVBatterySwapSMDPEnv(cfg, **env_kwargs)
    eval_device = device if device is not None else getattr(policy, "device", "cpu")

    episodes: list[dict[str, float | int | str | bool]] = []
    for idx in range(n_test):
        ep_seed = seed_start + idx

        def _run_one(s: int = ep_seed) -> dict[str, float]:
            return evaluate_episode(env, policy, seed=s, deterministic=deterministic)

        kpis, telemetry = log_gpu_memory_and_latency(_run_one, device=eval_device)
        policy_inf_sec = float(kpis.get("policy_inference_sec", telemetry["inference_sec"]))
        episodes.append(
            {
                "variant": variant,
                "preset": preset,
                "seed": ep_seed,
                "use_worst_case_gamma": bool(use_worst_case_gamma),
                **kpis,
                "inference_sec": policy_inf_sec,
                "episode_wall_sec": float(telemetry["inference_sec"]),
                "gpu_mem_mb": float(telemetry["gpu_mem_mb"]),
            }
        )

    costs = np.asarray([float(ep["cum_cost"]) for ep in episodes], dtype=np.float64)
    empty_kms = np.asarray([float(ep["empty_km"]) for ep in episodes], dtype=np.float64)
    total_kms = np.asarray([float(ep["total_km"]) for ep in episodes], dtype=np.float64)
    stockouts = np.asarray([float(ep["stockouts"]) for ep in episodes], dtype=np.float64)
    self_swaps = np.asarray([float(ep["self_swaps"]) for ep in episodes], dtype=np.float64)
    max_sigmas = np.asarray([float(ep["max_sigma_t"]) for ep in episodes], dtype=np.float64)
    soc_viols = np.asarray([float(ep["soc_violations"]) for ep in episodes], dtype=np.float64)
    const_viols = np.asarray(
        [float(ep["constraint_violations"]) for ep in episodes],
        dtype=np.float64,
    )
    completed_flags = np.asarray([float(ep.get("completed", 1.0)) for ep in episodes], dtype=np.float64)
    latencies = np.asarray([float(ep["inference_sec"]) for ep in episodes], dtype=np.float64)
    wall_secs = np.asarray([float(ep["episode_wall_sec"]) for ep in episodes], dtype=np.float64)
    mems = np.asarray([float(ep["gpu_mem_mb"]) for ep in episodes], dtype=np.float64)

    summary: dict[str, Any] = {
        "variant": variant,
        "preset": preset,
        "n_test": int(n_test),
        "seed_start": int(seed_start),
        "use_worst_case_gamma": bool(use_worst_case_gamma),
        "mean_cum_cost": float(np.mean(costs)),
        "std_cum_cost": float(np.std(costs)),
        "mean_empty_km": float(np.mean(empty_kms)),
        "mean_total_km": float(np.mean(total_kms)),
        "mean_stockouts": float(np.mean(stockouts)),
        "mean_self_swaps": float(np.mean(self_swaps)),
        "max_sigma_t": float(np.max(max_sigmas)),
        "total_soc_violations": int(np.sum(soc_viols)),
        "total_constraint_violations": int(np.sum(const_viols)),
        "completion_rate": float(np.mean(completed_flags)),
        "incomplete_episodes": int(np.sum(1.0 - completed_flags)),
        "inference_sec": float(np.mean(latencies)),
        "episode_wall_sec": float(np.mean(wall_secs)),
        "gpu_mem_mb": float(np.max(mems)),
    }
    return {"summary": summary, "episodes": episodes}


def _to_finite_1d(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"{name} must be a 1D sequence with length >= 2, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def run_statistical_tests(
    proposed_costs: Sequence[float] | np.ndarray,
    baseline_costs: Sequence[float] | np.ndarray,
    all_model_costs: dict[str, Sequence[float] | np.ndarray] | None = None,
    alpha_sig: float = DEFAULT_ALPHA_SIG,
) -> dict[str, Any]:
    """Run paired Wilcoxon Signed-Rank and Friedman multi-model tests at `alpha_sig=0.01`."""
    prop_arr = _to_finite_1d(proposed_costs, "proposed_costs")
    base_arr = _to_finite_1d(baseline_costs, "baseline_costs")
    if prop_arr.shape != base_arr.shape:
        raise ValueError(
            f"proposed_costs and baseline_costs length mismatch: {prop_arr.shape} vs {base_arr.shape}"
        )

    rel_red_pct = compute_relative_cost_reduction(
        baseline_cost=float(np.mean(base_arr)),
        proposed_cost=float(np.mean(prop_arr)),
    )

    if np.allclose(prop_arr, base_arr, rtol=1e-12, atol=1e-12):
        wilcoxon_stat, p_value = 0.0, 1.0
    else:
        w_res = stats.wilcoxon(prop_arr, base_arr, zero_method="wilcox", alternative="two-sided")
        wilcoxon_stat = float(w_res.statistic)
        p_value = float(w_res.pvalue)
        if not (math.isfinite(wilcoxon_stat) and math.isfinite(p_value)):
            wilcoxon_stat, p_value = 0.0, 1.0

    friedman_stat = 0.0
    friedman_p = 1.0
    if all_model_costs is not None and len(all_model_costs) >= 3:
        arrays = [_to_finite_1d(vals, name) for name, vals in all_model_costs.items()]
        first_len = arrays[0].shape[0]
        if any(a.shape[0] != first_len for a in arrays):
            raise ValueError("All models in all_model_costs must have identical test counts.")
        stacked = np.column_stack(arrays)
        if not np.allclose(stacked, stacked[:, :1], rtol=1e-12, atol=1e-12):
            f_res = stats.friedmanchisquare(*arrays)
            f_stat = float(f_res.statistic)
            f_pval = float(f_res.pvalue)
            if math.isfinite(f_stat) and math.isfinite(f_pval):
                friedman_stat, friedman_p = f_stat, f_pval

    return {
        "wilcoxon_stat": wilcoxon_stat,
        "p_value": p_value,
        "significant_001": bool(p_value < alpha_sig),
        "friedman_stat": friedman_stat,
        "friedman_p_value": friedman_p,
        "friedman_significant_001": bool(friedman_p < alpha_sig),
        "relative_cost_reduction_pct": rel_red_pct,
        "alpha_sig": float(alpha_sig),
    }


def run_sensitivity_sweep(
    policy: Any,
    variant: str = "proposed",
    preset: str = "small",
    n_test: int = 3,
    seed_start: int = DEFAULT_TEST_SEED_START,
    alphas: Sequence[float] | None = None,
    epsilons: Sequence[float] | None = None,
    gamma_demands: Sequence[float] | None = None,
    use_worst_case_gamma: bool = True,
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    """Run Table 3-5 parameter sensitivity sweeps over alpha, epsilon, and Gamma."""
    alpha_vals = tuple(alphas) if alphas is not None else SENSITIVITY_GRID["alpha"]
    eps_vals = tuple(epsilons) if epsilons is not None else SENSITIVITY_GRID["epsilon"]
    gamma_vals = tuple(gamma_demands) if gamma_demands is not None else (
        SENSITIVITY_GRID["gamma_demand"]
    )

    rows: list[dict[str, Any]] = []
    for alpha in alpha_vals:
        res = evaluate_policy(
            policy=policy,
            variant=variant,
            preset=preset,
            n_test=n_test,
            seed_start=seed_start,
            use_worst_case_gamma=use_worst_case_gamma,
            alpha_override=float(alpha),
            device=device,
        )
        rows.append({"sweep_param": "alpha", "sweep_value": float(alpha), **res["summary"]})

    for eps in eps_vals:
        res = evaluate_policy(
            policy=policy,
            variant=variant,
            preset=preset,
            n_test=n_test,
            seed_start=seed_start,
            use_worst_case_gamma=use_worst_case_gamma,
            epsilon_override=float(eps),
            device=device,
        )
        rows.append({"sweep_param": "epsilon", "sweep_value": float(eps), **res["summary"]})

    for gam in gamma_vals:
        res = evaluate_policy(
            policy=policy,
            variant=variant,
            preset=preset,
            n_test=n_test,
            seed_start=seed_start,
            use_worst_case_gamma=use_worst_case_gamma,
            gamma_demand_override=float(gam),
            device=device,
        )
        rows.append({"sweep_param": "gamma_demand", "sweep_value": float(gam), **res["summary"]})

    return rows


def save_artifacts(
    output_dir: str | Path,
    summary_payload: dict[str, Any],
    episode_rows: list[dict[str, Any]],
    prefix: str = "eval",
) -> tuple[Path, Path]:
    """Atomically serialize summary statistics as JSON and per-episode metrics as CSV."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_path = out_path / f"{prefix}_summary.json"
    csv_path = out_path / f"{prefix}_episodes.csv"
    pid = os.getpid()
    json_tmp = out_path / f".{prefix}_summary.json.tmp.{pid}"
    csv_tmp = out_path / f".{prefix}_episodes.csv.tmp.{pid}"

    try:
        with json_tmp.open("w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)

        if episode_rows:
            fieldnames = list(episode_rows[0].keys())
            with csv_tmp.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(episode_rows)
        else:
            csv_tmp.write_text("", encoding="utf-8")

        os.replace(csv_tmp, csv_path)
        os.replace(json_tmp, json_path)
    except BaseException:
        for tmp in (json_tmp, csv_tmp):
            if tmp.exists():
                tmp.unlink()
        raise

    return json_path, csv_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the non-blocking CLI parser for Chapter 4 training and evaluation."""
    parser = argparse.ArgumentParser(description="Chapter 4 2E-CL-BSCS-LIRP Train & Eval Runner")
    parser.add_argument("--preset", type=str, default="small", choices=("toy", "small", "medium", "large"))
    parser.add_argument("--variants", nargs="+", default=["proposed", "greedy", "decoupled"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-iterations", type=int, default=2)
    parser.add_argument("--episodes-per-iter", type=int, default=1)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--mini-batch-size", type=int, default=32)
    parser.add_argument("--n-test", type=int, default=DEFAULT_N_TEST)
    parser.add_argument("--seed-start", type=int, default=DEFAULT_TEST_SEED_START)
    parser.add_argument("--worst-case-gamma", action="store_true")
    parser.add_argument("--output-dir", type=str, default="outputs/train_eval")
    parser.add_argument("--device", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Execute end-to-end training, OOD evaluation, statistical tests, and artifact saving."""
    args = build_arg_parser().parse_args(argv)
    non_trainable = {"greedy", "decoupled"}
    train_seeds_used = {
        args.seed + it * args.episodes_per_iter + ep
        for it in range(args.n_iterations)
        for ep in range(args.episodes_per_iter)
    }
    eval_seeds = {args.seed_start + idx for idx in range(args.n_test)}
    has_trainable = any(v not in non_trainable for v in args.variants)
    overlap = sorted(train_seeds_used & eval_seeds) if has_trainable else []
    if overlap:
        raise ValueError(
            f"Evaluation seeds overlap training seeds: {overlap}. "
            "Pass a disjoint --seed-start (e.g., >= 1000)."
        )

    run_id = uuid.uuid4().hex[:10]
    run_dir = Path(args.output_dir) / f"run_{run_id}"
    ckpt_dir = run_dir / "checkpoints"
    all_summaries: dict[str, Any] = {}
    all_episodes: list[dict[str, Any]] = []
    model_costs: dict[str, list[float]] = {}

    for variant in args.variants:
        policy, history = run_training(
            variant=variant,
            preset=args.preset,
            seed=args.seed,
            n_iterations=args.n_iterations,
            episodes_per_iter=args.episodes_per_iter,
            ppo_epochs=args.ppo_epochs,
            mini_batch_size=args.mini_batch_size,
            device=args.device,
            checkpoint_dir=str(ckpt_dir),
        )
        eval_res = evaluate_policy(
            policy=policy,
            variant=variant,
            preset=args.preset,
            n_test=args.n_test,
            seed_start=args.seed_start,
            use_worst_case_gamma=args.worst_case_gamma,
            disallowed_seeds=train_seeds_used if variant not in non_trainable else None,
            device=args.device,
        )
        all_summaries[variant] = {
            "summary": eval_res["summary"],
            "training_history": history,
        }
        all_episodes.extend(eval_res["episodes"])
        model_costs[variant] = [float(ep["cum_cost"]) for ep in eval_res["episodes"]]

    stats_summary: dict[str, Any] = {}
    if "proposed" in model_costs:
        prop_costs = model_costs["proposed"]
        for other_name, other_costs in model_costs.items():
            if other_name == "proposed":
                continue
            stats_summary[f"proposed_vs_{other_name}"] = run_statistical_tests(
                proposed_costs=prop_costs,
                baseline_costs=other_costs,
                all_model_costs=model_costs if len(model_costs) >= 3 else None,
            )

    payload = {
        "run_id": run_id,
        "preset": args.preset,
        "seed": args.seed,
        "use_worst_case_gamma": bool(args.worst_case_gamma),
        "checkpoint_dir": str(ckpt_dir),
        "variants": all_summaries,
        "statistics": stats_summary,
    }
    json_path, csv_path = save_artifacts(run_dir, payload, all_episodes, prefix=f"eval_{run_id}")
    payload["json_path"] = str(json_path)
    payload["csv_path"] = str(csv_path)
    return payload


if __name__ == "__main__":
    main()
