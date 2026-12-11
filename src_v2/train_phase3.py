"""Phase 3 Resumable Multi-Instance Trainer CLI (`src_v2/train_phase3.py`).

Trains Candidate B (`StaticEdgeGT + Dynamic SRU-Pointer + Critic-Free CRN-REINFORCE`)
or Candidate C (`ResEdgeGCN + Sigmoid-Gated GAT + Dual-Timescale Masked Discrete-SAC`)
on strictly disjoint multi-instance seeds with Colab-safe atomic checkpointing (`--resume`),
fixed validation checkpoint selection (`best.pt`), and Candidate C telescoping shaper
annealing (`beta -> 0.0` over the first 70% of the training budget).

Hard guardrails:
  - ZERO edits to locked `src/`.
  - ZERO test-time leakage: validation and evaluation call unmodified
    `src/baselines.py:evaluate_episode(..., deterministic=True)` (single-pass online
    masked decoding, zero CRN at eval, exact `PID-Lagrangian` intact).
  - Test seeds `1000..1029` are strictly excluded from training and validation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.baselines import evaluate_episode
from src.config import get_config
from src.mdp_env import EVBatterySwapSMDPEnv
from src_v2.cand_b_crn_gt import CRNReinforceAgent
from src_v2.cand_c_dsac_gat import DualTimescaleDSACAgent
from src_v2.wrappers import RunningPIDLagrangian

__all__ = [
    "RESERVED_TEST_SEEDS",
    "VAL_SEEDS",
    "compute_shaper_beta",
    "run_phase3_training",
]

VAL_SEEDS: tuple[int, ...] = (900, 901, 902, 903, 904)
RESERVED_TEST_SEEDS: frozenset[int] = frozenset(range(1000, 1030))


def compute_shaper_beta(progress: float, anneal_end: float = 0.70) -> float:
    """Linearly anneal `TelescopingPotentialShaper` beta from 1.0 to 0.0 over `[0, anneal_end]`."""
    p = float(np.clip(progress, 0.0, 1.0))
    end = max(float(anneal_end), 1e-8)
    if p >= end:
        return 0.0
    return float(max(0.0, 1.0 - p / end))


def _set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Atomically write a `weights_only=True`-safe PyTorch checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _get_peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    return float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0)


def _evaluate_val_set(
    agent: Any,
    val_env: EVBatterySwapSMDPEnv,
    val_seeds: tuple[int, ...],
) -> dict[str, float]:
    """Run strictly single-pass deterministic evaluation across fixed validation seeds."""
    costs: list[float] = []
    stockouts: list[float] = []
    sigmas: list[float] = []
    viols = 0.0
    for s in val_seeds:
        kpi = evaluate_episode(val_env, agent, seed=int(s), deterministic=True)
        costs.append(float(kpi["cum_cost"]))
        stockouts.append(float(kpi["stockouts"]))
        sigmas.append(float(kpi["max_sigma_t"]))
        viols += float(kpi["soc_violations"]) + float(kpi["constraint_violations"])
    return {
        "val_mean_cost": float(np.mean(costs)),
        "val_std_cost": float(np.std(costs)),
        "val_mean_stockouts": float(np.mean(stockouts)),
        "val_max_sigma_t": float(np.max(sigmas)),
        "val_violations": float(viols),
    }


def _build_cand_b_agent(
    cfg: Any,
    mode: str,
    device: str,
    num_trajectories: int,
) -> CRNReinforceAgent:
    if mode == "bc":
        return CRNReinforceAgent(
            cfg,
            device=device,
            lr=3e-4,
            num_trajectories=num_trajectories,
            ppo_epochs=2,
            clip_eps=0.2,
            target_kl=0.02,
            ent_coef_start=5e-4,
            ent_coef_end=0.0,
            max_grad_norm=1.0,
            use_causal_rloo=True,
            force_diverse_start=True,
            mini_batch_size=128,
            eval_on_cpu_numpy=True,
            use_bc_warmstart=True,
        )
    return CRNReinforceAgent(
        cfg,
        device=device,
        lr=1.5e-3,
        num_trajectories=num_trajectories,
        ppo_epochs=4,
        clip_eps=0.2,
        target_kl=0.04,
        ent_coef_start=0.002,
        ent_coef_end=0.0,
        max_grad_norm=1.0,
        use_causal_rloo=True,
        force_diverse_start=True,
        mini_batch_size=128,
        eval_on_cpu_numpy=True,
        use_bc_warmstart=False,
    )


def _build_cand_c_agent(
    cfg: Any,
    mode: str,
    device: str,
    seed: int,
) -> DualTimescaleDSACAgent:
    if mode == "bc":
        return DualTimescaleDSACAgent(
            cfg,
            device=device,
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
            micro_capacity=50_000,
            macro_capacity=15_000,
            use_shaping=True,
            use_bc_warmstart=True,
            seed=seed,
        )
    return DualTimescaleDSACAgent(
        cfg,
        device=device,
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
        micro_capacity=50_000,
        macro_capacity=15_000,
        use_shaping=True,
        use_bc_warmstart=False,
        seed=seed,
    )


def run_phase3_training(
    *,
    candidate: str,
    mode: str = "bc",
    scale: str = "small",
    seed: int = 42,
    max_minutes: float = 30.0,
    max_steps: int | None = None,
    out_dir: str | Path | None = None,
    resume: bool = False,
    device: str | None = None,
    save_every_minutes: float = 5.0,
    save_every_steps: int = 5,
    val_every_steps: int = 5,
    n_val: int = 5,
    bc_steps: int = 300,
    bc_episodes: int = 4,
    num_trajectories: int = 8,
    updates_per_ep: int = 12,
    critic_warmup_steps: int = 100,
) -> dict[str, Any]:
    """Run resumable multi-instance Phase 3 training for Candidate B or Candidate C."""
    if candidate not in ("cand_b", "cand_c"):
        raise ValueError(f"Unsupported candidate={candidate!r}; expected 'cand_b' or 'cand_c'.")
    if mode not in ("bc", "scratch"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'bc' or 'scratch'.")

    dev = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else (device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    )
    run_dir = (
        Path(out_dir)
        if out_dir is not None
        else Path("outputs/phase3") / f"{candidate}_{mode}_{scale}_seed{seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    latest_path = run_dir / "latest.pt"
    best_path = run_dir / "best.pt"
    log_path = run_dir / "train_log.jsonl"

    val_seeds = VAL_SEEDS[: max(1, min(int(n_val), len(VAL_SEEDS)))]
    train_seed_base = 10_000 + int(seed) * 10_000
    if train_seed_base in RESERVED_TEST_SEEDS or any(s in RESERVED_TEST_SEEDS for s in val_seeds):
        raise RuntimeError("Training/validation seed range overlaps reserved test seeds 1000..1029!")

    _set_seeds(seed)
    cfg = get_config(scale, seed=seed)
    train_env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    val_env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)

    meta: dict[str, Any] = {
        "candidate": candidate,
        "mode": mode,
        "scale": scale,
        "seed": int(seed),
        "val_seeds": list(val_seeds),
        "train_seed_base": int(train_seed_base),
    }

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    step_idx = 0
    elapsed_prior_sec = 0.0
    best_val_cost = float("inf")
    bc_done = False
    train_seed_cursor = train_seed_base
    pid_mirror = RunningPIDLagrangian(cfg)

    if candidate == "cand_b":
        agent: Any = _build_cand_b_agent(cfg, mode, dev, num_trajectories=num_trajectories)
        lr_start, lr_end = (3e-4, 5e-5) if mode == "bc" else (1.5e-3, 1.5e-4)
    else:
        agent = _build_cand_c_agent(cfg, mode, dev, seed=seed)
        lr_start, lr_end = (1.5e-4, 1.5e-4) if mode == "bc" else (3e-4, 3e-4)

    # Restore checkpoint cleanly when --resume is passed and latest.pt exists
    if resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=dev, weights_only=True)
        step_idx = int(ckpt["step_idx"])
        elapsed_prior_sec = float(ckpt["elapsed_sec"])
        best_val_cost = float(ckpt["best_val_cost"])
        bc_done = bool(ckpt["bc_done"])
        train_seed_cursor = int(ckpt["train_seed_cursor"])
        if candidate == "cand_b":
            agent.policy.load_state_dict(ckpt["policy_state_dict"])
            agent.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            agent.policy.clear_static_cache()
            agent.reset_eval_state()
            if "pid_state" in ckpt:
                pid_mirror.load_state_dict(ckpt["pid_state"])
        else:
            agent.load_state_dict(ckpt["agent_state_dict"])
            agent.actor_opt.load_state_dict(ckpt["actor_opt"])
            agent.q1_opt.load_state_dict(ckpt["q1_opt"])
            agent.q2_opt.load_state_dict(ckpt["q2_opt"])
            agent.alpha_macro_opt.load_state_dict(ckpt["alpha_macro_opt"])
            agent.alpha_micro_opt.load_state_dict(ckpt["alpha_micro_opt"])
            agent.shaper.set_beta(float(ckpt.get("shaper_beta", agent.shaper.beta)))
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if torch.cuda.is_available() and "cuda_rng_state" in ckpt and ckpt["cuda_rng_state"]:
            try:
                torch.cuda.set_rng_state_all([t.cpu() for t in ckpt["cuda_rng_state"]])
            except RuntimeError:
                pass
        print(
            f"[Phase3] Resumed {candidate}/{mode}/{scale} seed={seed} from step={step_idx}, "
            f"elapsed={elapsed_prior_sec:.1f}s, best_val=${best_val_cost:.2f}",
            flush=True,
        )

    t_session_start = time.perf_counter()
    max_budget_sec = float(max_minutes) * 60.0
    save_interval_sec = float(save_every_minutes) * 60.0
    last_save_wall = t_session_start

    def _total_elapsed() -> float:
        return elapsed_prior_sec + (time.perf_counter() - t_session_start)

    def _progress(cur_step: int) -> float:
        p_time = _total_elapsed() / max(max_budget_sec, 1e-6)
        if max_steps is not None and max_steps > 0:
            p_step = float(cur_step) / float(max_steps)
            return float(np.clip(max(p_time, p_step), 0.0, 1.0))
        return float(np.clip(p_time, 0.0, 1.0))

    def _save_latest() -> None:
        cuda_rng = (
            [t.cpu() for t in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []
        )
        base_payload: dict[str, Any] = {
            "meta": meta,
            "step_idx": int(step_idx),
            "elapsed_sec": float(_total_elapsed()),
            "best_val_cost": float(best_val_cost),
            "bc_done": bool(bc_done),
            "train_seed_cursor": int(train_seed_cursor),
            "torch_rng_state": torch.get_rng_state().cpu(),
            "cuda_rng_state": cuda_rng,
        }
        if candidate == "cand_b":
            base_payload["policy_state_dict"] = agent.policy.state_dict()
            base_payload["optimizer_state_dict"] = agent.optimizer.state_dict()
            base_payload["pid_state"] = pid_mirror.state_dict()
        else:
            base_payload["agent_state_dict"] = agent.state_dict()
            base_payload["actor_opt"] = agent.actor_opt.state_dict()
            base_payload["q1_opt"] = agent.q1_opt.state_dict()
            base_payload["q2_opt"] = agent.q2_opt.state_dict()
            base_payload["alpha_macro_opt"] = agent.alpha_macro_opt.state_dict()
            base_payload["alpha_micro_opt"] = agent.alpha_micro_opt.state_dict()
            base_payload["shaper_beta"] = float(agent.shaper.beta)
        _atomic_torch_save(base_payload, latest_path)

    def _save_best(val_cost: float) -> None:
        best_payload: dict[str, Any] = {
            "meta": meta,
            "step_idx": int(step_idx),
            "elapsed_sec": float(_total_elapsed()),
            "best_val_cost": float(val_cost),
        }
        if candidate == "cand_b":
            best_payload["policy_state_dict"] = agent.policy.state_dict()
        else:
            best_payload["agent_state_dict"] = agent.state_dict()
        _atomic_torch_save(best_payload, best_path)

    # Stage-1 BC Warm-Start (only when mode == "bc" and not yet done)
    bc_stats: dict[str, float] = {}
    if mode == "bc" and not bc_done:
        if candidate == "cand_b":
            bc_stats = agent.warm_start_bc(
                train_env,
                n_episodes=bc_episodes,
                n_steps=bc_steps,
                batch_size=64,
                lr=1e-3,
                seed_start=train_seed_cursor,
            )
        else:
            for pg in agent.actor_opt.param_groups:
                pg["lr"] = 1e-3
            bc_stats = agent.warm_start_bc(
                train_env,
                n_episodes=bc_episodes,
                n_steps=bc_steps,
                batch_size=64,
                seed_start=train_seed_cursor,
                seed_replay=True,
                pretrain_q_steps=0,
            )
            for pg in agent.actor_opt.param_groups:
                pg["lr"] = lr_start
            # Critic-only warmup so twin Q-networks match BC actor before actor updates
            for _ in range(max(0, int(critic_warmup_steps))):
                agent.update(
                    batch_size=64,
                    macro_batch_size=32,
                    min_micro_samples=16,
                    min_macro_samples=4,
                    update_actor=False,
                )
        train_seed_cursor += int(bc_episodes)
        bc_done = True

        val_res = _evaluate_val_set(agent, val_env, val_seeds)
        is_best = val_res["val_mean_cost"] < best_val_cost
        if is_best:
            best_val_cost = val_res["val_mean_cost"]
            _save_best(best_val_cost)
        _save_latest()
        _append_jsonl(
            log_path,
            {
                "event": "stage1_bc",
                "step": int(step_idx),
                "elapsed_sec": round(_total_elapsed(), 2),
                "bc_loss": round(float(bc_stats.get("bc_loss", 0.0)), 4),
                "bc_acc": round(float(bc_stats.get("bc_acc", 0.0)), 4),
                **{k: round(v, 4) for k, v in val_res.items()},
                "shaper_beta": float(agent.shaper.beta) if candidate == "cand_c" else 0.0,
                "lambda_pid": float(agent.pid.current_lambda)
                if candidate == "cand_c"
                else float(pid_mirror.current_lambda),
                "vram_mb": round(_get_peak_vram_mb(), 2),
                "is_best": is_best,
            },
        )

    # Seed replay buffer lightly on fresh Candidate C Scratch start
    if candidate == "cand_c" and step_idx == 0 and agent.replay.micro.active_count() < 32:
        for w_ep in range(2):
            ep_seed = train_seed_cursor
            train_seed_cursor += 1
            agent.collect_episode(
                train_env,
                seed=ep_seed,
                deterministic=False,
                explore_random_prob=0.35 if w_ep == 0 else 0.15,
                update_pid=True,
                store_in_replay=True,
            )

    # Initial best.pt if starting fresh Scratch without BC
    if not best_path.exists():
        val_res = _evaluate_val_set(agent, val_env, val_seeds)
        best_val_cost = val_res["val_mean_cost"]
        _save_best(best_val_cost)

    # Stage-2 Multi-Instance Training Loop
    steps_this_session = 0
    while True:
        if _total_elapsed() >= max_budget_sec:
            break
        if max_steps is not None and step_idx >= int(max_steps):
            break

        prog = _progress(step_idx)
        ep_seed = train_seed_cursor
        if ep_seed in RESERVED_TEST_SEEDS or ep_seed in val_seeds:
            ep_seed += 100
        train_seed_cursor = ep_seed + 1

        if candidate == "cand_b":
            cur_lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * prog))
            for pg in agent.optimizer.param_groups:
                pg["lr"] = cur_lr
            stats = agent.train_iteration(train_env, seeds=ep_seed, progress=prog)
            pid_mirror.step(float(stats["max_sigma_t"]))
            train_cost = float(stats["mean_cost"])
            train_stockouts = float(stats["mean_stockouts"])
            lam_pid = float(pid_mirror.current_lambda)
            shaper_beta = 0.0
        else:
            agent.set_progress(prog)
            shaper_beta = compute_shaper_beta(prog, anneal_end=0.70)
            agent.shaper.set_beta(shaper_beta)
            eps_rand = (0.05 if mode == "bc" else 0.15) * (1.0 - prog)
            ep_stats = agent.collect_episode(
                train_env,
                seed=ep_seed,
                deterministic=False,
                explore_random_prob=eps_rand,
                update_pid=True,
                store_in_replay=True,
            )
            for _ in range(max(1, int(updates_per_ep))):
                if _total_elapsed() >= max_budget_sec:
                    break
                agent.update(
                    batch_size=64,
                    macro_batch_size=32,
                    min_micro_samples=16,
                    min_macro_samples=4,
                    update_actor=True,
                )
            train_cost = float(ep_stats["cum_cost"])
            train_stockouts = float(ep_stats["stockouts"])
            lam_pid = float(agent.pid.current_lambda)

        step_idx += 1
        steps_this_session += 1
        now = time.perf_counter()

        do_val = (
            step_idx % max(1, int(val_every_steps)) == 0
            or (max_steps is not None and step_idx >= int(max_steps))
            or _total_elapsed() >= max_budget_sec
        )
        do_save = (
            do_val
            or step_idx % max(1, int(save_every_steps)) == 0
            or (now - last_save_wall) >= save_interval_sec
        )

        val_res_opt: dict[str, float] | None = None
        is_best = False
        if do_val:
            val_res_opt = _evaluate_val_set(agent, val_env, val_seeds)
            if val_res_opt["val_mean_cost"] < best_val_cost:
                best_val_cost = val_res_opt["val_mean_cost"]
                _save_best(best_val_cost)
                is_best = True

        if do_save:
            _save_latest()
            last_save_wall = now
            log_row: dict[str, Any] = {
                "event": "train_step",
                "step": int(step_idx),
                "train_seed": int(ep_seed),
                "progress": round(prog, 4),
                "elapsed_sec": round(_total_elapsed(), 2),
                "train_cost": round(train_cost, 2),
                "train_stockouts": round(train_stockouts, 2),
                "lambda_pid": round(lam_pid, 5),
                "shaper_beta": round(shaper_beta, 5),
                "vram_mb": round(_get_peak_vram_mb(), 2),
                "is_best": is_best,
            }
            if val_res_opt is not None:
                log_row.update({k: round(v, 4) for k, v in val_res_opt.items()})
            _append_jsonl(log_path, log_row)

    # Always flush final latest.pt at clean exit
    _save_latest()
    return {
        "meta": meta,
        "run_dir": str(run_dir),
        "latest_ckpt": str(latest_path),
        "best_ckpt": str(best_path),
        "train_log": str(log_path),
        "step_idx": int(step_idx),
        "steps_this_session": int(steps_this_session),
        "elapsed_sec": round(_total_elapsed(), 2),
        "best_val_cost": round(float(best_val_cost), 2),
        "shaper_beta_final": float(agent.shaper.beta) if candidate == "cand_c" else 0.0,
        "lambda_pid_final": float(agent.pid.current_lambda)
        if candidate == "cand_c"
        else float(pid_mirror.current_lambda),
        "peak_vram_mb": round(_get_peak_vram_mb(), 2),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3 Resumable Multi-Instance Trainer CLI (Cand B / Cand C)."
    )
    parser.add_argument("--candidate", type=str, required=True, choices=["cand_b", "cand_c"])
    parser.add_argument("--mode", type=str, default="bc", choices=["bc", "scratch"])
    parser.add_argument("--scale", type=str, default="small", choices=["toy", "small", "medium"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-minutes", type=float, default=30.0)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"])
    parser.add_argument("--save-every-minutes", type=float, default=5.0)
    parser.add_argument("--save-every-steps", type=int, default=5)
    parser.add_argument("--val-every-steps", type=int, default=5)
    parser.add_argument("--n-val", type=int, default=5)
    parser.add_argument("--bc-steps", type=int, default=300)
    parser.add_argument("--bc-episodes", type=int, default=4)
    parser.add_argument("--num-trajectories", type=int, default=8)
    parser.add_argument("--updates-per-ep", type=int, default=12)
    parser.add_argument("--critic-warmup-steps", type=int, default=100)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    summary = run_phase3_training(
        candidate=args.candidate,
        mode=args.mode,
        scale=args.scale,
        seed=args.seed,
        max_minutes=args.max_minutes,
        max_steps=args.max_steps,
        out_dir=args.out_dir,
        resume=args.resume,
        device=args.device,
        save_every_minutes=args.save_every_minutes,
        save_every_steps=args.save_every_steps,
        val_every_steps=args.val_every_steps,
        n_val=args.n_val,
        bc_steps=args.bc_steps,
        bc_episodes=args.bc_episodes,
        num_trajectories=args.num_trajectories,
        updates_per_ep=args.updates_per_ep,
        critic_warmup_steps=args.critic_warmup_steps,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
