"""Fast unit tests for Phase 2 Step 2 shared `src_v2/` modules & `toy_oracle.py`."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from src.baselines import DecoupledSitingRoutingPolicy, evaluate_episode
from src.config import get_config
from src.mdp_env import EVBatterySwapSMDPEnv
from src_v2.features import (
    StatefulV2FeatureExtractor,
    build_static_episode_cache,
    fast_masked_argmax,
    safe_masked_categorical,
)
from src_v2.toy_oracle import (
    SharpUrgencyPolicy,
    evaluate_toy_reference_ladder,
)
from src_v2.wrappers import (
    RunningPIDLagrangian,
    TelescopingPotentialShaper,
    V2SMDPWrapper,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_static_cache_shapes_and_zero_repeated_h2d_copy() -> None:
    cfg = get_config("small", seed=1000)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    _ = env.reset(seed=1000)
    inst = env.inst
    n_ccs, n_bss = inst["n_ccs"], inst["n_bss"]
    n_total = n_ccs + n_bss

    cache = build_static_episode_cache(inst, cfg)
    assert cache.x_ccs_static.shape == (n_ccs, 6)
    assert cache.x_bss_static.shape == (n_bss, 8)
    assert cache.e_full.shape == (n_total, n_total, 4)
    assert cache.e_mean_out.shape == (n_total, 4)
    assert cache.knn_bool_mask.shape == (n_total, n_total)
    assert cache.adj_et.shape == (n_total, n_total)

    # Self-loops must be strictly unblocked (False) and adj_et row-stochastic
    assert not np.any(np.diag(cache.knn_bool_mask))
    assert np.allclose(cache.adj_et.sum(axis=-1), 1.0, atol=1e-5)
    assert np.all(cache.adj_et >= 0.0)

    t1 = cache.to("cpu")
    t2 = cache.to("cpu")
    for key in ("x_ccs_static", "x_bss_static", "e_full", "e_mean_out", "knn_bool_mask", "adj_et"):
        assert t1[key] is t2[key], f"Expected cached tensor reuse for {key}"
        assert t1[key].shape[0] == 1


def test_temporal_non_aliasing_tau35_vs_tau85() -> None:
    """SG2 proof: tau=35 (07:00 AM) and tau=85 (17:00 PM) must NOT alias in `x_ctx`."""
    cfg = get_config("small", seed=1000)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    obs0 = env.reset(seed=1000)
    inst = env.inst

    obs_am = dict(obs0)
    obs_am["macro_step"] = 35
    obs_am["tou_feat"] = inst["tou_feat"][35].copy()

    obs_pm = dict(obs0)
    obs_pm["macro_step"] = 85
    obs_pm["tou_feat"] = inst["tou_feat"][85].copy()

    # Confirm v1 tou_feat IS aliased at tau=35 vs tau=85
    assert np.allclose(obs_am["tou_feat"], obs_pm["tou_feat"], atol=1e-5)

    ext_am = StatefulV2FeatureExtractor(cfg)
    ext_pm = StatefulV2FeatureExtractor(cfg)
    f_am = ext_am.extract(obs_am, inst, device="cpu")
    f_pm = ext_pm.extract(obs_pm, inst, device="cpu")

    assert f_am["x_ctx"].shape == (1, 35)
    assert f_am["x_dyn_act"].shape == (1, cfg.n_total_nodes, 32)
    assert f_am["a_feat"].shape == (1, cfg.n_total_nodes, 12)

    linf_diff = float((f_am["x_ctx"] - f_pm["x_ctx"]).abs().max().item())
    assert linf_diff > 0.4, f"Expected L_inf diff > 0.4 between tau=35 & tau=85, got {linf_diff:.4f}"


@pytest.mark.parametrize("use_explicit_observe", [True, False])
def test_exact_state_reconstruction_and_clock_mae_on_small(use_explicit_observe: bool) -> None:
    """Verify 100% exact discrete trackers & < 3.0 min van_clock_est MAE on a full `small` episode."""
    cfg = get_config("small", seed=1000)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    obs = env.reset(seed=1000)
    policy = DecoupledSitingRoutingPolicy(cfg)
    extractor = StatefulV2FeatureExtractor(cfg)

    clock_abs_errors: list[float] = []
    steps = 0
    done = False

    while not done:
        feats = extractor.extract(obs, env.inst, device="cpu")
        assert feats["x_dyn_act"].shape == (1, cfg.n_total_nodes, 32)
        assert feats["a_feat"].shape == (1, cfg.n_total_nodes, 12)
        assert feats["x_ctx"].shape == (1, 35)
        assert feats["stage_I"].shape == (1, 1)
        assert feats["valid_mask"].shape == (1, cfg.n_total_nodes)
        assert feats["inst_id"] == id(env.inst)

        # 100% exact match against private env.state (test-only verification)
        assert np.array_equal(extractor.ccs_opened, env.state["ccs_opened"])
        assert np.array_equal(extractor.bss_visited_subtour, env.state["bss_visited_subtour"])
        assert np.array_equal(extractor.van_steps_since_ccs, env.state["van_steps_since_ccs"])
        assert np.array_equal(extractor.van_stage_I, env.state["van_stage_I"])

        clock_abs_errors.extend(
            np.abs(extractor.van_clock_est - env.state["van_clock_min"]).tolist()
        )

        action, _, _, _ = policy.select_action(obs, env.inst, deterministic=True)
        if use_explicit_observe:
            extractor.observe_action(action, obs, env.inst)
        obs, _, done, _ = env.step(action)
        steps += 1

    assert steps > 50
    mae_min = float(np.mean(clock_abs_errors))
    assert mae_min < 3.0, f"Expected van_clock_est MAE < 3.0 min, got {mae_min:.3f} min"

    # Verify auto-reset on fresh env.reset()
    obs_new = env.reset(seed=1001)
    _ = extractor.extract(obs_new, env.inst, device="cpu")
    assert not np.any(extractor.ccs_opened)
    assert not np.any(extractor.bss_visited_subtour)
    assert np.all(extractor.van_clock_est == 0.0)


def test_wrapper_exact_pid_decomposition_and_telescoping_shaper() -> None:
    """Verify `raw_cost_no_pid + pid_penalty_env == step_cost` and exact telescoping sum."""
    cfg = get_config("toy", seed=1000)
    base_env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    shaper = TelescopingPotentialShaper(cfg, w1=2.0, w2=0.5, gamma=1.0, beta=0.75, enabled=True)
    env = V2SMDPWrapper(base_env, shaper=shaper, eval_mode=False, add_shaping_to_reward=False)
    policy = DecoupledSitingRoutingPolicy(cfg)

    obs0 = env.reset(seed=1000)
    phi0 = shaper.potential(obs0, env.inst, done=False)
    assert phi0 > 0.0

    obs = obs0
    done = False
    sum_shaping = 0.0
    pid_runner = RunningPIDLagrangian(cfg)

    while not done:
        action, _, _, _ = policy.select_action(obs, env.inst, deterministic=True)
        obs, reward, done, info = env.step(action)

        # Exact PID decomposition identity within 1e-9
        reconstructed = info["raw_cost_no_pid"] + info["pid_penalty_env"]
        assert abs(reconstructed - info["step_cost"]) < 1e-9
        assert abs(reward - (-info["step_cost"])) < 1e-9
        assert abs(info["shaped_reward"] - (reward + info["shaping_delta"])) < 1e-9

        lam_live = pid_runner.step(info["sigma_t"])
        assert abs(lam_live - info["lambda_pid"]) < 1e-9
        sum_shaping += info["shaping_delta"]

    # Exact algebraic telescoping: sum F(s_t, s_{t+1}) == -beta * Phi(s_0)
    expected_telescope = -shaper.beta * phi0
    assert abs(sum_shaping - expected_telescope) < 1e-6

    # Eval mode must strictly zero shaping_delta
    env.set_eval_mode(True)
    obs = env.reset(seed=1000)
    action, _, _, _ = policy.select_action(obs, env.inst, deterministic=True)
    _, _, _, eval_info = env.step(action)
    assert eval_info["shaping_delta"] == 0.0


def test_safe_masked_categorical_zero_invalid_grad_and_fast_argmax() -> None:
    """Verify exact zero gradient on invalid logits and fast_masked_argmax equivalence."""
    torch.manual_seed(42)
    raw_logits = torch.randn(4, 23, dtype=torch.float32, requires_grad=True)
    valid_mask = torch.zeros(4, 23, dtype=torch.bool)
    valid_mask[:, [0, 3, 7, 15]] = True

    actions_det, log_p, ent = safe_masked_categorical(
        raw_logits, valid_mask, deterministic=True
    )
    fast_acts = fast_masked_argmax(raw_logits, valid_mask)
    assert torch.equal(actions_det, fast_acts)
    assert torch.isfinite(log_p).all()
    assert torch.isfinite(ent).all()
    assert (ent >= 0.0).all()

    loss = -(log_p.mean() + 0.01 * ent.mean())
    loss.backward()
    assert raw_logits.grad is not None
    invalid_grad_max = float(raw_logits.grad[~valid_mask].abs().max().item())
    valid_grad_max = float(raw_logits.grad[valid_mask].abs().max().item())
    assert invalid_grad_max == 0.0, f"Invalid logit leaked gradient: {invalid_grad_max}"
    assert valid_grad_max > 0.0

    # Stochastic sampling always lands inside valid_mask
    actions_sto, log_p_sto, ent_sto = safe_masked_categorical(
        raw_logits.detach(), valid_mask, deterministic=False
    )
    assert bool(valid_mask.gather(-1, actions_sto.unsqueeze(-1)).all())
    assert torch.isfinite(log_p_sto).all()
    assert torch.isfinite(ent_sto).all()


def test_toy_oracle_sandwich_ladder_seed1000() -> None:
    """Verify HiGHS LB <= Hindsight24 <= SharpUrgency < decoupled on `toy seed=1000`."""
    ladder = evaluate_toy_reference_ladder(seed=1000, use_worst_case_gamma=True)

    dec_cost = ladder["decoupled"]["cum_cost"]
    su_cost = ladder["sharp_urgency"]["cum_cost"]
    h24_cost = ladder["hindsight24"]["best_cost"]
    lp_lb_cost = ladder["highs_lb"]["lp_lb_cost"]
    lp_lb_ex = ladder["highs_lb"]["lp_lb_cost_ex_grid"]
    milp_lb_ex = ladder["highs_lb"]["milp_lb_cost_ex_grid"]

    assert ladder["highs_lb"]["milp_status"] == 0
    assert ladder["hindsight24"]["n_configs"] == 24
    assert ladder["sharp_urgency"]["soc_violations"] == 0.0
    assert ladder["sharp_urgency"]["constraint_violations"] == 0.0
    assert ladder["sharp_urgency"]["completed"] == 1.0

    assert lp_lb_ex <= lp_lb_cost
    assert lp_lb_cost <= h24_cost
    assert milp_lb_ex <= h24_cost
    assert h24_cost <= su_cost + 1e-6
    assert su_cost < dec_cost, f"Expected SharpUrgency ({su_cost:.1f}) < decoupled ({dec_cost:.1f})"

    # Drop-in compatibility with unmodified evaluate_episode
    cfg = get_config("toy", seed=1000)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    res = evaluate_episode(env, SharpUrgencyPolicy(cfg), seed=1000, deterministic=True)
    assert abs(res["cum_cost"] - su_cost) < 1e-6


def test_src_directory_unmodified_git_status() -> None:
    """Strict guardrail check: zero tracked files inside `src/` have been modified."""
    proc = subprocess.run(
        ["git", "status", "--porcelain", "src"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "", f"Locked `src/` was unexpectedly modified:\n{proc.stdout}"
