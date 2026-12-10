"""Consolidated thesis invariant verification suite (Task T10: Test 1..Test 5b + Large & AST Audit)."""

import ast
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.config import get_config
from src.graph_encoder import EVBSSActorCritic, extract_obs_tensors
from src.instance_gen import cyclical_tou_encoding, generate_instance
from src.mask_engine import apply_logit_mask, compute_energy_survival_and_self_swap
from src.mdp_env import EVBatterySwapSMDPEnv
from src.ppo_agent import MaskablePPOAgent, masked_categorical_stats
from src.uncertainty_physics import (
    PIDLagrangianController,
    analytical_reorder_point,
    step_ccs_four_state_pool,
)


@pytest.mark.parametrize("preset", ["toy", "small"])
def test_1_four_state_and_network_mass_conservation(preset: str) -> None:
    """Test 1: 4-state (F, W, C, D) conservation (Eq. 3-13), Eq. 3-13b & cyclic phi_tau."""
    cfg = get_config(preset, seed=42)
    inst = generate_instance(cfg, seed=42)
    pool = inst["pool_4state"]
    tou_feat = inst["tou_feat"]

    assert pool.shape == (cfg.scale.n_ccs, 4, 4) and pool.dtype == np.int32
    assert tou_feat.shape == (cfg.horizon_macro_steps, 2) and tou_feat.dtype == np.float32

    init_totals = pool.sum(axis=-1)
    cur_pool = pool.copy()
    for _ in range(cfg.horizon_macro_steps):
        cur_pool = step_ccs_four_state_pool(
            cur_pool,
            np.full((cfg.scale.n_ccs, 4), 2, dtype=np.int32),
            np.full((cfg.scale.n_ccs, 4), 1, dtype=np.int32),
        )
        assert (cur_pool >= 0).all()
        assert np.array_equal(cur_pool.sum(axis=-1), init_totals)

    phi_endpoints = cyclical_tou_encoding(
        np.array([0, cfg.horizon_macro_steps]), cfg.horizon_macro_steps
    )
    assert (tou_feat[:, 0] >= 0.0).all() and (tou_feat[:, 0] <= 1.0 + 1e-6).all()
    assert math.isclose(float(phi_endpoints[0]), float(phi_endpoints[1]), abs_tol=1e-6)

    # Full SMDP episode verifying global network mass conservation (Eq. 3-13b)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    obs = env.reset(seed=42)
    init_net = obs["pool_4state"].sum(axis=(0, 2)) + (obs["bss_full"] + obs["bss_empty"]).sum(axis=0)
    rng = np.random.default_rng(42)
    done = False
    while not done:
        valid = np.where(obs["valid_mask"])[0]
        obs, _, done, _ = env.step(int(rng.choice(valid)))
    final_net = (
        obs["pool_4state"].sum(axis=(0, 2))
        + (obs["bss_full"] + obs["bss_empty"]).sum(axis=0)
        + (obs["van_full"] + obs["van_empty"]).sum(axis=0)
    )
    assert np.array_equal(final_net, init_net)


def test_2_invalid_action_zero_gradient() -> None:
    """Test 2: Theorem 1 (Huang & Ontanon, 2022) — zero probability & zero invalid gradient."""
    torch.manual_seed(42)
    cfg = get_config("small", seed=42)
    raw_logits = torch.randn(4, 12, requires_grad=True)
    valid_mask_np = np.zeros((4, 12), dtype=bool)
    valid_mask_np[0, [0, 3, 7]] = True
    valid_mask_np[1, [1, 4, 11]] = True
    valid_mask_np[2, [2, 5, 8]] = True
    valid_mask_np[3, [0, 6, 9]] = True

    np_masked = apply_logit_mask(
        raw_logits.detach().numpy(), valid_mask_np, cfg.control.invalid_logit_mask
    )
    valid_mask_t = torch.from_numpy(valid_mask_np)
    masked_logits = raw_logits.masked_fill(~valid_mask_t, cfg.control.invalid_logit_mask)
    assert np.allclose(np_masked, masked_logits.detach().numpy(), atol=1e-5)

    probs = torch.exp(F.log_softmax(masked_logits, dim=-1))
    assert probs.detach()[~valid_mask_t].abs().max().item() < 1e-7

    chosen = valid_mask_t.float().argmax(dim=-1)
    _, log_p, ent = masked_categorical_stats(
        raw_logits, valid_mask_t, invalid_value=cfg.control.invalid_logit_mask, actions=chosen
    )
    (-log_p.mean() - 0.01 * ent.mean()).backward()

    assert raw_logits.grad is not None
    assert raw_logits.grad[~valid_mask_t].abs().max().item() < 1e-7
    assert raw_logits.grad[valid_mask_t].abs().max().item() > 1e-4


def test_3_alpha_120_self_swap_5a_and_20_rollouts() -> None:
    """Test 3 (Notebook) / Test 4 (Spec): 5A boundary mask + 20/20 zero-violation rollouts."""
    cfg_small = get_config("small", seed=42)
    feasible, self_swap = compute_energy_survival_and_self_swap(
        van_soc=0.55,
        e_to_target=np.array([0.15, 0.30, 0.45, 0.30], dtype=np.float32),
        e_target_to_origin=np.array([0.15, 0.25, 0.20, 0.25], dtype=np.float32),
        bss_has_full_pack=np.array([True, True, True, False], dtype=bool),
        cfg=cfg_small,
    )
    assert np.array_equal(feasible, np.array([True, True, False, False]))
    assert np.array_equal(self_swap, np.array([False, True, False, False]))

    for preset in ("toy", "small"):
        cfg_p = get_config(preset, seed=42)
        env = EVBatterySwapSMDPEnv(cfg_p, use_worst_case_gamma=True)
        for ep in range(20):
            obs = env.reset(seed=100 + ep)
            init_pool = obs["pool_4state"].sum(axis=-1).copy()
            ep_rng = np.random.default_rng(500 + ep)
            done = False
            while not done:
                valid = np.where(obs["valid_mask"])[0]
                assert valid.size > 0
                obs, reward, done, _ = env.step(int(ep_rng.choice(valid)))
                assert math.isfinite(reward)
                assert (obs["van_soc"] >= cfg_p.control.van_soc_min - 1e-5).all()
            assert np.array_equal(obs["pool_4state"].sum(axis=-1), init_pool)


def test_4_exact_524161_params_stage_i_and_full_grads() -> None:
    """Test 4 (Notebook) / Test 5a (Spec): 524,161 params, stage_I switching & 100% nonzero grads."""
    torch.manual_seed(42)
    device = torch.device("cpu")
    cfg = get_config("small", seed=42)
    env = EVBatterySwapSMDPEnv(cfg)

    obs_loc = env.reset(seed=42)
    t_loc = extract_obs_tensors(obs_loc, env.inst, cfg, device)

    valid_ccs = int(torch.where(t_loc["valid_mask"][0])[0][0].item())
    obs_route, _, _, _ = env.step(valid_ccs)
    while obs_route["macro_step"] == 0 and obs_route["stage_I"] == 0:
        valid_bss = int(torch.where(torch.as_tensor(obs_route["valid_mask"]))[0][0].item())
        obs_route, _, _, _ = env.step(valid_bss)
        if obs_route["stage_I"] == 1:
            valid_ccs = int(torch.where(torch.as_tensor(obs_route["valid_mask"]))[0][0].item())
            obs_route, _, _, _ = env.step(valid_ccs)
    t_route = extract_obs_tensors(obs_route, env.inst, cfg, device)

    batch = {k: torch.cat([t_loc[k], t_loc[k], t_route[k], t_route[k]], dim=0) for k in t_loc}
    model = EVBSSActorCritic(d_h=128, n_heads=8, d_ff=256, n_layers=3).to(device)
    assert model.count_trainable_parameters() == 524161

    raw_logits, state_val = model(batch)
    assert raw_logits.shape == (4, 23) and state_val.shape == (4, 1)
    assert torch.isfinite(raw_logits).all() and torch.isfinite(state_val).all()

    batch_flip = dict(batch)
    batch_flip["stage_I"] = 1.0 - batch["stage_I"]
    raw_logits_flip, _ = model(batch_flip)
    assert not torch.allclose(raw_logits, raw_logits_flip, atol=1e-4)

    _, log_p, ent = masked_categorical_stats(
        raw_logits, batch["valid_mask"], invalid_value=cfg.control.invalid_logit_mask
    )
    loss = -log_p.mean() + 0.5 * state_val.pow(2).mean() - 0.01 * ent.mean()
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert param.grad.abs().max().item() > 0.0, f"Zero gradient on {name}"


def test_5a_analytical_reorder_point_27_5232() -> None:
    """Test 5a (Notebook) / Test 3 (Spec): Closed-form chance bound r* = 27.5232."""
    r_star = analytical_reorder_point(mu=20.0, sigma=4.0, epsilon=0.03)
    assert abs(r_star - 27.5232) < 1e-4
    assert abs(r_star - 27.52) < 1e-2


def test_5b_pid_monotonic_and_3_epoch_ppo_smoke() -> None:
    """Test 5b: Monotonic PID dual multipliers & 3-epoch Maskable PPO smoke on toy & small."""
    torch.manual_seed(42)
    cfg_s = get_config("small", seed=42)
    pid = PIDLagrangianController(cfg_s)
    lam1, lam2, lam3 = pid.step(0.22), pid.step(0.28), pid.step(0.35)
    assert math.isclose(lam1, 0.0091, abs_tol=1e-6)
    assert math.isclose(lam2, 0.0176, abs_tol=1e-6)
    assert math.isclose(lam3, 0.0287, abs_tol=1e-6)
    assert 0.0 < lam1 < lam2 < lam3

    for preset in ("toy", "small"):
        cfg_p = get_config(preset, seed=42)
        env_p = EVBatterySwapSMDPEnv(cfg_p, use_worst_case_gamma=True)
        agent = MaskablePPOAgent(cfg_p, lr=3e-4, device="cpu")
        for epoch in range(3):
            roll_stats = agent.collect_rollout(env_p, n_episodes=2, seed_start=100 + epoch * 10)
            upd_stats = agent.update(ppo_epochs=2, mini_batch_size=32)
            for key, val in {**roll_stats, **upd_stats}.items():
                assert math.isfinite(val), f"Non-finite metric {key}={val} on {preset} epoch {epoch}"


def test_layer_1_to_3_zero_torch_import_audit() -> None:
    """Strict AST + fresh-subprocess audit confirming Layers 1-3 never import PyTorch."""
    src_dir = pathlib.Path(__file__).resolve().parents[1] / "src"
    pure_modules = (
        "__init__.py",
        "config.py",
        "instance_gen.py",
        "uncertainty_physics.py",
        "mask_engine.py",
        "mdp_env.py",
    )
    for fname in pure_modules:
        tree = ast.parse((src_dir / fname).read_text(encoding="utf-8"))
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
                "import sys, src.config, src.instance_gen, src.uncertainty_physics, "
                "src.mask_engine, src.mdp_env; assert 'torch' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"PyTorch leaked into Layer 1-3: {proc.stderr}"


def test_large_preset_108_nodes_rollout_and_forward_backward() -> None:
    """Verify 'large' preset (N_ccs=8, N_bss=100, K=6 -> 108 nodes) rollout & Actor-Critic pass."""
    torch.manual_seed(42)
    cfg_l = get_config("large", seed=42)
    env_l = EVBatterySwapSMDPEnv(cfg_l, use_worst_case_gamma=True)
    assert env_l.max_micro_steps == 800

    obs = env_l.reset(seed=42)
    device = torch.device("cpu")
    model = EVBSSActorCritic(d_h=128, n_heads=8, d_ff=256, n_layers=3).to(device)
    t_obs = extract_obs_tensors(obs, env_l.inst, cfg_l, device)

    raw_logits, state_val = model(t_obs)
    assert raw_logits.shape == (1, 108) and state_val.shape == (1, 1)
    assert torch.isfinite(raw_logits).all() and torch.isfinite(state_val).all()

    _, lp, ent = masked_categorical_stats(
        raw_logits, t_obs["valid_mask"], invalid_value=cfg_l.control.invalid_logit_mask
    )
    (-lp.mean() + 0.5 * state_val.pow(2).mean() - 0.01 * ent.mean()).backward()
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()

    rng = np.random.default_rng(42)
    done = False
    while not done:
        valid = np.where(obs["valid_mask"])[0]
        assert valid.size > 0
        obs, reward, done, _ = env_l.step(int(rng.choice(valid)))
        assert math.isfinite(reward)
        assert (obs["van_soc"] >= cfg_l.control.van_soc_min - 1e-5).all()
