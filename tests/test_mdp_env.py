"""Unit & rollout tests for Layer 3 Dual-Clock SMDP environment (Task T06)."""

import ast
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from src.config import get_config
from src.mdp_env import EVBatterySwapSMDPEnv


@pytest.mark.parametrize("preset", ["toy", "small"])
def test_3_twenty_zero_violation_rollouts_toy_and_small(preset: str) -> None:
    """Test 3 (Notebook) / Test 4 (Spec): 20/20 zero-violation U_Gamma SMDP rollouts."""
    cfg = get_config(preset, seed=42)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)

    for ep in range(20):
        obs = env.reset(seed=100 + ep)
        init_pool_totals = obs["pool_4state"].sum(axis=-1).copy()
        init_bss_totals = (obs["bss_full"] + obs["bss_empty"]).copy()
        init_net_totals = init_pool_totals.sum(axis=0) + init_bss_totals.sum(axis=0)

        ep_rng = np.random.default_rng(500 + ep)
        done = False
        while not done:
            valid_actions = np.where(obs["valid_mask"])[0]
            assert valid_actions.size > 0, f"Deadlock in {preset} ep {ep}"
            action = int(ep_rng.choice(valid_actions))
            obs, reward, done, info = env.step(action)

            assert math.isfinite(reward)
            assert math.isfinite(info["cum_cost"])
            assert math.isfinite(info["sigma_t"])
            assert math.isfinite(info["lambda_pid"])
            assert (obs["van_soc"] >= cfg.control.van_soc_min - 1e-5).all(), (
                f"SoC < 0.10 violation in {preset} ep {ep}: {obs['van_soc']}"
            )

        assert np.array_equal(obs["pool_4state"].sum(axis=-1), init_pool_totals), (
            f"Final Eq. 3-13 CCS mass conservation failed in {preset} ep {ep}"
        )
        assert np.array_equal(obs["bss_full"] + obs["bss_empty"], init_bss_totals)
        final_net = (
            obs["pool_4state"].sum(axis=(0, 2))
            + (obs["bss_full"] + obs["bss_empty"]).sum(axis=0)
            + (obs["van_full"] + obs["van_empty"]).sum(axis=0)
        )
        assert np.array_equal(final_net, init_net_totals), (
            f"Final Eq. 3-13b network mass conservation failed in {preset} ep {ep}"
        )


def test_large_preset_dynamic_max_micro_steps_and_rollout() -> None:
    """Verify max_micro_steps = max(400, 8 * n_bss) across presets & full 'large' rollout."""
    assert EVBatterySwapSMDPEnv(get_config("toy")).max_micro_steps == 400
    assert EVBatterySwapSMDPEnv(get_config("small")).max_micro_steps == 400
    assert EVBatterySwapSMDPEnv(get_config("medium")).max_micro_steps == 400

    cfg_large = get_config("large", seed=42)
    env_large = EVBatterySwapSMDPEnv(cfg_large, use_worst_case_gamma=True)
    assert env_large.max_micro_steps == 800

    obs = env_large.reset(seed=100)
    init_net_totals = (
        obs["pool_4state"].sum(axis=(0, 2)) + (obs["bss_full"] + obs["bss_empty"]).sum(axis=0)
    )
    ep_rng = np.random.default_rng(500)
    done = False
    while not done:
        valid_actions = np.where(obs["valid_mask"])[0]
        assert valid_actions.size > 0
        obs, reward, done, info = env_large.step(int(ep_rng.choice(valid_actions)))
        assert math.isfinite(reward)
        assert (obs["van_soc"] >= cfg_large.control.van_soc_min - 1e-5).all()

    assert done is True
    assert math.isfinite(info["cum_cost"])
    final_net = (
        obs["pool_4state"].sum(axis=(0, 2))
        + (obs["bss_full"] + obs["bss_empty"]).sum(axis=0)
        + (obs["van_full"] + obs["van_empty"]).sum(axis=0)
    )
    assert np.array_equal(final_net, init_net_totals)


def test_mdp_env_determinism_and_error_guards() -> None:
    """Verify deterministic trajectory replay, invalid action rejection, and post-done guard."""
    cfg = get_config("toy", seed=42)

    def _run_episode() -> tuple[list[float], float]:
        env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=False)
        obs = env.reset(seed=42)
        rng = np.random.default_rng(77)
        rewards: list[float] = []
        done = False
        while not done:
            valid = np.where(obs["valid_mask"])[0]
            obs, r, done, info = env.step(int(rng.choice(valid)))
            rewards.append(r)
        return rewards, info["cum_cost"]

    rew_a, cost_a = _run_episode()
    rew_b, cost_b = _run_episode()
    assert rew_a == rew_b
    assert cost_a == cost_b

    env = EVBatterySwapSMDPEnv(cfg)
    obs = env.reset(seed=42)
    invalid_actions = np.where(~obs["valid_mask"])[0]
    assert invalid_actions.size > 0
    with pytest.raises(ValueError, match="Invalid action"):
        env.step(int(invalid_actions[0]))

    # Finish episode then confirm RuntimeError on stepping past termination
    rng = np.random.default_rng(77)
    done = False
    while not done:
        valid = np.where(obs["valid_mask"])[0]
        obs, _, done, _ = env.step(int(rng.choice(valid)))
    with pytest.raises(RuntimeError, match="already finished"):
        env.step(0)


def test_zero_torch_dependency_mdp_env() -> None:
    """Layer 3 mdp_env.py must never import torch."""
    src_path = pathlib.Path(__file__).resolve().parents[1] / "src" / "mdp_env.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "torch" for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] != "torch"

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, src.mdp_env; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected torch import or failure: {proc.stderr}"
