"""Unit & integration tests for Constrained Maskable PPO agent (Task T09 / Test 2 & 5b)."""

import math
import pathlib

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.config import get_config
from src.graph_encoder import extract_obs_tensors
from src.mask_engine import apply_logit_mask
from src.mdp_env import EVBatterySwapSMDPEnv
from src.ppo_agent import MaskablePPOAgent, RolloutBuffer, masked_categorical_stats


def test_2_theorem_1_zero_gradient_on_invalid_actions() -> None:
    """Test 2 (Notebook & Spec): Theorem 1 zero invalid gradient & AMP float32 NaN-safe masking."""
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
    assert torch.isfinite(log_p).all() and torch.isfinite(ent).all()
    loss = -log_p.mean() - 0.01 * ent.mean()
    loss.backward()

    assert raw_logits.grad is not None
    max_invalid_grad = raw_logits.grad[~valid_mask_t].abs().max().item()
    max_valid_grad = raw_logits.grad[valid_mask_t].abs().max().item()
    assert max_invalid_grad < 1e-7
    assert max_valid_grad > 1e-4

    # Verify float16 / bfloat16 inputs (simulating CUDA AMP output) cast safely to float32
    for amp_dtype in (torch.float16, torch.bfloat16):
        logits_amp = torch.randn(4, 12, dtype=amp_dtype, requires_grad=True)
        act_a, lp_a, ent_a = masked_categorical_stats(
            logits_amp, valid_mask_t, invalid_value=cfg.control.invalid_logit_mask
        )
        assert lp_a.dtype == torch.float32 and ent_a.dtype == torch.float32
        assert torch.isfinite(lp_a).all() and torch.isfinite(ent_a).all()
        assert (ent_a >= 0.0).all()
        assert bool(valid_mask_t[torch.arange(4), act_a].all())
        (-lp_a.mean() - 0.01 * ent_a.mean()).backward()
        assert logits_amp.grad is not None
        assert logits_amp.grad[~valid_mask_t].abs().max().item() < 1e-7

    # Single valid action per row: safe_log_p prevents 0 * (-1e8) = NaN
    single_mask = torch.zeros((2, 6), dtype=bool)
    single_mask[0, 2] = True
    single_mask[1, 5] = True
    act_s, lp_s, ent_s = masked_categorical_stats(torch.randn(2, 6), single_mask)
    assert torch.equal(act_s, torch.tensor([2, 5]))
    assert torch.allclose(lp_s, torch.zeros(2), atol=1e-6)
    assert torch.allclose(ent_s, torch.zeros(2), atol=1e-6)

    # All-False mask must raise RuntimeError rather than producing NaN
    with pytest.raises(RuntimeError, match="zero valid actions"):
        masked_categorical_stats(torch.randn(1, 4), torch.zeros((1, 4), dtype=bool))


def test_gae_gamma_1_multi_episode_boundary() -> None:
    """Verify undiscounted GAE (Eq. 3-28a..b, gamma=1.0) respects episode done boundaries."""
    cfg = get_config("toy", seed=42)
    agent = MaskablePPOAgent(cfg, device="cpu")

    # Populate 2 short episodes: rewards [-1, -2] (ep1) and [-3, -4] (ep2), values [0.5, 0.2, 0.8, 0.4]
    dummy_obs = {"stage_I": torch.zeros((1, 1))}
    rewards = [-1.0, -2.0, -3.0, -4.0]
    values = [0.5, 0.2, 0.8, 0.4]
    dones = [False, True, False, True]
    for r, v, d in zip(rewards, values, dones, strict=True):
        agent.buffer.add(dummy_obs, action=0, log_prob=-0.1, value=v, reward=r, done=d)

    adv_t, ret_t = agent._compute_gae()
    assert adv_t.shape == (4,) and ret_t.shape == (4,)
    assert torch.isfinite(adv_t).all() and torch.isfinite(ret_t).all()
    assert math.isclose(float(adv_t.mean().item()), 0.0, abs_tol=1e-6)

    # Exact hand-computed GAE (gamma=1.0, lam=0.95):
    # t=3 (done): delta3 = -4.0 - 0.4 = -4.4 => gae3 = -4.4
    # t=2: delta2 = -3.0 + 0.4 - 0.8 = -3.4 => gae2 = -3.4 + 0.95 * (-4.4) = -7.58
    # t=1 (done): delta1 = -2.0 - 0.2 = -2.2 => gae1 = -2.2 (no leakage from ep2!)
    # t=0: delta0 = -1.0 + 0.2 - 0.5 = -1.3 => gae0 = -1.3 + 0.95 * (-2.2) = -3.39
    expected_raw_adv = np.array([-3.39, -2.20, -7.58, -4.40], dtype=np.float32)
    expected_ret = expected_raw_adv + np.array(values, dtype=np.float32)
    assert np.allclose(ret_t.numpy(), expected_ret, atol=1e-5)


@pytest.mark.parametrize("preset", ["toy", "small"])
def test_5b_ppo_three_epoch_smoke_toy_and_small(preset: str) -> None:
    """Test 5b (PPO): 3-epoch collect_rollout -> update smoke run with zero NaN/Inf."""
    torch.manual_seed(42)
    cfg = get_config(preset, seed=42)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    agent = MaskablePPOAgent(cfg, lr=3e-4, device="cpu")

    # Empty buffer guard
    with pytest.raises(RuntimeError, match="empty"):
        agent.update()

    for epoch in range(3):
        roll_stats = agent.collect_rollout(env, n_episodes=2, seed_start=100 + epoch * 10)
        assert roll_stats["num_steps"] > 0.0
        upd_stats = agent.update(ppo_epochs=2, mini_batch_size=32)
        for key, val in {**roll_stats, **upd_stats}.items():
            assert math.isfinite(val), f"Non-finite metric {key}={val} on {preset} epoch {epoch}"


def test_checkpoint_save_and_load_roundtrip(tmp_path: pathlib.Path) -> None:
    """Verify MaskablePPOAgent checkpoint save/load restores exact policy predictions."""
    torch.manual_seed(42)
    cfg = get_config("toy", seed=42)
    env = EVBatterySwapSMDPEnv(cfg)
    obs = env.reset(seed=42)

    agent_a = MaskablePPOAgent(cfg, device="cpu", checkpoint_dir=str(tmp_path))
    act_a, lp_a, val_a, t_a = agent_a.select_action(obs, env.inst, deterministic=True)
    assert t_a["valid_mask"].shape == (1, cfg.n_total_nodes)

    ckpt_path = agent_a.save_checkpoint("test_ckpt.pt", extra={"epoch": 3, "preset": "toy"})
    assert pathlib.Path(ckpt_path).exists()

    agent_b = MaskablePPOAgent(cfg, device="cpu", checkpoint_dir=str(tmp_path))
    extra = agent_b.load_checkpoint("test_ckpt.pt")
    assert extra == {"epoch": 3, "preset": "toy"}

    act_b, lp_b, val_b, _ = agent_b.select_action(obs, env.inst, deterministic=True)
    assert act_a == act_b
    assert math.isclose(lp_a, lp_b, abs_tol=1e-6)
    assert math.isclose(val_a, val_b, abs_tol=1e-6)

    # RolloutBuffer length & extract_obs_tensors sanity
    buf = RolloutBuffer()
    assert len(buf) == 0
    buf.add(extract_obs_tensors(obs, env.inst, cfg, torch.device("cpu")), act_a, lp_a, val_a, -1.0, False)
    assert len(buf) == 1
