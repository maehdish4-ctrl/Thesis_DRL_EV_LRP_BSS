"""Comprehensive unit, invariant, latency, and GPU smoke tests for Candidate C.

Verifies:
  1. Exact parameter counts (Actor=84,390, Q1=Q2=109,224, trainable=302,838, EMA=218,448)
     and ZERO InstanceNorm/BatchNorm/LayerNorm modules.
  2. Dynamic PID-Lagrangian Replay Proof (exact analytical delta when `current_lambda_pid`
     changes from 0.0 to 2.0 on identical sampled indices; zero frozen stale multipliers).
  3. Exact zero invalid-action gradient (`max|grad[invalid]| == 0.0`) & strictly valid-masked
     Dueling advantage mean invariance (`< 1e-6` perturbation error).
  4. Drop-in `src/baselines.py:evaluate_episode` compatibility on `toy` and `small`
     (0 SoC/constraint violations), `< 0.15 s` inference latency on `small` (300 steps),
     `< 300 MB` CPU replay RAM, and `< 2.5 GB` GTX 1650 VRAM.
  5. Short GPU smoke test (`collect_episode` + Macro/Micro `update` + optional 2-step
     `warm_start_bc`) checking finite losses, MTL-DW weights, and EMA target drift.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.baselines import evaluate_episode
from src.config import get_config
from src.mdp_env import EVBatterySwapSMDPEnv
from src_v2.cand_c_dsac_gat import (
    DualTimescaleDSACAgent,
    DualTimescaleMaskedActor,
    DualTimescaleMaskedDuelingQ,
    DualTimescalePERBuffer,
    SigmoidGatedResEdgeGAT,
)
from src_v2.features import StatefulV2FeatureExtractor, safe_masked_categorical


def _count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _sample_real_batches(preset: str = "toy", seed: int = 1000) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Extract one real Macro (`stage_I=1`) and one real Micro (`stage_I=0`) feature batch."""
    cfg = get_config(preset=preset, seed=42)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    obs = env.reset(seed=seed)
    extractor = StatefulV2FeatureExtractor(cfg)

    macro_batch = extractor.extract(obs, env.inst, device="cpu")
    valid_idx = np.flatnonzero(obs["valid_mask"])
    act0 = int(valid_idx[0])
    extractor.observe_action(act0, obs, env.inst)
    obs_next, _, done, _ = env.step(act0)

    micro_batch = None
    while not done and micro_batch is None:
        if int(obs_next["stage_I"]) == 0:
            micro_batch = extractor.extract(obs_next, env.inst, device="cpu")
            break
        v_idx = np.flatnonzero(obs_next["valid_mask"])
        a = int(v_idx[0])
        extractor.observe_action(a, obs_next, env.inst)
        obs_next, _, done, _ = env.step(a)

    assert micro_batch is not None
    return macro_batch, micro_batch


# ---------------------------------------------------------------------------
# Test 1: Exact Parameter Counts, Zero Norm Modules, & 2D Fast-Path Parity
# ---------------------------------------------------------------------------
def test_exact_parameter_counts_and_zero_norm_modules() -> None:
    enc = SigmoidGatedResEdgeGAT(d_model=64, n_heads=2)
    actor = DualTimescaleMaskedActor(d_model=64, n_heads=2)
    q_net = DualTimescaleMaskedDuelingQ(d_model=64, n_heads=2)

    assert _count_params(enc) == 51_212
    assert _count_params(actor) == 84_390
    assert _count_params(q_net) == 109_224

    cfg = get_config(preset="toy", seed=42)
    agent = DualTimescaleDSACAgent(cfg, device="cpu")
    trainable = sum(
        p.numel()
        for net in (agent.actor, agent.q1, agent.q2)
        for p in net.parameters()
        if p.requires_grad
    )
    ema_frozen = sum(
        p.numel()
        for net in (agent.q1_tgt, agent.q2_tgt)
        for p in net.parameters()
        if not p.requires_grad
    )
    assert trainable == 302_838
    assert ema_frozen == 218_448
    assert agent.use_bc_warmstart is False

    forbidden_norms = (
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.LayerNorm,
        nn.GroupNorm,
    )
    for net in (agent.actor, agent.q1, agent.q2, agent.q1_tgt, agent.q2_tgt):
        for mod in net.modules():
            assert not isinstance(mod, forbidden_norms), (
                f"Forbidden normalization layer found in Candidate C: {type(mod)}"
            )


def test_single_path_matches_batched_forward_exact() -> None:
    cfg = get_config(preset="small", seed=42)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    obs = env.reset(seed=1000)
    extractor = StatefulV2FeatureExtractor(cfg)
    actor = DualTimescaleMaskedActor(d_model=64, n_heads=2).eval()

    # Check both Macro (step 0) and Micro (after siting)
    for _ in range(4):
        np_feat = extractor.extract_numpy(obs, env.inst)
        batch = extractor.extract(obs, env.inst, device="cpu")
        sc = extractor.static_cache
        assert sc is not None
        stage_i = int(obs["stage_I"])
        cur_node = int(np_feat["cur_node_idx"])
        orig_ccs = int(np_feat["origin_ccs_idx"])

        with torch.inference_mode():
            ref = actor(batch).squeeze(0)
            pt_single = actor.forward_single(
                sc,
                torch.from_numpy(np_feat["x_dyn_act"]),
                torch.from_numpy(np_feat["x_ctx"]),
                stage_i,
                cur_node,
                orig_ccs,
            )
            np_single = torch.from_numpy(
                actor.forward_single_numpy(
                    sc,
                    np_feat["x_dyn_act"],
                    np_feat["x_ctx"],
                    stage_i,
                    cur_node,
                    orig_ccs,
                )
            )

        assert float((ref - pt_single).abs().max().item()) < 1e-5
        assert float((ref - np_single).abs().max().item()) < 1e-5

        act = int(np.flatnonzero(obs["valid_mask"])[0])
        extractor.observe_action(act, obs, env.inst)
        obs, _, done, _ = env.step(act)
        if done:
            break


# ---------------------------------------------------------------------------
# Test 2: Dynamic PID-Lagrangian Replay Proof (ZERO Frozen Dual Multipliers!)
# ---------------------------------------------------------------------------
def test_dynamic_pid_lagrangian_replay_proof() -> None:
    cfg = get_config(preset="toy", seed=42)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    obs = env.reset(seed=1000)
    extractor = StatefulV2FeatureExtractor(cfg)
    feat_mac = extractor.extract_numpy(obs, env.inst)
    sc = extractor.static_cache
    assert sc is not None

    act0 = int(np.flatnonzero(obs["valid_mask"])[0])
    extractor.observe_action(act0, obs, env.inst)
    obs_mic, _, _, _ = env.step(act0)
    feat_mic = extractor.extract_numpy(obs_mic, env.inst)

    buf = DualTimescalePERBuffer(
        micro_capacity=128,
        macro_capacity=64,
        n_step_micro=5,
        gamma_micro=0.995,
        gamma_macro=0.99,
        seed=7,
    )

    # Insert Micro transitions with explicit non-zero sigma_excess & shaping
    for i in range(12):
        buf.add_micro_transition(
            static_cache=sc,
            feat=feat_mic,
            action=int(np.flatnonzero(feat_mic["valid_mask"])[0]),
            next_feat=feat_mic,
            done=(i == 11),
            gamma_pow=0.995**5,
            disc_raw_cost_no_pid=120.0 + 10.0 * i,
            disc_sigma_excess=0.04 + 0.01 * i,
            disc_shaping_delta=2.5 + 0.5 * i,
        )

    # Insert Macro transitions with explicit non-zero sigma_excess
    for i in range(8):
        buf.add_macro_transition(
            static_cache=sc,
            feat=feat_mac,
            action=int(np.flatnonzero(feat_mac["valid_mask"])[0]),
            next_feat=feat_mac,
            done=(i == 7),
            macro_raw_cost_no_pid=450.0 + 50.0 * i,
            macro_sigma_excess=0.12 + 0.02 * i,
            macro_shaping_delta=-1.5 * i,
        )

    reward_scale = 1e-3
    for phase, n_items in (("micro", 12), ("macro", 8)):
        same_indices = np.arange(n_items, dtype=np.int64)
        b_lam0 = buf.sample_batch(
            batch_size=n_items,
            current_lambda_pid=0.0,
            reward_scale=reward_scale,
            use_shaping=False,
            phase=phase,
            indices=same_indices,
        )
        b_lam2 = buf.sample_batch(
            batch_size=n_items,
            current_lambda_pid=2.0,
            reward_scale=reward_scale,
            use_shaping=False,
            phase=phase,
            indices=same_indices,
        )
        # Exact analytical Lagrangian delta: -(2.0 * disc_sigma_excess * 100.0 * reward_scale)
        expected_delta = -(2.0 * b_lam0["disc_sigma_excess"] * 100.0 * reward_scale)
        observed_delta = (b_lam2["rewards"] - b_lam0["rewards"]).numpy()
        assert np.all(b_lam0["disc_sigma_excess"] > 0.0)
        np.testing.assert_allclose(observed_delta, expected_delta, rtol=1e-5, atol=1e-6)

        # Also verify shaping toggle dynamically adds beta_shaping * disc_shaping_delta
        b_shp = buf.sample_batch(
            batch_size=n_items,
            current_lambda_pid=2.0,
            reward_scale=reward_scale,
            use_shaping=True,
            beta_shaping=0.5,
            phase=phase,
            indices=same_indices,
        )
        expected_shp_delta = 0.5 * b_lam2["disc_shaping_delta"]
        observed_shp_delta = (b_shp["rewards"] - b_lam2["rewards"]).numpy()
        np.testing.assert_allclose(observed_shp_delta, expected_shp_delta, rtol=1e-5, atol=1e-6)

    # Verify episode-level add_episode constructs exact discounted sums for Micro & Macro
    steps_seq = []
    for t in range(7):
        is_mac = t in (0, 4)
        steps_seq.append(
            {
                "feat": feat_mac if is_mac else feat_mic,
                "action": int(np.flatnonzero((feat_mac if is_mac else feat_mic)["valid_mask"])[0]),
                "stage_I": 1 if is_mac else 0,
                "active_van": 0,
                "raw_cost_no_pid": 100.0 + t,
                "sigma_excess": 0.05 * (t + 1),
                "shaping_delta": 0.0,
                "done": t == 6,
            }
        )
    buf2 = DualTimescalePERBuffer(
        micro_capacity=64, macro_capacity=32, n_step_micro=5, gamma_micro=0.995, gamma_macro=0.99
    )
    n_mic, n_mac = buf2.add_episode(sc, steps_seq)
    assert n_mic == 5  # steps 1, 2, 3, 5, 6
    assert n_mac == 2  # steps 0 (subtour [0..3]) and 4 (subtour [4..6])
    # First macro subtour sums steps 0..3 exactly
    expected_mac0_sig = sum(0.05 * (t + 1) for t in range(4))
    assert math.isclose(float(buf2.macro.disc_sigma_excess[0]), expected_mac0_sig, rel_tol=1e-7)
    # First micro step (t=1) discounts steps 1..5 with gamma_micro=0.995
    expected_mic0_sig = sum((0.995**k) * (0.05 * (1 + k + 1)) for k in range(5))
    assert math.isclose(float(buf2.micro.disc_sigma_excess[0]), expected_mic0_sig, rel_tol=1e-7)


# ---------------------------------------------------------------------------
# Test 3: Exact Zero Invalid-Action Gradient & Masked Dueling Mean Invariance
# ---------------------------------------------------------------------------
def test_zero_invalid_action_gradient_and_masked_dueling_invariance() -> None:
    macro_batch, micro_batch = _sample_real_batches(preset="small", seed=1000)
    actor = DualTimescaleMaskedActor(d_model=64, n_heads=2)
    q_net = DualTimescaleMaskedDuelingQ(d_model=64, n_heads=2)

    for phase, batch in (("macro", macro_batch), ("micro", micro_batch)):
        valid_mask = batch["valid_mask"].bool()
        assert bool((~valid_mask).any()), f"Expected some invalid actions in {phase} batch."

        # (a) Exact zero invalid-action gradient through safe_masked_categorical
        raw_logits = actor(batch, phase=phase)
        raw_logits.retain_grad()
        _, log_p, ent = safe_masked_categorical(raw_logits, valid_mask, deterministic=False)
        (log_p.sum() + 0.1 * ent.sum()).backward()
        assert raw_logits.grad is not None
        assert float(raw_logits.grad[~valid_mask].abs().max().item()) == 0.0

        # (b) Exact zero invalid-action gradient through SAC masked policy objective
        actor.zero_grad(set_to_none=True)
        raw_logits2 = actor(batch, phase=phase)
        raw_logits2.retain_grad()
        masked = raw_logits2.float().masked_fill(~valid_mask, -1e8)
        lp = F.log_softmax(masked, dim=-1)
        probs = torch.exp(lp).masked_fill(~valid_mask, 0.0)
        safe_lp = lp.masked_fill(~valid_mask, 0.0)
        with torch.no_grad():
            q_vals = q_net(batch, phase=phase)
        loss_pi = (probs * (0.2 * safe_lp - q_vals)).sum(dim=-1).mean()
        loss_pi.backward()
        assert raw_logits2.grad is not None
        assert float(raw_logits2.grad[~valid_mask].abs().max().item()) == 0.0

        # (c) Strictly valid-masked Dueling Q mean invariance + zero invalid grad
        q_net.zero_grad(set_to_none=True)
        val, raw_adv, q_orig = q_net.forward_components(batch, phase=phase)
        raw_adv.retain_grad()
        q_orig[valid_mask].sum().backward()
        assert raw_adv.grad is not None
        assert float(raw_adv.grad[~valid_mask].abs().max().item()) == 0.0
        assert float(q_orig[~valid_mask].abs().max().item()) == 0.0

        # Perturb invalid advantages by massive values; valid Q(s,a) must be unchanged (< 1e-6)
        perturbed_adv = raw_adv.detach().clone()
        perturbed_adv[~valid_mask] = 1e6
        q_pert = q_net.combine_masked_dueling(val.detach(), perturbed_adv, valid_mask)
        max_diff_valid = float((q_pert[valid_mask] - q_orig.detach()[valid_mask]).abs().max().item())
        assert max_diff_valid < 1e-6
        assert float(q_pert[~valid_mask].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# Test 4: Drop-in evaluate_episode, Latency (< 0.15 s), CPU RAM, & GTX 1650 VRAM
# ---------------------------------------------------------------------------
def test_dropin_evaluate_episode_latency_and_vram() -> None:
    # (a) Drop-in evaluate_episode on toy & small with 0 SoC / constraint violations
    for preset in ("toy", "small"):
        cfg = get_config(preset=preset, seed=42)
        env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
        agent = DualTimescaleDSACAgent(cfg, device="cpu")
        kpis = evaluate_episode(env, agent, seed=1000, deterministic=True)
        assert kpis["soc_violations"] == 0.0
        assert kpis["constraint_violations"] == 0.0
        assert kpis["completed"] == 1.0
        assert kpis["cum_cost"] > 0.0 and math.isfinite(kpis["cum_cost"])
        assert kpis["steps"] > 0.0

    # (b) Single-pass 300-step inference latency on `small` MUST be < 0.15 s
    cfg_small = get_config(preset="small", seed=42)
    env_small = EVBatterySwapSMDPEnv(cfg_small, use_worst_case_gamma=True)
    agent_small = DualTimescaleDSACAgent(cfg_small, device="cpu")
    obs = env_small.reset(seed=1000)
    feat = agent_small.feature_extractor.extract_numpy(obs, env_small.inst)
    sc = agent_small.feature_extractor.static_cache
    assert sc is not None

    # Warmup once
    agent_small.actor.forward_single_numpy(sc, feat["x_dyn_act"], feat["x_ctx"], 0, 0, 0)
    t0 = time.perf_counter()
    for _ in range(300):
        logits_np = agent_small.actor.forward_single_numpy(
            sc, feat["x_dyn_act"], feat["x_ctx"], 0, 0, 0
        )
        _ = int(np.argmax(np.where(feat["valid_mask"], logits_np, -1e8)))
    elapsed_300 = time.perf_counter() - t0
    assert elapsed_300 < 0.15, f"300-step inference latency {elapsed_300:.4f}s >= 0.15s!"

    # (c) Verify full-capacity small replay buffer CPU RAM footprint < 300 MB
    buf_small = DualTimescalePERBuffer(micro_capacity=50_000, macro_capacity=15_000)
    buf_small.add_micro_transition(
        static_cache=sc,
        feat=feat,
        action=0,
        next_feat=feat,
        done=False,
        gamma_pow=0.995**5,
        disc_raw_cost_no_pid=10.0,
        disc_sigma_excess=0.0,
    )
    buf_small.add_macro_transition(
        static_cache=sc,
        feat=feat,
        action=0,
        next_feat=feat,
        done=False,
        macro_raw_cost_no_pid=10.0,
        macro_sigma_excess=0.0,
    )
    ram_mb = buf_small.memory_bytes() / (1024.0 * 1024.0)
    assert ram_mb < 300.0, f"Replay CPU RAM {ram_mb:.1f} MB exceeded 300 MB ceiling!"

    # (d) Peak GTX 1650 VRAM check on `small` B=64 Macro+Micro update (< 2.5 GB)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        agent_gpu = DualTimescaleDSACAgent(
            cfg_small, device="cuda", micro_capacity=2048, macro_capacity=512
        )
        agent_gpu.collect_episode(env_small, seed=1000)
        stats = agent_gpu.update(batch_size=64, macro_batch_size=32, min_macro_samples=2)
        assert stats["updated"] == 1.0
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024.0**3)
        assert peak_vram_gb < 2.5, f"Peak VRAM {peak_vram_gb:.3f} GB >= 2.5 GB!"


# ---------------------------------------------------------------------------
# Test 5: Short GPU Smoke Test (collect_episode + Macro/Micro update + BC)
# ---------------------------------------------------------------------------
def test_gpu_smoke_collect_update_mtl_ema_and_bc() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = get_config(preset="toy", seed=42)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    agent = DualTimescaleDSACAgent(
        cfg,
        device=device,
        micro_capacity=4096,
        macro_capacity=1024,
        use_shaping=True,
    )

    ep1 = agent.collect_episode(env, seed=1000)
    ep2 = agent.collect_episode(env, seed=1001)
    assert ep1["n_micro_added"] > 0 and ep1["n_macro_added"] > 0
    assert ep2["n_micro_added"] > 0 and ep2["n_macro_added"] > 0

    q1_tgt_before = [p.detach().clone() for p in agent.q1_tgt.parameters()]
    q2_tgt_before = [p.detach().clone() for p in agent.q2_tgt.parameters()]

    last_stats: dict[str, float] = {}
    for step_idx in range(4):
        agent.set_progress(step_idx / 4.0)
        last_stats = agent.update(batch_size=32, macro_batch_size=8, min_macro_samples=2)
        assert last_stats["updated"] == 1.0
        for key in (
            "loss_q1",
            "loss_q2",
            "loss_pi",
            "alpha_macro",
            "alpha_micro",
            "mtl_w_q_macro",
            "mtl_w_q_micro",
            "mtl_w_pi_macro",
            "mtl_w_pi_micro",
        ):
            assert math.isfinite(last_stats[key]), f"Non-finite metric {key}={last_stats[key]}"

    # MTL-DW weights remain positive and sum to 2.0
    assert math.isclose(
        last_stats["mtl_w_q_macro"] + last_stats["mtl_w_q_micro"], 2.0, rel_tol=1e-5
    )
    assert math.isclose(
        last_stats["mtl_w_pi_macro"] + last_stats["mtl_w_pi_micro"], 2.0, rel_tol=1e-5
    )
    assert last_stats["mtl_w_q_macro"] > 0.0 and last_stats["mtl_w_q_micro"] > 0.0

    # EMA targets drifted strictly from initial snapshot and remain frozen
    drift_q1 = max(
        float((p1 - p0).abs().max().item())
        for p1, p0 in zip(agent.q1_tgt.parameters(), q1_tgt_before)
    )
    drift_q2 = max(
        float((p1 - p0).abs().max().item())
        for p1, p0 in zip(agent.q2_tgt.parameters(), q2_tgt_before)
    )
    assert drift_q1 > 0.0 and drift_q2 > 0.0
    assert all(not p.requires_grad for p in agent.q1_tgt.parameters())
    assert all(not p.requires_grad for p in agent.q2_tgt.parameters())

    # Optional ablatable Stage-1 BC warm-start (2-step smoke on SharpUrgencyPolicy)
    bc_stats = agent.warm_start_bc(
        env,
        n_episodes=1,
        n_steps=2,
        batch_size=32,
        seed_start=1000,
        pretrain_q_steps=1,
    )
    assert math.isfinite(bc_stats["bc_loss"]) and bc_stats["bc_loss"] >= 0.0
    assert 0.0 <= bc_stats["bc_acc"] <= 1.0
    assert bc_stats["bc_samples"] > 0

    # Checkpoint state_dict round-trip + post-update drop-in evaluation
    ckpt = agent.state_dict()
    agent.load_state_dict(ckpt)
    eval_res = evaluate_episode(env, agent, seed=1000, deterministic=True)
    assert eval_res["soc_violations"] == 0.0
    assert eval_res["constraint_violations"] == 0.0
    assert eval_res["completed"] == 1.0
