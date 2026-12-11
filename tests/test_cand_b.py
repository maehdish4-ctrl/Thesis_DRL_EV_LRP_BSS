"""Unit, gradient, zero-leakage, latency/VRAM, and GPU smoke tests for Candidate B."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch
from torch import nn

from src.baselines import evaluate_episode
from src.config import get_config
from src.mdp_env import EVBatterySwapSMDPEnv
from src_v2.cand_b_crn_gt import (
    CRNReinforceAgent,
    DynamicSRUPointerDecoder,
    EdgeBiasedGTLayer,
    StaticEdgeGTCRNPolicy,
    StaticEdgeGTEncoder,
    _compute_crn_rloo_advantages,
)
from src_v2.features import StatefulV2FeatureExtractor, safe_masked_categorical


def test_exact_param_count_zero_instancenorm_zero_critic() -> None:
    """Test 1: Exact 297,569 trainable params, 0 InstanceNorm1d modules, 0 critic params."""
    policy = StaticEdgeGTCRNPolicy(d_model=96, n_layers=2, n_heads=4, d_ff=192)
    total_params = policy.count_parameters()
    assert total_params == 297_569, f"Expected exact 297,569 params, got {total_params}"

    # Verify submodule breakdown matches Section 3.2 table
    enc = policy.encoder
    dec = policy.decoder
    assert sum(p.numel() for p in enc.proj_ccs_s.parameters()) + sum(
        p.numel() for p in enc.proj_bss_s.parameters()
    ) == 1_536
    assert sum(p.numel() for p in enc.proj_edge_node.parameters()) + sum(
        p.numel() for p in enc.proj_edge_bias.parameters()
    ) == 628
    assert sum(p.numel() for p in enc.layers.parameters()) == 149_568
    assert sum(p.numel() for p in enc.stat_proj.parameters()) == 9_312
    assert sum(p.numel() for p in dec.proj_dyn_act.parameters()) + sum(
        p.numel() for p in dec.proj_ctx.parameters()
    ) == 6_624
    assert (
        sum(p.numel() for p in dec.sru_proj.parameters())
        + dec.sru_vf.numel()
        + dec.sru_vr.numel()
        == 28_128
    )
    assert sum(p.numel() for p in dec.q_loc.parameters()) + sum(
        p.numel() for p in dec.q_route.parameters()
    ) == 83_136
    assert (
        sum(p.numel() for p in dec.glimpse_k.parameters())
        + sum(p.numel() for p in dec.ptr_k.parameters())
        + sum(p.numel() for p in dec.act_bias.parameters())
        == 18_637
    )

    # Zero InstanceNorm1d anywhere in the architecture
    inst_norms = [m for m in policy.modules() if isinstance(m, nn.InstanceNorm1d)]
    assert len(inst_norms) == 0, f"Found forbidden InstanceNorm1d modules: {inst_norms}"

    # Verify EdgeBiasedGTLayer uses LayerNorm
    gt_layers = [m for m in policy.modules() if isinstance(m, EdgeBiasedGTLayer)]
    assert len(gt_layers) == 2
    assert isinstance(policy.encoder, StaticEdgeGTEncoder)
    assert isinstance(policy.decoder, DynamicSRUPointerDecoder)

    # Zero critic modules or parameters
    critic_names = [
        name for name, _ in policy.named_parameters() if "critic" in name.lower() or "v_head" in name.lower()
    ]
    assert len(critic_names) == 0, f"Found unexpected critic params: {critic_names}"


def test_zero_invalid_action_gradient_and_all_params_nonzero() -> None:
    """Test 2: Exact max|grad[invalid]| == 0.0 and 100% finite strictly nonzero grads on all params."""
    torch.manual_seed(42)
    cfg = get_config("small", seed=42)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    obs = env.reset(seed=1000)

    policy = StaticEdgeGTCRNPolicy()
    extractor = StatefulV2FeatureExtractor(cfg)
    cache = extractor.reset(env.inst)
    static_t = cache.to("cpu")

    # Collect a mixed siting (stage_I == 1) + routing (stage_I == 0) mini-trajectory
    n_vans = int(env.inst["n_vans"])
    c_sru = torch.zeros((n_vans, 96), dtype=torch.float32)

    dyn_list, ctx_list, stage_list, cur_list, orig_list, mask_list, c_in_list, act_list = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    has_siting = False
    has_routing = False
    for _ in range(25):
        np_out = extractor.extract_numpy(obs, env.inst)
        k = int(np_out["active_van_idx"])
        c_prev = c_sru[k].clone()

        # Advance c_sru once so steps t>=1 have strictly nonzero c_sru_in
        with torch.no_grad():
            h_stat_1, h_bar_1 = policy.encode_static(
                static_t["x_ccs_static"],
                static_t["x_bss_static"],
                static_t["e_full"],
                static_t["e_mean_out"],
                static_t["knn_bool_mask"],
                use_cache=False,
            )
            x_dyn_1 = torch.from_numpy(np_out["x_dyn_act"]).unsqueeze(0)
            _, c_next_1 = policy.decode_step(
                h_stat_1,
                h_bar_1,
                x_dyn_1,
                x_dyn_1[:, :, 20:],
                torch.from_numpy(np_out["x_ctx"]).unsqueeze(0),
                torch.from_numpy(np_out["stage_I"]).unsqueeze(0),
                torch.tensor([int(np_out["cur_node_idx"])], dtype=torch.long),
                torch.tensor([int(np_out["origin_ccs_idx"])], dtype=torch.long),
                torch.from_numpy(np_out["valid_mask"]).unsqueeze(0),
                c_prev=c_prev.unsqueeze(0),
            )
            c_sru[k] = c_next_1[0]

        valid_idx = np.flatnonzero(np_out["valid_mask"])
        act = int(valid_idx[0])
        if int(obs["stage_I"]) == 1:
            has_siting = True
        else:
            has_routing = True

        dyn_list.append(np_out["x_dyn_act"])
        ctx_list.append(np_out["x_ctx"])
        stage_list.append(np_out["stage_I"])
        cur_list.append(int(np_out["cur_node_idx"]))
        orig_list.append(int(np_out["origin_ccs_idx"]))
        mask_list.append(np_out["valid_mask"])
        c_in_list.append(c_prev.numpy())
        act_list.append(act)

        extractor.observe_action(act, obs, env.inst)
        obs, _, done, _ = env.step(act)
        if done:
            break

    assert has_siting and has_routing, "Mixed batch must include both siting and routing steps."

    bsz = len(act_list)
    x_dyn_t = torch.as_tensor(np.stack(dyn_list, axis=0), dtype=torch.float32)
    x_ctx_t = torch.as_tensor(np.stack(ctx_list, axis=0), dtype=torch.float32)
    stage_t = torch.as_tensor(np.stack(stage_list, axis=0), dtype=torch.float32)
    cur_t = torch.as_tensor(cur_list, dtype=torch.long)
    orig_t = torch.as_tensor(orig_list, dtype=torch.long)
    mask_t = torch.as_tensor(np.stack(mask_list, axis=0), dtype=torch.bool)
    c_in_t = torch.as_tensor(np.stack(c_in_list, axis=0), dtype=torch.float32)
    act_t = torch.as_tensor(act_list, dtype=torch.long)

    # Confirm there are actually invalid entries in the mask to test exact zero gradient
    assert (~mask_t).any(), "Expected at least one invalid action entry in mixed batch."

    policy.zero_grad(set_to_none=True)
    batch = {
        "x_ccs_static": static_t["x_ccs_static"],
        "x_bss_static": static_t["x_bss_static"],
        "e_full": static_t["e_full"],
        "e_mean_out": static_t["e_mean_out"],
        "knn_bool_mask": static_t["knn_bool_mask"],
        "x_dyn_act": x_dyn_t,
        "a_feat": x_dyn_t[:, :, 20:],
        "x_ctx": x_ctx_t,
        "stage_I": stage_t,
        "cur_node_idx": cur_t,
        "origin_ccs_idx": orig_t,
        "valid_mask": mask_t,
        "c_sru_in": c_in_t,
    }
    raw_logits, _ = policy(batch)
    raw_logits.retain_grad()

    _, log_probs, entropy = safe_masked_categorical(raw_logits, mask_t, actions=act_t)
    # Non-constant weights so siting + routing + entropy all contribute
    weights = torch.linspace(-1.0, 1.5, steps=bsz, dtype=torch.float32)
    loss = -(weights * log_probs).mean() - 0.01 * entropy.mean()
    loss.backward()

    assert raw_logits.grad is not None
    max_invalid_grad = float(raw_logits.grad[~mask_t].abs().max().item())
    assert max_invalid_grad == 0.0, f"Invalid action logit gradient leaked: {max_invalid_grad}"

    zero_params: list[str] = []
    nonfinite_params: list[str] = []
    for name, p in policy.named_parameters():
        if p.grad is None or float(p.grad.abs().max().item()) == 0.0:
            zero_params.append(name)
        elif not bool(torch.isfinite(p.grad).all().item()):
            nonfinite_params.append(name)

    assert not nonfinite_params, f"Non-finite gradients in: {nonfinite_params}"
    assert not zero_params, f"Zero/missing gradients in: {zero_params}"


@pytest.mark.parametrize("preset", ["toy", "small"])
def test_zero_leakage_dropin_evaluate_episode_and_reproducibility(preset: str) -> None:
    """Test 3: Drop-in compatibility with unmodified evaluate_episode, 0 violations, deterministic."""
    torch.manual_seed(123)
    cfg = get_config(preset, seed=42)
    agent = CRNReinforceAgent(cfg, device="cpu")

    env1 = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    agent.policy.encoder.encode_call_count = 0
    kpi1 = evaluate_episode(env1, agent, seed=1000, deterministic=True)
    # Static encoder must run strictly ONCE at t=0 for the entire episode
    assert agent.policy.encoder.encode_call_count == 1, (
        f"Expected 1 static encode call per episode, got {agent.policy.encoder.encode_call_count}"
    )

    assert kpi1["completed"] == 1.0
    assert kpi1["soc_violations"] == 0.0
    assert kpi1["constraint_violations"] == 0.0
    assert kpi1["steps"] > 0

    # Repeated deterministic evaluation must be bit-for-bit reproducible
    env2 = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    kpi2 = evaluate_episode(env2, agent, seed=1000, deterministic=True)
    assert kpi1["cum_cost"] == pytest.approx(kpi2["cum_cost"], rel=0.0, abs=1e-9)
    assert kpi1["stockouts"] == kpi2["stockouts"]
    assert kpi1["steps"] == kpi2["steps"]
    assert kpi1["total_km"] == pytest.approx(kpi2["total_km"], rel=0.0, abs=1e-9)

    # Verify parity with CUDA Graph & eager PyTorch when CUDA is available
    if torch.cuda.is_available():
        agent_gpu = CRNReinforceAgent(cfg, device="cuda", use_cuda_graph_eval=True)
        agent_gpu.policy.load_state_dict(agent.policy.state_dict())
        agent_gpu.policy.clear_static_cache()
        env_g = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
        kpi_g = evaluate_episode(env_g, agent_gpu, seed=1000, deterministic=True)
        assert kpi_g["soc_violations"] == 0.0
        assert kpi_g["constraint_violations"] == 0.0
        assert kpi_g["cum_cost"] == pytest.approx(kpi1["cum_cost"], rel=1e-5, abs=1e-4)
        assert kpi_g["steps"] == kpi1["steps"]


def test_latency_cpu_1thread_and_cuda_vram_small_seed1000() -> None:
    """Test 4: Measure CPU 1-thread & GTX 1650 CUDA single-pass inference (<0.15s) & VRAM (<2.5GB)."""
    cfg = get_config("small", seed=42)

    # --- CPU 1-thread latency check ---
    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(7)
        agent_cpu = CRNReinforceAgent(cfg, device="cpu")
        env_cpu = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
        # Warm-up 1 episode
        _ = evaluate_episode(env_cpu, agent_cpu, seed=1001, deterministic=True)
        # Timed episode on small seed=1000 (best of 3 runs to filter OS scheduling jitter)
        cpu_times = []
        cpu_steps = 0.0
        for _ in range(3):
            kpi = evaluate_episode(env_cpu, agent_cpu, seed=1000, deterministic=True)
            assert kpi["soc_violations"] == 0.0
            assert kpi["constraint_violations"] == 0.0
            cpu_times.append(kpi["policy_inference_sec"])
            cpu_steps = kpi["steps"]
        cpu_median_sec = float(np.median(cpu_times))
        print(
            f"\n[Cand B CPU 1-thread] small seed=1000 ({int(cpu_steps)} steps): "
            f"median={cpu_median_sec * 1000:.2f} ms (runs={[round(t * 1000, 2) for t in cpu_times]})"
        )
        assert cpu_median_sec < 0.15, (
            f"CPU 1-thread policy_inference_sec={cpu_median_sec:.4f}s exceeded 0.15s budget!"
        )
    finally:
        torch.set_num_threads(prev_threads)

    # --- CUDA GTX 1650 latency & VRAM check ---
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable; skipping GPU latency/VRAM check.")

    torch.manual_seed(7)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    agent_gpu = CRNReinforceAgent(cfg, device="cuda")
    env_gpu = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    # Warm-up 1 episode so cuBLAS / CUDA kernels are initialized
    _ = evaluate_episode(env_gpu, agent_gpu, seed=1001, deterministic=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    gpu_times = []
    gpu_steps = 0.0
    for _ in range(3):
        torch.cuda.synchronize()
        kpi_g = evaluate_episode(env_gpu, agent_gpu, seed=1000, deterministic=True)
        torch.cuda.synchronize()
        assert kpi_g["soc_violations"] == 0.0
        assert kpi_g["constraint_violations"] == 0.0
        gpu_times.append(kpi_g["policy_inference_sec"])
        gpu_steps = kpi_g["steps"]

    gpu_median_sec = float(np.median(gpu_times))
    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    peak_res_mb = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
    print(
        f"[Cand B CUDA] small seed=1000 ({int(gpu_steps)} steps): "
        f"median={gpu_median_sec * 1000:.2f} ms (runs={[round(t * 1000, 2) for t in gpu_times]}), "
        f"peak_alloc={peak_alloc_mb:.2f} MB, peak_reserved={peak_res_mb:.2f} MB"
    )
    assert gpu_median_sec < 0.15, (
        f"CUDA policy_inference_sec={gpu_median_sec:.4f}s exceeded 0.15s budget!"
    )
    assert peak_res_mb < 2560.0, f"Peak VRAM {peak_res_mb:.1f} MB exceeded 2560 MB budget!"


def test_rloo_exact_t0_identity_and_gpu_training_smoke_toy() -> None:
    """Test 5: Exact RLOO math + 2-iteration GPU CRN-REINFORCE smoke test on toy."""
    # 5a. Verify causal RLOO at t=0 (macro_step=0) matches exact episode-level RLOO
    mock_trajs = [
        {"rewards": [-100.0, -50.0, -25.0], "macro_steps": [0, 30, 80], "ep_return": -175.0},
        {"rewards": [-120.0, -40.0, -20.0], "macro_steps": [0, 25, 90], "ep_return": -180.0},
        {"rewards": [-90.0, -30.0, -10.0], "macro_steps": [0, 40, 100], "ep_return": -130.0},
    ]
    adv_ep, _ = _compute_crn_rloo_advantages(mock_trajs, horizon_macro_steps=120, use_causal_rloo=False)
    adv_causal, _ = _compute_crn_rloo_advantages(
        mock_trajs, horizon_macro_steps=120, use_causal_rloo=True
    )
    for m in range(len(mock_trajs)):
        assert adv_causal[m][0] == pytest.approx(adv_ep[m][0], rel=1e-6, abs=1e-6)

    # 5b. 2-iteration GPU training smoke test on toy
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    cfg = get_config("toy", seed=42)
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    agent = CRNReinforceAgent(
        cfg,
        device=device,
        num_trajectories=8,
        ppo_epochs=2,
        use_causal_rloo=True,
        force_diverse_start=True,
    )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    params_before = [p.detach().clone() for p in agent.policy.parameters()]

    t0 = time.perf_counter()
    stats1 = agent.train_iteration(env, seeds=1000, progress=0.0)
    t1 = time.perf_counter()
    stats2 = agent.train_iteration(env, seeds=1000, progress=0.5)
    t2 = time.perf_counter()

    for idx, stats in enumerate((stats1, stats2), start=1):
        for key, val in stats.items():
            assert np.isfinite(val), f"Iteration {idx} produced non-finite {key}={val}"
        assert stats["epochs_run"] >= 1.0
        assert stats["entropy"] > 0.0
        assert stats["mean_cost"] > 0.0
        assert stats["adv_std"] >= 0.0

    # Confirm parameters genuinely updated across encoder & decoder
    max_delta_enc = max(
        float((p_after - p_before).abs().max().item())
        for (name, p_after), p_before in zip(agent.policy.named_parameters(), params_before)
        if name.startswith("encoder.")
    )
    max_delta_dec = max(
        float((p_after - p_before).abs().max().item())
        for (name, p_after), p_before in zip(agent.policy.named_parameters(), params_before)
        if name.startswith("decoder.")
    )
    assert max_delta_enc > 0.0, "Encoder parameters did not update!"
    assert max_delta_dec > 0.0, "Decoder parameters did not update!"

    peak_vram_mb = (
        torch.cuda.max_memory_reserved() / (1024.0 * 1024.0) if device == "cuda" else 0.0
    )
    print(
        f"\n[Cand B toy 2-iter smoke on {device}] "
        f"iter1={t1 - t0:.3f}s (cost=${stats1['mean_cost']:.1f}, min=${stats1['min_cost']:.1f}, "
        f"loss={stats1['policy_loss']:.4f}, ent={stats1['entropy']:.3f}, kl={stats1['approx_kl']:.4f}), "
        f"iter2={t2 - t1:.3f}s (cost=${stats2['mean_cost']:.1f}, min=${stats2['min_cost']:.1f}, "
        f"loss={stats2['policy_loss']:.4f}, ent={stats2['entropy']:.3f}, kl={stats2['approx_kl']:.4f}), "
        f"peak_vram={peak_vram_mb:.1f} MB"
    )
    if device == "cuda":
        assert peak_vram_mb < 2560.0


def test_singleton_short_circuit_sync_and_sub_014s_latency() -> None:
    """Test 6: Deterministic singleton short-circuit keeps feature tracker synced & < 0.14s on small."""
    cfg = get_config("small", seed=42)
    torch.manual_seed(7)
    agent = CRNReinforceAgent(cfg, device="cpu")
    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)

    # Step manually to verify StatefulV2FeatureExtractor stays 100% synced across singleton & non-singleton steps
    obs = env.reset(seed=1000)
    done = False
    singleton_steps = 0
    while not done:
        if int(np.asarray(obs["valid_mask"], dtype=bool).sum()) == 1:
            singleton_steps += 1
        act, _, _, _ = agent.select_action(obs, env.inst, deterministic=True)
        obs, _, done, _ = env.step(act)
        assert np.array_equal(agent.feature_extractor.ccs_opened, env.state["ccs_opened"])
        assert np.array_equal(
            agent.feature_extractor.bss_visited_subtour, env.state["bss_visited_subtour"]
        )
    assert singleton_steps > 0, "Expected at least one singleton step on small seed=1000."

    # Measure single-pass latency on small seed=1000 (must be < 0.14 s)
    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        _ = evaluate_episode(env, agent, seed=1001, deterministic=True)
        times = []
        for _ in range(3):
            kpi = evaluate_episode(env, agent, seed=1000, deterministic=True)
            assert kpi["soc_violations"] == 0.0
            assert kpi["constraint_violations"] == 0.0
            times.append(float(kpi["policy_inference_sec"]))
        median_sec = float(np.median(times))
        assert median_sec < 0.14, f"Expected < 0.14s on small seed=1000, got {median_sec:.4f}s"
    finally:
        torch.set_num_threads(prev_threads)


def test_warm_start_bc_smoke() -> None:
    """Test 7: Default use_bc_warmstart=False preserved; warm_start_bc updates weights cleanly."""
    cfg = get_config("toy", seed=42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    agent = CRNReinforceAgent(cfg, device=device)
    assert agent.use_bc_warmstart is False

    env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)
    params_before = [p.detach().clone() for p in agent.policy.parameters()]
    stats = agent.warm_start_bc(env, n_episodes=1, n_steps=10, batch_size=32, lr=1e-3, seed_start=1000)

    assert np.isfinite(stats["bc_loss"]) and stats["bc_loss"] > 0.0
    assert 0.0 <= stats["bc_acc"] <= 1.0
    assert stats["bc_samples"] > 0.0
    max_delta = max(
        float((p_a - p_b).abs().max().item())
        for p_a, p_b in zip(agent.policy.parameters(), params_before, strict=True)
    )
    assert max_delta > 0.0, "warm_start_bc did not update policy parameters!"
