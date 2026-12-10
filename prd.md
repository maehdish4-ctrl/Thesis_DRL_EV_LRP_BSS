# Product Requirements Document (`prd.md`) — 2E-CL-BSCS-LIRP (Mode 4)

- **Problem Specification:** `docs/problem_spec.md`
- **Architecture Specification:** `docs/architecture.md`
- **Strict Exclusion:** Never read, cite, or import assumptions from legacy `docs/Thesis_Methodology_and_Implementation_Log_v2`.

## Ralph Loop Execution Rules
1. **Single Task Per Session:** Each fresh Ralph Loop iteration MUST select **only the first task** in the JSON array below with `"passes": false`. Never implement multiple tasks in one session.
2. **Context7 Verification:** Before writing or editing PyTorch, NumPy, or SciPy code, query Context7 MCP (`resolve-library-id` / `query-docs`) for exact API signatures.
3. **Zero Mocking of Constraints:** Never bypass physical constraints, 6-rule action masks, 4-state mass conservation, or numerical invariants using dummy/mocked returns.
4. **Verification Gate (Max 3 Fix Attempts):**
   - Run `.venv\Scripts\python.exe -m pytest` (deterministic fixed seeds).
   - Run `.venv\Scripts\ruff.exe check .`.
   - Run **CodeRabbit** review (`coderabbit --plain` or `code-reviewer` subagent), resolve any reported findings, and re-run `pytest`.
5. **Completion & Stop:** Only after all checks pass, update ONLY that completed task's `"passes"` field to `true`, append a concise log entry to `activity.md`, create one clean `git commit`, and **STOP immediately**.
6. **Local `.venv` Prerequisite:** `.venv` currently contains `pytest` and `ruff` only; obtain explicit user permission before installing `numpy`, `scipy`, and `torch` prior to `T01`/`T02`.

---

## Atomic Task Backlog (Ralph Loop JSON)

```json
[
  {
    "id": "T01",
    "category": "config-gen",
    "description": "Scaffold Python package structure (pyproject.toml, src/__init__.py) and implement Layer 1 frozen dataclasses and network presets in src/config.py (Table 3-1, Table 3-4, PRESETS toy/small/medium/large, BatterySpec, PhysicsSpec, UncertaintySpec, MaskingAndControlSpec, NetworkScaleSpec, ThesisConfig, get_config) with zero PyTorch imports.",
    "steps": [
      "Create pyproject.toml configuring pytest pythonpath=['.'] and ruff targets, plus src/__init__.py.",
      "Implement frozen dataclasses BatterySpec, PhysicsSpec, UncertaintySpec, MaskingAndControlSpec, NetworkScaleSpec, mutable container ThesisConfig, PRESETS ('toy', 'small', 'medium', 'large'), and get_config(preset, seed) in src/config.py.",
      "Write tests/test_config.py asserting immutability (FrozenInstanceError), exact PRESETS dimensions, horizon_macro_steps == 120, n_total_nodes, and zero torch imports."
    ],
    "acceptance_criteria": ".venv\\Scripts\\python.exe -m pytest tests/test_config.py -v passes with seed=42; all PRESETS match toy(2,6,2,6,16,12.0,6), small(3,20,2,10,28,18.0,12), medium(5,50,4,12,40,25.0,14), large(8,100,6,12,52,32.0,16); FrozenInstanceError raised on BatterySpec/PhysicsSpec/UncertaintySpec/MaskingAndControlSpec mutation; 'torch' not in sys.modules after importing src.config.",
    "recommended_model": "fast",
    "passes": true
  },
  {
    "id": "T02",
    "category": "config-gen",
    "description": "Implement Layer 1 deterministic Mode 4 instance generator in src/instance_gen.py covering Eq. 3-14 (cyclical_tou_encoding), 3-tier urban TOU schedule (build_tou_schedule), spatial layout, asymmetric circuity dist_matrix, antisymmetric grade_matrix, Spec 1B zone_coverage_mask (R_zone=5.0 km), Spec 2A/2B discrete BSS tiers (12, 24) & CapEx scaling (1 + 0.45*tier_idx), Spec 7B pool_4state [N_ccs,4,4] int32, kNN indices, and origin lock.",
    "steps": [
      "Implement cyclical_tou_encoding(tau, horizon_macro_steps), build_tou_schedule(cfg), and generate_instance(cfg, seed) in src/instance_gen.py using pure NumPy/SciPy (no PyTorch).",
      "Enforce exact shapes/dtypes: pool_4state [N_ccs,4,4] int32, tou_feat [120,2] float32, demand_mean/demand_std [N_bss,4,120] float32, knn_mask [N_total,k] int64, van_origin_ccs [K] int32.",
      "Write tests/test_instance_gen.py verifying determinism for fixed seed=42, shape/dtype contracts, periodicity phi_0 == phi_120 == 0.0, TOU tariffs ($0.07/$0.14/$0.24 and 0.85x B2G), no NaN/Inf, and zero torch imports."
    ],
    "acceptance_criteria": ".venv\\Scripts\\python.exe -m pytest tests/test_instance_gen.py -v passes deterministically with seed=42 across 'toy' and 'small'; assert inst['pool_4state'].shape == (n_ccs, 4, 4) and dtype == np.int32; assert inst['tou_feat'].shape == (120, 2) and dtype == np.float32; assert phi_tau in [0, 1] and phi_0 == phi_120; assert no NaN/Inf in any array.",
    "recommended_model": "fast",
    "passes": true
  },
  {
    "id": "T03",
    "category": "physics-uncertainty",
    "description": "Implement Layer 2 nonlinear load-dependent longitudinal EV physics (Eq. 3-1 to Eq. 3-6) and correlated bimodal rush-hour travel/energy shocks (Eq. 3-7, Eq. 3-8a/b) in src/uncertainty_physics.py using pure NumPy/SciPy without PyTorch.",
    "steps": [
      "Implement compute_arc_energy_kwh(dist_km, grade, speed_kmh, payload_kg, cfg) matching Eq. 3-1..3-5 (m_curb=2800, C_r=0.012, C_d=0.38, A=4.2, eta_driv=0.88, eta_reg=0.60, P_aux=2.5, clamped >= 0).",
      "Implement sample_correlated_travel_and_energy(dist_km, grade, payload_kg, macro_step, cfg, rng, apply_worst_case_gamma) matching Eq. 3-6..3-8b (rush peaks at 8.5h and 18.0h, rho=0.75 Cholesky shock, clipping [0.75,1.45] and [0.80,1.40]).",
      "Write tests/test_physics.py verifying uphill vs downhill regen behavior, zero negative arc energy, positive payload dependence, rush-hour peak ordering, correlated shock bounds, and zero NaN/Inf."
    ],
    "acceptance_criteria": ".venv\\Scripts\\python.exe -m pytest tests/test_physics.py -v passes with rng seed=42; assert t_min.shape == dist_km.shape and e_soc.shape == dist_km.shape; assert (e_soc >= 0.0).all(); assert downhill regen reduces energy vs flat/uphill while clamped >= 0.0; assert no NaN/Inf and zero torch imports.",
    "recommended_model": "heavy",
    "passes": true
  },
  {
    "id": "T04",
    "category": "physics-uncertainty",
    "description": "Complete Layer 2 in src/uncertainty_physics.py with Bertsimas-Sim U_Gamma (Eq. 3-9), chance-constrained reorder point r* (Eq. 3-10), CCS safety stock R_safe (Eq. 3-11), exact 4-state CCS pool transition (Eq. 3-12a..d, Eq. 3-13), and PIDLagrangianController (Eq. 3-30).",
    "steps": [
      "Implement apply_budgeted_uncertainty(nominal, delta_max, gamma_budget) matching Eq. 3-9 (floor(Gamma) full + fractional next largest).",
      "Implement analytical_reorder_point(mu, sigma, epsilon=0.03) (Eq. 3-10) and analytical_ccs_safety_stock(mu_lead, sigma_lead, epsilon=0.03, beta_backup_margin=0.15) (Eq. 3-11).",
      "Implement step_ccs_four_state_pool(pool_4state, req_w_to_c, req_f_to_d, charge_finish_rate=0.25, b2g_finish_rate=0.50) (Eq. 3-12a..d) and PIDLagrangianController (Eq. 3-30, Kp=0.10, Ki=0.02, Kd=0.01, sigma_limit=0.15).",
      "Write tests/test_uncertainty_and_pool.py verifying Test 1 (120-step F+W+C+D conservation on toy/small), Test 3/5a (r* == 27.5232 within 1e-4 for mu=20, sigma=4, eps=0.03), and Test 5b PID monotonicity (0.0091 < 0.0176 < 0.0287 for sigma=[0.22, 0.28, 0.35])."
    ],
    "acceptance_criteria": ".venv\\Scripts\\python.exe -m pytest tests/test_uncertainty_and_pool.py -v passes; assert abs(r_star - 27.5232) < 1e-4; assert pool_4state.shape == (n_ccs, 4, 4) and dtype == np.int32 with exact F+W+C+D conservation over 120 macro steps; assert PID outputs match [0.0091, 0.0176, 0.0287] within 1e-4 and are strictly increasing; zero NaN/Inf.",
    "recommended_model": "heavy",
    "passes": true
  },
  {
    "id": "T05",
    "category": "mask-smdp",
    "description": "Implement Layer 3 six-rule dynamic feasibility & energy-survival masking engine with binary van self-swapping (Rule 5A) in src/mask_engine.py (Eq. 3-16 to Eq. 3-21) using pure NumPy/SciPy without PyTorch.",
    "steps": [
      "Implement apply_logit_mask(logits, valid_mask, invalid_value=-1e8) (Eq. 3-21) and estimate_nominal_arc_energy_soc(from_node, target_nodes, payload_kg, inst, cfg) (Eq. 3-6).",
      "Implement compute_energy_survival_and_self_swap(van_soc, e_to_target, e_target_to_origin, bss_has_full_pack, cfg, van_full_soc=1.0) (Eq. 3-19, Eq. 3-20a..d, alpha=1.20, SoC_min=0.10, Rule 5A).",
      "Implement compute_action_mask(state, inst, cfg) enforcing Rules 1..6 (M_N Eq. 3-16, M_D Eq. 3-17, M_M Eq. 3-18, Anti-Self-Loop, stage_I==1 R_safe filter with non-empty fallback, and routing deadlock fallback to o(k)).",
      "Write tests/test_mask_engine.py verifying the 5A boundary scenario (van_soc=0.55 -> feasible==[True, True, False, False], self_swap==[False, True, False, False]), all 6 rules individually, and zero torch imports."
    ],
    "acceptance_criteria": ".venv\\Scripts\\python.exe -m pytest tests/test_mask_engine.py -v passes; assert np.array_equal(feasible, [True, True, False, False]); assert np.array_equal(self_swap, [False, True, False, False]); assert valid_mask.shape == (n_total,) and valid_mask.dtype == bool; assert no NaN/Inf and zero torch imports.",
    "recommended_model": "heavy",
    "passes": true
  },
  {
    "id": "T06",
    "category": "mask-smdp",
    "description": "Implement Layer 3 Dual-Clock Event-Driven Finite-Horizon SMDP environment EVBatterySwapSMDPEnv in src/mdp_env.py (Eq. 3-13, Eq. 3-13b, Eq. 3-14, Eq. 3-15, Eq. 3-15b, Eq. 3-30) with dynamic max_micro_steps = max(400, 8 * n_bss) and pure NumPy/SciPy.",
    "steps": [
      "Implement EVBatterySwapSMDPEnv.__init__, reset, _build_obs, _advance_macro_clock (U_Gamma demand, rule-based G2B/B2G with buy<=0.14 and sell>=0.18 above R_safe), _dock_van_at_origin, _verify_mass_conservation (both Eq. 3-13 per-CCS and Eq. 3-13b global network totals), and step.",
      "Set self.max_micro_steps = max(400, 8 * cfg.scale.n_bss) to prevent premature episode truncation on 'large' (n_bss=100 -> 800).",
      "Write tests/test_mdp_env.py verifying 20/20 zero-violation worst-case U_Gamma rollouts on 'toy' and 'small' (SoC >= 0.10, zero deadlocks, exact Eq. 3-13 and Eq. 3-13b mass conservation) plus dynamic max_micro_steps=800 and 1 full rollout on 'large'."
    ],
    "acceptance_criteria": ".venv\\Scripts\\python.exe -m pytest tests/test_mdp_env.py -v passes deterministically with fixed seeds (100..119, 500..519); 20/20 episodes on 'toy' and 'small' satisfy van_soc >= 0.10 - 1e-5, exact Eq. 3-13 and Eq. 3-13b invariants, finite rewards; large preset sets max_micro_steps == 800 and completes without mass/SoC violation; zero torch imports.",
    "recommended_model": "heavy",
    "passes": true
  },
  {
    "id": "T07",
    "category": "neural-arch",
    "description": "Implement Layer 4 neural observation extractor (L0), sparse kNN attention mask with mandatory self-loops (i,i), heterogeneous input projections with LeakyReLU(0.01) (L1), and 3x CompactHAELayer encoder with InstanceNorm1d (L2) in src/graph_encoder.py (Eq. 3-22a..d, Eq. 3-23a..b).",
    "steps": [
      "Verify PyTorch InstanceNorm1d and MultiheadAttention APIs via Context7.",
      "Implement extract_obs_tensors(obs, inst, cfg, device), build_sparse_knn_attn_mask(knn_mask, n_total, num_heads), CompactHAELayer(d_h=128, n_heads=8, d_ff=256), and CompactHAE in src/graph_encoder.py.",
      "Write tests/test_graph_encoder.py asserting exact tensor shapes (x_ccs [B,N_ccs,8], x_bss [B,N_bss,6], van_state [B,K,6], tou_feat [B,2], knn_mask [B,N_total,k], attn_mask [B*8,N_total,N_total], h_nodes [B,N_total,128], h_vans [B,K,128], h_tou [B,128]), diagonal self-loop False in attn_mask, exact 400,768 encoder params (3,328 + 397,440), and non-zero gradient on proj_tou.weight at tau=0 (tou_feat=[0,0])."
    ],
    "acceptance_criteria": ".venv\\Scripts\\python.exe -m pytest tests/test_graph_encoder.py -v passes with torch.manual_seed(42); assert encoder param count == 400768; assert h_nodes.shape == (B, n_total, 128), h_vans.shape == (B, K, 128), h_tou.shape == (B, 128); assert proj_tou.weight.grad.abs().max() > 0 at tau=0; assert no NaN/Inf.",
    "recommended_model": "heavy",
    "passes": true
  },
  {
    "id": "T08",
    "category": "neural-arch",
    "description": "Complete Layer 4 decoder and full Actor-Critic network in src/graph_encoder.py: MADHQDecoder (L3, Eq. 3-24a..3-26 with C=10.0*tanh clip and stage_I switch), Critic MLP 384->64->1 (L5, Eq. 3-27), and EVBSSActorCritic with orthogonal initialization (gain=sqrt(2)) totaling exactly 524,161 trainable parameters.",
    "steps": [
      "Verify torch.nn.init.orthogonal_ signature via Context7.",
      "Implement MADHQDecoder(d_h=128, clip_c=10.0) and EVBSSActorCritic(d_h=128, n_heads=8, d_ff=256, n_layers=3) with _init_weights() and count_trainable_parameters() in src/graph_encoder.py.",
      "Write tests/test_actor_critic.py verifying exact 524,161 trainable parameters (3,328 + 397,440 + 98,688 + 24,705), logits shape (B, N_total) bounded in [-10, 10], state_value shape (B, 1), stage_I switching sensitivity, and 100% nonzero finite gradients across all named_parameters()."
    ],
    "acceptance_criteria": ".venv\\Scripts\\python.exe -m pytest tests/test_actor_critic.py -v passes with torch.manual_seed(42); assert model.count_trainable_parameters() == 524161; assert raw_logits.shape == (4, 23) and state_val.shape == (4, 1) on 'small'; assert raw_logits.abs().max() <= 10.0; assert not torch.allclose(logits, logits_flipped); assert 100% of parameters have non-None, finite, nonzero grads.",
    "recommended_model": "heavy",
    "passes": true
  },
  {
    "id": "T09",
    "category": "ppo-pid",
    "description": "Implement Layer 4 Constrained Maskable Actor-Critic PPO agent in src/ppo_agent.py covering L4 float32 masked_categorical_stats (Eq. 3-21, M=-1e8, safe_log_p entropy), RolloutBuffer, and MaskablePPOAgent with CUDA AMP + GradScaler, undiscounted GAE (Eq. 3-28a..b, gamma=1.0, lambda=0.95), reward_scale=1e-3, advantage norm, clipped loss (Eq. 3-29), clip_grad_norm_(1.0), and environment-agnostic checkpointing.",
    "steps": [
      "Verify torch.amp.autocast, torch.amp.GradScaler, Categorical, and clip_grad_norm_ via Context7.",
      "Implement masked_categorical_stats, RolloutBuffer, and MaskablePPOAgent in src/ppo_agent.py with configurable checkpoint_dir (default local './checkpoints').",
      "Write tests/test_ppo_agent.py verifying Test 2 (max(|grad[invalid]|) == 0.0 < 1e-7, max(|grad[valid]|) > 1e-4), safe entropy zero NaN on all-but-one masked logits, GAE gamma=1.0 math, 3-epoch PPO smoke updates on 'toy' and 'small', and checkpoint save/load round-trip."
    ],
    "acceptance_criteria": ".venv\\Scripts\\python.exe -m pytest tests/test_ppo_agent.py -v passes with seed=42; assert max(|grad[invalid]|) < 1e-7 and probs[~valid_mask].max() < 1e-7; assert finite entropy, policy_loss, value_loss, approx_kl across 3 PPO epochs on 'toy' and 'small'; assert checkpoint round-trip preserves exact logits/values.",
    "recommended_model": "heavy",
    "passes": true
  },
  {
    "id": "T10",
    "category": "verification",
    "description": "Create consolidated thesis invariant suite tests/test_thesis_invariants.py validating all Test 1..Test 5b requirements end-to-end, strict Layer 1-3 zero-PyTorch import isolation, and large-preset (N_total=108) dynamic-horizon rollout + forward/backward pass.",
    "steps": [
      "Implement tests/test_thesis_invariants.py consolidating Test 1 (4-state + Eq. 3-13b mass conservation), Test 2 (zero invalid grad < 1e-7), Test 3/5a (r*=27.5232), Test 4/3 (alpha=1.20 + 5A boundary + 20/20 rollouts), Test 5a/4 (524,161 params + 100% nonzero finite grads), and Test 5b (PID monotonic [0.0091, 0.0176, 0.0287] + 3-epoch PPO smoke).",
      "Add AST/subprocess import check verifying config.py, instance_gen.py, uncertainty_physics.py, mask_engine.py, and mdp_env.py never import torch.",
      "Add large preset (N_ccs=8, N_bss=100, K=6) rollout + EVBSSActorCritic forward/backward shape verification (logits [1, 108], value [1, 1])."
    ],
    "acceptance_criteria": ".venv\\Scripts\\python.exe -m pytest tests/test_thesis_invariants.py -v passes 100% with deterministic seeds; full repository test suite + ruff check . passes with zero warnings/errors and zero NaN/Inf.",
    "recommended_model": "heavy",
    "passes": true
  },
  {
    "id": "T11",
    "category": "verification",
    "description": "Implement Chapter 4 Table 3-5 baselines (Greedy Nearest-Neighbor, Decoupled Siting-then-Routing, Pure Lagrangian PPO) and Ablations 1-5 configuration switches in src/baselines.py for comparative hypothesis testing (H1-H4).",
    "steps": [
      "Implement GreedyNearestNeighborPolicy and DecoupledSitingRoutingPolicy operating on EVBatterySwapSMDPEnv under identical 6-rule physical masks.",
      "Implement PureLagrangianPPOAgent (hard action mask disabled or reduced to depot/horizon safety, relying on Lagrangian penalties per Hasturk et al., 2025) and factory helpers for Ablation 1 (enable_self_swap=False), Ablation 2 (uniform query ignoring stage_I), Ablation 3 (deterministic demand/no R_safe), Ablation 4 (mask alpha=1.00 vs env 1.20), and Ablation 5 (PID Kp=Ki=Kd=0).",
      "Write tests/test_baselines.py verifying all 3 baselines and 5 ablations execute complete deterministic episodes on 'toy'/'small' and return valid KPI dictionaries."
    ],
    "acceptance_criteria": ".venv\\Scripts\\python.exe -m pytest tests/test_baselines.py -v passes with seed=42; assert all baselines and ablations produce finite KPIs (cum_cost, empty_km, stockouts, self_swaps, max_sigma_t, soc_violations) with deterministic reproducibility.",
    "recommended_model": "heavy",
    "passes": true
  },
  {
    "id": "T12",
    "category": "verification",
    "description": "Implement Chapter 4 training, N_test=30 OOD worst-case U_Gamma evaluation, Relative Cost Reduction (%), GPU VRAM/latency telemetry, and Wilcoxon/Friedman (alpha_sig=0.01) statistical runner in src/train_eval.py (non-blocking CLI/library module ready for GPU execution).",
    "steps": [
      "Implement run_training, evaluate_policy (N_test=30, seed>=1000, use_worst_case_gamma=True/False), compute_relative_cost_reduction, log_gpu_memory_and_latency, and run_statistical_tests (scipy.stats.wilcoxon and friedmanchisquare at alpha_sig=0.01) in src/train_eval.py.",
      "Support training seeds {42, 100, 2026} and Table 3-5 sensitivity sweeps (alpha in {1.0, 1.1, 1.2, 1.3}, epsilon in {0.01, 0.03, 0.05}, Gamma).",
      "Write tests/test_train_eval.py executing a fast CPU dry-run (2 epochs, N_test=3) verifying JSON/CSV artifact serialization, Relative Cost Reduction math, and Wilcoxon/Friedman output schema."
    ],
    "acceptance_criteria": ".venv\\Scripts\\python.exe -m pytest tests/test_train_eval.py -v passes on CPU dry-run with fixed seed=42; assert statistical output keys (wilcoxon_stat, p_value, significant_001, friedman_stat, relative_cost_reduction_pct, inference_sec, gpu_mem_mb) are finite and valid.",
    "recommended_model": "fast",
    "passes": true
  }
]
```
