# Activity Log — Thesis DRL EV-LRP-BSS

## Current Status
- **Branch:** `ralph/thesis-loop`
- **Completed Tasks:** 12
- **Last Updated:** 2026-12-09

## Session Log

<!-- Each Ralph Loop iteration appends a new entry below with date, task ID/title, summary of changes, verification results, and any blockers. -->

### 2026-12-09 21:56 — `T01`: Package Scaffolding & Layer 1 Frozen Configuration
- **Environment Setup (`.venv`):** Installed `numpy==2.5.5`, `scipy==1.18.1`, and `torch==2.15.0+cpu` inside `.venv` with explicit user approval.
- **Files Created/Modified:**
  - `docs/problem_spec.md` (locked `Eq. 3-1..3-30`, unnumbered `Relative Cost Reduction (%)` per Sec. 3-5-2, canonical `01_test_env_and_mask.ipynb` test numbering)
  - `pyproject.toml` (pytest `pythonpath = ["."]`, `testpaths = ["tests"]`, ruff config)
  - `src/__init__.py`
  - `src/config.py` (`BatterySpec`, `PhysicsSpec`, `UncertaintySpec`, `MaskingAndControlSpec`, `NetworkScaleSpec`, `ThesisConfig`, `PRESETS`, `get_config`)
  - `tests/test_config.py` (8 deterministic unit tests covering immutability, Table 3-1 constants, Table 3-4 presets, validation, and zero-`torch` import isolation)
  - `prd.md` (marked ONLY `T01` `"passes": true`)
- **Verification Results:**
  - `.venv\Scripts\python.exe -m pytest tests/test_config.py -v`: **8 passed in 0.18s**
  - `.venv\Scripts\ruff.exe check .`: **All checks passed!**
  - Code review: `coderabbit` CLI was not found on Windows `PATH`; performed manual senior review against `prd.md` and `docs/problem_spec.md` (all checks clean).
- **Notes / Pending:** `git` was not found on Windows `PATH`, so a local `git commit` could not be executed in this shell session.

### 2026-12-09 22:04 — `T02`: Layer 1 Mode 4 Instance Generator & TOU Schedule
- **Files Created/Modified:**
  - `src/instance_gen.py` (`CLASS_DEMAND_SHARES`, `cyclical_tou_encoding` [Eq. 3-14], `build_tou_schedule`, `generate_instance` matching Drive reference RNG sequence, Spec `1B/2A/2B/7B`, `pool_4state [N_ccs,4,4] int32`, `tou_feat [120,2] float32`, `knn_mask [N_total,k] int64`, and `van_origin_ccs`)
  - `tests/test_instance_gen.py` (7 deterministic test cases covering Eq. 3-14, 3-tier TOU + 0.85x B2G, all 4 presets `toy/small/medium/large`, zero `NaN`/`Inf`, determinism, and zero-`torch` AST/subprocess isolation)
  - `prd.md` (marked ONLY `T02` `"passes": true`)
- **Verification Results:**
  - `.venv\Scripts\python.exe -m pytest -v`: **15 passed in 5.31s** (`8` from `test_config.py` + `7` from `test_instance_gen.py`)
  - `.venv\Scripts\ruff.exe check .`: **All checks passed!**
  - Manual review: verified exact parity with Drive `src/instance_gen.py`, `docs/problem_spec.md`, and zero `torch` dependency.

### 2026-12-09 22:10 — `T03`: Layer 2 Nonlinear EV Physics & Correlated Traffic-Energy Shocks
- **Files Created/Modified:**
  - `src/uncertainty_physics.py` (Part 1: `apply_budgeted_uncertainty` [Eq. 3-9], `compute_arc_energy_kwh` [Eq. 3-1..3-5], `sample_correlated_travel_and_energy` [Eq. 3-6..3-8b]; pure NumPy, zero `torch`)
  - `tests/test_physics.py` (4 deterministic test functions verifying Eq. 3-1..3-5 exact math, payload monotonicity, downhill regen `eta_reg=0.60`, `>= 0` clamp, bimodal rush peaks, `rho=0.75` correlation, `U_Gamma` travel shock, determinism, and zero-`torch` isolation)
  - `prd.md` (marked ONLY `T03` `"passes": true`)
- **Verification Results:**
  - `.venv\Scripts\python.exe -m pytest -v`: **19 passed in 2.18s** (`8` `test_config.py` + `7` `test_instance_gen.py` + `4` `test_physics.py`)
  - `.venv\Scripts\ruff.exe check .`: **All checks passed!**
  - Manual review: verified exact parity with Drive `src/uncertainty_physics.py` and `docs/problem_spec.md`.

### 2026-12-09 22:17 — `T04`: Complete Layer 2 Uncertainty Bounds, 4-State Pool & PID-Lagrangian Controller
- **Files Created/Modified:**
  - `src/uncertainty_physics.py` (added `analytical_reorder_point` [Eq. 3-10], `analytical_ccs_safety_stock` [Eq. 3-11], `step_ccs_four_state_pool` [Eq. 3-12a..d, Eq. 3-13], `PIDLagrangianController` [Eq. 3-30]; pure NumPy + SciPy, zero `torch`)
  - `tests/test_uncertainty_and_pool.py` (10 test cases covering `U_Gamma` allocation, `Test 5a` `r*=27.5232`, `R_safe` branch selection, `Test 1` 120-step `F+W+C+D` conservation across all 4 presets + cyclic `phi_tau`, validation guards, `Test 5b` PID monotonic `[0.0091, 0.0176, 0.0287]` + anti-windup, and zero-`torch` isolation)
  - `prd.md` (marked ONLY `T04` `"passes": true`)
- **Verification Results:**
  - `.venv\Scripts\python.exe -m pytest -v`: **29 passed in 8.23s** (`8` `test_config.py` + `7` `test_instance_gen.py` + `4` `test_physics.py` + `10` `test_uncertainty_and_pool.py`)
  - `.venv\Scripts\ruff.exe check .`: **All checks passed!**
  - Manual review: verified exact numerical invariants (`27.5232`, `[0.0091, 0.0176, 0.0287]`, integer `int32` mass conservation) and zero `torch` imports.

### 2026-12-09 22:24 — `T05`: Layer 3 Six-Rule Feasibility & 5A Self-Swap Mask Engine
- **Files Created/Modified:**
  - `src/mask_engine.py` (`apply_logit_mask` [Eq. 3-21], `compute_energy_survival_and_self_swap` [Eq. 3-19..3-20d, Rule 5A], `estimate_nominal_arc_energy_soc`, `compute_action_mask` [Rules 1..6 + fallbacks]; pure NumPy/SciPy, zero `torch`)
  - `tests/test_mask_engine.py` (5 deterministic test functions verifying canonical `Test 3` `alpha=1.20` + `5A` boundary `[T,T,F,F]`/`[F,T,F,F]`, `enable_self_swap=False` ablation, `apply_logit_mask` `-1e8`, Rule 5 siting + fallbacks, `M_N`/`M_D`/`M_M`/Anti-Self-Loop/deadlock fallback, and zero-`torch` isolation)
  - `prd.md` (marked ONLY `T05` `"passes": true`)
- **Verification Results:**
  - `.venv\Scripts\python.exe -m pytest -v`: **34 passed in 7.57s** (`8` `test_config.py` + `7` `test_instance_gen.py` + `5` `test_mask_engine.py` + `4` `test_physics.py` + `10` `test_uncertainty_and_pool.py`)
  - `.venv\Scripts\ruff.exe check .`: **All checks passed!**
  - Manual review: verified exact parity with Drive `src/mask_engine.py`, `docs/problem_spec.md`, and zero `torch` dependency.

### 2026-12-09 22:26 — `T06`: Layer 3 Dual-Clock SMDP Environment (`EVBatterySwapSMDPEnv`)
- **Files Created/Modified:**
  - `src/mdp_env.py` (`EVBatterySwapSMDPEnv` with 3-min micro clock + 12-min macro clock, `U_Gamma` demand, rule-based G2B/B2G, `Eq. 3-13` + `Eq. 3-13b` mass conservation, `Eq. 3-15`/`3-15b` reward + PID penalty, binary `5A` self-swap, and dynamic `max_micro_steps = max(400, 8 * n_bss)`)
  - `tests/test_mdp_env.py` (5 test cases covering canonical `Test 3` 20/20 zero-violation rollouts on `toy` and `small`, dynamic `max_micro_steps=800` + full `large` rollout, determinism/error guards, and zero-`torch` isolation)
  - `prd.md` (marked ONLY `T06` `"passes": true`)
- **Verification Results:**
  - `.venv\Scripts\python.exe -m pytest -v`: **39 passed in 20.29s** (`8` `test_config.py` + `7` `test_instance_gen.py` + `5` `test_mask_engine.py` + `5` `test_mdp_env.py` + `4` `test_physics.py` + `10` `test_uncertainty_and_pool.py`)
  - `.venv\Scripts\ruff.exe check .`: **All checks passed!**
  - Manual review: verified exact parity with Drive `src/mdp_env.py`, both `Eq. 3-13`/`3-13b` conservation checks, dynamic `large` horizon cap, and zero `torch` imports.

### 2026-12-09 22:32 — `T07`: Layer 4 Observation Extractor (`L0`), Sparse kNN Self-Loop Mask & `CompactHAE` Encoder (`L1`–`L2`)
- **Files Created/Modified:**
  - `src/graph_encoder.py` (Part 1: `extract_obs_tensors` [L0], `build_sparse_knn_attn_mask` with mandatory `(i,i)` self-loops, `CompactHAELayer` with `InstanceNorm1d` + `LeakyReLU(0.01)` FFN [L2], `CompactHAE` [L1+L2 = `400,768` params])
  - `tests/test_graph_encoder.py` (8 test cases covering all 4 presets' L0 shapes/dtypes, kNN self-loops anti-NaN, exact `3,328 + 397,440 = 400,768` parameter ledger, forward shapes on `small`/`large`, `LeakyReLU(0.01)` Dead-ReLU prevention + 100% nonzero finite gradients, and Layer 1–3 zero-`torch` isolation)
  - `prd.md` (marked ONLY `T07` `"passes": true`)
- **Verification Results:**
  - `.venv\Scripts\python.exe -m pytest -v`: **47 passed in 20.25s**
  - `.venv\Scripts\ruff.exe check .`: **All checks passed!**
  - Manual review: verified exact parity with Drive `src/graph_encoder.py`, `docs/architecture.md`, and Context7 PyTorch `MultiheadAttention`/`InstanceNorm1d` signatures.

### 2026-12-09 22:36 — `T08`: `MADHQDecoder`, Critic MLP & Full `EVBSSActorCritic` (`524,161` Params)
- **Files Created/Modified:**
  - `src/graph_encoder.py` (added `MADHQDecoder` [L3 Actor + L5 Critic MLP `384->64->1`, `Eq. 3-24a..3-27`, `10.0 * tanh` clip, `stage_I` query switch] and `EVBSSActorCritic` with orthogonal init `gain=sqrt(2)` totaling exact `524,161` trainable parameters)
  - `tests/test_actor_critic.py` (3 test cases verifying exact `3,328 + 397,440 + 98,688 + 24,705 = 524,161` parameter ledger, orthogonal `gain=sqrt(2)` Gram matrix, canonical `Test 4` shapes/switching/`100%` nonzero finite grads, and `large` `108`-node forward shapes)
  - `prd.md` (marked ONLY `T08` `"passes": true`)
- **Verification Results:**
  - `.venv\Scripts\python.exe -m pytest -v`: **50 passed** across full suite; `tests/test_actor_critic.py`: **3 passed, 0 warnings**
  - `.venv\Scripts\ruff.exe check .`: **All checks passed!**
  - Manual review: verified exact parity with Drive `src/graph_encoder.py` and `docs/architecture.md`.

### 2026-12-09 23:13 — `T09`: Layer 4 Constrained Maskable Actor-Critic PPO Agent (`src/ppo_agent.py`)
- **Files Created/Modified:**
  - `src/ppo_agent.py` (`masked_categorical_stats` [L4 float32 masking `M=-1e8` + `safe_log_p` entropy, Eq. 3-21], `RolloutBuffer`, `MaskablePPOAgent` with `torch.amp.autocast`/`GradScaler`, undiscounted GAE `gamma=1.0, lambda=0.95` [Eq. 3-28a..b], `reward_scale=1e-3`, batch advantage norm, clipped PPO loss [Eq. 3-29], `clip_grad_norm_(1.0)`, and environment-agnostic `checkpoint_dir`)
  - `tests/test_ppo_agent.py` (5 test cases covering canonical `Test 2` zero invalid gradient `< 1e-7` across `float32`/`float16`/`bfloat16`, single-valid-action `safe_log_p` entropy, GAE multi-episode boundary math, canonical `Test 5b` 3-epoch PPO smoke on `toy`/`small`, and checkpoint round-trip)
  - `prd.md` (marked ONLY `T09` `"passes": true`)
- **Verification Results:**
  - `.venv\Scripts\python.exe -m pytest tests/test_ppo_agent.py -v`: **5 passed in 28.06s, 0 warnings**
  - `.venv\Scripts\ruff.exe check .`: **All checks passed!**
  - Manual review: verified exact parity with Drive `src/ppo_agent.py`, `docs/architecture.md`, and Context7 PyTorch AMP/Categorical/`clip_grad_norm_` signatures.

### 2026-12-09 23:17 — `T10`: Consolidated Thesis Invariants Suite (`Test 1..5b`, Layer 1–3 AST Audit & `large` Smoke)
- **Files Created/Modified:**
  - `tests/test_thesis_invariants.py` (9 consolidated end-to-end invariant tests covering `Test 1` 4-state + `Eq. 3-13b` conservation, `Test 2` zero invalid grad `< 1e-7`, `Test 3` `alpha=1.20` + `5A` + 20/20 rollouts, `Test 4` `524,161` params + `stage_I` switching + 100% nonzero grads, `Test 5a` `r*=27.5232`, `Test 5b` PID monotonic + 3-epoch PPO smoke, strict AST/subprocess zero-`torch` audit on Layers 1–3, and `large` 108-node dynamic-horizon rollout + forward/backward check)
  - `prd.md` (marked ONLY `T10` `"passes": true`)
- **Verification Results:**
  - `.venv\Scripts\python.exe -m pytest tests/test_thesis_invariants.py -v`: **9 passed in 30.98s, 0 warnings**
  - `.venv\Scripts\ruff.exe check .`: **All checks passed!**
  - Manual review: verified complete alignment with `docs/problem_spec.md` and `docs/architecture.md`.

### Task `T11` — Chapter 4 Baselines & Ablations (`src/baselines.py`)
- **Result:** Passed (`tests/test_baselines.py` `15/15` passed; full suite verification run post-edit; `ruff check .` passed with zero issues).
- **Implemented:**
  - `src/baselines.py`: `EXPERIMENT_VARIANTS` (all 9 Table 3-5 variants), `GreedyNearestNeighborPolicy`, `DecoupledSitingRoutingPolicy`, `UniformQueryActorCritic` (Ablation 2 neutralizing `stage_I` to `0.5`), `PureLagrangianPPOAgent` (phase-only mask with `_LagrangianRelaxedEnvWrapper` fallback projection and violation penalty), `make_ablation_config`, `build_variant`, and `evaluate_episode`.
  - `tests/test_baselines.py`: Deterministic evaluation checks across all 9 variants on `"toy"` and core variants on `"small"`, exact config/flag checks for Ablations 1–5 (`enable_self_swap=False`, `stage_I` invariance, deterministic `U_Γ` / `R_safe` removal, `alpha=1.00` vs env `1.20`, zeroed PID gains), and 2-epoch `PureLagrangianPPOAgent` rollout + PPO update smoke test.
  - Manual review: verified complete alignment with `docs/problem_spec.md` and `docs/architecture.md`.

### Task `T12` — Chapter 4 Training, OOD Evaluation, Telemetry & Statistical Runner (`src/train_eval.py`)
- **Result:** Passed (`tests/test_train_eval.py` `4/4` passed; full suite verification run post-edit; `ruff check .` passed with zero issues).
- **Implemented:**
  - `src/train_eval.py`: `TRAINING_SEEDS` (`(42, 100, 2026)`), `DEFAULT_N_TEST` (`30`), `DEFAULT_TEST_SEED_START` (`1000`), `DEFAULT_ALPHA_SIG` (`0.01`), `SENSITIVITY_GRID`, `compute_relative_cost_reduction` (Sec. 3-5-2), `log_gpu_memory_and_latency` (CUDA peak VRAM MB + `perf_counter` latency sec, CPU fallback `0.0`), `run_training` (with checkpoint saving), `evaluate_policy` (`use_worst_case_gamma` + `alpha`/`epsilon`/`gamma` overrides), `run_statistical_tests` (`scipy.stats.wilcoxon` & `friedmanchisquare` at `alpha_sig=0.01` with tie guards), `run_sensitivity_sweep`, `save_artifacts` (JSON + CSV), and non-blocking CLI `build_arg_parser`/`main`.
  - `tests/test_train_eval.py`: Locked constant and Relative Cost Reduction math checks, `N_test=30` Wilcoxon/Friedman significance + tie-guard tests, deterministic CPU dry-run (`n_iterations=2`, `n_test=3`, `use_worst_case_gamma=True`) with checkpoint/JSON/CSV round-trips, sensitivity sweep, and CLI dry-run tests.
  - Manual review: verified complete alignment with `docs/problem_spec.md`, `docs/architecture.md`, and `prd.md`.
