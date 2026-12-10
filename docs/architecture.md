# Architecture Specification: Compact HAE + MAD-HQ + Constrained Maskable PPO + PID-Lagrangian

## 1. Design Lineage & Architectural Principles

The architecture in `src/` resolves five coupled failure modes identified in Chapters 2 and 3:
1. **Single-Stage Integration (`MAD-HQ` vs. MILP-in-the-loop):** Replaces decoupled Gurobi-per-step dispatching (Wu et al., 2025, 1,672.8s on 4 stations) with a phase-conditioned pointer decoder $Q_t = q_t^L I^t + q_t^R (1 - I^t)$ (Miao et al., 2026).
2. **Actor-Critic Maskable PPO vs. `POMO`:** Stochastic $U_\Gamma$ demand, 12-min TOU macro-clock progression, and dynamic 4-state pools break `POMO`'s multi-start symmetry; an online state-value critic $V_\psi(s_t)$ with undiscounted GAE ($\gamma = 1.0$) replaces `POMO`.
3. **Colab-Ready Graph Compression (`Compact HAE`):** Uses $L = 3$, $d_h = 128$, $M = 8$ ($d_k = 16$), $d_{\text{ff}} = 256$, `InstanceNorm1d` (scale-invariant across $N_{\text{total}} \in \{8, 23, 55, 108\}$), and sparse `kNN` attention with forced self-loops $(i, i)$, totaling **524,161** trainable parameters (`< 1M`, fits Google Colab T4/L4).
4. **Hard Physical Mask vs. Soft PID-Lagrangian:** Non-negotiable physical constraints (`SoC >= 0.10`, mass conservation, origin lock, class compatibility) are enforced via hard invalid-action masking ($M = -10^8$, Huang & Ontañón, 2022), while fleet workload equity ($\sigma(t) \le 0.15$, Li et al., 2026) is regulated softly by `PIDLagrangianController` (avoiding infeasibility deadlocks and pure-Lagrangian oscillation per Hasturk et al., 2025).
5. **Strict Exclusion:** Legacy `docs/Thesis_Methodology_and_Implementation_Log_v2` (obsolete `POMO`/battery notes) is never used.

---

## 2. Four-Layer Modular Code Architecture (`src/`)

### 2.1 Dependency Isolation Rule
Layers 1–3 MUST remain **100% pure Python / NumPy / SciPy** with **ZERO `torch` imports**. Only Layer 4 (`graph_encoder.py`, `ppo_agent.py`) may import PyTorch. This prevents autograd side effects in OR physics, enables independent unit auditing, and guarantees fair non-neural baseline execution on the exact same SMDP environment.

| Layer | Modules | Core Classes / Functions | Allowed Stack |
| :--- | :--- | :--- | :--- |
| **Layer 1: Config & Instances** | `src/config.py`, `src/instance_gen.py` | `BatterySpec`, `PhysicsSpec`, `UncertaintySpec`, `MaskingAndControlSpec`, `NetworkScaleSpec`, `ThesisConfig`, `PRESETS`, `get_config`; `cyclical_tou_encoding`, `build_tou_schedule`, `generate_instance` | Pure Python, `dataclasses(frozen=True)`, `NumPy`, `SciPy` (`cdist`) |
| **Layer 2: Physics & Uncertainty** | `src/uncertainty_physics.py` | `analytical_reorder_point`, `analytical_ccs_safety_stock`, `apply_budgeted_uncertainty`, `compute_arc_energy_kwh`, `sample_correlated_travel_and_energy`, `step_ccs_four_state_pool`, `PIDLagrangianController` | `NumPy`, `SciPy` (`scipy.stats.norm`) |
| **Layer 3: Mask Engine & SMDP** | `src/mask_engine.py`, `src/mdp_env.py` | `apply_logit_mask`, `compute_energy_survival_and_self_swap`, `estimate_nominal_arc_energy_soc`, `compute_action_mask`; `EVBatterySwapSMDPEnv` (`reset`, `step`, `_build_obs`, `_advance_macro_clock`, `_dock_van_at_origin`, `_verify_mass_conservation`) | `NumPy`, `SciPy` (via Layer 2) |
| **Layer 4: Neural Net & RL** | `src/graph_encoder.py`, `src/ppo_agent.py` | `extract_obs_tensors`, `build_sparse_knn_attn_mask`, `CompactHAELayer`, `CompactHAE`, `MADHQDecoder`, `EVBSSActorCritic`; `masked_categorical_stats`, `RolloutBuffer`, `MaskablePPOAgent` | `PyTorch` (`CUDA AMP` + `float32` masking) |
| **Planned Ch. 4 Extensions** | `src/baselines.py`, `src/train_eval.py` | `GreedyNearestNeighborPolicy`, `DecoupledSitingRoutingPolicy`, `PureLagrangianPPOAgent`, Ablation configs `1..5`; OOD evaluation, GPU VRAM/latency logger, Wilcoxon/Friedman runner | Layer 1–4 + `SciPy.stats` |

### 2.2 Required Engineering Improvements Over Drive Prototype
When implementing the local codebase in Ralph Loop tasks, preserve all locked math and interfaces while applying these four verified improvements:
1. **Dynamic Horizon Cap (`src/mdp_env.py`):** Initialize `self.max_micro_steps = max(400, 8 * cfg.scale.n_bss)` (yields `800` for `large` where `n_bss = 100`), preventing premature truncation before 24h (`1,440 min`).
2. **Complete Closed-Loop Conservation Check (`src/mdp_env.py:_verify_mass_conservation`):** Enforce BOTH `Eq. 3-13` (per-CCS pool + assigned vans == `_init_ccs_totals`) AND `Eq. 3-13b` (total network packs across all CCSs + BSSs + vans per class == `_init_network_totals`).
3. **Package-Safe Imports (`src/__init__.py`, `pyproject.toml`):** Use explicit package imports (`from src.config import ...` or relative `from .config import ...`) with `pyproject.toml` setting `pythonpath = ["."]` so `pytest` and Colab execute identically without `sys.path` mutations inside `src/`.
4. **Environment-Agnostic Checkpointing (`src/ppo_agent.py`):** Accept `checkpoint_dir: Optional[str] = None` in `MaskablePPOAgent.__init__`, defaulting to local `./checkpoints` unless Colab Drive `/content/drive/MyDrive/Thesis_DRL_EV_LRP_BSS/checkpoints` exists or is specified.

---

## 3. Six-Layer Neural Pipeline (`L0`–`L5`) & Tensor Contracts

```mermaid
flowchart TD
    S["Raw SMDP Obs Dict (NumPy)"] --> L0["L0: extract_obs_tensors (0 params)"]
    L0 -->|"x_ccs [B,N_ccs,8], x_bss [B,N_bss,6], van [B,K,6], tou [B,2]"| L1["L1: Heterogeneous Projections + LeakyReLU(0.01) (3,328 params)"]
    L1 -->|"H^(0) [B,N_total,128], knn_mask [B,N_total,k]"| L2["L2: 3x CompactHAELayer (MHA+kNN+SelfLoop+InstanceNorm1d+FFN) (397,440 params)"]
    L2 -->|"H^(3) [B,N_total,128], h_vans [B,K,128], h_tou [B,128], stage_I [B,1]"| L3["L3: MADHQDecoder Actor (Q_t switch + 10*tanh clip) (98,688 params)"]
    L3 -->|"raw_logits [B,N_total]"| L4["L4: masked_categorical_stats float32 + M=-1e8 (0 params)"]
    L2 -->|"graph_emb, fleet_emb, h_tou [B,384]"| L5["L5: Critic MLP 384->64->1 + PPO + PID-Lagrangian (24,705 params)"]
    L4 -->|"a_t, log_prob, safe entropy"| S
    L5 -->|"V(s_t) [B,1], lambda_PID"| S
```

### 3.1 Layer 0: `extract_obs_tensors` (`0` params)
Converts a single SMDP observation dictionary into `B = 1` PyTorch tensors on target `device`:
- `x_ccs`: `[B, N_ccs, 8]` (`float32`) — `[coords_ccs / box (2), F/total, W/total, C/total, D/total (4), capex / max(capex, 1.0) (1), clip(F / max(bss_empty.sum(), 1.0), 0.0, 2.0) (1)]`
- `x_bss`: `[B, N_bss, 6]` (`float32`) — `[coords_bss / box (2), deficit/cap (1), bss_full/cap (1), bss_empty/cap (1), zone_coverage_mask.mean(-1) (1)]`
- `van_state`: `[B, K, 6]` (`float32`) — `[coords_all[van_node] / box (2), van_full.sum()/Q_van (1), van_empty.sum()/Q_van (1), van_soc (1), active_ind (1)]`
- `tou_feat`: `[B, 2]` (`float32`) — `[phi_tau, norm_buy_price]` (`[0.0, 0.0]` at $\tau = 0$)
- `stage_I`: `[B, 1]` (`float32`) — `1.0` (siting) or `0.0` (routing)
- `active_van_idx`, `cur_node_idx`, `origin_ccs_idx`: `[B]` (`int64`)
- `knn_mask`: `[B, N_total, k]` (`int64`)
- `valid_mask`: `[B, N_total]` (`bool`)

### 3.2 Layer 1: Heterogeneous Input Projections (`3,328` params)
- `proj_ccs = nn.Linear(8, 128)`: `8*128 + 128 = 1,152`
- `proj_bss = nn.Linear(6, 128)`: `6*128 + 128 = 896`
- `proj_van = nn.Linear(6, 128)` + `F.leaky_relu(..., negative_slope=0.01)`: `6*128 + 128 = 896`
- `proj_tou = nn.Linear(2, 128)` + `F.leaky_relu(..., negative_slope=0.01)`: `2*128 + 128 = 384`
- Node concatenation: $H^{(0)} = [h_{\text{ccs}}; h_{\text{bss}}]$ of shape `[B, N_total, 128]`.
- **Dead-ReLU Fix:** At $\tau = 0$, `tou_feat = [0.0, 0.0]` and biases are zero-initialized; standard ReLU produces zero gradient on `proj_tou.weight`. `LeakyReLU(0.01)` guarantees non-zero slope $0.01$ everywhere.

### 3.3 Layer 2: Sparse kNN `3 × CompactHAELayer` (`397,440` params)
- `build_sparse_knn_attn_mask(knn_mask, n_total, num_heads=8)` produces boolean mask `[B * 8, N_total, N_total]` where `True` = blocked and `False` = allowed:
  - Unblocks the `k` nearest neighbors in `knn_mask`.
  - **Mandatory Self-Loop `(i, i)`:** Sets `blocked[:, diag, diag] = False` so no row is ever all-`True` (prevents `Softmax(-inf, ..., -inf) = NaN`).
- Per `CompactHAELayer` (`132,480` params; $\times 3 = 397,440$):
  - `nn.MultiheadAttention(embed_dim=128, num_heads=8, batch_first=True)`: `in_proj (128*384 + 384 = 49,536) + out_proj (128*128 + 128 = 16,512) = 66,048`
  - `norm1 = nn.InstanceNorm1d(128, affine=True)`: `128 + 128 = 256`
  - `ffn = Sequential(Linear(128, 256), LeakyReLU(0.01), Linear(256, 128))`: `(128*256 + 256) + (256*128 + 128) = 33,024 + 32,896 = 65,920`
  - `norm2 = nn.InstanceNorm1d(128, affine=True)`: `256`
  - `_inst_norm` transposes `[B, N, 128] -> [B, 128, N]`, applies `InstanceNorm1d`, and transposes back.
  - Output: $H^{(3)}$ `[B, N_total, 128]` (3-hop receptive field), $h_{\text{vans}}$ `[B, K, 128]`, $h_{\text{tou}}$ `[B, 128]`.

### 3.4 Layer 3: `MADHQDecoder` Actor (`98,688` params)
- Aggregates `graph_emb = h_nodes.mean(dim=1)` (`[B, 128]`), `fleet_emb = h_vans.mean(dim=1)` (`[B, 128]`), `cur_emb`, `origin_emb`, `van_emb` (`[B, 128]`).
- `q_loc_proj = nn.Linear(256, 128)`: `256*128 + 128 = 32,896`
- `q_route_proj = nn.Linear(384, 128)`: `384*128 + 128 = 49,280`
- `k_proj = nn.Linear(128, 128)`: `128*128 + 128 = 16,512`
- Phase switch: `q_t = stage_I * q_loc + (1.0 - stage_I) * q_route`.
- Clipped compatibility logits: `raw_logits = 10.0 * torch.tanh(bmm(keys, q_t.unsqueeze(-1)).squeeze(-1) / sqrt(128))` (`[B, N_total]`, bounded in `[-10, 10]`).

### 3.5 Layer 4: Float32 Hard Masking & Safe Entropy (`0` params)
- `masked_categorical_stats(raw_logits, valid_mask, invalid_value=-1e8, actions=None, deterministic=False)`:
  - Casts `logits_f32 = raw_logits.float()` (mandatory `float32` even under CUDA AMP `fp16`/`bf16`).
  - Asserts `valid_mask.bool().any(dim=-1).all()`.
  - `masked_logits = logits_f32.masked_fill(~mask_bool, -1e8)`.
  - `log_probs = F.log_softmax(masked_logits, dim=-1)`, `probs = torch.exp(log_probs)`.
  - `dist = Categorical(probs=probs)`, samples or takes `argmax` if `deterministic`.
  - Safe entropy: `safe_log_p = log_probs.masked_fill(~mask_bool, 0.0)`, `entropy = -(probs * safe_log_p).sum(dim=-1)` (prevents `0 * (-1e8) = NaN`).
  - Guarantees `max(|grad[invalid]|) == 0.00e+00 < 1e-7`.

### 3.6 Layer 5: Critic MLP, PPO Trainer & PID-Lagrangian (`24,705` params)
- `value_head = Sequential(Linear(384, 64), LeakyReLU(0.01), Linear(64, 1))` on `[graph_emb, fleet_emb, h_tou]`:
  - `Linear(384, 64)`: `384*64 + 64 = 24,640`
  - `Linear(64, 1)`: `64*1 + 1 = 65`
  - Total Critic = `24,705` params.
- **Exact Parameter Budget Ledger:**

| Layer / Component | Trainable Parameters |
| :--- | ---: |
| L0: `extract_obs_tensors` | `0` |
| L1: `proj_ccs` (1,152) + `proj_bss` (896) + `proj_van` (896) + `proj_tou` (384) | `3,328` |
| L2: `3 × CompactHAELayer` (`3 × 132,480`) | `397,440` |
| L3: `MADHQDecoder` (`q_loc_proj` 32,896 + `q_route_proj` 49,280 + `k_proj` 16,512) | `98,688` |
| L4: `masked_categorical_stats` | `0` |
| L5: `value_head` (`24,640 + 65`) | `24,705` |
| **Total `EVBSSActorCritic` Trainable Parameters** | **`524,161`** |

---

## 4. Context7-Verified PyTorch 2.x API Contract

Verified against official PyTorch documentation (`/websites/pytorch`):
- `torch.nn.InstanceNorm1d(num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=False)`: expects input shape `(N, C, L)`; `CompactHAELayer._inst_norm` transposes `[B, N, d_h]` to `[B, d_h, N]` and back.
- `torch.nn.init.orthogonal_(tensor, gain=math.sqrt(2.0))`: fills `nn.Linear.weight` (`n >= 2` dims); paired with `nn.init.zeros_(m.bias)` inside `EVBSSActorCritic._init_weights()`.
- `torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp)`: wraps **forward pass only** (`self.policy(...)`); backward pass and `masked_categorical_stats` run outside `autocast` in `float32`.
- `torch.amp.GradScaler("cuda", enabled=(self.amp_dtype == torch.float16))`: call sequence `scaler.scale(loss).backward()` → `scaler.unscale_(self.optimizer)` → `nn.utils.clip_grad_norm_(...)` → `scaler.step(self.optimizer)` → `scaler.update()`.
- `torch.distributions.Categorical(probs=probs)`: parameterized by normalized `probs`; actions sampled via `dist.sample()`.
- `torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)`: clips total L2 gradient norm in-place.

---

## 5. PPO Training Loop & Triple Value-Loss Stabilization

- **Triple Value-Loss Stabilization (handles `$450` first-step CapEx spike under $\gamma = 1.0$):**
  1. `reward_scale = 1e-3` applied when storing rewards in `RolloutBuffer`.
  2. Orthogonal weight initialization (`gain = sqrt(2.0)`) on all linear layers including `value_head`.
  3. Batch advantage normalization `(adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)`, plus `log_ratio.clamp(-20.0, 20.0)` and `clip_grad_norm_(..., max_norm=1.0)`.
- **Locked Hyperparameters:** `Adam(lr=3e-4, eps=1e-5)`, `gamma=1.0`, `gae_lambda=0.95`, `clip_eps=0.2`, `vf_coef=0.5`, `ent_coef=0.01`, `max_grad_norm=1.0`, `PID (Kp=0.10, Ki=0.02, Kd=0.01, sigma_limit=0.15)`.
- **PID Feedback Loop:** At each SMDP step in `mdp_env.py`, `sigma_t = np.std(van_active_time_min / 1440.0)` is fed into `PIDLagrangianController.step(sigma_t)`, returning `lambda_pid` for `C_PID = lambda_pid * max(0, sigma_t - 0.15) * 100.0`.
