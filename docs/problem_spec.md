# Problem Specification: 2E-CL-BSCS-LIRP (Mode 4)

## 1. Overview & Authoritative Source Provenance

This specification defines the mathematical formulation, locked physical and uncertainty constants, Dual-Clock Semi-Markov Decision Process (SMDP) dynamics, six-rule feasibility masking engine, numerical invariants, and Chapter 4 evaluation protocol for the master's thesis:

**Two-Echelon Closed-Loop Battery Swapping and Charging System Location-Inventory-Routing Problem (`2E-CL-BSCS-LIRP`, Mode 4)** solved via **Compact HAE + MAD-HQ + Constrained Maskable Actor-Critic PPO + PID-Lagrangian**.

### Authoritative Sources Consulted
- **Chapter 3 (Primary Mathematical & DRL Truth):** `فصل ۳ — مدلسازی ریاضی و معماری الگوریتم یادگیری تقویتی عمیق`
- **DRL Engineering Blueprint:** `راهنمای جامع درک معماری DRL، منطق کدنویسی و ارائه زنده — جلسه استاد راهنما`
- **Chapter 1 (Research Context):** `فصل ۱ — کلیات پژوهش (نسخه تعمیق‌شده و هم‌تراز با فصل دوم)`
- **Chapter 2 Section 2C (Gap Analysis & Hypotheses):** `فصل ۲ (بخش 2C) — تحلیل شکاف‌های پژوهشی، ماتریس تطبیقی ادبیات و جایگاه‌یابی پایان‌نامه`
- **Literature & Dataset Master Log:** `EV Battery-Swapping LIRP Thesis — Literature Screening Master Log` (`Screened Papers`: 126 screened papers; `Open Data & Code Repos`: 29 repositories)
- **Reference Codebase (Read-Only Drive Inspection):** `Thesis_DRL_EV_LRP_BSS/src/` (`config.py`, `instance_gen.py`, `uncertainty_physics.py`, `mask_engine.py`, `mdp_env.py`, `graph_encoder.py`, `ppo_agent.py`)
- **Verification Notebook:** `01_test_env_and_mask.ipynb`
- **Exclusion & Training Status Note:** Legacy `docs/Thesis_Methodology_and_Implementation_Log_v2` is strictly excluded. `02_train_and_eval.ipynb` has NOT completed Chapter 4 GPU training yet; no training convergence claims are assumed.

---

## 2. Structural Formulation & Modeling Assumptions (Section 3-1)

### 2.1 Directed Two-Echelon Closed-Loop Network (Mode 4)
Following the Mode 4 centralized-charging paradigm (Wu et al., 2025; Ai et al., 2026), battery charging is decoupled from urban swap demand:
- **Graph:** $G = (V, A)$ with $V = V_{\text{CCS}} \cup V_{\text{BSS}}$ and $N_{\text{total}} = N_{\text{ccs}} + N_{\text{bss}}$.
  - $V_{\text{CCS}}$ ($|V_{\text{CCS}}| = N_{\text{ccs}}$, node indices $0 \dots N_{\text{ccs}}-1$): Suburban Centralized Charging Stations (`CCS` / `SBSS`) equipped with high-voltage grid connections for G2B charging and B2G discharging.
  - $V_{\text{BSS}}$ ($|V_{\text{BSS}}| = N_{\text{bss}}$, node indices $N_{\text{ccs}} \dots N_{\text{total}}-1$): Unpowered urban Battery Swapping Stations (`BSS`) performing automated 3-minute swaps ($t_{\text{swap}} = 3.0\text{ min}$) without grid chargers, storing only full (`bss_full`) and empty (`bss_empty`) packs.
- **Arc Geometry:** Each directed arc $(i, j) \in A$ has:
  - Asymmetric road distance $d_{ij} = \|x_i - x_j\|_2 \cdot \xi_{ij}$ (km) with road circuity $\xi_{ij} \sim \text{Uniform}(1.08, 1.28)$ and $d_{ii} = 0$.
  - Antisymmetric elevation grade $g_{ij} = \sin(\theta_{ij}) = \text{clip}\left(\frac{\text{elev}_j - \text{elev}_i}{\max(d_{ij}, 10^{-3})}, -0.05, 0.05\right)$ from node elevations $\text{elev}_i \sim \text{Uniform}(0.0, 0.12)\text{ km}$ with $g_{ii} = 0$ (the physics kernel additionally clips grades to $[-0.15, 0.15]$ for external/real road networks).

### 2.2 Spatial Coverage, CapEx & Discrete Capacity Tiers (Specs 1B, 2A, 2B)
- **Zone Coverage (`Spec 1B`, Fang & Li, 2026):** `R_zone = 5.0 km`. Urban coverage matrix $\text{zone\_coverage\_mask}[i, j] = \mathbf{1}(d_{ij} \le 5.0\text{ km})$ for $i, j \in V_{\text{BSS}}$.
- **Amortized Daily CapEx (`Spec 2A`):**
  - Base CCS daily capex: $c_{\text{CCS}} = \$450.0/\text{day}$ (instance generator applies per-candidate multiplier $\sim \text{Uniform}(0.90, 1.15)$).
  - Base BSS daily capex: $c_{\text{BSS}} = \$50.0/\text{day}$ (Yang & Sun, 2014).
- **Discrete Modular BSS Tiers (`Spec 2B`, Horesh et al., 2024; Hong et al., 2026):**
  - Slot tiers: `(12, 24)` slots (`tier_idx` $\in \{0, 1\}$).
  - Modular CapEx scaling: $\text{bss\_capex}_j = c_{\text{BSS}} \cdot (1.0 + 0.45 \cdot \text{tier\_idx}_j)$.

### 2.3 Heterogeneous Incompatible Battery Classes & 4-State CCS Pool (Spec 7B)
- **Four Incompatible Classes ($c \in C_{\text{cls}} = \{0, 1, 2, 3\}$, Hu et al., 2026):**
  - Capacities: `(40.0, 55.0, 82.0, 100.0) kWh`.
  - Pack masses: `m_pack = (280.0, 360.0, 500.0, 600.0) kg`.
  - Demand & rack capacity shares: `(30%, 30%, 25%, 15%)` (`[0.30, 0.30, 0.25, 0.15]`).
  - Strict class incompatibility: class-$c$ demand can only be served by class-$c$ packs.
  - **No Dynamic SOH Capacity Fade:** Electrochemical State-of-Health (SOH) degradation is held constant over the 24-hour operational horizon.
- **BSS Slot Initialization:** $\text{cap}[j, c] = \max(1, \text{round}(\text{total\_slots}_j \cdot \text{share}_c))$, $\text{init\_full}[j, c] = \max(1, \lfloor 0.65 \cdot \text{cap}[j, c] \rfloor)$, $\text{init\_empty}[j, c] = \text{cap}[j, c] - \text{init\_full}[j, c]$.
- **4-State CCS Inventory (`pool_4state`, Zhang et al., 2026):**
  - Tensor shape `[N_ccs, 4, 4]`, dtype `int32` indexing `(ccs_id, class_c, state_s)` for $s \in \{0:\text{F (Full)}, 1:\text{W (Waiting)}, 2:\text{C (Charging)}, 3:\text{D (Discharging B2G)}\}$.
  - Initial per-CCS per-class pool size: $\text{total}_{ic} = \text{round}(\text{ccs\_init\_pool\_per\_class} \cdot (0.85 + 0.30 \cdot \text{share}_c / 0.25))$, split as `55% F`, `20% W`, `15% C`, and `total - (F + W + C)` in `D`.
  - G2B charging power: `50.0 kW` (`eta_c = 0.92`); B2G discharging power: `40.0 kW` (`eta_d = 0.90`).
  - Allowed operating SoC window: `[20%, 80%]` (`[0.20, 0.80]`); macro-step completion rates per 12-min step: `0.25` (charge `C -> F`) and `0.50` (discharge `D -> W`).
  - Returned depleted pack SoC distribution (Pla et al., 2025): $\text{SoC} \sim \mathcal{N}(0.45, 0.15^2)$.

### 2.4 Origin-Locked Multi-Van Fleet & Binary Self-Swapping (Specs 4/6B & 5A)
- **EV-BDV Fleet:** $|K| > 1$ electric battery-distribution vans, curb mass `m_curb = 2,800.0 kg`, propulsion battery `E_van = 100.0 kWh` (Wu et al., 2025), discrete cabin capacity $Q_{\text{van}} \in \{6, 10, 12\}$ packs.
- **Origin-Depot Lock (`Spec 4/6B`, Lu et al., 2026):** Each van $k$ is locked to its origin CCS $o(k) \in V_{\text{CCS}}$ and must start and terminate every subtour at $o(k)$ before $T_H = 1,440\text{ min}$.
- **Paired Pickup-and-Delivery (Kocer et al., 2025):** At visited BSS $j$, van $k$ performs 1-for-1 class-matched swaps (`actual_swap = min(bss_deficit[j, c], van_full[k, c], bss_empty[j, c])`).
- **Hard Propulsion Safety Floor & Binary Self-Swap (`Spec 5A`):** $\text{SoC}_k \ge \text{SoC}_{\min} = 0.10$ at all times (Feng et al., 2025; Zhou et al., 2026). If a van can reach BSS $j$ safely ($\text{SoC}_k - 1.20 e_{ij} \ge 0.10$) but cannot return directly to $o(k)$, and BSS $j$ holds $\ge 1$ full pack enabling return at $\text{SoC} = 1.0$, the van performs a binary propulsion self-swap (`5A`) at BSS $j$ (converting 1 full pack at BSS $j$ to empty and resetting $\text{SoC}_k \leftarrow 1.0$). Docking at $o(k)$ also resets $\text{SoC}_k \leftarrow 1.0$.

---

## 3. Locked Parameter & Preset Tables (`src/config.py`)

### Table 3-1: Locked Problem, Physics, Uncertainty & Control Constants
| Spec Group | Symbol / Field | Value | Units / Domain | Source / Reference |
| :--- | :--- | :--- | :--- | :--- |
| `BatterySpec` | `classes_kwh` | `(40.0, 55.0, 82.0, 100.0)` | kWh | Hu et al. (2026) |
| `BatterySpec` | `pack_mass_kg` | `(280.0, 360.0, 500.0, 600.0)` | kg | Thesis calibration |
| `BatterySpec` | `state_names` | `("F", "W", "C", "D")` | 4 states (`int32`) | Zhang et al. (2026) |
| `BatterySpec` | `soc_operating_min`, `max` | `0.20`, `0.80` | SoC fraction | Zhang et al. (2026) |
| `BatterySpec` | `return_soc_mean`, `std` | `0.45`, `0.15` | SoC fraction | Pla et al. (2025) |
| `BatterySpec` | `charge_rate_kw`, `charge_efficiency` | `50.0` kW, `0.92` | kW, dimensionless | Thesis calibration |
| `BatterySpec` | `discharge_rate_kw`, `discharge_efficiency` | `40.0` kW, `0.90` | kW, dimensionless | Thesis calibration |
| `BatterySpec` | `beta_backup_margin` ($\beta$) | `0.15` | dimensionless | Zhang et al. (2026) |
| `PhysicsSpec` | `van_curb_mass_kg` ($m_{\text{curb}}$) | `2800.0` | kg | Thesis calibration |
| `PhysicsSpec` | `van_battery_kwh` ($E_{\text{van}}$) | `100.0` | kWh | Wu et al. (2025, Table V) |
| `PhysicsSpec` | `gravity_m_s2` ($g$), `air_density_kg_m3` ($\rho_{\text{air}}$) | `9.81` m/s², `1.225` kg/m³ | SI | Physical constants |
| `PhysicsSpec` | `rolling_resistance_coeff` ($C_r$) | `0.012` | dimensionless | Thesis calibration |
| `PhysicsSpec` | `drag_coeff` ($C_d$), `frontal_area_m2` ($A$) | `0.38`, `4.2` m² | dimensionless, m² | Thesis calibration |
| `PhysicsSpec` | `drivetrain_efficiency` ($\eta_{\text{driv}}$), `regen_efficiency` ($\eta_{\text{reg}}$) | `0.88`, `0.60` | dimensionless | Hulagu & Celikoglu (2022) |
| `PhysicsSpec` | `base_speed_kmh` ($v_{\text{base}}$), `hvac_aux_kw` ($P_{\text{aux}}$) | `36.0` km/h, `2.5` kW | km/h, kW | Thesis calibration |
| `PhysicsSpec` | `swap_service_time_min` ($t_{\text{swap}}$) | `3.0` | min | Horesh et al. (2024) |
| `UncertaintySpec` | `epsilon_stockout` ($\varepsilon$) | `0.03` | probability | Ai et al. (2026) |
| `UncertaintySpec` | `gamma_budget_demand`, `gamma_budget_travel` | `3.0`, `2.5` | $\Gamma$ budgets | Bertsimas & Sim (2004) |
| `UncertaintySpec` | `demand_dev_ratio`, `travel_dev_ratio` | `0.25`, `0.30` | fraction | Thesis calibration |
| `UncertaintySpec` | `rho_traffic_energy` ($\rho$) | `0.75` | correlation | Orfanoudakis et al. (2026) |
| `MaskingAndControlSpec` | `alpha_energy_safety` ($\alpha$) | `1.20` | safety multiplier | Orfanoudakis et al. (2026) |
| `MaskingAndControlSpec` | `van_soc_min` ($\text{SoC}_{\min}$) | `0.10` | SoC fraction | Feng et al. (2025); Zhou et al. (2026) |
| `MaskingAndControlSpec` | `invalid_logit_mask` ($M$) | `-1e8` | logit penalty | Huang & Ontañón (2022) |
| `MaskingAndControlSpec` | `enable_self_swap` | `True` | boolean (`5A`) | Thesis innovation |
| `MaskingAndControlSpec` | `gamma_discount` ($\gamma$) | `1.0` | finite-horizon SMDP | Thesis design |
| `MaskingAndControlSpec` | `horizon_hours`, `macro_step_minutes` | `24.0` h (`T_H=1440` min), `12.0` min (`H=120`) | hours, min | Dual-clock SMDP |
| `MaskingAndControlSpec` | `pid_kp`, `pid_ki`, `pid_kd`, `workload_sigma_limit` | `0.10`, `0.02`, `0.01`, `0.15` | PID gains, $\sigma_{\max}$ | Li et al. (2026) |
| `NetworkScaleSpec` | `zone_capture_radius_km` ($R_{\text{zone}}$) | `5.0` | km | Fang & Li (2026) |
| `NetworkScaleSpec` | `bss_slot_tiers` | `(12, 24)` | slots | Horesh et al. (2024) |
| `NetworkScaleSpec` | `ccs_amortized_capex_daily`, `bss_amortized_capex_daily` | `$450.0`, `$50.0` | USD/day | Thesis / Yang & Sun (2014) |

### Table 3-4: Standard Experimental Scale Presets (`PRESETS`)
| Preset | `n_ccs` ($N_{\text{ccs}}$) | `n_bss` ($N_{\text{bss}}$) | `n_vans` ($K$) | `van_pack_capacity` ($Q_{\text{van}}$) | `ccs_init_pool_per_class` | `city_box_km` | `knn_k` ($k$) | `N_total` | `max_micro_steps` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `toy` | `2` | `6` | `2` | `6` | `16` | `12.0` km | `6` | `8` | `max(400, 8*6) = 400` |
| `small` | `3` | `20` | `2` | `10` | `28` | `18.0` km | `12` | `23` | `max(400, 8*20) = 400` |
| `medium` | `5` | `50` | `4` | `12` | `40` | `25.0` km | `14` | `55` | `max(400, 8*50) = 400` |
| `large` | `8` | `100` | `6` | `12` | `52` | `32.0` km | `16` | `108` | `max(400, 8*100) = 800` |

---

## 4. Complete Equation Mapping (`Eq. 3-1` through `Eq. 3-30`)

### 4.1 Master Traceability Table
| Equation | Description | Implementing Module(s) & Symbol(s) |
| :--- | :--- | :--- |
| `Eq. 3-1` | Load-dependent total van mass $m_{\text{tot}}(k)$ | `uncertainty_physics.py:compute_arc_energy_kwh`, `mask_engine.py:compute_action_mask`, `mdp_env.py:step` |
| `Eq. 3-2` | Longitudinal tractive force $F_{\text{trac}}$ | `uncertainty_physics.py:compute_arc_energy_kwh` |
| `Eq. 3-3` | Mechanical arc energy $E_{\text{mech}}$ (kWh) | `uncertainty_physics.py:compute_arc_energy_kwh` |
| `Eq. 3-4` | Piecewise drivetrain / regenerative battery energy $E_{\text{bat}}$ | `uncertainty_physics.py:compute_arc_energy_kwh` |
| `Eq. 3-5` | Non-negative clamped total arc energy $E_{\text{arc}}$ with HVAC | `uncertainty_physics.py:compute_arc_energy_kwh` |
| `Eq. 3-6` | Propulsion SoC drop fraction $e_{ij}$ | `uncertainty_physics.py:sample_correlated_travel_and_energy`, `mask_engine.py:estimate_nominal_arc_energy_soc` |
| `Eq. 3-7` | Bimodal rush-hour traffic congestion factor $f_{\text{rush}}(h)$ | `uncertainty_physics.py:sample_correlated_travel_and_energy` |
| `Eq. 3-8` (`3-8a/b`) | Correlated Cholesky travel-time and energy shock multipliers | `uncertainty_physics.py:sample_correlated_travel_and_energy` |
| `Eq. 3-9` | Bertsimas-Sim budgeted uncertainty set $\mathcal{U}_\Gamma$ | `uncertainty_physics.py:apply_budgeted_uncertainty` |
| `Eq. 3-10` | Chance-constrained analytical reorder point $r^*$ ($\varepsilon = 0.03$) | `uncertainty_physics.py:analytical_reorder_point` |
| `Eq. 3-11` | Analytical CCS safety stock $R_{\text{safe}}$ with $\beta = 0.15$ | `uncertainty_physics.py:analytical_ccs_safety_stock` |
| `Eq. 3-12a..d` | 4-state CCS pool discrete integer transitions $(F, W, C, D)$ | `uncertainty_physics.py:step_ccs_four_state_pool` |
| `Eq. 3-13` | Local CCS + assigned-vans closed-loop mass conservation | `mdp_env.py:_verify_mass_conservation` |
| `Eq. 3-13b` | Global two-echelon network battery mass conservation | `mdp_env.py:_verify_mass_conservation` |
| `Eq. 3-14` | Cyclical sinusoidal macro-clock encoding $\phi_\tau$ | `instance_gen.py:cyclical_tou_encoding` |
| `Eq. 3-15` | Undiscounted multi-component SMDP reward $R_t$ | `mdp_env.py:step`, `mdp_env.py:_advance_macro_clock` |
| `Eq. 3-15b` | PID-Lagrangian fleet workload imbalance penalty $C_{\text{PID}}$ | `mdp_env.py:step` |
| `Eq. 3-16` | Mask Rule 1 ($M_N$): positive deficit, unvisited subtour, time window | `mask_engine.py:compute_action_mask` |
| `Eq. 3-17` | Mask Rule 2 ($M_D$): origin CCS lock $i = o(k)$ in routing phase | `mask_engine.py:compute_action_mask` |
| `Eq. 3-18` | Mask Rule 3 ($M_M$): class compatibility & cabin capacity $Q_{\text{van}}$ | `mask_engine.py:compute_action_mask` |
| Rule 4 & Rule 5 | Anti-self-loop & siting phase $I^t=1$ safety-stock validation | `mask_engine.py:compute_action_mask` |
| `Eq. 3-19` | Mask Rule 6: conservative outbound energy survival ($\alpha = 1.20$) | `mask_engine.py:compute_energy_survival_and_self_swap` |
| `Eq. 3-20a..d` | Direct return, binary self-swap (`5A`), energy feasibility, `requires_self_swap` | `mask_engine.py:compute_energy_survival_and_self_swap` |
| `Eq. 3-21` | Invalid action logit masking $\tilde{l}_j$ with $M = -10^8$ | `mask_engine.py:apply_logit_mask`, `ppo_agent.py:masked_categorical_stats` |
| `Eq. 3-22a..d` | Heterogeneous input projections (`ccs`, `bss`, `van`, `tou`) | `graph_encoder.py:CompactHAE` |
| `Eq. 3-23a..b` | `CompactHAELayer` kNN MHA + `InstanceNorm1d` + `LeakyReLU` FFN | `graph_encoder.py:CompactHAELayer` |
| `Eq. 3-24a..b` | Dual-phase queries $q_t^L$ (siting) and $q_t^R$ (routing) | `graph_encoder.py:MADHQDecoder` |
| `Eq. 3-25` | Phase-conditioned query switch $Q_t = q_t^L I^t + q_t^R (1 - I^t)$ | `graph_encoder.py:MADHQDecoder` |
| `Eq. 3-26` | Clipped pointer compatibility logits $l_j = C \tanh(\dots)$ ($C=10.0$) | `graph_encoder.py:MADHQDecoder` |
| `Eq. 3-27` | Critic state-value MLP head $V_\psi(s_t)$ (`384 -> 64 -> 1`) | `graph_encoder.py:MADHQDecoder` |
| `Eq. 3-28a..b` | Undiscounted finite-horizon GAE ($\gamma = 1.0, \lambda_{\text{GAE}} = 0.95$) | `ppo_agent.py:MaskablePPOAgent._compute_gae` |
| `Eq. 3-29` | Clipped Maskable PPO surrogate + value + entropy loss | `ppo_agent.py:MaskablePPOAgent.update` |
| `Eq. 3-30` | PID-Lagrangian dual multiplier update $\lambda_{\text{PID}}(t)$ | `uncertainty_physics.py:PIDLagrangianController` |
| `Unnumbered (Sec. 3-5-2)` | Relative Cost Reduction (%) evaluation metric | `train_eval.py:compute_relative_cost_reduction` |

### 4.2 Physics & Energy Equations (`Eq. 3-1` to `Eq. 3-6`)
- **Total Vehicle Mass (`Eq. 3-1`):**
  $$m_{\text{tot}}(k) = m_{\text{curb}} + \sum_{c=0}^{3} \Big(n_{\text{full}}[k,c] + n_{\text{empty}}[k,c]\Big) \cdot m_{\text{pack}}[c]$$
- **Tractive Force (`Eq. 3-2`):**
  $$F_{\text{trac}} = m_{\text{tot}} \cdot g \cdot \Big(C_r \cdot \cos(\theta_{ij}) + \sin(\theta_{ij})\Big) + 0.5 \cdot \rho_{\text{air}} \cdot C_d \cdot A \cdot v_{ij}^2$$
  where $\sin\theta_{ij} = \text{clip}(g_{ij}, -0.15, 0.15)$, $\cos\theta_{ij} = \sqrt{\max(1 - \sin^2\theta_{ij}, 0)}$, and $v_{ij} = \max(v_{\text{kmh}} / 3.6, 1.0)\text{ m/s}$.
- **Mechanical Energy (`Eq. 3-3`):**
  $$E_{\text{mech}} = \frac{F_{\text{trac}} \cdot (1000 \cdot d_{ij})}{3.6 \times 10^6} \quad (\text{kWh})$$
- **Piecewise Battery Energy (`Eq. 3-4`):**
  $$E_{\text{bat}} = \begin{cases} \frac{E_{\text{mech}}}{\eta_{\text{driv}}}, & \text{if } E_{\text{mech}} \ge 0 \\ E_{\text{mech}} \cdot \eta_{\text{reg}}, & \text{if } E_{\text{mech}} < 0 \end{cases}$$
- **Total Clamped Arc Energy (`Eq. 3-5`) & SoC Drop (`Eq. 3-6`):**
  $$E_{\text{arc}} = \max\left(E_{\text{bat}} + P_{\text{aux}} \cdot \frac{d_{ij}}{\max(v_{\text{kmh}}, 3.6)}, \; 0\right), \qquad e_{ij} = \frac{E_{\text{arc}}}{E_{\text{van}}}$$

### 4.3 Traffic Congestion, Uncertainty & Inventory Conservation (`Eq. 3-7` to `Eq. 3-13b`)
- **Bimodal Rush-Hour Factor (`Eq. 3-7`):** At hour $h = (\tau \cdot \Delta t_{\text{macro}}) / 60$:
  $$f_{\text{rush}}(h) = 1 + 0.35 \cdot \exp\left(-0.5 \cdot \left(\frac{h - 8.5}{1.5}\right)^2\right) + 0.45 \cdot \exp\left(-0.5 \cdot \left(\frac{h - 18.0}{1.8}\right)^2\right)$$
  with $v_{\text{nom}} = v_{\text{base}} / f_{\text{rush}}(h)$ and $t_{\text{nom}} = 60 \cdot d_{ij} / \max(v_{\text{nom}}, 5.0)$ (minutes).
- **Correlated Cholesky Shocks (`Eq. 3-8a`, `Eq. 3-8b`):** Given independent $z_c, z_e \sim \mathcal{N}(0, 1)$ and $\rho = 0.75$:
  $$\text{Time Multiplier} = \text{clip}(1 + 0.12 \cdot z_c, \; 0.75, \; 1.45)$$
  $$\text{Energy Multiplier} = \text{clip}\left(1 + 0.10 \cdot \left(\rho \cdot z_c + \sqrt{1 - \rho^2} \cdot z_e\right), \; 0.80, \; 1.40\right)$$
  Effective speed for `compute_arc_energy_kwh` is $v_{\text{eff}} = d_{ij} / \max(t_{ij}/60, 10^{-4})$ if $d_{ij} > 10^{-6}$ else $v_{\text{nom}}$.
- **Bertsimas-Sim Budgeted Uncertainty Set (`Eq. 3-9`):**
  $$\mathcal{U}_\Gamma = \left\{ x_i = \bar{x}_i + \xi_i \cdot \delta_i \;:\; 0 \le \xi_i \le 1, \; \sum_i \xi_i \le \Gamma \right\}$$
  Worst-case realization assigns $\xi_i = 1$ to the $\lfloor \Gamma \rfloor$ entries with largest $\delta_i$ and $\Gamma - \lfloor \Gamma \rfloor$ to the next largest entry. Used with $\delta_{\text{demand}} = 0.25 \bar{d}$ ($\Gamma_{\text{demand}} = 3.0$) and $\delta_{\text{travel}} = 0.30 \bar{t}$ ($\Gamma_{\text{travel}} = 2.5$).
- **Analytical Chance-Constrained Reorder Point (`Eq. 3-10`):**
  $$\mathbb{P}(D > r^*) \le \varepsilon = 0.03 \implies r^* = \mu + \Phi^{-1}(1 - \varepsilon) \cdot \sigma$$
  For $\mu = 20, \sigma = 4, \varepsilon = 0.03$: $\Phi^{-1}(0.97) \approx 1.8807936 \implies r^* = 27.5232$.
- **CCS Safety Stock (`Eq. 3-11`):**
  $$R_{\text{safe}} = \max\Big(\mu_{\text{lead}} + \Phi^{-1}(1 - \varepsilon)\cdot \sigma_{\text{lead}}, \; (1 + \beta) \cdot \mu_{\text{lead}}\Big), \quad \beta = 0.15$$
- **4-State CCS Pool Transitions (`Eq. 3-12a` to `Eq. 3-12d`):** With $c_{\text{to\_f}} = \lfloor 0.25 C \rfloor$, $d_{\text{to\_w}} = \lfloor 0.50 D \rfloor$, $w_{\text{to\_c}} = \text{clip}(\text{req}_{W \to C}, 0, W)$, $f_{\text{to\_d}} = \text{clip}(\text{req}_{F \to D}, 0, F)$:
  $$F' = F + c_{\text{to\_f}} - f_{\text{to\_d}}, \quad W' = W + d_{\text{to\_w}} - w_{\text{to\_c}}, \quad C' = C - c_{\text{to\_f}} + w_{\text{to\_c}}, \quad D' = D - d_{\text{to\_w}} + f_{\text{to\_d}}$$
- **Local & Global Closed-Loop Mass Conservation (`Eq. 3-13`, `Eq. 3-13b`):**
  $$F_{ic} + W_{ic} + C_{ic} + D_{ic} + \sum_{k: o(k)=i} \Big(n_{\text{full}}[k,c] + n_{\text{empty}}[k,c]\Big) = N_{\text{pool}}[i,c] = \text{const} \quad (\text{Eq. 3-13})$$
  $$\sum_{i \in V_{\text{CCS}}} (F_{ic} + W_{ic} + C_{ic} + D_{ic}) + \sum_{j \in V_{\text{BSS}}} (\text{bss\_full}[j,c] + \text{bss\_empty}[j,c]) + \sum_{k \in K} (n_{\text{full}}[k,c] + n_{\text{empty}}[k,c]) = N_{\text{net}}[c] = \text{const} \quad (\text{Eq. 3-13b})$$

### 4.4 Dual-Clock SMDP, TOU Schedule, Reward & 6-Rule Mask (`Eq. 3-14` to `Eq. 3-21`)
- **Cyclical TOU Time Encoding (`Eq. 3-14`):** For macro step $\tau \in \{0, \dots, H-1\}$ with $H = 120$:
  $$\phi_\tau = \left| \sin\left(\frac{\pi \cdot \tau}{H}\right) \right|$$
- **3-Tier Urban TOU Pricing & Rule-Based G2B/B2G:**
  - Buy tariff $p_{\text{buy}}(\tau)$: `$0.07/kWh` for hours `[00, 07)`; `$0.24/kWh` for peak hours `[11, 14)` and `[18, 22)`; `$0.14/kWh` for mid-peak hours `[07, 11)`, `[14, 18)`, `[22, 24)`.
  - B2G feed-in tariff: $p_{\text{sell}}(\tau) = 0.85 \cdot p_{\text{buy}}(\tau)$.
  - Normalized price feature: $p_{\text{norm}}(\tau) = (p_{\text{buy}}(\tau) - 0.07) / (0.24 - 0.07) \in [0, 1]$, forming `tou_feat` $= [\phi_\tau, p_{\text{norm}}]$ (`[0.0, 0.0]` at $\tau = 0$).
  - Inside `_advance_macro_clock`:
    - **G2B (`W -> C`):** $\text{req}_{W \to C} = \min(W, 4)$ if $p_{\text{buy}} \le 0.14$ else $\min(W, 1)$.
    - **B2G (`F -> D`):** $\text{req}_{F \to D} = \min(\max(F - \lceil R_{\text{safe}} \rceil, 0), 2)$ if $p_{\text{sell}} \ge 0.18$ else $0$.
    - Note: Peak buy `$0.24` yields $p_{\text{sell}} = 0.85 \times 0.24 = \$0.204 \ge 0.18$, activating B2G exclusively during peak hours on stock exceeding $\lceil R_{\text{safe}} \rceil$.
    - Energy balance per 12-min step ($\Delta t_{\text{hr}} = 0.2\text{ h}$): $C_{\text{grid}} = c_{\text{packs}} \cdot 50.0 \cdot 0.2 \cdot p_{\text{buy}}$, $R_{\text{B2G}} = d_{\text{packs}} \cdot 40.0 \cdot 0.2 \cdot p_{\text{sell}} \cdot 0.90$.
- **SMDP Reward (`Eq. 3-15`, `Eq. 3-15b`):** With undiscounted $\gamma = 1.0$:
  $$R_t = -\Big( C_{\text{capex}} + C_{\text{travel}} + C_{\text{grid}} - R_{\text{B2G}} + C_{\text{stockout}} + C_{\text{PID}} \Big) \quad (\text{Eq. 3-15})$$
  where $C_{\text{travel}} = 1.13 \cdot d_{ij}$, $C_{\text{stockout}} = 15.0 \cdot n_{\text{missed}}$, $C_{\text{capex}}$ is charged once when CCS $i$ opens, and:
  $$C_{\text{PID}} = \lambda_{\text{PID}} \cdot \max\big(0, \; \sigma(t) - 0.15\big) \cdot 100 \quad (\text{Eq. 3-15b})$$
  with $\sigma(t) = \text{std}(\text{van\_active\_time\_min} / T_H)$ across all $K$ vans.
- **Dynamic Micro-Step Horizon:** `max_micro_steps = max(400, 8 * n_bss)` (e.g., `800` for `large` where `n_bss = 100`) to prevent premature episode truncation before 24 hours.
- **Bounded Energy Realization:** In `mdp_env.py`, realized arc SoC drop is `e_soc = min(e_arr, alpha_energy_safety * e_nom)`, enforcing the bounded uncertainty set consistent with `Eq. 3-19` (while Ablation 4 lowers the *mask* safety factor to $\alpha = 1.00$ against the $1.20$ environment bound).
- **Six-Rule Dynamic Action Mask (`Eq. 3-16` to `Eq. 3-21`):**
  1. **Rule 1 (`M_N`, `Eq. 3-16`):**
     $$M_N(j) = \mathbf{1}\left( \sum_c (\text{cap}[j,c] - \text{full}[j,c]) > 0 \;\land\; \neg \text{visited}[j] \;\land\; t_{\text{van}}[k] + t_{ij}^{\text{nom}} + t_{\text{swap}} + t_{j,o(k)}^{\text{nom}} \le T_H \right)$$
  2. **Rule 2 (`M_D`, `Eq. 3-17`):** For $I^t = 0$: $M_D(i) = \mathbf{1}(i = o(k)) \;\forall i \in V_{\text{CCS}}$.
  3. **Rule 3 (`M_M`, `Eq. 3-18`):**
     $$M_M(j) = \mathbf{1}\left( \sum_c \min(\text{deficit}[j,c], \text{van\_full}[k,c]) > 0 \;\land\; \text{load}_k \le Q_{\text{van}} \right)$$
  4. **Rule 4 (Anti-Self-Loop):** If $\text{cur\_node}_k = o(k)$ and $\text{steps\_since\_ccs}_k = 0$, set $\text{valid\_mask}[o(k)] = \text{False}$.
  5. **Rule 5 (Siting Phase $I^t = 1$):** Block all BSSs; allow CCSs with $\sum_c F_{ic} \ge \sum_c R_{\text{safe},c}$ (with deterministic non-empty fallback to $\sum_c F_{ic} > 0$, then all CCSs, preventing empty masks).
  6. **Rule 6 (Conservative Energy Survival & `5A` Self-Swap, `Eq. 3-19` to `Eq. 3-20d`):**
     $$\text{SoC}_k - 1.20 \cdot e_{ij} \ge 0.10 \quad (\text{Eq. 3-19})$$
     $$\text{can\_return\_direct}[j] = \mathbf{1}\Big(\text{SoC}_k - 1.20 \cdot (e_{ij} + e_{j,o(k)}) \ge 0.10\Big) \quad (\text{Eq. 3-20a})$$
     $$\text{can\_return\_self\_swap}[j] = \mathbf{1}\left(\sum_c \text{bss\_full}[j,c] \ge 1 \;\land\; 1.0 - 1.20 \cdot e_{j,o(k)} \ge 0.10\right) \quad (\text{Eq. 3-20b})$$
     $$\text{feasible\_energy}[j] = \mathbf{1}\Big(\text{SoC}_k - 1.20 \cdot e_{ij} \ge 0.10\Big) \land \Big(\text{can\_return\_direct}[j] \lor \text{can\_return\_self\_swap}[j]\Big) \quad (\text{Eq. 3-20c})$$
     $$\text{requires\_self\_swap}[j] = \text{feasible\_energy}[j] \land \neg \text{can\_return\_direct}[j] \quad (\text{Eq. 3-20d})$$
     Deadlock fallback in routing phase: if `not any(valid_mask)`, set `valid_mask[o(k)] = True`.
  - **Logit Masking (`Eq. 3-21`, Huang & Ontañón, 2022 Prop. 1):**
    $$\tilde{l}_j = \begin{cases} l_j, & \text{if } \text{valid\_mask}[j] = \text{True} \\ M = -10^8, & \text{if } \text{valid\_mask}[j] = \text{False} \end{cases}$$

### 4.5 Neural Network, PPO & PID-Lagrangian Equations (`Eq. 3-22a` to `Eq. 3-30`)
- **Heterogeneous Projections (`Eq. 3-22a..d`):**
  $$h_{\text{ccs}} = W_{\text{ccs}} x_{\text{ccs}} + b_{\text{ccs}}, \quad h_{\text{bss}} = W_{\text{bss}} x_{\text{bss}} + b_{\text{bss}}$$
  $$h_{\text{vans}} = \text{LeakyReLU}_{0.01}(W_{\text{van}} \text{van\_state} + b_{\text{van}}), \quad h_{\text{tou}} = \text{LeakyReLU}_{0.01}(W_{\text{tou}} \text{tou\_feat} + b_{\text{tou}})$$
- **`CompactHAELayer` (`Eq. 3-23a..b`, $l \in \{1, 2, 3\}$):**
  $$\tilde{H}^{(l)} = \text{InstanceNorm1d}\Big(H^{(l-1)} + \text{MHA}_{\text{kNN}}(H^{(l-1)})\Big), \quad H^{(l)} = \text{InstanceNorm1d}\Big(\tilde{H}^{(l)} + \text{FFN}_{\text{LeakyReLU}}(\tilde{H}^{(l)})\Big)$$
- **`MADHQDecoder` & Critic (`Eq. 3-24a` to `Eq. 3-27`):**
  $$q_t^L = W_q^L [\bar{h}_G ; h_{\text{tou}}] + b_q^L, \quad q_t^R = W_q^R [h_{\text{orig}} ; h_{\text{cur}} ; h_k] + b_q^R, \quad Q_t = q_t^L \cdot I^t + q_t^R \cdot (1 - I^t)$$
  $$l_j = C \cdot \tanh\left(\frac{(W_K h_j^{(3)})^T Q_t}{\sqrt{d_h}}\right), \quad C = 10.0, \quad V_\psi(s_t) = \text{MLP}_{384 \to 64 \to 1}([\bar{h}_G ; \bar{h}_F ; h_{\text{tou}}])$$
- **Undiscounted GAE (`Eq. 3-28a..b`, $\gamma = 1.0, \lambda_{\text{GAE}} = 0.95$):**
  $$\delta_t = r_t + \gamma V(s_{t+1})(1 - \text{done}_t) - V(s_t), \qquad \hat{A}_t = \sum_{l=0}^{T-t-1} (\gamma \lambda_{\text{GAE}})^l \delta_{t+l}$$
- **Clipped Maskable PPO Loss (`Eq. 3-29`, $\varepsilon_{\text{clip}} = 0.2, c_v = 0.5, c_{\text{ent}} = 0.01$):**
  $$\mathcal{L}_{\text{PPO}}(\theta) = \mathbb{E}_t \left[ -\min\Big(r_t(\theta)\hat{A}_t, \; \text{clip}(r_t(\theta), 1 - \varepsilon_{\text{clip}}, 1 + \varepsilon_{\text{clip}})\hat{A}_t\Big) + c_v (V_\theta(s_t) - \hat{R}_t)^2 - c_{\text{ent}} \mathcal{H}(\pi_\theta(\cdot | s_t)) \right]$$
- **PID-Lagrangian Controller (`Eq. 3-30`, $K_p = 0.10, K_i = 0.02, K_d = 0.01, \sigma_{\max} = 0.15$):**
  $$e_t = \sigma(t) - \sigma_{\max}, \quad I_t = \max(0, I_{t-1} + e_t), \quad D_t = \max(0, e_t - e_{t-1})$$
  $$\lambda_{\text{PID}}(t) = \max\Big(0, \; K_p \cdot \max(0, e_t) + K_i \cdot I_t + K_d \cdot D_t\Big)$$

### 4.6 Confirmed Equation Range & Unnumbered Evaluation Metric (Sec. 3-5-2)
- Numbered equations in Chapter 3 (`فصل ۳ — مدلسازی ریاضی و معماری الگوریتم یادگیری تقویتی عمیق`) span strictly from `Eq. 3-1` through `Eq. 3-30` (PID-Lagrangian dual update).
- In Section 3-5-2, the evaluation metric below is intentionally unnumbered in the thesis text and implemented in `src/train_eval.py`:
  $$\text{Relative Cost Reduction (\%)} = \frac{\text{Cost}_{\text{baseline}} - \text{Cost}_{\text{proposed}}}{\text{Cost}_{\text{baseline}}} \times 100$$

---

## 5. Mandatory Numerical Invariants (`Test 1` to `Test 5b`)

> **Canonical Pytest Labeling Convention:** The `pytest` suite uses the actual `01_test_env_and_mask.ipynb` test numbers (`Test 1`, `Test 2`, `Test 3`, `Test 4`, `Test 5a`, `Test 5b`) as primary identifiers alongside explicit numerical invariant names. Both prompt and notebook labels are cross-referenced below.

| Invariant Name | Prompt Label | Notebook Label | Exact Verification Condition & Target Values |
| :--- | :--- | :--- | :--- |
| 4-State Mass Conservation & Cyclic $\phi_\tau$ | `Test 1` | `Test 1` | `pool_4state` `[N_ccs, 4, 4]` (`int32`): `F+W+C+D == init_total` over all 120 macro steps on `toy`/`small`; global `Eq. 3-13b` invariant holds per step; $\phi_\tau \in [0, 1]$ and $\phi_0 \approx \phi_H$. |
| Invalid Action Zero Gradient | `Test 2` | `Test 2` | Under `M = -1e8`, `probs[~valid_mask].abs().max() < 1e-7` and `max(\|grad[invalid]\|) == 0.00e+00 < 1e-7`, while `max(\|grad[valid]\|) > 1e-4`. |
| Analytical Chance Reorder Point | `Test 3` | `Test 5a` | `analytical_reorder_point(mu=20.0, sigma=4.0, epsilon=0.03) == 27.5232` (within `1e-4` of `27.5232`, `1e-2` of `27.52`). |
| Energy Survival (`alpha=1.20`), `5A` & 20/20 Rollouts | `Test 4` | `Test 3` | Boundary test (`van_soc=0.55`, `e_to_target=[0.15,0.30,0.45,0.30]`, `e_to_origin=[0.15,0.25,0.20,0.25]`, `bss_has_full=[T,T,T,F]`): exact `feasible=[True, True, False, False]`, `self_swap=[False, True, False, False]`. Full `20/20` rollouts on `toy` and `small` with `use_worst_case_gamma=True`: zero `SoC < 0.10` violations, zero deadlocks, exact mass conservation. |
| Parameter Budget & Full Finite Nonzero Grads | `Test 5a` | `Test 4` | `EVBSSActorCritic` has **exactly `524,161`** trainable parameters (`< 1,000,000`); mixed siting+routing batch produces finite `(B, N_total)` logits and `(B, 1)` values; flipping `stage_I` alters logits; 100% of parameters have finite, strictly nonzero gradients (`LeakyReLU(0.01)` defeats `tau=0` Dead-ReLU). |
| PID Monotonic Response & PPO Smoke | `Test 5b` | `Test 5b` | Consecutive violations `[0.22, 0.28, 0.35]` yield monotonic `0.0091 < 0.0176 < 0.0287` (`pid.step`); 3-epoch `collect_rollout -> update` smoke run on `toy` and `small` finishes with finite `policy_loss`, `value_loss`, `entropy`, `approx_kl`. |

---

## 6. Chapter 4 Experimental Protocol, Baselines, Ablations & Priority Datasets

### 6.1 Baselines & Ablations (Table 3-5)
- **Proposed Model:** `Compact HAE + MAD-HQ Maskable PPO + PID-Lagrangian` (3 training seeds `{42, 100, 2026}`, `N_test = 30` out-of-sample test instances with `seed >= 1000`, plus OOD worst-case `use_worst_case_gamma = True`, recording GPU VRAM in MB and inference latency in seconds).
- **3 Baselines:**
  1. `Siting-then-Routing` (decoupled two-stage baseline)
  2. `Greedy Nearest-Neighbor Heuristic`
  3. `Pure Lagrangian PPO` (no hard 6-rule action mask; tests hard-constraint failure per Hasturk et al., 2025)
- **5 Ablations:**
  1. `Ablation 1`: `enable_self_swap = False` (disables `5A` propulsion self-swap)
  2. `Ablation 2`: Uniform query (disables `stage_I` dual-phase switching $I^t$)
  3. `Ablation 3`: Deterministic demand without $U_\Gamma$ or chance safety stock ($\varepsilon = 0.03$)
  4. `Ablation 4`: Mask $\alpha = 1.00$ (disables conservative energy-survival buffer against $1.20$ environment bound)
  5. `Ablation 5`: `K_p = K_i = K_d = 0.0` (disables PID-Lagrangian workload balancing)
- **Statistical Protocol:** Paired Wilcoxon Signed-Rank Test ($\alpha_{\text{sig}} = 0.01$) and Friedman multi-model test ($\alpha_{\text{sig}} = 0.01$) across `H1`–`H4`, plus sensitivity sweeps on $\alpha \in \{1.0, 1.1, 1.2, 1.3\}$, $\varepsilon \in \{0.01, 0.03, 0.05\}$, and $\Gamma$.

### 6.2 Priority Open Datasets (From `Open Data & Code Repos`)
| Repo # | Reference | Role in Chapter 4 | Verified URL / Source |
| :---: | :--- | :--- | :--- |
| `#18` | Liu et al. (2020) | Sioux Falls transportation network benchmark (Mode 4 multiregion BSCS) | `https://github.com/bstabler/TransportationNetworks/tree/master/` |
| `#21` | Bektas, Gouveia, & Santos (2020) | Public Prodhon LRP benchmark instances (100 clients, 5–10 depots) | `http://prodhonc.free.fr/Instances/instances_us.htm` |
| `#4` | Feng et al. (2025) | Beijing 4th Ring Road electric taxi BSS guidance & TOU dataset | `https://github.com/codefish941/Vehicle-Guidance-Problem-of-Battery-Swapping-Stations` |
| `#1` | Orfanoudakis et al. (2026) | California 258-node / 25-CS road network OOD & GraphPPO SMDP benchmark | `https://github.com/StavrosOrf/eTruckRouting` |
