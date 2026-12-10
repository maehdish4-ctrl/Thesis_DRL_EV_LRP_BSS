"""
mdp_env.py
==========
Layer 3: Dual-Clock Event-Driven Finite-Horizon SMDP Environment (gamma = 1.0)
for the 2E-CL-BSCS-LIRP (Mode 4) EV Battery-Swapping Network.

Key invariants enforced at every step:
  - Micro-clock advances on van arrival/swap events (swap_service_time_min = 3.0).
  - Macro-clock advances every 12.0 minutes (120 steps/day), updating TOU features,
    realizing Bertsimas-Sim U_Gamma demand, and stepping 4-state CCS pool (F, W, C, D).
  - Strict closed-loop battery mass conservation across CCSs, BSSs, and vans (Eq. 3-13, Eq. 3-13b).
  - Strict van propulsion SoC >= 0.10 enforced via alpha = 1.20 energy-survival mask.
  - Multi-van active working-time std-dev sigma(t) fed into PIDLagrangianController (Eq. 3-30).
  - Dynamic micro-step horizon max(400, 8 * n_bss) preventing premature truncation on 'large'.

Pure Python + NumPy + SciPy ONLY (NO PyTorch).
"""

from typing import Any

import numpy as np

from .config import ThesisConfig
from .instance_gen import generate_instance
from .mask_engine import compute_action_mask, estimate_nominal_arc_energy_soc
from .uncertainty_physics import (
    PIDLagrangianController,
    analytical_ccs_safety_stock,
    apply_budgeted_uncertainty,
    sample_correlated_travel_and_energy,
    step_ccs_four_state_pool,
)


class EVBatterySwapSMDPEnv:
    """Dual-clock event-driven SMDP environment for Mode 4 EV battery-swapping LIRP."""

    def __init__(
        self,
        cfg: ThesisConfig,
        use_worst_case_gamma: bool = False,
        env_energy_bound_alpha: float | None = None,
        deterministic_demand: bool = False,
    ):
        self.cfg = cfg
        self.use_worst_case_gamma = use_worst_case_gamma
        self.env_energy_bound_alpha = env_energy_bound_alpha
        self.deterministic_demand = deterministic_demand
        self.pid = PIDLagrangianController(cfg)
        self.rng = np.random.default_rng(cfg.seed)
        self.inst: dict[str, Any] = {}
        self.state: dict[str, Any] = {}
        self.done: bool = False
        self.max_micro_steps: int = max(400, 8 * cfg.scale.n_bss)
        self.micro_step_count: int = 0
        self._init_ccs_totals: np.ndarray = np.empty((0, 4), dtype=np.int32)
        self._init_bss_totals: np.ndarray = np.empty((0, 4), dtype=np.int32)
        self._init_network_totals: np.ndarray = np.zeros(4, dtype=np.int32)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Reset environment, generate fresh Mode 4 instance, and return initial observation."""
        ep_seed = self.cfg.seed if seed is None else int(seed)
        self.rng = np.random.default_rng(ep_seed)
        self.inst = generate_instance(self.cfg, seed=ep_seed)
        self.pid.reset()
        self.done = False
        self.micro_step_count = 0

        n_ccs = self.inst["n_ccs"]
        n_bss = self.inst["n_bss"]
        n_vans = self.inst["n_vans"]

        pool_4state = self.inst["pool_4state"].copy()  # [N_ccs, 4, 4] int32
        bss_init_full = self.inst["bss_init_full"].copy()
        bss_init_empty = self.inst["bss_init_empty"].copy()

        self._init_ccs_totals = pool_4state.sum(axis=-1).copy()  # [N_ccs, 4] int32
        self._init_bss_totals = (bss_init_full + bss_init_empty).copy()  # [N_bss, 4] int32
        self._init_network_totals = (
            self._init_ccs_totals.sum(axis=0) + self._init_bss_totals.sum(axis=0)
        ).copy()

        self.state = {
            "stage_I": 1,  # Start in siting/hub-selection phase
            "van_stage_I": np.ones(n_vans, dtype=np.int32),
            "active_van": 0,
            "macro_step": 0,
            "pool_4state": pool_4state,
            "ccs_opened": np.zeros(n_ccs, dtype=bool),
            "bss_full": bss_init_full,
            "bss_empty": bss_init_empty,
            "bss_visited_subtour": np.zeros((n_vans, n_bss), dtype=bool),
            "demand_carryover": np.zeros((n_bss, 4), dtype=np.float64),
            "remaining_travel_gamma": float(self.cfg.uncertainty.gamma_budget_travel),
            "van_origin_ccs": self.inst["van_origin_ccs"].copy(),
            "van_node": self.inst["van_origin_ccs"].copy(),
            "van_soc": np.ones(n_vans, dtype=np.float32),
            "van_full": np.zeros((n_vans, 4), dtype=np.int32),
            "van_empty": np.zeros((n_vans, 4), dtype=np.int32),
            "van_clock_min": np.zeros(n_vans, dtype=np.float32),
            "van_active_time_min": np.zeros(n_vans, dtype=np.float32),
            "van_steps_since_ccs": np.zeros(n_vans, dtype=np.int32),
            "van_finished": np.zeros(n_vans, dtype=bool),
            "total_stockouts": 0,
            "total_self_swaps": 0,
            "cum_cost": 0.0,
        }
        return self._build_obs()

    def _build_obs(self) -> dict[str, Any]:
        """Construct observation dictionary including exact 6-rule feasibility masks."""
        valid_mask, self_swap_mask = compute_action_mask(self.state, self.inst, self.cfg)
        macro_idx = min(int(self.state["macro_step"]), self.cfg.horizon_macro_steps - 1)
        return {
            "stage_I": int(self.state["stage_I"]),
            "active_van": int(self.state["active_van"]),
            "macro_step": macro_idx,
            "tou_feat": self.inst["tou_feat"][macro_idx].copy(),
            "pool_4state": self.state["pool_4state"].copy(),
            "bss_full": self.state["bss_full"].copy(),
            "bss_empty": self.state["bss_empty"].copy(),
            "van_origin_ccs": self.state["van_origin_ccs"].copy(),
            "van_node": self.state["van_node"].copy(),
            "van_soc": self.state["van_soc"].copy(),
            "van_full": self.state["van_full"].copy(),
            "van_empty": self.state["van_empty"].copy(),
            "valid_mask": valid_mask,
            "requires_self_swap": self_swap_mask,
        }

    def _verify_mass_conservation(self) -> None:
        """
        Verify strict closed-loop battery mass conservation:
          - Local (Eq. 3-13): pool_4state[i, c].sum() + sum_{k: o(k)=i}(van_full + van_empty) == init_ccs[i, c]
          - BSS 1-for-1 (Eq. 3-13b): bss_full[j, c] + bss_empty[j, c] == init_bss[j, c]
          - Global network (Eq. 3-13b): total packs across CCS + BSS + vans per class == init_net[c]
        """
        ccs_totals = self.state["pool_4state"].sum(axis=-1).copy()  # [N_ccs, 4]
        for k in range(self.inst["n_vans"]):
            orig = int(self.state["van_origin_ccs"][k])
            ccs_totals[orig] += self.state["van_full"][k] + self.state["van_empty"][k]
        if not np.array_equal(ccs_totals, self._init_ccs_totals):
            raise AssertionError(
                f"Local closed-loop mass conservation (Eq. 3-13) violated!\n"
                f"Current:\n{ccs_totals}\nExpected:\n{self._init_ccs_totals}"
            )

        bss_totals = self.state["bss_full"] + self.state["bss_empty"]
        if not np.array_equal(bss_totals, self._init_bss_totals):
            raise AssertionError("BSS rack mass conservation violated!")

        net_totals = (
            self.state["pool_4state"].sum(axis=(0, 2))
            + bss_totals.sum(axis=0)
            + (self.state["van_full"] + self.state["van_empty"]).sum(axis=0)
        )
        if not np.array_equal(net_totals, self._init_network_totals):
            raise AssertionError(
                f"Global closed-loop network mass conservation (Eq. 3-13b) violated!\n"
                f"Current: {net_totals} vs Expected: {self._init_network_totals}"
            )

    def _advance_macro_clock(self, target_time_min: float) -> tuple[float, int]:
        """
        Advance 12-minute macro-clock up to `target_time_min`:
          - Realize U_Gamma swapping demand at BSSs (depleting bss_full -> bss_empty)
          - Step 4-state CCS pool (F, W, C, D) under TOU buy/sell pricing
          - Return (macro_net_cost, stockouts_incurred)
        """
        macro_cost = 0.0
        stockouts = 0
        dt_min = self.cfg.control.macro_step_minutes
        H = self.cfg.horizon_macro_steps
        n_ccs = self.inst["n_ccs"]

        while self.state["macro_step"] < H and (self.state["macro_step"] + 1) * dt_min <= target_time_min:
            t_idx = int(self.state["macro_step"])
            buy_p = float(self.inst["tou_buy_price"][t_idx])
            sell_p = float(self.inst["tou_sell_price"][t_idx])

            # 1. Realize multi-class BSS swapping demand (worst-case U_Gamma, deterministic, or Poisson)
            nom_d = self.inst["demand_mean"][:, :, t_idx]
            if self.use_worst_case_gamma:
                delta_d = self.cfg.uncertainty.demand_dev_ratio * nom_d
                eff_d = apply_budgeted_uncertainty(
                    nom_d, delta_d, self.cfg.uncertainty.gamma_budget_demand
                )
                acc = self.state["demand_carryover"] + eff_d
                realized = np.floor(acc).astype(np.int32)
                self.state["demand_carryover"] = acc - realized
            elif self.deterministic_demand:
                acc = self.state["demand_carryover"] + np.maximum(nom_d, 0.0)
                realized = np.floor(acc).astype(np.int32)
                self.state["demand_carryover"] = acc - realized
            else:
                realized = self.rng.poisson(np.maximum(nom_d, 0.0)).astype(np.int32)

            served = np.minimum(realized, self.state["bss_full"])
            missed = realized - served
            self.state["bss_full"] -= served
            self.state["bss_empty"] += served
            missed_cnt = int(missed.sum())
            stockouts += missed_cnt
            macro_cost += 15.0 * missed_cnt  # Stockout penalty ($)

            # 2. TOU-aware CCS charging (W -> C) & B2G discharging (F -> D) respecting safety stock
            pool = self.state["pool_4state"]
            if self.cfg.uncertainty.use_chance_safety_stock:
                mu_cls = self.inst["demand_mean"][:, :, t_idx].sum(axis=0) / max(n_ccs, 1)
                sig_cls = np.sqrt((self.inst["demand_std"][:, :, t_idx] ** 2).sum(axis=0)) / max(
                    n_ccs, 1
                )
                safety_stock = np.ceil(
                    analytical_ccs_safety_stock(
                        mu_cls,
                        sig_cls,
                        self.cfg.uncertainty.epsilon_stockout,
                        self.cfg.battery.beta_backup_margin,
                    )
                ).astype(np.int32)
            else:
                safety_stock = np.zeros(4, dtype=np.int32)

            if buy_p <= 0.14 + 1e-6:
                req_w_to_c = np.minimum(pool[:, :, 1], 4)
            else:
                req_w_to_c = np.minimum(pool[:, :, 1], 1)

            if sell_p >= 0.18:
                surplus_f = np.maximum(pool[:, :, 0] - safety_stock[None, :], 0)
                req_f_to_d = np.minimum(surplus_f, 2)
            else:
                req_f_to_d = np.zeros((n_ccs, 4), dtype=np.int32)

            self.state["pool_4state"] = step_ccs_four_state_pool(pool, req_w_to_c, req_f_to_d)

            dt_hr = dt_min / 60.0
            c_packs = int(self.state["pool_4state"][:, :, 2].sum())
            d_packs = int(self.state["pool_4state"][:, :, 3].sum())
            grid_cost = c_packs * self.cfg.battery.charge_rate_kw * dt_hr * buy_p
            b2g_rev = (
                d_packs
                * self.cfg.battery.discharge_rate_kw
                * dt_hr
                * sell_p
                * self.cfg.battery.discharge_efficiency
            )
            macro_cost += grid_cost - b2g_rev

            self.state["macro_step"] += 1

        self.state["total_stockouts"] += stockouts
        return macro_cost, stockouts

    def advance_remaining_horizon(self, horizon_min: float) -> tuple[float, int]:
        """Advance remaining macro-clock steps to horizon_min (e.g. after an aborted episode)."""
        return self._advance_macro_clock(horizon_min)

    def _dock_van_at_origin(self, k: int) -> None:
        """Unload van k's empty & unused full packs back into its origin CCS (exact conservation)."""
        orig = int(self.state["van_origin_ccs"][k])
        self.state["pool_4state"][orig, :, 0] += self.state["van_full"][k]
        self.state["pool_4state"][orig, :, 1] += self.state["van_empty"][k]
        self.state["van_full"][k] = 0
        self.state["van_empty"][k] = 0
        self.state["van_node"][k] = orig
        self.state["van_soc"][k] = 1.0
        self.state["van_steps_since_ccs"][k] = 0

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """
        Execute one SMDP decision step (siting phase I=1 or routing phase I=0).
        Returns: (obs, reward, done, info).
        """
        if self.done:
            raise RuntimeError("Episode already finished; call reset().")

        obs_pre = self._build_obs()
        valid_mask = obs_pre["valid_mask"]
        self_swap_mask = obs_pre["requires_self_swap"]
        if not valid_mask[action]:
            raise ValueError(f"Invalid action {action} selected under active 6-rule mask!")

        self.micro_step_count += 1
        n_ccs = self.inst["n_ccs"]
        k = int(self.state["active_van"])
        step_cost = 0.0
        horizon_min = self.cfg.control.horizon_hours * 60.0

        # ------------------------------------------------------------------
        # Phase 1: Siting / Hub Selection (stage_I == 1)
        # ------------------------------------------------------------------
        if self.state["stage_I"] == 1:
            ccs_id = int(action)
            if not self.state["ccs_opened"][ccs_id]:
                self.state["ccs_opened"][ccs_id] = True
                step_cost += float(self.inst["ccs_amortized_capex"][ccs_id])

            self.state["van_origin_ccs"][k] = ccs_id
            self.state["van_node"][k] = ccs_id
            self.state["van_soc"][k] = 1.0
            self.state["van_steps_since_ccs"][k] = 0
            self.state["bss_visited_subtour"][k, :] = False

            bss_def = np.maximum(
                self.inst["bss_slot_capacity"] - self.state["bss_full"], 0
            ).sum(axis=0)
            avail_f = self.state["pool_4state"][ccs_id, :, 0]
            cap_left = self.cfg.scale.van_pack_capacity

            order = np.argsort(-bss_def)
            for c in order:
                if cap_left <= 0:
                    break
                want = max(1, int(bss_def[c])) if bss_def[c] > 0 else 0
                take = min(int(avail_f[c]), want, cap_left)
                if take > 0:
                    self.state["pool_4state"][ccs_id, c, 0] -= take
                    self.state["van_full"][k, c] += take
                    cap_left -= take
            if self.state["van_full"][k].sum() == 0 and avail_f.sum() > 0:
                c_best = int(np.argmax(avail_f))
                take = min(int(avail_f[c_best]), self.cfg.scale.van_pack_capacity)
                self.state["pool_4state"][ccs_id, c_best, 0] -= take
                self.state["van_full"][k, c_best] += take

            self.state["van_stage_I"][k] = 0
            self.state["stage_I"] = 0

        # ------------------------------------------------------------------
        # Phase 2: Routing & Binary Van Self-Swap (stage_I == 0)
        # ------------------------------------------------------------------
        else:
            cur_node = int(self.state["van_node"][k])
            origin_ccs = int(self.state["van_origin_ccs"][k])
            pack_masses = np.asarray(self.cfg.battery.pack_mass_kg, dtype=np.float64)
            payload_kg = float(
                np.dot(self.state["van_full"][k] + self.state["van_empty"][k], pack_masses)
            )

            dist_ij = np.array([self.inst["dist_matrix"][cur_node, action]], dtype=np.float32)
            grade_ij = np.array([self.inst["grade_matrix"][cur_node, action]], dtype=np.float32)
            eff_travel_gamma = 0.0
            if self.use_worst_case_gamma and float(dist_ij[0]) > 1e-6:
                eff_travel_gamma = min(1.0, float(self.state["remaining_travel_gamma"]))
                self.state["remaining_travel_gamma"] = max(
                    0.0, float(self.state["remaining_travel_gamma"]) - eff_travel_gamma
                )
            t_arr, e_arr = sample_correlated_travel_and_energy(
                dist_ij,
                grade_ij,
                np.array([payload_kg], dtype=np.float32),
                macro_step=int(self.state["macro_step"]),
                cfg=self.cfg,
                rng=self.rng,
                apply_worst_case_gamma=self.use_worst_case_gamma,
                travel_gamma_override=eff_travel_gamma if self.use_worst_case_gamma else None,
            )
            t_min = float(t_arr[0])
            e_nom = float(
                estimate_nominal_arc_energy_soc(
                    cur_node, np.array([action], dtype=np.int32), payload_kg, self.inst, self.cfg
                )[0]
            )
            # Under budgeted uncertainty set U_Gamma, realized arc energy is bounded by alpha * E_nom
            bound_alpha = (
                self.cfg.control.alpha_energy_safety
                if self.env_energy_bound_alpha is None
                else float(self.env_energy_bound_alpha)
            )
            e_soc = min(float(e_arr[0]), bound_alpha * e_nom)

            self.state["van_soc"][k] = float(self.state["van_soc"][k]) - e_soc
            if self.state["van_soc"][k] < self.cfg.control.van_soc_min - 1e-5:
                raise AssertionError(
                    f"Energy survival violated! Van {k} SoC={self.state['van_soc'][k]:.4f} "
                    f"< {self.cfg.control.van_soc_min}"
                )

            step_cost += 1.13 * float(dist_ij[0])

            if action >= n_ccs:
                j = int(action - n_ccs)
                # Advance travel clock & intervening macro demand BEFORE crediting delivery
                self.state["van_clock_min"][k] += t_min
                travel_macro_cost, _ = self._advance_macro_clock(float(self.state["van_clock_min"][k]))
                step_cost += travel_macro_cost

                bss_def = np.maximum(
                    self.inst["bss_slot_capacity"][j] - self.state["bss_full"][j], 0
                )
                deliver = np.minimum(bss_def, self.state["van_full"][k])
                pickup = np.minimum(deliver, self.state["bss_empty"][j])
                actual_swap = np.minimum(deliver, pickup)

                self.state["van_full"][k] -= actual_swap
                self.state["bss_full"][j] += actual_swap
                self.state["bss_empty"][j] -= actual_swap
                self.state["van_empty"][k] += actual_swap

                # Spec 5A: Binary Van Self-Swap if required by energy-survival lookahead
                if bool(self_swap_mask[action]):
                    cls_avail = np.where(self.state["bss_full"][j] > 0)[0]
                    if cls_avail.size == 0:
                        raise AssertionError(f"Self-swap triggered at empty BSS {j}!")
                    c_swap = int(cls_avail[0])
                    self.state["bss_full"][j, c_swap] -= 1
                    self.state["bss_empty"][j, c_swap] += 1
                    self.state["van_soc"][k] = 1.0
                    self.state["total_self_swaps"] += 1

                self.state["bss_visited_subtour"][k, j] = True
                self.state["van_node"][k] = action
                self.state["van_steps_since_ccs"][k] += 1
                svc_t = self.cfg.physics.swap_service_time_min
                self.state["van_clock_min"][k] += svc_t
                self.state["van_active_time_min"][k] += t_min + svc_t
                svc_macro_cost, _ = self._advance_macro_clock(float(self.state["van_clock_min"][k]))
                step_cost += svc_macro_cost
            else:
                if action != origin_ccs:
                    raise AssertionError(
                        f"Origin CCS lock violated: action={action}, origin={origin_ccs}"
                    )
                self._dock_van_at_origin(k)
                self.state["van_clock_min"][k] += max(t_min, self.cfg.control.macro_step_minutes)
                self.state["van_active_time_min"][k] += t_min
                dock_macro_cost, _ = self._advance_macro_clock(float(self.state["van_clock_min"][k]))
                step_cost += dock_macro_cost
                self.state["van_stage_I"][k] = 1
                if self.state["van_clock_min"][k] >= horizon_min - self.cfg.control.macro_step_minutes:
                    self.state["van_finished"][k] = True

            # Event-driven scheduling: always select the earliest-clock unfinished van so active
            # van and shared macro-clock inventory advance on the same monotonic timeline.
            unfinished = np.where(~self.state["van_finished"])[0]
            if unfinished.size > 0:
                next_k = int(unfinished[np.argmin(self.state["van_clock_min"][unfinished])])
                self.state["active_van"] = next_k
                self.state["stage_I"] = int(self.state["van_stage_I"][next_k])

        # Spec 9A: Multi-van workload std-dev sigma(t) & PID-Lagrangian penalty (Eq. 3-15b)
        norm_work = self.state["van_active_time_min"] / max(horizon_min, 1.0)
        sigma_t = float(np.std(norm_work))
        lambda_pid = self.pid.step(sigma_t)
        pid_penalty = lambda_pid * max(0.0, sigma_t - self.cfg.control.workload_sigma_limit) * 100.0
        step_cost += pid_penalty

        if (
            np.all(self.state["van_finished"])
            or self.state["macro_step"] >= self.cfg.horizon_macro_steps
            or self.micro_step_count >= self.max_micro_steps
        ):
            for vk in range(self.inst["n_vans"]):
                orig_vk = int(self.state["van_origin_ccs"][vk])
                cur_vk = int(self.state["van_node"][vk])
                has_packs = (
                    self.state["van_full"][vk].sum() > 0 or self.state["van_empty"][vk].sum() > 0
                )
                if cur_vk != orig_vk:
                    ret_km = float(self.inst["dist_matrix"][cur_vk, orig_vk])
                    ret_min = (ret_km / max(self.cfg.physics.base_speed_kmh, 5.0)) * 60.0
                    step_cost += 1.13 * ret_km
                    self.state["van_clock_min"][vk] += ret_min
                    self.state["van_active_time_min"][vk] += ret_min
                if has_packs or cur_vk != orig_vk:
                    self._dock_van_at_origin(vk)
            final_macro_cost, _ = self._advance_macro_clock(horizon_min)
            step_cost += final_macro_cost
            self.done = True

        self._verify_mass_conservation()

        self.state["cum_cost"] += step_cost
        reward = -float(step_cost)  # Undiscounted finite-horizon SMDP (gamma = 1.0; Eq. 3-15)
        info = {
            "step_cost": step_cost,
            "cum_cost": self.state["cum_cost"],
            "sigma_t": sigma_t,
            "lambda_pid": lambda_pid,
            "total_stockouts": self.state["total_stockouts"],
            "total_self_swaps": self.state["total_self_swaps"],
            "macro_step": int(self.state["macro_step"]),
        }
        return self._build_obs(), reward, self.done, info
