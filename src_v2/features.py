"""Shared zero-edit v2 feature extraction, static episode caching, and safe masking.

Strictly isolated in `src_v2/`: accesses ZERO private `env.state` attributes and makes
ZERO edits to locked `src/` modules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.config import ThesisConfig
from src.uncertainty_physics import (
    analytical_ccs_safety_stock,
    compute_arc_energy_kwh,
    compute_rush_factor,
)

__all__ = [
    "StatefulV2FeatureExtractor",
    "StaticEpisodeCache",
    "build_static_episode_cache",
    "fast_masked_argmax",
    "safe_masked_categorical",
]

# Precomputed scale constants for Maity & Sarkar (2025) Eq. 9 energy/time adjacency
_ADJ_TAU0_MIN: float = 15.0
_ADJ_E0_SOC: float = 0.05


@dataclass
class StaticEpisodeCache:
    """Episode-level static topology, edge, and demand-horizon cache built ONCE per `id(inst)`."""

    inst_id: int
    n_ccs: int
    n_bss: int
    n_total: int
    x_ccs_static: np.ndarray        # [N_ccs, 6] float32
    x_bss_static: np.ndarray        # [N_bss, 8] float32
    e_full: np.ndarray              # [N_total, N_total, 4] float32
    e_mean_out: np.ndarray          # [N_total, 4] float32
    knn_bool_mask: np.ndarray       # [N_total, N_total] bool (True=blocked, False=allowed)
    adj_et: np.ndarray              # [N_total, N_total] float32 (row-normalized energy/time adj)
    # Fast NumPy helpers precomputed once for <0.05 ms/step dynamic feature construction
    demand_1h: np.ndarray           # [N_bss, 4, H] float32
    safety_req_sum: np.ndarray      # [H] float32
    mean_ccs_bss_dist: np.ndarray   # [N_ccs] float32
    dist_mat_f32: np.ndarray        # [N_total, N_total] float32
    e_base_soc: np.ndarray          # [N_total, N_total] float32 (payload=0)
    e_slope_soc: np.ndarray         # [N_total, N_total] float32 (per kg payload)
    bss_cap_i32: np.ndarray         # [N_bss, 4] int32
    bss_cap_f32: np.ndarray         # [N_bss, 4] float32
    inv_bss_cap_f32: np.ndarray     # [N_bss, 4] float32
    ccs_pool_tot_f32: np.ndarray    # [N_ccs, 4] float32
    inv_ccs_pool_tot_f32: np.ndarray  # [N_ccs, 4, 1] float32
    inv_tot_ccs_cap_f32: np.ndarray   # [N_ccs] float32
    capex_norm_f32: np.ndarray      # [N_ccs] float32
    coords_norm_f32: np.ndarray     # [N_total, 2] float32
    tou_is_b2g_f32: np.ndarray      # [H] float32
    rush_f32: np.ndarray            # [H] float32
    f_rush_norm_f32: np.ndarray     # [H] float32
    inv_nom_speed_60_f32: np.ndarray  # [H] float32 (60.0 / nom_speed)
    tau_trig_f32: np.ndarray        # [H, 3] float32 (tau_frac, sin, cos)
    pack_masses_f32: np.ndarray     # [4] float32
    _torch_cache: dict[str, dict[str, torch.Tensor]] = field(default_factory=dict, repr=False)

    def as_numpy_dict(self) -> dict[str, np.ndarray]:
        """Return unbatched static NumPy arrays for CPU replay / inspection."""
        return {
            "x_ccs_static": self.x_ccs_static,
            "x_bss_static": self.x_bss_static,
            "e_full": self.e_full,
            "e_mean_out": self.e_mean_out,
            "knn_bool_mask": self.knn_bool_mask,
            "adj_et": self.adj_et,
        }

    def to(self, device: torch.device | str) -> dict[str, torch.Tensor]:
        """Return cached B=1 torch tensors on `device` with zero repeated H2D copies."""
        dev = torch.device(device)
        key = str(dev)
        cached = self._torch_cache.get(key)
        if cached is not None:
            return cached
        tensors = {
            "x_ccs_static": torch.as_tensor(
                self.x_ccs_static, dtype=torch.float32, device=dev
            ).unsqueeze(0),
            "x_bss_static": torch.as_tensor(
                self.x_bss_static, dtype=torch.float32, device=dev
            ).unsqueeze(0),
            "e_full": torch.as_tensor(
                self.e_full, dtype=torch.float32, device=dev
            ).unsqueeze(0),
            "e_mean_out": torch.as_tensor(
                self.e_mean_out, dtype=torch.float32, device=dev
            ).unsqueeze(0),
            "knn_bool_mask": torch.as_tensor(
                self.knn_bool_mask, dtype=torch.bool, device=dev
            ).unsqueeze(0),
            "adj_et": torch.as_tensor(
                self.adj_et, dtype=torch.float32, device=dev
            ).unsqueeze(0),
        }
        self._torch_cache[key] = tensors
        return tensors


def build_static_episode_cache(
    inst: dict[str, Any],
    cfg: ThesisConfig,
) -> StaticEpisodeCache:
    """Build `StaticEpisodeCache` once at `t=0` for an instance dictionary."""
    n_ccs = int(inst["n_ccs"])
    n_bss = int(inst["n_bss"])
    n_total = n_ccs + n_bss
    box = max(float(cfg.scale.city_box_km), 1e-6)
    base_speed = max(float(cfg.physics.base_speed_kmh), 5.0)

    dist_mat = np.asarray(inst["dist_matrix"], dtype=np.float32)
    grade_mat = np.asarray(inst["grade_matrix"], dtype=np.float32)
    coords_ccs = np.asarray(inst["coords_ccs"], dtype=np.float32)
    coords_bss = np.asarray(inst["coords_bss"], dtype=np.float32)

    # 1. x_ccs_static: [N_ccs, 6] float32
    capex = np.asarray(inst["ccs_amortized_capex"], dtype=np.float32)
    capex_max = max(float(capex.max()), 1.0)
    ccs_pool_total = np.asarray(inst["ccs_pool_total"], dtype=np.float32).sum(axis=-1)
    cap_per_capex = ccs_pool_total / np.maximum(capex, 1.0)
    mean_ccs_bss_dist = dist_mat[:n_ccs, n_ccs:].mean(axis=-1).astype(np.float32)
    inv_mean_dist = 1.0 / (1.0 + mean_ccs_bss_dist / box)
    x_ccs_static = np.concatenate(
        [
            coords_ccs / box,
            (capex / 500.0)[:, None],
            (capex / capex_max)[:, None],
            cap_per_capex[:, None],
            inv_mean_dist[:, None],
        ],
        axis=-1,
    ).astype(np.float32)

    # 2. x_bss_static: [N_bss, 8] float32
    bss_cap = np.asarray(inst["bss_slot_capacity"], dtype=np.float32) / 24.0
    tier_idx = np.asarray(inst["bss_capacity_tiers"], dtype=np.float32)[:, None]
    zone_deg = np.asarray(inst["zone_coverage_mask"], dtype=np.float32).mean(
        axis=-1, keepdims=True
    )
    x_bss_static = np.concatenate(
        [coords_bss / box, bss_cap, tier_idx, zone_deg],
        axis=-1,
    ).astype(np.float32)

    # 3. e_full: [N_total, N_total, 4] float32 -> (d/box, t_nom_base/60, e_nom_ij, grade/0.05)
    t_nom_base_min = (dist_mat / base_speed) * 60.0
    speeds_mat = np.full_like(dist_mat, base_speed, dtype=np.float32)
    zeros_payload = np.zeros_like(dist_mat, dtype=np.float32)
    inv_van_kwh = 1.0 / float(cfg.physics.van_battery_kwh)
    e_nom_mat = (
        compute_arc_energy_kwh(dist_mat, grade_mat, speeds_mat, zeros_payload, cfg) * inv_van_kwh
    ).astype(np.float32)
    np.fill_diagonal(e_nom_mat, 0.0)
    # Precompute exact payload sensitivity (affine in payload_kg at constant base_speed)
    ref_payload_kg = 1000.0
    e_ref_mat = (
        compute_arc_energy_kwh(
            dist_mat, grade_mat, speeds_mat, np.full_like(dist_mat, ref_payload_kg), cfg
        )
        * inv_van_kwh
    ).astype(np.float32)
    np.fill_diagonal(e_ref_mat, 0.0)
    e_slope_soc = np.ascontiguousarray((e_ref_mat - e_nom_mat) / ref_payload_kg, dtype=np.float32)
    e_base_soc = np.ascontiguousarray(e_nom_mat, dtype=np.float32)
    grade_norm = np.clip(grade_mat, -0.05, 0.05) / 0.05
    e_full = np.stack(
        [dist_mat / box, t_nom_base_min / 60.0, e_nom_mat, grade_norm],
        axis=-1,
    ).astype(np.float32)

    # 4. knn_bool_mask: [N_total, N_total] bool (True = blocked, False = allowed; self-loop False)
    knn_idx = np.asarray(inst["knn_mask"], dtype=np.int64)
    knn_bool_mask = np.ones((n_total, n_total), dtype=bool)
    row_idx = np.arange(n_total, dtype=np.int64)[:, None]
    if knn_idx.shape[1] > 0:
        knn_clamped = np.clip(knn_idx, 0, n_total - 1)
        knn_bool_mask[row_idx, knn_clamped] = False
        e_mean_out = e_full[row_idx, knn_clamped].mean(axis=1).astype(np.float32)
    else:
        e_mean_out = np.zeros((n_total, 4), dtype=np.float32)
    np.fill_diagonal(knn_bool_mask, False)

    # 5. adj_et: [N_total, N_total] float32 (Maity & Sarkar, 2025 Eq. 9)
    allowed = ~knn_bool_mask
    raw_w = np.exp(-t_nom_base_min / _ADJ_TAU0_MIN) * np.exp(-e_nom_mat / _ADJ_E0_SOC)
    raw_w = np.where(allowed, raw_w, 0.0).astype(np.float32)
    row_sum = np.maximum(raw_w.sum(axis=-1, keepdims=True), 1e-8)
    adj_et = (raw_w / row_sum).astype(np.float32)

    # 6. Precompute 1h (5 macro-step) forward expected demand & Rule 5 safety stock sum per tau
    demand_mean = np.asarray(inst["demand_mean"], dtype=np.float32)  # [N_bss, 4, H]
    demand_std = np.asarray(inst["demand_std"], dtype=np.float32)    # [N_bss, 4, H]
    h_steps = demand_mean.shape[2]
    steps_1h = max(1, round(60.0 / float(cfg.control.macro_step_minutes)))
    csum = np.concatenate(
        [np.zeros((n_bss, 4, 1), dtype=np.float32), np.cumsum(demand_mean, axis=2)],
        axis=2,
    )
    end_idx = np.minimum(np.arange(h_steps) + steps_1h, h_steps)
    start_idx = np.arange(h_steps)
    demand_1h = (csum[:, :, end_idx] - csum[:, :, start_idx]).astype(np.float32)

    safety_req_sum = np.zeros(h_steps, dtype=np.float32)
    if cfg.uncertainty.use_chance_safety_stock:
        mu_all = demand_mean.sum(axis=0) / max(n_ccs, 1)  # [4, H]
        sig_all = np.sqrt((demand_std**2).sum(axis=0)) / max(n_ccs, 1)  # [4, H]
        req_all = analytical_ccs_safety_stock(
            mu_all,
            sig_all,
            cfg.uncertainty.epsilon_stockout,
            cfg.battery.beta_backup_margin,
        )
        safety_req_sum = req_all.sum(axis=0).astype(np.float32)

    # Precompute static per-step lookup arrays to keep extract_numpy < 0.06 ms/step
    bss_cap_i32 = np.ascontiguousarray(inst["bss_slot_capacity"], dtype=np.int32)
    bss_cap_f32 = np.maximum(bss_cap_i32.astype(np.float32), 1.0)
    inv_bss_cap_f32 = np.ascontiguousarray(1.0 / bss_cap_f32, dtype=np.float32)
    ccs_pool_tot_f32 = np.maximum(
        np.asarray(inst["ccs_pool_total"], dtype=np.float32), 1.0
    )
    inv_ccs_pool_tot_f32 = np.ascontiguousarray(
        (1.0 / ccs_pool_tot_f32)[:, :, None], dtype=np.float32
    )
    inv_tot_ccs_cap_f32 = np.ascontiguousarray(
        1.0 / np.maximum(ccs_pool_tot_f32.sum(axis=-1), 1.0), dtype=np.float32
    )
    capex_norm_f32 = np.ascontiguousarray(capex / 500.0, dtype=np.float32)
    coords_norm_f32 = np.ascontiguousarray(
        np.asarray(inst["coords_all"], dtype=np.float32) / box, dtype=np.float32
    )
    tou_sell = np.asarray(inst["tou_sell_price"], dtype=np.float32)
    tou_is_b2g_f32 = np.ascontiguousarray((tou_sell >= 0.18).astype(np.float32))
    rush_f32 = np.array([compute_rush_factor(t, cfg) for t in range(h_steps)], dtype=np.float32)
    f_rush_norm_f32 = np.ascontiguousarray((rush_f32 - 1.0) / 0.80, dtype=np.float32)
    nom_speeds = np.maximum(base_speed / rush_f32, 5.0)
    inv_nom_speed_60_f32 = np.ascontiguousarray(60.0 / nom_speeds, dtype=np.float32)
    tau_fracs = np.arange(h_steps, dtype=np.float32) / float(h_steps)
    angles = 2.0 * math.pi * tau_fracs
    tau_trig_f32 = np.ascontiguousarray(
        np.stack([tau_fracs, np.sin(angles), np.cos(angles)], axis=-1), dtype=np.float32
    )
    pack_masses_f32 = np.ascontiguousarray(cfg.battery.pack_mass_kg, dtype=np.float32)

    return StaticEpisodeCache(
        inst_id=id(inst),
        n_ccs=n_ccs,
        n_bss=n_bss,
        n_total=n_total,
        x_ccs_static=x_ccs_static,
        x_bss_static=x_bss_static,
        e_full=e_full,
        e_mean_out=e_mean_out,
        knn_bool_mask=knn_bool_mask,
        adj_et=adj_et,
        demand_1h=np.ascontiguousarray(demand_1h.transpose(2, 0, 1)),  # [H, N_bss, 4] contiguous per tau!
        safety_req_sum=safety_req_sum,
        mean_ccs_bss_dist=mean_ccs_bss_dist,
        dist_mat_f32=np.ascontiguousarray(dist_mat, dtype=np.float32),
        e_base_soc=e_base_soc,
        e_slope_soc=e_slope_soc,
        bss_cap_i32=bss_cap_i32,
        bss_cap_f32=bss_cap_f32,
        inv_bss_cap_f32=inv_bss_cap_f32,
        ccs_pool_tot_f32=ccs_pool_tot_f32,
        inv_ccs_pool_tot_f32=inv_ccs_pool_tot_f32,
        inv_tot_ccs_cap_f32=inv_tot_ccs_cap_f32,
        capex_norm_f32=capex_norm_f32,
        coords_norm_f32=coords_norm_f32,
        tou_is_b2g_f32=tou_is_b2g_f32,
        rush_f32=rush_f32,
        f_rush_norm_f32=f_rush_norm_f32,
        inv_nom_speed_60_f32=inv_nom_speed_60_f32,
        tau_trig_f32=tau_trig_f32,
        pack_masses_f32=pack_masses_f32,
    )


def _simulate_ccs_greedy_reload_fast(
    avail_f: np.ndarray,
    bss_def_cls: tuple[int, int, int, int],
    order: tuple[int, int, int, int],
    van_cap: int,
    cls_w: tuple[float, float, float, float],
    inv_q_van: float,
) -> tuple[float, float]:
    """Ultra-fast scalar exact CCS greedy reload returning `(reload_packs, reload_match_val)`."""
    cap_left = van_cap
    r_packs = 0
    r_val = 0.0
    for c in order:
        if cap_left <= 0:
            break
        d_c = bss_def_cls[c]
        if d_c > 0:
            a_c = int(avail_f[c])
            take = min(a_c, d_c, cap_left)
            if take > 0:
                r_packs += take
                r_val += take * cls_w[c]
                cap_left -= take
    if r_packs == 0:
        a0 = int(avail_f[0])
        a1 = int(avail_f[1])
        a2 = int(avail_f[2])
        a3 = int(avail_f[3])
        c_best = 0
        best_a = a0
        if a1 > best_a:
            best_a = a1
            c_best = 1
        if a2 > best_a:
            best_a = a2
            c_best = 2
        if a3 > best_a:
            best_a = a3
            c_best = 3
        if best_a > 0:
            take = min(best_a, van_cap)
            r_packs = take
            r_val = take * cls_w[c_best]
    return float(r_packs), r_val * inv_q_van


class StatefulV2FeatureExtractor:
    """Stateful zero-edit v2 feature extractor with exact episode tracking & static caching.

    Works drop-in with unmodified `src/baselines.py:evaluate_episode` by auto-resetting
    whenever a new `inst` object is observed, and supports both explicit `observe_action`
    calls and implicit step inference across consecutive `extract` calls.
    """

    def __init__(self, cfg: ThesisConfig) -> None:
        self.cfg = cfg
        self._last_inst_id: int | None = None
        self._last_inst_ref: dict[str, Any] | None = None
        self.static_cache: StaticEpisodeCache | None = None

        # Exact discrete trackers (100% match with env.state without touching env.state)
        self.ccs_opened: np.ndarray = np.empty(0, dtype=bool)
        self.bss_visited_subtour: np.ndarray = np.empty((0, 0), dtype=bool)
        self.van_steps_since_ccs: np.ndarray = np.empty(0, dtype=np.int32)
        self.van_stage_I: np.ndarray = np.empty(0, dtype=np.int32)

        # Continuous clock trackers anchored to macro_step * 12.0
        self.van_clock_est: np.ndarray = np.empty(0, dtype=np.float32)
        self.van_active_time_est: np.ndarray = np.empty(0, dtype=np.float32)

        # Internal step-tracking bookkeeping
        self._prev_obs: dict[str, Any] | None = None
        self._action_observed_for_prev: bool = False
        self._last_moved_van: int | None = None
        self._last_moved_macro_step: int = 0
        self._last_moved_was_bss: bool = False

    def reset(self, inst: dict[str, Any]) -> StaticEpisodeCache:
        """Explicitly reset all episode trackers and build/reuse static cache for `inst`."""
        n_ccs = int(inst["n_ccs"])
        n_bss = int(inst["n_bss"])
        n_vans = int(inst["n_vans"])

        if self.static_cache is None or inst is not self._last_inst_ref:
            self.static_cache = build_static_episode_cache(inst, self.cfg)
        self._last_inst_id = id(inst)
        self._last_inst_ref = inst

        self.ccs_opened = np.zeros(n_ccs, dtype=bool)
        self.bss_visited_subtour = np.zeros((n_vans, n_bss), dtype=bool)
        self.van_steps_since_ccs = np.zeros(n_vans, dtype=np.int32)
        self.van_stage_I = np.ones(n_vans, dtype=np.int32)
        self.van_clock_est = np.zeros(n_vans, dtype=np.float32)
        self.van_active_time_est = np.zeros(n_vans, dtype=np.float32)

        self._prev_obs = None
        self._action_observed_for_prev = False
        self._last_moved_van = None
        self._last_moved_macro_step = 0
        self._last_moved_was_bss = False
        return self.static_cache

    def _ensure_initialized(self, inst: dict[str, Any]) -> StaticEpisodeCache:
        if (
            self.static_cache is None
            or id(inst) != self._last_inst_id
            or inst is not self._last_inst_ref
        ):
            return self.reset(inst)
        return self.static_cache

    def observe_action(
        self,
        action: int,
        obs_before: dict[str, Any],
        inst: dict[str, Any],
    ) -> None:
        """Update exact discrete & continuous trackers immediately after selecting `action`."""
        self._ensure_initialized(inst)
        act = int(action)
        n_ccs = int(inst["n_ccs"])
        k = int(obs_before["active_van"])
        stage_i = int(obs_before["stage_I"])

        if stage_i == 1:
            ccs_id = act
            self.ccs_opened[ccs_id] = True
            self.van_steps_since_ccs[k] = 0
            self.bss_visited_subtour[k, :] = False
            self.van_stage_I[k] = 0
            self._last_moved_van = None
            self._last_moved_was_bss = False
        else:
            cur_node = int(obs_before["van_node"][k])
            m0 = int(obs_before["macro_step"])
            rush = compute_rush_factor(m0, self.cfg)
            nom_speed = max(float(self.cfg.physics.base_speed_kmh) / rush, 5.0)
            dist_km = float(inst["dist_matrix"][cur_node, act])
            t_nom = (dist_km / nom_speed) * 60.0

            if act >= n_ccs:
                j = act - n_ccs
                self.bss_visited_subtour[k, j] = True
                self.van_steps_since_ccs[k] += 1
                svc = float(self.cfg.physics.swap_service_time_min)
                self.van_clock_est[k] += np.float32(t_nom + svc)
                self.van_active_time_est[k] += np.float32(t_nom + svc)
                self._last_moved_was_bss = True
            else:
                self.van_steps_since_ccs[k] = 0
                self.van_stage_I[k] = 1
                dt_dock = max(t_nom, float(self.cfg.control.macro_step_minutes))
                self.van_clock_est[k] += np.float32(dt_dock)
                self.van_active_time_est[k] += np.float32(t_nom)
                self._last_moved_was_bss = False

            self._last_moved_van = k
            self._last_moved_macro_step = m0

        self._prev_obs = obs_before
        self._action_observed_for_prev = True

    def _apply_macro_clamp(self, obs: dict[str, Any]) -> None:
        """Anchor continuous `van_clock_est` against the exact 12-min macro_step bucket."""
        if self._last_moved_van is None:
            return
        k_prev = self._last_moved_van
        m0 = self._last_moved_macro_step
        m1 = int(obs["macro_step"])
        dt_macro = float(self.cfg.control.macro_step_minutes)
        h_steps = int(self.cfg.horizon_macro_steps)

        old_clk = float(self.van_clock_est[k_prev])
        new_clk = old_clk
        if m1 > m0:
            lo = m1 * dt_macro
            if m1 < h_steps - 1:
                hi = (m1 + 1) * dt_macro - 1e-3
                new_clk = float(np.clip(old_clk, lo, hi))
            else:
                new_clk = max(old_clk, lo)
        elif m1 < h_steps - 1:
            hi = (m1 + 1) * dt_macro - 1e-3
            new_clk = min(old_clk, hi)

        delta = new_clk - old_clk
        self.van_clock_est[k_prev] = np.float32(new_clk)
        if self._last_moved_was_bss and abs(delta) > 1e-6:
            self.van_active_time_est[k_prev] = np.float32(
                max(0.0, float(self.van_active_time_est[k_prev]) + delta)
            )
        self._last_moved_van = None

    def _sync_implicit_transition(self, obs: dict[str, Any], inst: dict[str, Any]) -> None:
        """Infer the executed action if `extract` was called sequentially without `observe_action`."""
        if self._prev_obs is None or obs is self._prev_obs:
            return
        if not self._action_observed_for_prev:
            prev = self._prev_obs
            k_prev = int(prev["active_van"])
            prev_stage = int(prev["stage_I"])
            # Guard against duplicate calls with a shallow copy of the same pre-step obs
            if (
                prev_stage == 1
                and int(obs["stage_I"]) == 1
                and int(obs["active_van"]) == k_prev
                and np.array_equal(obs["van_full"], prev["van_full"])
                and np.array_equal(obs["pool_4state"], prev["pool_4state"])
            ):
                return
            if prev_stage == 1:
                inferred_action = int(obs["van_origin_ccs"][k_prev])
            else:
                inferred_action = int(obs["van_node"][k_prev])
            self.observe_action(inferred_action, prev, inst)

        self._apply_macro_clamp(obs)

    def extract_numpy(
        self,
        obs: dict[str, Any],
        inst: dict[str, Any],
    ) -> dict[str, Any]:
        """Extract all v2 dynamic, lookahead, and context features as pure NumPy arrays."""
        cache = self._ensure_initialized(inst)
        self._sync_implicit_transition(obs, inst)

        n_ccs = cache.n_ccs
        n_total = cache.n_total
        n_vans = int(inst["n_vans"])
        q_van_int = max(int(self.cfg.scale.van_pack_capacity), 1)
        q_van = float(q_van_int)
        inv_q_van = 1.0 / q_van
        horizon_min = float(self.cfg.control.horizon_hours * 60.0)
        inv_horizon_min = 1.0 / horizon_min
        h_steps = int(self.cfg.horizon_macro_steps)
        svc_min = float(self.cfg.physics.swap_service_time_min)
        dt_macro = float(self.cfg.control.macro_step_minutes)

        k = int(obs["active_van"])
        stage_i = int(obs["stage_I"])
        macro_step = min(int(obs["macro_step"]), h_steps - 1)
        cur_node = int(obs["van_node"][k])
        origin_ccs = int(obs["van_origin_ccs"][k])
        van_soc_k = float(obs["van_soc"][k])
        van_full_all = obs["van_full"]
        van_empty_all = obs["van_empty"]
        van_full_k = van_full_all[k]
        van_empty_k = van_empty_all[k]

        pool_4state = obs["pool_4state"]  # [N_ccs, 4, 4]
        bss_full = obs["bss_full"]        # [N_bss, 4]
        bss_empty = obs["bss_empty"]      # [N_bss, 4]
        bss_cap = cache.bss_cap_i32       # [N_bss, 4]
        valid_mask = np.asarray(obs["valid_mask"], dtype=bool)
        req_self_swap = np.asarray(obs["requires_self_swap"], dtype=bool)

        dem_1h = cache.demand_1h[macro_step]  # [N_bss, 4] contiguous float32
        bss_def = np.maximum(bss_cap - bss_full, 0)  # [N_bss, 4]
        bss_def_cls_arr = bss_def.sum(axis=0)        # [4]
        bss_full_f = bss_full.astype(np.float32)

        # Urgency-weighted class importance for CCS reload value
        so_before_1h = np.maximum(dem_1h - bss_full_f, 0.0)
        cls_imp = so_before_1h.sum(axis=0) + 0.25 * bss_def_cls_arr.astype(np.float32)
        cls_sum = float(cls_imp.sum())
        inv_cls_sum = 1.0 / max(cls_sum, 1.0)
        cls_w = (
            float(cls_imp[0]) * inv_cls_sum,
            float(cls_imp[1]) * inv_cls_sum,
            float(cls_imp[2]) * inv_cls_sum,
            float(cls_imp[3]) * inv_cls_sum,
        )
        bss_def_tup = (
            int(bss_def_cls_arr[0]),
            int(bss_def_cls_arr[1]),
            int(bss_def_cls_arr[2]),
            int(bss_def_cls_arr[3]),
        )
        order = tuple(sorted((0, 1, 2, 3), key=lambda c: -bss_def_tup[c]))

        # Simulate exact CCS greedy reload for every CCS (scalar loop: <0.005 ms)
        reload_packs = np.empty(n_ccs, dtype=np.float32)
        reload_match_val = np.empty(n_ccs, dtype=np.float32)
        for i in range(n_ccs):
            avail_f_i = pool_4state[i, :, 0]
            if stage_i == 0 and i == origin_ccs:
                avail_f_i = avail_f_i + van_full_k
            rp, rmv = _simulate_ccs_greedy_reload_fast(
                avail_f_i, bss_def_tup, order, q_van_int, cls_w, inv_q_van
            )
            reload_packs[i] = rp
            reload_match_val[i] = rmv

        # ------------------------------------------------------------------
        # 1. Unified 20D Dynamic Node + 12D Action Features ([N_total, 32])
        # ------------------------------------------------------------------
        x_dyn_act = np.zeros((n_total, 32), dtype=np.float32)
        x_node_dyn = x_dyn_act[:, :20]
        a_feat = x_dyn_act[:, 20:]

        # CCS dynamic features [0:n_ccs, 0:20]
        x_node_dyn[:n_ccs, 0:16] = (
            pool_4state.astype(np.float32) * cache.inv_ccs_pool_tot_f32
        ).reshape(n_ccs, 16)
        ready_f_sum = pool_4state[:, :, 0].sum(axis=-1).astype(np.float32)
        x_node_dyn[:n_ccs, 16] = self.ccs_opened
        x_node_dyn[:n_ccs, 17] = np.clip(
            (ready_f_sum - float(cache.safety_req_sum[macro_step])) * cache.inv_tot_ccs_cap_f32,
            -1.0,
            1.0,
        )
        x_node_dyn[:n_ccs, 18] = reload_packs * inv_q_van
        x_node_dyn[:n_ccs, 19] = reload_match_val

        # BSS dynamic features [n_ccs:n_total, 0:20]
        inv_bss_cap = cache.inv_bss_cap_f32
        x_node_dyn[n_ccs:, 0:4] = bss_full_f * inv_bss_cap
        x_node_dyn[n_ccs:, 4:8] = bss_empty.astype(np.float32) * inv_bss_cap
        x_node_dyn[n_ccs:, 8:12] = dem_1h * inv_bss_cap
        x_node_dyn[n_ccs:, 12:16] = np.clip(dem_1h / (bss_full_f + 0.5), 0.0, 4.0) * 0.25
        x_node_dyn[n_ccs:, 16] = self.bss_visited_subtour[k]
        x_node_dyn[n_ccs:, 17] = bss_full.sum(axis=-1) >= 1

        # ------------------------------------------------------------------
        # 2. Exact 12D Per-Candidate Action-Lookahead (a_feat: [N_total, 12])
        # ------------------------------------------------------------------
        inv_speed_60 = float(cache.inv_nom_speed_60_f32[macro_step])
        dist_mat = cache.dist_mat_f32

        a_feat[:n_ccs, 0] = 1.0
        if stage_i == 0:
            a_feat[origin_ccs, 1] = 1.0
        a_feat[:n_ccs, 2] = cache.capex_norm_f32 * (1.0 - self.ccs_opened.astype(np.float32))

        if stage_i == 0:
            actual_swap = np.minimum(np.minimum(bss_def, van_full_k[None, :]), bss_empty)
            deliv_packs = actual_swap.sum(axis=-1).astype(np.float32)
            so_saved_1h = np.minimum(so_before_1h, actual_swap.astype(np.float32)).sum(axis=-1)

            t_rush_min = dist_mat[cur_node] * inv_speed_60
            t_to_orig_min = dist_mat[:, origin_ccs] * inv_speed_60
            return_detour_min = np.maximum(
                t_rush_min + t_to_orig_min - float(t_to_orig_min[cur_node]), 0.0
            )
            return_detour_min[:n_ccs] = 0.0

            payload_kg = float(np.dot((van_full_k + van_empty_k).astype(np.float32), cache.pack_masses_f32))
            e_load_soc = cache.e_base_soc[cur_node] + payload_kg * cache.e_slope_soc[cur_node]
            post_soc = np.clip(van_soc_k - e_load_soc, 0.0, 1.0)
            post_soc[origin_ccs] = 1.0
            if bool(req_self_swap.any()):
                post_soc = np.where(req_self_swap, 1.0, post_soc)

            inv_30 = np.float32(1.0 / 30.0)
            a_feat[:, 3] = t_rush_min * inv_30
            a_feat[:, 4] = return_detour_min * inv_30
            a_feat[:, 5] = e_load_soc
            a_feat[:, 6] = post_soc
            a_feat[:, 7] = req_self_swap

            a_feat[origin_ccs, 8] = reload_packs[origin_ccs] * inv_q_van
            a_feat[n_ccs:, 8] = deliv_packs * inv_q_van

            van_full_sum = float(van_full_k.sum())
            van_empty_frac = 1.0 - van_full_sum * inv_q_van
            reload_gain = max(0.0, float(reload_packs[origin_ccs]) - van_full_sum)
            a_feat[origin_ccs, 9] = reload_gain / max(float(t_rush_min[origin_ccs]), dt_macro, 3.0)
            a_feat[n_ccs:, 9] = deliv_packs / np.maximum(t_rush_min[n_ccs:] + svc_min, 3.0)

            a_feat[origin_ccs, 10] = float(reload_match_val[origin_ccs]) * van_empty_frac
            a_feat[n_ccs:, 10] = so_saved_1h * inv_q_van
        else:
            mean_ccs_t_min = cache.mean_ccs_bss_dist * inv_speed_60
            a_feat[:n_ccs, 3] = mean_ccs_t_min * np.float32(1.0 / 30.0)
            a_feat[:n_ccs, 6] = 1.0
            a_feat[:n_ccs, 8] = reload_packs * inv_q_van
            a_feat[:n_ccs, 9] = reload_packs / np.maximum(mean_ccs_t_min + svc_min, 3.0)
            a_feat[:n_ccs, 10] = reload_match_val

        a_feat[:, 11] = valid_mask

        # ------------------------------------------------------------------
        # 3. Non-Aliased Context Vector (x_ctx: [35])
        # ------------------------------------------------------------------
        van_nodes = obs["van_node"]
        van_feats = np.zeros((n_vans, 14), dtype=np.float32)
        van_feats[:, 0:2] = cache.coords_norm_f32[van_nodes]
        van_feats[:, 2:6] = van_full_all.astype(np.float32) * inv_q_van
        van_feats[:, 6:10] = van_empty_all.astype(np.float32) * inv_q_van
        van_feats[:, 10] = obs["van_soc"]
        van_feats[:, 11] = self.van_clock_est * inv_horizon_min
        van_feats[:, 12] = self.van_active_time_est * inv_horizon_min
        van_feats[k, 13] = 1.0

        x_ctx = np.empty(35, dtype=np.float32)
        x_ctx[0:14] = van_feats[k]
        x_ctx[14:28] = van_feats.mean(axis=0)
        x_ctx[28:31] = cache.tau_trig_f32[macro_step]
        x_ctx[31] = float(obs["tou_feat"][1])
        x_ctx[32] = float(cache.tou_is_b2g_f32[macro_step])
        x_ctx[33] = float(cache.f_rush_norm_f32[macro_step])
        x_ctx[34] = max(0.0, horizon_min - float(self.van_clock_est[k])) * inv_horizon_min

        self._prev_obs = obs
        self._action_observed_for_prev = False

        return {
            "x_ccs_static": cache.x_ccs_static,
            "x_bss_static": cache.x_bss_static,
            "e_full": cache.e_full,
            "e_mean_out": cache.e_mean_out,
            "knn_bool_mask": cache.knn_bool_mask,
            "adj_et": cache.adj_et,
            "x_dyn_act": x_dyn_act,
            "a_feat": x_dyn_act[:, 20:],
            "x_ctx": x_ctx,
            "stage_I": np.array([float(stage_i)], dtype=np.float32),
            "cur_node_idx": np.int64(cur_node),
            "origin_ccs_idx": np.int64(origin_ccs),
            "active_van_idx": np.int64(k),
            "valid_mask": valid_mask,
            "inst_id": cache.inst_id,
        }

    def extract(
        self,
        obs: dict[str, Any],
        inst: dict[str, Any],
        device: torch.device | str = "cpu",
    ) -> dict[str, Any]:
        """Return B=1 torch tensor dictionary reusing cached static tensors on `device`."""
        np_out = self.extract_numpy(obs, inst)
        assert self.static_cache is not None
        dev = torch.device(device)
        static_t = self.static_cache.to(dev)

        x_dyn_act_t = torch.as_tensor(
            np_out["x_dyn_act"], dtype=torch.float32, device=dev
        ).unsqueeze(0)
        return {
            "x_ccs_static": static_t["x_ccs_static"],
            "x_bss_static": static_t["x_bss_static"],
            "e_full": static_t["e_full"],
            "e_mean_out": static_t["e_mean_out"],
            "knn_bool_mask": static_t["knn_bool_mask"],
            "adj_et": static_t["adj_et"],
            "x_dyn_act": x_dyn_act_t,
            "a_feat": x_dyn_act_t[:, :, 20:],
            "x_ctx": torch.as_tensor(np_out["x_ctx"], dtype=torch.float32, device=dev).unsqueeze(0),
            "stage_I": torch.tensor(
                [[float(np_out["stage_I"][0])]], dtype=torch.float32, device=dev
            ),
            "cur_node_idx": torch.tensor(
                [int(np_out["cur_node_idx"])], dtype=torch.long, device=dev
            ),
            "origin_ccs_idx": torch.tensor(
                [int(np_out["origin_ccs_idx"])], dtype=torch.long, device=dev
            ),
            "active_van_idx": torch.tensor(
                [int(np_out["active_van_idx"])], dtype=torch.long, device=dev
            ),
            "valid_mask": torch.as_tensor(
                np_out["valid_mask"], dtype=torch.bool, device=dev
            ).unsqueeze(0),
            "inst_id": np_out["inst_id"],
        }


def fast_masked_argmax(
    raw_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    invalid_value: float = -1e8,
) -> torch.Tensor:
    """Fast float32 masked argmax without constructing `Categorical` (~11x faster at eval)."""
    logits_f32 = raw_logits.float()
    mask_bool = valid_mask.bool()
    if not bool(mask_bool.any(dim=-1).all()):
        raise RuntimeError("Invalid mask with zero valid actions encountered!")
    return logits_f32.masked_fill(~mask_bool, float(invalid_value)).argmax(dim=-1)


def safe_masked_categorical(
    raw_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    invalid_value: float = -1e8,
    actions: torch.Tensor | None = None,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Float32 invalid-action-masked categorical stats with exact zero gradient on invalid logits.

    Guarantees:
      - `max|grad(raw_logits[~valid_mask])| == 0.0` (exact gradient zeroing)
      - NaN-free log-probs and entropy even under AMP fp16/bf16 upstream
      - Supports 1D `[N]` or batched `[..., N]` logits
    """
    logits_f32 = raw_logits.float()
    mask_bool = valid_mask.bool()
    if not bool(mask_bool.any(dim=-1).all()):
        raise RuntimeError("Invalid mask with zero valid actions encountered!")

    masked_logits = logits_f32.masked_fill(~mask_bool, float(invalid_value))
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = torch.exp(log_probs).masked_fill(~mask_bool, 0.0)

    if actions is None:
        if deterministic:
            actions = masked_logits.argmax(dim=-1)
        else:
            orig_shape = probs.shape[:-1]
            probs_2d = probs.reshape(-1, probs.shape[-1])
            probs_sum = probs_2d.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            sampled = torch.multinomial(probs_2d / probs_sum, num_samples=1).squeeze(-1)
            actions = sampled.reshape(orig_shape)

    action_log_prob = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    safe_log_p = log_probs.masked_fill(~mask_bool, 0.0)
    entropy = -(probs * safe_log_p).sum(dim=-1)
    return actions, action_log_prob, entropy
