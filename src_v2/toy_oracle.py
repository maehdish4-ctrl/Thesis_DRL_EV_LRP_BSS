"""Optimality reference ladder on `toy`: HiGHS LP/MILP lower bounds, SharpUrgency, Hindsight24.

Provides provable two-sided sandwich reference bounds for Chapter 4 evaluation and the
`< 3 min` `toy` Overfit Sanity Gate without touching any file in `src/`.
"""

from __future__ import annotations

import itertools
import math
import time
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix

from src.baselines import (
    DecoupledSitingRoutingPolicy,
    GreedyNearestNeighborPolicy,
    evaluate_episode,
)
from src.config import ThesisConfig, get_config
from src.instance_gen import generate_instance
from src.mdp_env import EVBatterySwapSMDPEnv
from src.uncertainty_physics import apply_budgeted_uncertainty, compute_rush_factor

__all__ = [
    "SharpUrgencyPolicy",
    "compute_highs_flow_lb",
    "compute_hindsight24_oracle",
    "evaluate_toy_reference_ladder",
]


def _realize_demand_trajectory(
    inst: dict[str, Any],
    cfg: ThesisConfig,
    use_worst_case_gamma: bool = True,
) -> np.ndarray:
    """Replicate exact integer demand realization from `src/mdp_env.py:182-194`."""
    demand_mean = np.asarray(inst["demand_mean"], dtype=np.float64)
    n_bss, n_cls, h_steps = demand_mean.shape
    realized = np.zeros((n_bss, n_cls, h_steps), dtype=np.int32)
    carryover = np.zeros((n_bss, n_cls), dtype=np.float64)

    for t in range(h_steps):
        nom_d = demand_mean[:, :, t]
        if use_worst_case_gamma:
            delta_d = cfg.uncertainty.demand_dev_ratio * nom_d
            eff_d = apply_budgeted_uncertainty(
                nom_d, delta_d, cfg.uncertainty.gamma_budget_demand
            )
            acc = carryover + eff_d
        else:
            acc = carryover + np.maximum(nom_d, 0.0)
        r_t = np.floor(acc).astype(np.int32)
        carryover = acc - r_t
        realized[:, :, t] = r_t
    return realized


def _solve_subset_h120_lp(
    subset: tuple[int, ...],
    inst: dict[str, Any],
    cfg: ThesisConfig,
    realized_d: np.ndarray,
) -> dict[str, Any]:
    """Solve exact H=120 continuous flow-relaxation LP for an opened CCS subset via HiGHS."""
    n_ccs = int(inst["n_ccs"])
    n_bss = int(inst["n_bss"])
    n_cls = int(cfg.battery.num_classes)
    h_steps = int(cfg.horizon_macro_steps)
    k_vans = int(inst["n_vans"])
    q_van = float(cfg.scale.van_pack_capacity)
    dt_macro = float(cfg.control.macro_step_minutes)
    svc_min = float(cfg.physics.swap_service_time_min)
    base_speed = max(float(cfg.physics.base_speed_kmh), 5.0)
    dt_hr = dt_macro / 60.0

    subset_arr = np.array(subset, dtype=np.int64)
    capex_s = float(np.sum(inst["ccs_amortized_capex"][subset_arr]))
    dist_mat = np.asarray(inst["dist_matrix"], dtype=np.float64)
    bss_cap = np.asarray(inst["bss_slot_capacity"], dtype=np.float64)
    bss_init_full = np.asarray(inst["bss_init_full"], dtype=np.float64)
    pool_init = np.asarray(inst["pool_4state"][subset_arr], dtype=np.float64).sum(axis=0)  # [4, 4]
    buy_p = np.asarray(inst["tou_buy_price"], dtype=np.float64)
    sell_p = np.asarray(inst["tou_sell_price"], dtype=np.float64)

    # Strict lower-bound round-trip distance per pack for subset S
    d_to_bss = dist_mat[subset_arr, n_ccs:]  # [|S|, N_bss]
    d_back = dist_mat[n_ccs:, subset_arr].T  # [|S|, N_bss]
    min_rt_km = float(np.min(d_to_bss + d_back))
    min_oneway_km = float(np.min(d_to_bss))
    d_pack_lb = min_rt_km / q_van

    # Variable layout:
    # f[j, c, t], u[j, c, t], x[j, c, t] each N_bss * 4 * H
    # F[c, t], W[c, t], C[c, t], D[c, t], w2c[c, t], f2d[c, t] each 4 * H
    # T_cum[t] (H): sparse running cumulative fleet time (26 nnz/row instead of 2880!)
    n_b = n_bss * n_cls * h_steps
    n_c = n_cls * h_steps
    off_f = 0
    off_u = off_f + n_b
    off_x = off_u + n_b
    off_F = off_x + n_b
    off_W = off_F + n_c
    off_C = off_W + n_c
    off_D = off_C + n_c
    off_w2c = off_D + n_c
    off_f2d = off_w2c + n_c
    off_T = off_f2d + n_c
    n_vars = off_T + h_steps

    def idx_b(off: int, j: int, c: int, t: int) -> int:
        return off + (j * n_cls + c) * h_steps + t

    def idx_c(off: int, c: int, t: int) -> int:
        return off + c * h_steps + t

    # Bounds & objective
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)
    c_obj = np.zeros(n_vars, dtype=np.float64)

    # BSS variable bounds & costs
    cap_flat = np.repeat(bss_cap.ravel(), h_steps)
    dem_flat = realized_d.reshape(-1).astype(np.float64)
    ub[off_f : off_f + n_b] = cap_flat
    ub[off_u : off_u + n_b] = dem_flat
    ub[off_x : off_x + n_b] = cap_flat
    c_obj[off_u : off_u + n_b] = 15.0
    c_obj[off_x : off_x + n_b] = 1.13 * d_pack_lb

    # CCS charging/discharging bounds & grid costs
    n_open = len(subset)
    for c_cls in range(n_cls):
        for t in range(h_steps):
            c_idx = idx_c(off_C, c_cls, t)
            d_idx = idx_c(off_D, c_cls, t)
            w2c_idx = idx_c(off_w2c, c_cls, t)
            f2d_idx = idx_c(off_f2d, c_cls, t)
            ub[w2c_idx] = float((4 if buy_p[t] <= 0.14 + 1e-6 else 1) * n_open)
            ub[f2d_idx] = float((2 if sell_p[t] >= 0.18 else 0) * n_open)
            c_obj[c_idx] = float(cfg.battery.charge_rate_kw * dt_hr * buy_p[t])
            c_obj[d_idx] = -float(
                cfg.battery.discharge_rate_kw
                * dt_hr
                * sell_p[t]
                * cfg.battery.discharge_efficiency
            )

    # Equality constraints: BSS inventory balance + CCS 4-state mass balance
    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_vals: list[float] = []
    b_eq: list[float] = []
    row_id = 0

    for j in range(n_bss):
        for c_cls in range(n_cls):
            for t in range(h_steps):
                # f[t] - f[t-1] - x[t] - u[t] = -D[t]
                eq_rows.append(row_id)
                eq_cols.append(idx_b(off_f, j, c_cls, t))
                eq_vals.append(1.0)
                if t > 0:
                    eq_rows.append(row_id)
                    eq_cols.append(idx_b(off_f, j, c_cls, t - 1))
                    eq_vals.append(-1.0)
                eq_rows.append(row_id)
                eq_cols.append(idx_b(off_x, j, c_cls, t))
                eq_vals.append(-1.0)
                eq_rows.append(row_id)
                eq_cols.append(idx_b(off_u, j, c_cls, t))
                eq_vals.append(-1.0)
                rhs = -float(realized_d[j, c_cls, t])
                if t == 0:
                    rhs += float(bss_init_full[j, c_cls])
                b_eq.append(rhs)
                row_id += 1

    for c_cls in range(n_cls):
        f0, w0, c0, d0 = (
            float(pool_init[c_cls, 0]),
            float(pool_init[c_cls, 1]),
            float(pool_init[c_cls, 2]),
            float(pool_init[c_cls, 3]),
        )
        for t in range(h_steps):
            # F[t] - F[t-1] - 0.25*C[t-1] + sum_j x[j,c,t] + f2d[t] = 0
            eq_rows.append(row_id)
            eq_cols.append(idx_c(off_F, c_cls, t))
            eq_vals.append(1.0)
            eq_rows.append(row_id)
            eq_cols.append(idx_c(off_f2d, c_cls, t))
            eq_vals.append(1.0)
            for j in range(n_bss):
                eq_rows.append(row_id)
                eq_cols.append(idx_b(off_x, j, c_cls, t))
                eq_vals.append(1.0)
            if t > 0:
                eq_rows.append(row_id)
                eq_cols.append(idx_c(off_F, c_cls, t - 1))
                eq_vals.append(-1.0)
                eq_rows.append(row_id)
                eq_cols.append(idx_c(off_C, c_cls, t - 1))
                eq_vals.append(-0.25)
                b_eq.append(0.0)
            else:
                b_eq.append(f0 + 0.25 * c0)
            row_id += 1

            # W[t] - W[t-1] - 0.50*D[t-1] - sum_j x[j,c,t] + w2c[t] = 0
            eq_rows.append(row_id)
            eq_cols.append(idx_c(off_W, c_cls, t))
            eq_vals.append(1.0)
            eq_rows.append(row_id)
            eq_cols.append(idx_c(off_w2c, c_cls, t))
            eq_vals.append(1.0)
            for j in range(n_bss):
                eq_rows.append(row_id)
                eq_cols.append(idx_b(off_x, j, c_cls, t))
                eq_vals.append(-1.0)
            if t > 0:
                eq_rows.append(row_id)
                eq_cols.append(idx_c(off_W, c_cls, t - 1))
                eq_vals.append(-1.0)
                eq_rows.append(row_id)
                eq_cols.append(idx_c(off_D, c_cls, t - 1))
                eq_vals.append(-0.50)
                b_eq.append(0.0)
            else:
                b_eq.append(w0 + 0.50 * d0)
            row_id += 1

            # C[t] - 0.75*C[t-1] - w2c[t] = 0
            eq_rows.append(row_id)
            eq_cols.append(idx_c(off_C, c_cls, t))
            eq_vals.append(1.0)
            eq_rows.append(row_id)
            eq_cols.append(idx_c(off_w2c, c_cls, t))
            eq_vals.append(-1.0)
            if t > 0:
                eq_rows.append(row_id)
                eq_cols.append(idx_c(off_C, c_cls, t - 1))
                eq_vals.append(-0.75)
                b_eq.append(0.0)
            else:
                b_eq.append(0.75 * c0)
            row_id += 1

            # D[t] - 0.50*D[t-1] - f2d[t] = 0
            eq_rows.append(row_id)
            eq_cols.append(idx_c(off_D, c_cls, t))
            eq_vals.append(1.0)
            eq_rows.append(row_id)
            eq_cols.append(idx_c(off_f2d, c_cls, t))
            eq_vals.append(-1.0)
            if t > 0:
                eq_rows.append(row_id)
                eq_cols.append(idx_c(off_D, c_cls, t - 1))
                eq_vals.append(-0.50)
                b_eq.append(0.0)
            else:
                b_eq.append(0.50 * d0)
            row_id += 1

    # Sparse cumulative fleet time upper bounds on T_cum[t]
    t_pack_lb = np.zeros(h_steps, dtype=np.float64)
    for t in range(h_steps):
        rush = compute_rush_factor(t, cfg)
        nom_speed = max(base_speed / rush, 5.0)
        # Optimistic 0.75x minimum noise factor guarantees a strict relaxation
        min_travel_min = 0.75 * (min_oneway_km / nom_speed) * 60.0
        t_pack_lb[t] = (dt_macro + svc_min + min_travel_min) / q_van
        ub[off_T + t] = float(k_vans * (t + 1) * dt_macro + k_vans * (dt_macro + svc_min))

    # Sparse running-sum equality: T_cum[t] - T_cum[t-1] - sum_{j,c} t_pack_lb[t] * x[j,c,t] = 0
    for t in range(h_steps):
        eq_rows.append(row_id)
        eq_cols.append(off_T + t)
        eq_vals.append(1.0)
        if t > 0:
            eq_rows.append(row_id)
            eq_cols.append(off_T + t - 1)
            eq_vals.append(-1.0)
        coeff = -float(t_pack_lb[t])
        for j in range(n_bss):
            for c_cls in range(n_cls):
                eq_rows.append(row_id)
                eq_cols.append(idx_b(off_x, j, c_cls, t))
                eq_vals.append(coeff)
        b_eq.append(0.0)
        row_id += 1

    # Inequality constraints: per-step fleet load cap <= K * Q_van
    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_vals: list[float] = []
    b_ub: list[float] = []
    u_row = 0

    for t in range(h_steps):
        for j in range(n_bss):
            for c_cls in range(n_cls):
                ub_rows.append(u_row)
                ub_cols.append(idx_b(off_x, j, c_cls, t))
                ub_vals.append(1.0)
        b_ub.append(float(k_vans * q_van))
        u_row += 1

    a_eq = csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(row_id, n_vars))
    a_ub = csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(u_row, n_vars))

    res = linprog(
        c=c_obj,
        A_ub=a_ub,
        b_ub=np.asarray(b_ub, dtype=np.float64),
        A_eq=a_eq,
        b_eq=np.asarray(b_eq, dtype=np.float64),
        bounds=list(zip(lb, ub)),
        method="highs",
    )
    if not res.success or res.x is None:
        raise RuntimeError(f"HiGHS H=120 LP failed for subset {subset}: {res.message}")

    sol = res.x
    stockouts = float(sol[off_u : off_u + n_b].sum())
    delivered = float(sol[off_x : off_x + n_b].sum())
    cost_with_grid = capex_s + float(res.fun)
    cost_ex_grid = capex_s + 15.0 * stockouts + 1.13 * d_pack_lb * delivered
    return {
        "subset": subset,
        "cost_with_grid": cost_with_grid,
        "cost_ex_grid": cost_ex_grid,
        "stockouts": stockouts,
        "delivered": delivered,
        "status": int(res.status),
    }


def _solve_coarse_h12_milp(
    inst: dict[str, Any],
    cfg: ThesisConfig,
    realized_d: np.ndarray,
) -> dict[str, Any]:
    """Solve fast coarse H=12 (2-hour bucket) all-integer flow MILP lower bound via HiGHS."""
    n_ccs = int(inst["n_ccs"])
    n_bss = int(inst["n_bss"])
    n_cls = int(cfg.battery.num_classes)
    h_steps = int(cfg.horizon_macro_steps)
    h_coarse = 12
    bucket_len = h_steps // h_coarse  # 10 macro steps = 120 min
    k_vans = int(inst["n_vans"])
    q_van = float(cfg.scale.van_pack_capacity)
    dt_macro = float(cfg.control.macro_step_minutes)
    svc_min = float(cfg.physics.swap_service_time_min)
    base_speed = max(float(cfg.physics.base_speed_kmh), 5.0)

    dist_mat = np.asarray(inst["dist_matrix"], dtype=np.float64)
    bss_cap = np.asarray(inst["bss_slot_capacity"], dtype=np.float64)
    bss_init_full = np.asarray(inst["bss_init_full"], dtype=np.float64)
    capex = np.asarray(inst["ccs_amortized_capex"], dtype=np.float64)
    pool_init = np.asarray(inst["pool_4state"], dtype=np.float64)  # [N_ccs, 4, 4]
    pool_total = np.asarray(inst["ccs_pool_total"], dtype=np.float64)  # [N_ccs, 4]
    buy_p = np.asarray(inst["tou_buy_price"], dtype=np.float64)

    # Aggregate realized demand into 12 x 2-hour integer buckets
    dem_b = realized_d.reshape(n_bss, n_cls, h_coarse, bucket_len).sum(axis=-1)

    d_to_bss = dist_mat[:n_ccs, n_ccs:]
    d_back = dist_mat[n_ccs:, :n_ccs].T
    min_rt_km = float(np.min(d_to_bss + d_back))
    min_oneway_km = float(np.min(d_to_bss))
    d_pack_lb = min_rt_km / q_van

    # Variable layout (all integer!):
    # y[i] (N_ccs), f[j,c,b], u[j,c,b], x[j,c,b], F[c,b]
    n_b = n_bss * n_cls * h_coarse
    n_c = n_cls * h_coarse
    off_y = 0
    off_f = off_y + n_ccs
    off_u = off_f + n_b
    off_x = off_u + n_b
    off_F = off_x + n_b
    n_vars = off_F + n_c

    def idx_b(off: int, j: int, c: int, b: int) -> int:
        return off + (j * n_cls + c) * h_coarse + b

    def idx_c(off: int, c: int, b: int) -> int:
        return off + c * h_coarse + b

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)
    c_obj = np.zeros(n_vars, dtype=np.float64)
    integrality = np.ones(n_vars, dtype=np.int8)

    ub[off_y : off_y + n_ccs] = 1.0
    c_obj[off_y : off_y + n_ccs] = capex

    cap_flat = np.repeat(bss_cap.ravel(), h_coarse)
    dem_flat = dem_b.reshape(-1).astype(np.float64)
    ub[off_f : off_f + n_b] = cap_flat
    ub[off_u : off_u + n_b] = dem_flat
    ub[off_x : off_x + n_b] = float(k_vans * q_van * bucket_len)
    c_obj[off_u : off_u + n_b] = 15.0
    c_obj[off_x : off_x + n_b] = 1.13 * d_pack_lb

    # Per-bucket optimistic charging upper bound per opened CCS
    bucket_charge_cap = np.zeros(h_coarse, dtype=np.float64)
    t_pack_bucket_lb = np.zeros(h_coarse, dtype=np.float64)
    for b in range(h_coarse):
        t0, t1 = b * bucket_len, (b + 1) * bucket_len
        bucket_charge_cap[b] = float(np.sum(np.where(buy_p[t0:t1] <= 0.14 + 1e-6, 4.0, 1.0)))
        min_rush = min(compute_rush_factor(t, cfg) for t in range(t0, t1))
        nom_speed = max(base_speed / min_rush, 5.0)
        min_travel_min = 0.75 * (min_oneway_km / nom_speed) * 60.0
        t_pack_bucket_lb[b] = (dt_macro + svc_min + min_travel_min) / q_van

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    con_lb: list[float] = []
    con_ub: list[float] = []
    r = 0

    # 1. At least 1 CCS opened
    for i in range(n_ccs):
        rows.append(r)
        cols.append(off_y + i)
        vals.append(1.0)
    con_lb.append(1.0)
    con_ub.append(float(n_ccs))
    r += 1

    # 2. BSS inventory balance per bucket
    for j in range(n_bss):
        for c_cls in range(n_cls):
            for b in range(h_coarse):
                rows.append(r)
                cols.append(idx_b(off_f, j, c_cls, b))
                vals.append(1.0)
                if b > 0:
                    rows.append(r)
                    cols.append(idx_b(off_f, j, c_cls, b - 1))
                    vals.append(-1.0)
                rows.append(r)
                cols.append(idx_b(off_x, j, c_cls, b))
                vals.append(-1.0)
                rows.append(r)
                cols.append(idx_b(off_u, j, c_cls, b))
                vals.append(-1.0)
                rhs = -float(dem_b[j, c_cls, b]) + (float(bss_init_full[j, c_cls]) if b == 0 else 0.0)
                con_lb.append(rhs)
                con_ub.append(rhs)
                r += 1

    # 3. Relaxed CCS ready stock F[c, b] evolution tied to binary y[i]
    for c_cls in range(n_cls):
        for b in range(h_coarse):
            # F[c, b] <= F[c, b-1] + sum_i y_i * charge_cap[b] - sum_j x[j, c, b]
            rows.append(r)
            cols.append(idx_c(off_F, c_cls, b))
            vals.append(1.0)
            for j in range(n_bss):
                rows.append(r)
                cols.append(idx_b(off_x, j, c_cls, b))
                vals.append(1.0)
            if b > 0:
                rows.append(r)
                cols.append(idx_c(off_F, c_cls, b - 1))
                vals.append(-1.0)
                for i in range(n_ccs):
                    rows.append(r)
                    cols.append(off_y + i)
                    vals.append(-float(bucket_charge_cap[b]))
            else:
                for i in range(n_ccs):
                    rows.append(r)
                    cols.append(off_y + i)
                    vals.append(-float(pool_init[i, c_cls, 0] + bucket_charge_cap[b]))
            con_lb.append(-np.inf)
            con_ub.append(0.0)
            r += 1

            # F[c, b] <= sum_i y_i * pool_total[i, c]
            rows.append(r)
            cols.append(idx_c(off_F, c_cls, b))
            vals.append(1.0)
            for i in range(n_ccs):
                rows.append(r)
                cols.append(off_y + i)
                vals.append(-float(pool_total[i, c_cls]))
            con_lb.append(-np.inf)
            con_ub.append(0.0)
            r += 1

    # 4. Pure-integer fleet throughput caps per bucket & cumulative (strict relaxation, instant MIP)
    for b in range(h_coarse):
        max_packs_b = math.ceil(
            (k_vans * bucket_len * dt_macro + k_vans * (dt_macro + svc_min))
            / max(float(t_pack_bucket_lb[b]), 1e-6)
        )
        for j in range(n_bss):
            for c_cls in range(n_cls):
                rows.append(r)
                cols.append(idx_b(off_x, j, c_cls, b))
                vals.append(1.0)
        con_lb.append(-np.inf)
        con_ub.append(float(max_packs_b))
        r += 1

    # Total 24h integer fleet throughput cap (strictly relaxed via min_b t_pack_bucket_lb)
    min_t_pack = float(np.min(t_pack_bucket_lb))
    max_total_packs = math.ceil(
        (k_vans * h_steps * dt_macro + k_vans * (dt_macro + svc_min)) / max(min_t_pack, 1e-6)
    )
    for b in range(h_coarse):
        for j in range(n_bss):
            for c_cls in range(n_cls):
                rows.append(r)
                cols.append(idx_b(off_x, j, c_cls, b))
                vals.append(1.0)
    con_lb.append(-np.inf)
    con_ub.append(float(max_total_packs))
    r += 1

    mat = csc_matrix((vals, (rows, cols)), shape=(r, n_vars))
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(mat, con_lb, con_ub),
    )
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"HiGHS coarse H=12 MILP failed: status={res.status}, {res.message}")

    sol = res.x
    best_y = [round(float(v)) for v in sol[off_y : off_y + n_ccs]]
    stockouts = float(sol[off_u : off_u + n_b].sum())
    delivered = float(sol[off_x : off_x + n_b].sum())
    return {
        "cost_ex_grid": float(res.fun),
        "stockouts": stockouts,
        "delivered": delivered,
        "best_y": best_y,
        "status": int(res.status),
    }


def compute_highs_flow_lb(
    cfg: ThesisConfig,
    seed: int,
    use_worst_case_gamma: bool = True,
) -> dict[str, Any]:
    """Compute BOTH HiGHS flow-relaxation lower bounds on `cfg`/`seed`.

    Returns:
      - Exact multi-subset H=120 LP flow-relaxation lower bound (`lp_lb_*`)
      - Fast coarse H=12 all-integer flow MILP lower bound (`milp_lb_*`)
    """
    inst = generate_instance(cfg, seed=seed)
    realized_d = _realize_demand_trajectory(inst, cfg, use_worst_case_gamma=use_worst_case_gamma)

    # (a) Exact non-empty subset H=120 LP
    t0 = time.perf_counter()
    n_ccs = int(inst["n_ccs"])
    subsets: list[tuple[int, ...]] = []
    for sz in range(1, n_ccs + 1):
        subsets.extend(itertools.combinations(range(n_ccs), sz))

    subset_results = [
        _solve_subset_h120_lp(s, inst, cfg, realized_d) for s in subsets
    ]
    best_lp = min(subset_results, key=lambda d: d["cost_with_grid"])
    best_lp_ex = min(subset_results, key=lambda d: d["cost_ex_grid"])
    lp_sec = time.perf_counter() - t0

    # (b) Fast coarse H=12 all-integer MILP
    t1 = time.perf_counter()
    milp_res = _solve_coarse_h12_milp(inst, cfg, realized_d)
    milp_sec = time.perf_counter() - t1

    return {
        "seed": int(seed),
        "use_worst_case_gamma": bool(use_worst_case_gamma),
        "lp_lb_cost": float(best_lp["cost_with_grid"]),
        "lp_lb_cost_ex_grid": float(best_lp_ex["cost_ex_grid"]),
        "lp_lb_stockouts": float(best_lp["stockouts"]),
        "lp_best_subset": best_lp["subset"],
        "lp_subset_results": subset_results,
        "lp_runtime_sec": float(lp_sec),
        "milp_lb_cost_ex_grid": float(milp_res["cost_ex_grid"]),
        "milp_lb_stockouts": float(milp_res["stockouts"]),
        "milp_best_y": milp_res["best_y"],
        "milp_status": int(milp_res["status"]),
        "milp_runtime_sec": float(milp_sec),
    }


class SharpUrgencyPolicy:
    """Non-learned urgency + early-return + exact class-match diagnostic reference policy.

    Drop-in compatible with `src/baselines.py:evaluate_episode` (also usable as optional
    ablatable BC warm-start teacher for Candidate C).
    """

    def __init__(
        self,
        cfg: ThesisConfig,
        early_return_ratio: float = 1.05,
        urgency_horizon_steps: int = 5,
        detour_weight: float = 0.35,
        siting_mode: str = "split_dynamic",
        forced_ccs_seq: tuple[int, ...] | None = None,
        self_swap_penalty: float = 0.65,
    ) -> None:
        self.cfg = cfg
        self.early_return_ratio = float(early_return_ratio)
        self.urgency_horizon_steps = int(urgency_horizon_steps)
        self.detour_weight = float(detour_weight)
        self.siting_mode = str(siting_mode)
        self.forced_ccs_seq = forced_ccs_seq
        self.self_swap_penalty = float(self_swap_penalty)

        self._last_inst_ref: dict[str, Any] | None = None
        self._siting_calls: int = 0
        self._ccs_opened: np.ndarray = np.empty(0, dtype=bool)
        self._dem_short: np.ndarray | None = None
        self._dem_long: np.ndarray | None = None

    def _reset_for_inst(self, inst: dict[str, Any]) -> None:
        n_ccs = int(inst["n_ccs"])
        demand_mean = np.asarray(inst["demand_mean"], dtype=np.float32)
        n_bss, _, h_steps = demand_mean.shape
        csum = np.concatenate(
            [np.zeros((n_bss, 4, 1), dtype=np.float32), np.cumsum(demand_mean, axis=2)],
            axis=2,
        )
        t_idx = np.arange(h_steps)
        h1 = max(1, self.urgency_horizon_steps)
        h2 = max(h1 + 1, 2 * h1)
        self._dem_short = (csum[:, :, np.minimum(t_idx + h1, h_steps)] - csum[:, :, t_idx]).astype(
            np.float32
        )
        self._dem_long = (csum[:, :, np.minimum(t_idx + h2, h_steps)] - csum[:, :, t_idx]).astype(
            np.float32
        )
        self._ccs_opened = np.zeros(n_ccs, dtype=bool)
        self._siting_calls = 0
        self._last_inst_ref = inst

    @staticmethod
    def _simulate_reload(avail_f: np.ndarray, bss_def_cls: np.ndarray, van_cap: int) -> np.ndarray:
        out = np.zeros(4, dtype=np.int32)
        cap_left = int(van_cap)
        for c in np.argsort(-bss_def_cls):
            if cap_left <= 0:
                break
            want = max(1, int(bss_def_cls[c])) if bss_def_cls[c] > 0 else 0
            take = min(int(avail_f[c]), want, cap_left)
            if take > 0:
                out[c] = take
                cap_left -= take
        if out.sum() == 0 and avail_f.sum() > 0:
            c_best = int(np.argmax(avail_f))
            out[c_best] = min(int(avail_f[c_best]), int(van_cap))
        return out

    def select_action(
        self,
        obs: dict[str, Any],
        inst: dict[str, Any],
        deterministic: bool = True,
    ) -> tuple[int, float, float, dict[str, Any]]:
        """Select action using exact class-matched stockout urgency, return detour, and early return."""
        _ = deterministic
        if inst is not self._last_inst_ref:
            self._reset_for_inst(inst)
        assert self._dem_short is not None and self._dem_long is not None

        valid_mask = np.asarray(obs["valid_mask"], dtype=bool)
        valid_indices = np.flatnonzero(valid_mask)
        if valid_indices.size == 0:
            raise RuntimeError("No valid actions available for SharpUrgencyPolicy.")

        n_ccs = int(inst["n_ccs"])
        n_vans = int(inst["n_vans"])
        h_steps = int(self.cfg.horizon_macro_steps)
        tau = min(int(obs["macro_step"]), h_steps - 1)
        stage_i = int(obs["stage_I"])
        k = int(obs["active_van"])
        q_van = int(self.cfg.scale.van_pack_capacity)
        svc_min = float(self.cfg.physics.swap_service_time_min)
        dt_macro = float(self.cfg.control.macro_step_minutes)

        dist_mat = np.asarray(inst["dist_matrix"], dtype=np.float64)
        bss_cap = np.asarray(inst["bss_slot_capacity"], dtype=np.int32)
        bss_full = np.asarray(obs["bss_full"], dtype=np.int32)
        bss_empty = np.asarray(obs["bss_empty"], dtype=np.int32)
        pool_4state = np.asarray(obs["pool_4state"], dtype=np.int32)
        dem_1h = self._dem_short[:, :, tau].astype(np.float64)
        dem_2h = self._dem_long[:, :, tau].astype(np.float64)
        bss_def = np.maximum(bss_cap - bss_full, 0)
        bss_def_cls = bss_def.sum(axis=0)

        rush = compute_rush_factor(tau, self.cfg)
        nom_speed = max(float(self.cfg.physics.base_speed_kmh) / rush, 5.0)

        # ------------------------------------------------------------------
        # Phase 1: Siting / Reload-Hub Selection (stage_I == 1)
        # ------------------------------------------------------------------
        if stage_i == 1:
            call_idx = self._siting_calls
            self._siting_calls += 1

            if (
                self.forced_ccs_seq is not None
                and call_idx < len(self.forced_ccs_seq)
                and bool(valid_mask[self.forced_ccs_seq[call_idx]])
            ):
                chosen = int(self.forced_ccs_seq[call_idx])
                self._ccs_opened[chosen] = True
                return chosen, 0.0, 0.0, {}

            if valid_indices.size == 1:
                chosen = int(valid_indices[0])
                self._ccs_opened[chosen] = True
                return chosen, 0.0, 0.0, {}

            capex = np.asarray(inst["ccs_amortized_capex"], dtype=np.float64)
            urg_bss = np.maximum(dem_1h - bss_full, 0.0)
            urg_cls = urg_bss.sum(axis=0) + 0.25 * bss_def_cls.astype(np.float64)
            cls_w = urg_cls / max(float(urg_cls.sum()), 1.0)
            bss_w = urg_bss.sum(axis=-1) + 0.25 * bss_def.sum(axis=-1).astype(np.float64)
            bss_w = bss_w / max(float(bss_w.sum()), 1.0)

            other_origins = {
                int(obs["van_origin_ccs"][v]) for v in range(n_vans) if v != k and self._ccs_opened[int(obs["van_origin_ccs"][v])]
            }

            best_score = -1e18
            chosen = int(valid_indices[0])
            for ccs_id in valid_indices:
                i = int(ccs_id)
                reload_v = self._simulate_reload(pool_4state[i, :, 0], bss_def_cls, q_van)
                r_packs = float(reload_v.sum())
                r_val = float(reload_v @ cls_w)
                avg_d = float(dist_mat[i, n_ccs:] @ bss_w)
                avg_t = (avg_d / nom_speed) * 60.0 + svc_min

                score = (15.0 * r_val + 2.5 * r_packs) / max(avg_t, 3.0)
                if self.siting_mode == "split_dynamic":
                    if call_idx < n_vans and i not in other_origins:
                        score += 6.0  # Split fleet across distinct CCSs on initial dispatch
                    if not self._ccs_opened[i] and call_idx >= n_vans:
                        score -= capex[i] / 60.0
                elif self.siting_mode == "consolidate":
                    if not self._ccs_opened[i]:
                        score -= capex[i] / 25.0
                elif self.siting_mode == "cheapest":
                    score -= capex[i] / 40.0
                if score > best_score:
                    best_score = score
                    chosen = i

            self._ccs_opened[chosen] = True
            return chosen, 0.0, 0.0, {}

        # ------------------------------------------------------------------
        # Phase 2: Routing & Early Return (stage_I == 0)
        # ------------------------------------------------------------------
        if valid_indices.size == 1:
            return int(valid_indices[0]), 0.0, 0.0, {}

        cur_node = int(obs["van_node"][k])
        origin_ccs = int(obs["van_origin_ccs"][k])
        van_full_k = np.asarray(obs["van_full"][k], dtype=np.int32)
        req_self_swap = np.asarray(obs["requires_self_swap"], dtype=bool)

        bss_cands = valid_indices[valid_indices >= n_ccs]
        if bss_cands.size == 0:
            return origin_ccs, 0.0, 0.0, {}

        t_cur_to_orig = (dist_mat[cur_node, origin_ccs] / nom_speed) * 60.0

        best_bss = int(bss_cands[0])
        best_bss_rate = -1e18

        for node_id in bss_cands:
            j = int(node_id - n_ccs)
            deliver = np.minimum(bss_def[j], van_full_k)
            actual_swap = np.minimum(deliver, bss_empty[j]).astype(np.float64)
            packs = float(actual_swap.sum())
            if packs <= 0.0:
                continue

            so_1h = float(np.minimum(np.maximum(dem_1h[j] - bss_full[j], 0.0), actual_swap).sum())
            so_2h = float(np.minimum(np.maximum(dem_2h[j] - bss_full[j], 0.0), actual_swap).sum())

            d_ij = float(dist_mat[cur_node, node_id])
            t_ij = (d_ij / nom_speed) * 60.0
            t_j_orig = (dist_mat[node_id, origin_ccs] / nom_speed) * 60.0
            detour_t = max(0.0, t_ij + t_j_orig - t_cur_to_orig)
            eff_min = (1.0 - self.detour_weight) * t_ij + self.detour_weight * detour_t + svc_min

            swap_pen = (self.self_swap_penalty * 15.0) if bool(req_self_swap[node_id]) else 0.0
            val = 15.0 * (so_1h + 0.35 * max(0.0, so_2h - so_1h)) + 2.5 * packs - 1.13 * d_ij - swap_pen
            rate = val / max(eff_min, 3.0)
            if rate > best_bss_rate:
                best_bss_rate = rate
                best_bss = int(node_id)

        # Early-return check to origin CCS when remaining useful load is low
        if bool(valid_mask[origin_ccs]) and self.early_return_ratio > 0.0:
            avail_after_dock = pool_4state[origin_ccs, :, 0] + van_full_k
            reload_v = self._simulate_reload(avail_after_dock, bss_def_cls, q_van)
            reload_packs = float(reload_v.sum())
            cur_full_packs = float(van_full_k.sum())
            if reload_packs > cur_full_packs:
                urg_bss = np.maximum(dem_1h - bss_full, 0.0).sum(axis=-1)
                bss_w = urg_bss + 0.25 * bss_def.sum(axis=-1)
                bss_w = bss_w / max(float(bss_w.sum()), 1.0)
                mean_out_d = float(dist_mat[origin_ccs, n_ccs:] @ bss_w)
                mean_out_t = (mean_out_d / nom_speed) * 60.0 + svc_min
                t_dock = max(t_cur_to_orig, dt_macro)
                reload_val = 15.0 * 0.65 * reload_packs + 2.5 * reload_packs - 1.13 * (
                    float(dist_mat[cur_node, origin_ccs]) + mean_out_d
                )
                reload_rate = self.early_return_ratio * reload_val / max(t_dock + mean_out_t, 12.0)
                if best_bss_rate < reload_rate:
                    return origin_ccs, 0.0, 0.0, {}

        return best_bss, 0.0, 0.0, {}


def compute_hindsight24_oracle(
    cfg: ThesisConfig,
    seed: int,
    use_worst_case_gamma: bool = True,
) -> dict[str, Any]:
    """Evaluate 24-config siting/urgency portfolio on `cfg`/`seed` for a tight upper-bound oracle."""
    t0 = time.perf_counter()
    n_ccs = int(cfg.scale.n_ccs)

    # 3 siting strategies x 4 early-return thresholds x 2 urgency/detour profiles = 24 configs
    if n_ccs >= 2:
        siting_configs: list[tuple[str, tuple[int, ...] | None]] = [
            ("split_dynamic", None),
            ("split_dynamic", (0, 1)),
            ("split_dynamic", (1, 0)),
        ]
    else:
        siting_configs = [("split_dynamic", None), ("consolidate", None), ("cheapest", None)]

    er_ratios = (0.0, 0.85, 1.05, 1.30)
    urg_detour_pairs = ((5, 0.35), (8, 0.20))

    best_cost = float("inf")
    best_metrics: dict[str, float] = {}
    best_cfg_dict: dict[str, Any] = {}
    all_costs: list[float] = []

    for siting_mode, forced_seq in siting_configs:
        for er in er_ratios:
            for h_urg, dw in urg_detour_pairs:
                env = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=use_worst_case_gamma)
                pol = SharpUrgencyPolicy(
                    cfg,
                    early_return_ratio=er,
                    urgency_horizon_steps=h_urg,
                    detour_weight=dw,
                    siting_mode=siting_mode,
                    forced_ccs_seq=forced_seq,
                )
                metrics = evaluate_episode(env, pol, seed=seed, deterministic=True)
                cost = float(metrics["cum_cost"])
                all_costs.append(cost)
                if cost < best_cost:
                    best_cost = cost
                    best_metrics = metrics
                    best_cfg_dict = {
                        "siting_mode": siting_mode,
                        "forced_ccs_seq": forced_seq,
                        "early_return_ratio": er,
                        "urgency_horizon_steps": h_urg,
                        "detour_weight": dw,
                    }

    return {
        "seed": int(seed),
        "use_worst_case_gamma": bool(use_worst_case_gamma),
        "n_configs": len(all_costs),
        "best_cost": float(best_cost),
        "best_stockouts": float(best_metrics.get("stockouts", 0.0)),
        "best_config": best_cfg_dict,
        "best_metrics": best_metrics,
        "runtime_sec": float(time.perf_counter() - t0),
    }


def evaluate_toy_reference_ladder(
    seed: int = 1000,
    use_worst_case_gamma: bool = True,
) -> dict[str, Any]:
    """Run complete `toy` reference ladder: HiGHS LBs, Hindsight24, SharpUrgency, decoupled, greedy."""
    cfg = get_config("toy", seed=seed)

    env_dec = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=use_worst_case_gamma)
    dec_metrics = evaluate_episode(
        env_dec, DecoupledSitingRoutingPolicy(cfg), seed=seed, deterministic=True
    )

    env_grd = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=use_worst_case_gamma)
    grd_metrics = evaluate_episode(
        env_grd, GreedyNearestNeighborPolicy(cfg), seed=seed, deterministic=True
    )

    env_su = EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=use_worst_case_gamma)
    su_metrics = evaluate_episode(
        env_su, SharpUrgencyPolicy(cfg), seed=seed, deterministic=True
    )

    h24 = compute_hindsight24_oracle(cfg, seed=seed, use_worst_case_gamma=use_worst_case_gamma)
    highs_lb = compute_highs_flow_lb(cfg, seed=seed, use_worst_case_gamma=use_worst_case_gamma)

    dec_cost = float(dec_metrics["cum_cost"])

    def _rel_red(cost: float) -> float:
        return 100.0 * (dec_cost - cost) / max(dec_cost, 1e-6)

    return {
        "seed": int(seed),
        "use_worst_case_gamma": bool(use_worst_case_gamma),
        "decoupled": dec_metrics,
        "greedy": grd_metrics,
        "sharp_urgency": su_metrics,
        "hindsight24": h24,
        "highs_lb": highs_lb,
        "rel_reduction_vs_decoupled_pct": {
            "greedy": _rel_red(float(grd_metrics["cum_cost"])),
            "sharp_urgency": _rel_red(float(su_metrics["cum_cost"])),
            "hindsight24": _rel_red(float(h24["best_cost"])),
        },
    }
