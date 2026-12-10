"""
instance_gen.py
===============
Synthetic urban Mode 4 (CCS + BSS + EV-BDV) instance generator.
Strictly enforces tensor contracts:
  - pool_4state: [N_ccs, 4, 4] (int32)  -> (N_ccs x 4 battery classes x 4 states F, W, C, D)
  - tou_feat:    [horizon_macro_steps, 2] (float32) -> (phi_tau, normalized TOU tariff)
Pure Python + NumPy + SciPy (no PyTorch).
"""

import math
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist

from .config import ThesisConfig

CLASS_DEMAND_SHARES = (0.30, 0.30, 0.25, 0.15)


def cyclical_tou_encoding(tau: np.ndarray, horizon_macro_steps: int) -> np.ndarray:
    """
    Cyclical sinusoidal time encoding preventing RL stagnation under TOU tariffs
    (Xun et al., 2026; Eq. 3-14):
        phi_tau = |sin(pi * tau / H)|
    """
    if horizon_macro_steps <= 0:
        raise ValueError(f"horizon_macro_steps must be positive, got {horizon_macro_steps}")
    tau_f = np.asarray(tau, dtype=np.float64)
    return np.abs(np.sin(math.pi * tau_f / float(horizon_macro_steps))).astype(np.float32)


def build_tou_schedule(cfg: ThesisConfig) -> dict[str, np.ndarray]:
    """
    Build 24-hour 12-minute macro-clock TOU tariff profile and cyclical time features.

    Returns:
      - tou_feat:       [H, 2] float32 -> [phi_tau, normalized_buy_price]
      - tou_buy_price:  [H] float32 ($/kWh)
      - tou_sell_price: [H] float32 ($/kWh, B2G feed-in tariff = 0.85 * buy_price)
    """
    H = cfg.horizon_macro_steps
    tau = np.arange(H, dtype=np.int32)
    hours = (tau * cfg.control.macro_step_minutes) / 60.0

    # 3-tier urban TOU structure: valley (00-07), flat (07-11, 14-18, 22-24), peak (11-14, 18-22)
    buy_price = np.full(H, 0.14, dtype=np.float32)
    valley_mask = (hours >= 0.0) & (hours < 7.0)
    peak_mask = ((hours >= 11.0) & (hours < 14.0)) | ((hours >= 18.0) & (hours < 22.0))
    buy_price[valley_mask] = 0.07
    buy_price[peak_mask] = 0.24

    # B2G sell-back price (85% of buy price)
    sell_price = (0.85 * buy_price).astype(np.float32)

    phi_tau = cyclical_tou_encoding(tau, H)
    price_min, price_max = float(buy_price.min()), float(buy_price.max())
    norm_price = ((buy_price - price_min) / max(price_max - price_min, 1e-6)).astype(np.float32)

    tou_feat = np.stack([phi_tau, norm_price], axis=-1).astype(np.float32)
    if tou_feat.shape != (H, 2) or tou_feat.dtype != np.float32:
        raise AssertionError(f"Invalid tou_feat contract: {tou_feat.shape}, {tou_feat.dtype}")
    return {
        "tou_feat": tou_feat,
        "tou_buy_price": buy_price,
        "tou_sell_price": sell_price,
    }


def generate_instance(cfg: ThesisConfig, seed: int | None = None) -> dict[str, Any]:
    """
    Generate a complete deterministic Mode 4 2E-CL-BSCS-LIRP instance.

    Note on kNN mask:
      `knn_mask` [N_total, k] (int64) stores the k nearest distinct non-self neighbors
      for each node; Layer 4 `build_sparse_knn_attn_mask` additionally unblocks
      mandatory diagonal self-loops (i, i) so every node attends to itself plus k neighbors.
    """
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    n_ccs = cfg.scale.n_ccs
    n_bss = cfg.scale.n_bss
    n_total = n_ccs + n_bss
    n_cls = cfg.battery.num_classes
    n_states = cfg.battery.num_states
    H = cfg.horizon_macro_steps
    box = cfg.scale.city_box_km

    # 1. Spatial layout: CCSs on suburban ring, BSSs in urban core
    angles = np.linspace(0.0, 2.0 * math.pi, n_ccs, endpoint=False) + rng.uniform(-0.2, 0.2, size=n_ccs)
    radii_ccs = rng.uniform(0.38 * box, 0.48 * box, size=n_ccs)
    center = np.array([0.5 * box, 0.5 * box], dtype=np.float32)
    coords_ccs = np.stack(
        [center[0] + radii_ccs * np.cos(angles), center[1] + radii_ccs * np.sin(angles)],
        axis=-1,
    ).astype(np.float32)
    coords_bss = rng.uniform(0.12 * box, 0.88 * box, size=(n_bss, 2)).astype(np.float32)
    coords_all = np.concatenate([coords_ccs, coords_bss], axis=0).astype(np.float32)

    # 2. Asymmetric road distance matrix (km) & antisymmetric elevation grade matrix
    euclid = cdist(coords_all, coords_all, metric="euclidean").astype(np.float32)
    circuity = rng.uniform(1.08, 1.28, size=(n_total, n_total)).astype(np.float32)
    np.fill_diagonal(circuity, 0.0)
    dist_matrix = (euclid * circuity).astype(np.float32)

    elevations_km = rng.uniform(0.0, 0.12, size=n_total).astype(np.float32)
    safe_dist = np.maximum(dist_matrix, 1e-3)
    grade_matrix = np.clip(
        (elevations_km[None, :] - elevations_km[:, None]) / safe_dist, -0.05, 0.05
    ).astype(np.float32)
    np.fill_diagonal(grade_matrix, 0.0)

    # 3. Spec 1B: Zone-based distance-tolerance coverage matrix (<= 5.0 km)
    bss_dist = dist_matrix[n_ccs:, n_ccs:]
    zone_coverage_mask = bss_dist <= cfg.scale.zone_capture_radius_km

    # 4. Spec 2A + 2B: Amortized daily capex & discrete BSS capacity tiers
    ccs_capex = (cfg.scale.ccs_amortized_capex_daily * rng.uniform(0.90, 1.15, size=n_ccs)).astype(
        np.float32
    )
    tier_idx = rng.integers(0, len(cfg.scale.bss_slot_tiers), size=n_bss, dtype=np.int32)
    tiers_arr = np.array(cfg.scale.bss_slot_tiers, dtype=np.int32)
    bss_total_slots = tiers_arr[tier_idx]
    bss_capex = (cfg.scale.bss_amortized_capex_daily * (1.0 + 0.45 * tier_idx)).astype(np.float32)

    # Split BSS rack capacity across 4 incompatible battery classes while preserving exact tier total
    class_shares = np.array(CLASS_DEMAND_SHARES, dtype=np.float64)
    raw_slots = bss_total_slots[:, None] * class_shares[None, :]
    bss_slot_capacity = np.maximum(1, np.floor(raw_slots).astype(np.int32))
    for j in range(n_bss):
        diff = int(bss_total_slots[j] - bss_slot_capacity[j].sum())
        if diff > 0:
            remainders = raw_slots[j] - np.floor(raw_slots[j])
            for c_idx in np.argsort(-remainders)[:diff]:
                bss_slot_capacity[j, int(c_idx)] += 1
        elif diff < 0:
            for c_idx in np.argsort(raw_slots[j] - bss_slot_capacity[j]):
                if diff == 0:
                    break
                if bss_slot_capacity[j, int(c_idx)] > 1:
                    bss_slot_capacity[j, int(c_idx)] -= 1
                    diff += 1
    bss_init_full = np.maximum(1, np.floor(0.65 * bss_slot_capacity)).astype(np.int32)
    bss_init_empty = (bss_slot_capacity - bss_init_full).astype(np.int32)

    # 5. Spec 7B: Exact 4-state CCS battery pool [N_ccs, 4, 4] (int32) -> (F, W, C, D)
    pool_4state = np.zeros((n_ccs, n_cls, n_states), dtype=np.int32)
    base_pool = cfg.scale.ccs_init_pool_per_class
    for i in range(n_ccs):
        for c in range(n_cls):
            total_ic = round(float(base_pool * (0.85 + 0.30 * class_shares[c] / 0.25)))
            n_f = round(0.55 * total_ic)
            n_w = round(0.20 * total_ic)
            n_c = round(0.15 * total_ic)
            n_d = total_ic - (n_f + n_w + n_c)
            pool_4state[i, c, :] = [n_f, n_w, n_c, n_d]
    if pool_4state.shape != (n_ccs, 4, 4) or pool_4state.dtype != np.int32:
        raise AssertionError(f"Invalid pool_4state contract: {pool_4state.shape}, {pool_4state.dtype}")
    ccs_pool_total = pool_4state.sum(axis=-1).astype(np.int32)

    # 6. Macro TOU features [H, 2] (float32)
    tou_bundle = build_tou_schedule(cfg)

    # 7. Spatiotemporal multi-class swapping demand mean & std [N_bss, 4, H]
    hours = (np.arange(H) * cfg.control.macro_step_minutes) / 60.0
    diurnal_wave = (
        0.55
        + 0.70 * np.exp(-0.5 * ((hours - 9.0) / 2.2) ** 2)
        + 0.85 * np.exp(-0.5 * ((hours - 18.5) / 2.5) ** 2)
    ).astype(np.float32)
    bss_activity = rng.uniform(0.6, 1.4, size=n_bss).astype(np.float32)
    demand_mean = (
        bss_activity[:, None, None]
        * class_shares.astype(np.float32)[None, :, None]
        * diurnal_wave[None, None, :]
        * 1.8
    ).astype(np.float32)
    demand_std = (0.25 * demand_mean + 0.05).astype(np.float32)

    # 8. Sparse kNN neighbor indices [N_total, k] (int64) for Colab efficiency
    k = min(cfg.scale.knn_k, n_total - 1)
    dist_no_self = dist_matrix.copy()
    np.fill_diagonal(dist_no_self, np.inf)
    knn_mask = np.argsort(dist_no_self, axis=-1)[:, :k].astype(np.int64)

    # 9. Spec 4/6B: Origin CCS lock for K vans
    van_origin_ccs = (np.arange(cfg.scale.n_vans, dtype=np.int32) % n_ccs).astype(np.int32)

    return {
        "n_ccs": n_ccs,
        "n_bss": n_bss,
        "n_vans": cfg.scale.n_vans,
        "coords_ccs": coords_ccs,
        "coords_bss": coords_bss,
        "coords_all": coords_all,
        "dist_matrix": dist_matrix,
        "grade_matrix": grade_matrix,
        "zone_coverage_mask": zone_coverage_mask,
        "ccs_amortized_capex": ccs_capex,
        "bss_amortized_capex": bss_capex,
        "bss_capacity_tiers": tier_idx,
        "bss_slot_capacity": bss_slot_capacity,
        "bss_init_full": bss_init_full,
        "bss_init_empty": bss_init_empty,
        "pool_4state": pool_4state,
        "ccs_pool_total": ccs_pool_total,
        "tou_feat": tou_bundle["tou_feat"],
        "tou_buy_price": tou_bundle["tou_buy_price"],
        "tou_sell_price": tou_bundle["tou_sell_price"],
        "demand_mean": demand_mean,
        "demand_std": demand_std,
        "knn_mask": knn_mask,
        "van_origin_ccs": van_origin_ccs,
    }
