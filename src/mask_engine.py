"""
mask_engine.py
==============
Layer 3: Six-Rule Dynamic Feasibility & Energy-Survival Masking Engine for
the 2E-CL-BSCS-LIRP (Mode 4) dual-clock SMDP.

Enforces:
  1. M_N: Visited / satisfied BSS and time-window filter (Eq. 3-16).
  2. M_D: Origin CCS lock during routing (stage_I == 0) (Eq. 3-17).
  3. M_M: Van cabin capacity and class-compatible stock availability (Eq. 3-18).
  4. Anti-Self-Loop: Block immediate return to origin CCS on first departure step.
  5. Siting Phase (stage_I == 1): Block all BSSs; allow CCSs with sufficient ready stock F.
  6. Energy Survival (alpha = 1.20) + Binary Van Self-Swapping (5A) (Eq. 3-19..3-20d):
     SoC_van - 1.20 * E_ij >= 0.10 AND safe return to origin CCS either directly
     OR via self-swap when destination BSS holds >= 1 charged pack.

Pure Python + NumPy + SciPy ONLY (NO PyTorch).
"""

from typing import Any

import numpy as np

from .config import ThesisConfig
from .uncertainty_physics import (
    analytical_ccs_safety_stock,
    compute_arc_energy_kwh,
    compute_rush_factor,
)


def apply_logit_mask(
    logits: np.ndarray,
    valid_mask: np.ndarray,
    invalid_value: float = -1e8,
) -> np.ndarray:
    """
    Apply invalid action masking prior to Softmax (Huang & Ontanon, 2022; Eq. 3-21):
    replaces logits where valid_mask is False with invalid_value (-1e8).
    """
    logits_arr = np.asarray(logits)
    mask_arr = np.asarray(valid_mask, dtype=bool)
    if logits_arr.shape != mask_arr.shape:
        raise ValueError(f"Shape mismatch: logits {logits_arr.shape} vs valid_mask {mask_arr.shape}")
    return np.where(mask_arr, logits_arr, np.asarray(invalid_value, dtype=logits_arr.dtype))


def compute_energy_survival_and_self_swap(
    van_soc: float,
    e_to_target: np.ndarray,
    e_target_to_origin: np.ndarray,
    bss_has_full_pack: np.ndarray,
    cfg: ThesisConfig,
    van_full_soc: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rule 6 (Spec 8B + 5A; Eq. 3-19..3-20d): Conservative energy-survival lookahead mask
    (alpha = 1.20) with binary van self-swapping at visited BSSs.

    Args:
      van_soc:            scalar current propulsion SoC of active van in [0, 1].
      e_to_target:        [N_bss] nominal energy (SoC fraction) from current node to each BSS.
      e_target_to_origin: [N_bss] nominal energy (SoC fraction) from each BSS back to origin CCS.
      bss_has_full_pack:  [N_bss] bool indicating whether each BSS holds >= 1 charged pack.
      cfg:                ThesisConfig.
      van_full_soc:       propulsion SoC immediately after a self-swap (default 1.0).

    Returns:
      feasible_energy:    [N_bss] bool mask of energy-survivable BSS targets.
      requires_self_swap: [N_bss] bool mask indicating binary self-swap (5A) is required.
    """
    alpha = cfg.control.alpha_energy_safety
    soc_min = cfg.control.van_soc_min
    e_ij = np.asarray(e_to_target, dtype=np.float64)
    e_j0 = np.asarray(e_target_to_origin, dtype=np.float64)
    has_full = np.asarray(bss_has_full_pack, dtype=bool)

    can_reach = (van_soc - alpha * e_ij) >= soc_min
    can_return_direct = (van_soc - alpha * (e_ij + e_j0)) >= soc_min

    if cfg.control.enable_self_swap:
        can_return_swap = has_full & ((van_full_soc - alpha * e_j0) >= soc_min)
    else:
        can_return_swap = np.zeros_like(can_reach, dtype=bool)

    feasible_energy = can_reach & (can_return_direct | can_return_swap)
    requires_self_swap = feasible_energy & (~can_return_direct)
    return feasible_energy.astype(bool), requires_self_swap.astype(bool)


def estimate_nominal_arc_energy_soc(
    from_node: int,
    target_nodes: np.ndarray,
    payload_kg: float,
    inst: dict[str, Any],
    cfg: ThesisConfig,
) -> np.ndarray:
    """Compute nominal load-dependent arc energy (SoC fraction, Eq. 3-6) from `from_node`."""
    dists = inst["dist_matrix"][from_node, target_nodes]
    grades = inst["grade_matrix"][from_node, target_nodes]
    speeds = np.full_like(dists, cfg.physics.base_speed_kmh, dtype=np.float32)
    payloads = np.full_like(dists, payload_kg, dtype=np.float32)
    e_kwh = compute_arc_energy_kwh(dists, grades, speeds, payloads, cfg)
    return (e_kwh / cfg.physics.van_battery_kwh).astype(np.float32)


def _estimate_nominal_return_energy_soc(
    from_nodes: np.ndarray,
    origin_node: int,
    payload_kg: float,
    inst: dict[str, Any],
    cfg: ThesisConfig,
) -> np.ndarray:
    """Vectorized nominal arc energy (SoC fraction) from each node in `from_nodes` to `origin_node`."""
    dists = inst["dist_matrix"][from_nodes, origin_node]
    grades = inst["grade_matrix"][from_nodes, origin_node]
    speeds = np.full_like(dists, cfg.physics.base_speed_kmh, dtype=np.float32)
    payloads = np.full_like(dists, payload_kg, dtype=np.float32)
    e_kwh = compute_arc_energy_kwh(dists, grades, speeds, payloads, cfg)
    return (e_kwh / cfg.physics.van_battery_kwh).astype(np.float32)


def compute_action_mask(
    state: dict[str, Any],
    inst: dict[str, Any],
    cfg: ThesisConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the 6-rule dynamic feasibility mask [N_total] (bool) and binary self-swap
    indicator [N_total] (bool) for the currently active van in `state`.
    """
    n_ccs = inst["n_ccs"]
    n_bss = inst["n_bss"]
    n_total = n_ccs + n_bss
    k = int(state["active_van"])
    stage_i = int(state["stage_I"])

    valid_mask = np.zeros(n_total, dtype=bool)
    requires_self_swap = np.zeros(n_total, dtype=bool)

    pool_4state = state["pool_4state"]  # [N_ccs, 4, 4] int32

    # ------------------------------------------------------------------
    # Rule 5: Siting / Hub Selection Phase (stage_I == 1)
    # ------------------------------------------------------------------
    if stage_i == 1:
        ready_f = pool_4state[:, :, 0]  # [N_ccs, 4]
        macro_step = min(int(state["macro_step"]), cfg.horizon_macro_steps - 1)
        if cfg.uncertainty.use_chance_safety_stock:
            mu_cls = inst["demand_mean"][:, :, macro_step].sum(axis=0) / max(n_ccs, 1)
            sig_cls = np.sqrt((inst["demand_std"][:, :, macro_step] ** 2).sum(axis=0)) / max(
                n_ccs, 1
            )
            safety_req = analytical_ccs_safety_stock(
                mu_cls, sig_cls, cfg.uncertainty.epsilon_stockout, cfg.battery.beta_backup_margin
            )
        else:
            safety_req = np.zeros(4, dtype=np.float32)
        ccs_sufficient = ready_f.sum(axis=-1) >= float(safety_req.sum())
        if not np.any(ccs_sufficient):
            ccs_sufficient = ready_f.sum(axis=-1) > 0
        if not np.any(ccs_sufficient):
            ccs_sufficient = np.ones(n_ccs, dtype=bool)
        valid_mask[:n_ccs] = ccs_sufficient
        return valid_mask, requires_self_swap

    # ------------------------------------------------------------------
    # Routing Phase (stage_I == 0)
    # ------------------------------------------------------------------
    origin_ccs = int(state["van_origin_ccs"][k])
    cur_node = int(state["van_node"][k])
    van_soc = float(state["van_soc"][k])
    van_full = state["van_full"][k]       # [4] int32
    van_empty = state["van_empty"][k]     # [4] int32
    van_clock = float(state["van_clock_min"][k])
    steps_since_ccs = int(state["van_steps_since_ccs"][k])

    bss_full = state["bss_full"]                 # [N_bss, 4] int32
    bss_cap = inst["bss_slot_capacity"]          # [N_bss, 4] int32
    raw_visited = state["bss_visited_subtour"]
    bss_visited = raw_visited[k] if raw_visited.ndim == 2 else raw_visited  # [N_bss] bool

    # Rule 2 (M_D, Eq. 3-17): Origin CCS lock — block all CCSs except origin_ccs
    valid_mask[:n_ccs] = False
    valid_mask[origin_ccs] = True

    # Rule 4 (Anti-Self-Loop): Block immediate return to origin_ccs on first step departing CCS
    if cur_node == origin_ccs and steps_since_ccs == 0:
        valid_mask[origin_ccs] = False

    # Evaluate all BSS candidates (indices n_ccs .. n_total - 1)
    bss_indices = np.arange(n_ccs, n_total, dtype=np.int32)
    horizon_min = cfg.control.horizon_hours * 60.0

    # Rule 1 (M_N, Eq. 3-16): Unvisited/unsatisfied BSS and conservative time-window feasibility
    bss_deficit = np.maximum(bss_cap - bss_full, 0)  # [N_bss, 4]
    has_deficit = (bss_deficit.sum(axis=-1) > 0) & (~bss_visited)
    macro_step = min(int(state["macro_step"]), cfg.horizon_macro_steps - 1)
    rush_factor = compute_rush_factor(macro_step, cfg)
    wc_time_mult = rush_factor * (1.45 + cfg.uncertainty.travel_dev_ratio)
    eff_speed_kmh = max(cfg.physics.base_speed_kmh / wc_time_mult, 5.0)
    wc_travel_to_bss = (inst["dist_matrix"][cur_node, bss_indices] / eff_speed_kmh) * 60.0
    wc_travel_back = (inst["dist_matrix"][bss_indices, origin_ccs] / eff_speed_kmh) * 60.0
    within_tw = (
        van_clock + wc_travel_to_bss + cfg.physics.swap_service_time_min + wc_travel_back
    ) <= horizon_min
    m_n_ok = has_deficit & within_tw

    # Rule 3 (M_M, Eq. 3-18): Van cabin capacity & class-compatible stock availability
    deliverable_per_cls = np.minimum(bss_deficit, van_full[None, :])  # [N_bss, 4]
    can_deliver = deliverable_per_cls.sum(axis=-1) > 0
    cur_load = int(van_full.sum() + van_empty.sum())
    cabin_ok = cur_load <= cfg.scale.van_pack_capacity
    m_m_ok = can_deliver & cabin_ok

    # Rule 6: Conservative Energy-Survival Lookahead (alpha = 1.20) + Binary Self-Swap (5A)
    pack_masses = np.asarray(cfg.battery.pack_mass_kg, dtype=np.float64)
    cur_payload_kg = float(np.dot(van_full + van_empty, pack_masses))
    e_to_bss = estimate_nominal_arc_energy_soc(cur_node, bss_indices, cur_payload_kg, inst, cfg)
    e_bss_to_origin = _estimate_nominal_return_energy_soc(
        bss_indices, origin_ccs, cur_payload_kg, inst, cfg
    )

    bss_has_full_pack = bss_full.sum(axis=-1) >= 1
    e_ok, self_swap_bss = compute_energy_survival_and_self_swap(
        van_soc=van_soc,
        e_to_target=e_to_bss,
        e_target_to_origin=e_bss_to_origin,
        bss_has_full_pack=bss_has_full_pack,
        cfg=cfg,
    )

    bss_valid = m_n_ok & m_m_ok & e_ok
    valid_mask[n_ccs:] = bss_valid
    requires_self_swap[n_ccs:] = self_swap_bss & bss_valid

    # Deadlock safety fallback: allow returning to origin_ccs if no BSS is feasible
    if not np.any(valid_mask):
        valid_mask[origin_ccs] = True

    return valid_mask, requires_self_swap
