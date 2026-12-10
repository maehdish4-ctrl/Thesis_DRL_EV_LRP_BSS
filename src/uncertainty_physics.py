"""
uncertainty_physics.py
======================
Layer 2: Distribution-Free Uncertainty (Bertsimas-Sim U_Gamma),
Analytical Stockout Chance Bounds (epsilon = 0.03), Nonlinear Load-Dependent
EV Energy Physics (with regenerative braking), 4-State CCS Battery Pool
Conservation Dynamics, and PID-Lagrangian Fleet Workload Controller.
Pure Python + NumPy + SciPy (no PyTorch).
"""

import math

import numpy as np
from scipy.stats import norm

from .config import ThesisConfig


# ---------------------------------------------------------------------------
# 1. Spec 8A: Analytical Stockout Chance Bound (Ai et al., 2026)
# ---------------------------------------------------------------------------
def analytical_reorder_point(mu: float, sigma: float, epsilon: float = 0.03) -> float:
    """
    Closed-form Normal/CLT stockout chance constraint (Eq. 3-10):
        P(D > r*) <= epsilon  ==>  r* = mu + Phi^{-1}(1 - epsilon) * sigma
    For mu=20, sigma=4, epsilon=0.03 => r* = 27.5232 (matches 27.52 within 1e-2).
    """
    if not (0.0 < epsilon < 0.5):
        raise ValueError(f"epsilon must lie in (0, 0.5), got {epsilon}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")
    z_eps = float(norm.ppf(1.0 - epsilon))
    return float(mu + z_eps * sigma)


def analytical_ccs_safety_stock(
    mu_lead: np.ndarray,
    sigma_lead: np.ndarray,
    epsilon: float = 0.03,
    beta_backup_margin: float = 0.15,
) -> np.ndarray:
    """
    Vectorized CCS safety stock (Eq. 3-11) combining CLT chance bound (Ai et al., 2026)
    and minimum backup margin F_it >= mu_lead * (1 + beta) (Zhang et al., 2026).
    """
    if not (0.0 < epsilon < 0.5):
        raise ValueError(f"epsilon must lie in (0, 0.5), got {epsilon}")
    if beta_backup_margin < 0.0:
        raise ValueError(f"beta_backup_margin must be non-negative, got {beta_backup_margin}")
    z_eps = float(norm.ppf(1.0 - epsilon))
    mu_arr = np.asarray(mu_lead, dtype=np.float64)
    sig_arr = np.asarray(sigma_lead, dtype=np.float64)
    chance_bound = mu_arr + z_eps * sig_arr
    margin_bound = mu_arr * (1.0 + beta_backup_margin)
    return np.maximum(chance_bound, margin_bound).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Spec 8A: Bertsimas-Sim Budgeted Uncertainty Set U_Gamma (Eq. 3-9)
# ---------------------------------------------------------------------------
def apply_budgeted_uncertainty(
    nominal: np.ndarray,
    delta_max: np.ndarray,
    gamma_budget: float,
) -> np.ndarray:
    """
    Worst-case realization over the Bertsimas-Sim budgeted uncertainty set (Eq. 3-9):
        U_Gamma = { d_i = d_bar_i + xi_i * delta_i : 0 <= xi_i <= 1, sum_i xi_i <= Gamma }
    Allocates full perturbation (xi = 1) to the floor(Gamma) largest delta_max entries
    and fractional perturbation (Gamma - floor(Gamma)) to the next largest entry.
    """
    nom = np.asarray(nominal, dtype=np.float64)
    dmax = np.asarray(delta_max, dtype=np.float64)
    if nom.shape != dmax.shape:
        raise ValueError(f"Shape mismatch: nominal {nom.shape} vs delta_max {dmax.shape}")

    flat_nom = nom.ravel().copy()
    flat_dmax = np.maximum(dmax.ravel(), 0.0)
    n = flat_nom.size
    g = float(np.clip(gamma_budget, 0.0, float(n)))

    order = np.argsort(-flat_dmax)
    full_k = math.floor(g)
    frac = g - full_k

    if full_k > 0:
        flat_nom[order[:full_k]] += flat_dmax[order[:full_k]]
    if frac > 1e-12 and full_k < n:
        flat_nom[order[full_k]] += frac * flat_dmax[order[full_k]]

    out_dtype = nominal.dtype if hasattr(nominal, "dtype") else np.float32
    return flat_nom.reshape(nom.shape).astype(out_dtype)


# ---------------------------------------------------------------------------
# 3. Spec 8B: Nonlinear Load-Dependent Energy Physics & Correlated Travel Time
# ---------------------------------------------------------------------------
def compute_arc_energy_kwh(
    dist_km: np.ndarray,
    grade: np.ndarray,
    speed_kmh: np.ndarray,
    payload_kg: np.ndarray,
    cfg: ThesisConfig,
) -> np.ndarray:
    """
    Physics-based longitudinal motion energy consumption with regenerative braking
    (Hulagu & Celikoglu, 2022; Rave & Fontaine, 2025; Eq. 3-1 to Eq. 3-5):
        m_tot = m_curb + payload_kg
        F_trac = m_tot * g * (C_r * cos(theta) + sin(theta)) + 0.5 * rho * C_d * A * v^2
        E_mech (kWh) = F_trac * (1000 * d_km) / 3.6e6
        E_bat = E_mech / eta_driv        if E_mech >= 0
              = E_mech * eta_reg         if E_mech < 0
        E_arc = max(E_bat + P_aux * t_hr, 0.0)
    """
    p = cfg.physics
    d_km = np.asarray(dist_km, dtype=np.float64)
    d_m = d_km * 1000.0
    sin_theta = np.clip(np.asarray(grade, dtype=np.float64), -0.15, 0.15)
    cos_theta = np.sqrt(np.maximum(1.0 - sin_theta**2, 0.0))
    speed_arr = np.asarray(speed_kmh, dtype=np.float64)
    v_ms = np.maximum(speed_arr / 3.6, 1.0)
    total_mass = p.van_curb_mass_kg + np.asarray(payload_kg, dtype=np.float64)

    f_roll = total_mass * p.gravity_m_s2 * p.rolling_resistance_coeff * cos_theta
    f_grade = total_mass * p.gravity_m_s2 * sin_theta
    f_aero = 0.5 * p.air_density_kg_m3 * p.drag_coeff * p.frontal_area_m2 * (v_ms**2)

    e_mech_kwh = (f_roll + f_grade + f_aero) * d_m / 3.6e6
    e_tractive_kwh = np.where(
        e_mech_kwh >= 0.0,
        e_mech_kwh / p.drivetrain_efficiency,
        e_mech_kwh * p.regen_efficiency,
    )
    t_hr = d_km / np.maximum(speed_arr, 3.6)
    e_aux_kwh = p.hvac_aux_kw * t_hr
    return np.maximum(e_tractive_kwh + e_aux_kwh, 0.0).astype(np.float32)


def compute_rush_factor(macro_step: int, cfg: ThesisConfig) -> float:
    """Compute bimodal rush-hour traffic multiplier f_rush(h) (Eq. 3-7)."""
    hour = (macro_step * cfg.control.macro_step_minutes) / 60.0
    return float(
        1.0
        + 0.35 * math.exp(-0.5 * ((hour - 8.5) / 1.5) ** 2)
        + 0.45 * math.exp(-0.5 * ((hour - 18.0) / 1.8) ** 2)
    )


def sample_correlated_travel_and_energy(
    dist_km: np.ndarray,
    grade: np.ndarray,
    payload_kg: np.ndarray,
    macro_step: int,
    cfg: ThesisConfig,
    rng: np.random.Generator,
    apply_worst_case_gamma: bool = False,
    travel_gamma_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Correlated rush-hour travel time (minutes) and nonlinear load-dependent energy (SoC fraction)
    matching Eq. 3-6, Eq. 3-7, and Eq. 3-8a/b:
      - Bimodal rush-hour wave f_rush(h) peaking at h=8.5 (0.35) and h=18.0 (0.45)
      - Correlated Cholesky shocks (rho = 0.75) clipped to [0.75, 1.45] and [0.80, 1.40]
      - Optional Bertsimas-Sim U_Gamma worst-case travel-time shock
    """
    rush_factor = compute_rush_factor(macro_step, cfg)
    nominal_speed_kmh = cfg.physics.base_speed_kmh / rush_factor
    dist_arr = np.asarray(dist_km, dtype=np.float64)
    nominal_time_min = (dist_arr / max(nominal_speed_kmh, 5.0)) * 60.0

    # Common congestion shock z_c induces positive correlation between travel time and energy draw
    z_common = rng.normal(0.0, 1.0, size=nominal_time_min.shape)
    z_indep = rng.normal(0.0, 1.0, size=nominal_time_min.shape)
    rho = cfg.uncertainty.rho_traffic_energy
    travel_noise = np.clip(1.0 + 0.12 * z_common, 0.75, 1.45)
    travel_time_min = nominal_time_min * travel_noise

    if apply_worst_case_gamma:
        gamma_t = (
            cfg.uncertainty.gamma_budget_travel
            if travel_gamma_override is None
            else float(travel_gamma_override)
        )
        if gamma_t > 0.0:
            delta_t = cfg.uncertainty.travel_dev_ratio * nominal_time_min
            travel_time_min = apply_budgeted_uncertainty(travel_time_min, delta_t, gamma_t)

    eff_speed_kmh = np.where(
        dist_arr > 1e-6,
        dist_arr / np.maximum(travel_time_min / 60.0, 1e-4),
        nominal_speed_kmh,
    )
    base_energy_kwh = compute_arc_energy_kwh(dist_arr, grade, eff_speed_kmh, payload_kg, cfg)
    corr_energy_mult = np.clip(
        1.0 + 0.10 * (rho * z_common + math.sqrt(max(1.0 - rho**2, 0.0)) * z_indep),
        0.80,
        1.40,
    )
    energy_soc_frac = (base_energy_kwh * corr_energy_mult) / cfg.physics.van_battery_kwh
    return travel_time_min.astype(np.float32), energy_soc_frac.astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Spec 7B: Exact 4-State CCS Battery Pool Transition (F, W, C, D)
# ---------------------------------------------------------------------------
def step_ccs_four_state_pool(
    pool_4state: np.ndarray,
    req_w_to_c: np.ndarray,
    req_f_to_d: np.ndarray,
    charge_finish_rate: float = 0.25,
    b2g_finish_rate: float = 0.50,
) -> np.ndarray:
    """
    Execute one 12-minute macro-clock transition on CCS 4-state battery pool [N_ccs, 4, 4] (int32)
    per Eq. 3-12a..d and Eq. 3-13:
      State 0 (F): Full / Ready
      State 1 (W): Waiting / Depleted
      State 2 (C): Charging (G2B)
      State 3 (D): Discharging (B2G)

    Strictly enforces:
      - Non-negativity across all 4 states
      - Integer-valued state counts (int32)
      - Exact mass conservation: sum_{s in {F,W,C,D}} pool'[i, c, s] == sum_s pool[i, c, s]
    """
    if pool_4state.ndim != 3 or pool_4state.shape[1:] != (4, 4):
        raise ValueError(f"Expected pool_4state shape [N_ccs, 4, 4], got {pool_4state.shape}")
    if pool_4state.dtype != np.int32:
        raise TypeError(f"Expected pool_4state dtype int32, got {pool_4state.dtype}")

    f_cnt = pool_4state[:, :, 0]
    w_cnt = pool_4state[:, :, 1]
    c_cnt = pool_4state[:, :, 2]
    d_cnt = pool_4state[:, :, 3]

    # Completed charging transitions (C -> F) and completed B2G discharges (D -> W)
    c_to_f = np.floor(c_cnt * charge_finish_rate).astype(np.int32)
    d_to_w = np.floor(d_cnt * b2g_finish_rate).astype(np.int32)

    # New charging starts (W -> C) and new B2G starts (F -> D), clipped to available pool
    w_to_c = np.clip(np.asarray(req_w_to_c, dtype=np.int32), 0, w_cnt)
    f_to_d = np.clip(np.asarray(req_f_to_d, dtype=np.int32), 0, f_cnt)

    new_pool = np.empty_like(pool_4state, dtype=np.int32)
    new_pool[:, :, 0] = f_cnt + c_to_f - f_to_d
    new_pool[:, :, 1] = w_cnt + d_to_w - w_to_c
    new_pool[:, :, 2] = c_cnt - c_to_f + w_to_c
    new_pool[:, :, 3] = d_cnt - d_to_w + f_to_d

    if (new_pool < 0).any():
        raise AssertionError("Negative battery count produced in 4-state transition!")
    if not np.array_equal(new_pool.sum(axis=-1), pool_4state.sum(axis=-1)):
        raise AssertionError("4-state mass conservation (F + W + C + D = const) violated!")
    return new_pool


# ---------------------------------------------------------------------------
# 5. Spec 9A: PID-Lagrangian Fleet Workload Balance Controller (Eq. 3-30)
# ---------------------------------------------------------------------------
class PIDLagrangianController:
    """
    Soft PID-Lagrangian dual multiplier for multi-van workload balance (Eq. 3-30):
        e_t = sigma(t) - sigma_limit
        I_t = max(0, I_{t-1} + e_t)
        D_t = max(0, e_t - e_{t-1})
        lambda_t = max(0, K_p * max(0, e_t) + K_i * I_t + K_d * D_t)
    """

    def __init__(self, cfg: ThesisConfig):
        self.kp = cfg.control.pid_kp
        self.ki = cfg.control.pid_ki
        self.kd = cfg.control.pid_kd
        self.sigma_limit = cfg.control.workload_sigma_limit
        self.integral = 0.0
        self.prev_err = 0.0

    def reset(self) -> None:
        """Reset integral and previous-error states between episodes."""
        self.integral = 0.0
        self.prev_err = 0.0

    def step(self, workload_std: float) -> float:
        """Update dual multiplier lambda_PID(t) given current workload std-dev sigma(t)."""
        err = float(workload_std) - self.sigma_limit
        self.integral = max(0.0, self.integral + err)
        deriv = max(0.0, err - self.prev_err)
        self.prev_err = err
        return max(0.0, self.kp * max(0.0, err) + self.ki * self.integral + self.kd * deriv)
