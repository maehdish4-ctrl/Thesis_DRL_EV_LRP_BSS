"""
config.py
=========
Central configuration and locked thesis specifications for the
2E-CL-BSCS-LIRP (Mode 4) EV Battery-Swapping Location-Routing & Inventory model.
Pure Python (no PyTorch).
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BatterySpec:
    """Locked Spec 7B: 4 incompatible battery classes and 4-state pool indices."""

    classes_kwh: tuple[float, float, float, float] = (40.0, 55.0, 82.0, 100.0)
    pack_mass_kg: tuple[float, float, float, float] = (280.0, 360.0, 500.0, 600.0)
    state_names: tuple[str, str, str, str] = ("F", "W", "C", "D")
    num_classes: int = 4
    num_states: int = 4
    soc_operating_min: float = 0.20
    soc_operating_max: float = 0.80
    return_soc_mean: float = 0.45
    return_soc_std: float = 0.15
    charge_rate_kw: float = 50.0
    discharge_rate_kw: float = 40.0
    charge_efficiency: float = 0.92
    discharge_efficiency: float = 0.90
    beta_backup_margin: float = 0.15  # Optimal range [0.10, 0.20] (Zhang et al., 2026)


@dataclass(frozen=True)
class PhysicsSpec:
    """Locked Spec 8B: Longitudinal vehicle motion & nonlinear load-dependent energy model."""

    van_curb_mass_kg: float = 2800.0
    van_battery_kwh: float = 100.0
    gravity_m_s2: float = 9.81
    rolling_resistance_coeff: float = 0.012
    air_density_kg_m3: float = 1.225
    drag_coeff: float = 0.38
    frontal_area_m2: float = 4.2
    drivetrain_efficiency: float = 0.88
    regen_efficiency: float = 0.60  # Hulagu & Celikoglu (2022)
    base_speed_kmh: float = 36.0
    hvac_aux_kw: float = 2.5
    swap_service_time_min: float = 3.0


@dataclass(frozen=True)
class UncertaintySpec:
    """Locked Spec 8A & 8B: Budgeted uncertainty set U_Gamma & analytical stockout chance bound."""

    epsilon_stockout: float = 0.03       # Closed-form Normal/CLT stockout probability (Ai et al., 2026)
    gamma_budget_demand: float = 3.0     # Bertsimas-Sim demand uncertainty budget
    gamma_budget_travel: float = 2.5     # Bertsimas-Sim travel-time uncertainty budget
    demand_dev_ratio: float = 0.25       # Max fractional demand deviation delta_max / nominal
    travel_dev_ratio: float = 0.30       # Max fractional rush-hour travel-time deviation
    rho_traffic_energy: float = 0.75     # Correlation between traffic congestion and energy shock
    use_chance_safety_stock: bool = True  # Toggle analytical R_safe safety buffer (False in Ablation 3)


@dataclass(frozen=True)
class MaskingAndControlSpec:
    """Locked Spec 5A, 8B & 9A: Feasibility masks, SMDP clock & PID-Lagrangian control."""

    alpha_energy_safety: float = 1.20    # Conservative energy-survival lookahead factor (Orfanoudakis et al., 2026)
    van_soc_min: float = 0.10            # Hard minimum propulsion SoC floor
    invalid_logit_mask: float = -1e8     # Exact gradient zeroing logit mask (Huang & Ontanon, 2022)
    enable_self_swap: bool = True        # Spec 5A: Binary van self-swapping at visited BSS
    gamma_discount: float = 1.0          # Finite-horizon event-driven SMDP discount factor
    horizon_hours: float = 24.0
    macro_step_minutes: float = 12.0     # 12-minute macro clock => 120 steps/day
    pid_kp: float = 0.10
    pid_ki: float = 0.02
    pid_kd: float = 0.01
    workload_sigma_limit: float = 0.15   # Target upper bound on fleet workload std-dev sigma(t)

    @property
    def horizon_macro_steps(self) -> int:
        return round((self.horizon_hours * 60.0) / self.macro_step_minutes)


@dataclass(frozen=True)
class NetworkScaleSpec:
    """Network size, zone capture (1B), capacity tiers (2A/2B) & sparse kNN parameters."""

    preset_name: str
    n_ccs: int
    n_bss: int
    n_vans: int
    van_pack_capacity: int
    ccs_init_pool_per_class: int
    bss_slot_tiers: tuple[int, int] = (12, 24)     # Discrete BSS capacity tiers (Spec 2B)
    zone_capture_radius_km: float = 5.0            # Spec 1B distance tolerance (Fang & Li, 2026)
    city_box_km: float = 20.0
    ccs_amortized_capex_daily: float = 450.0       # Spec 2A amortized daily CCS capex ($)
    bss_amortized_capex_daily: float = 50.0        # Spec 2A amortized daily BSS capex ($)
    knn_k: int = 12


@dataclass
class ThesisConfig:
    """Top-level configuration container anchored to Google Drive project root."""

    project_root: str = "/content/drive/MyDrive/Thesis_DRL_EV_LRP_BSS/src/"
    seed: int = 42
    scale: NetworkScaleSpec = field(default_factory=lambda: PRESETS["small"])
    battery: BatterySpec = field(default_factory=BatterySpec)
    physics: PhysicsSpec = field(default_factory=PhysicsSpec)
    uncertainty: UncertaintySpec = field(default_factory=UncertaintySpec)
    control: MaskingAndControlSpec = field(default_factory=MaskingAndControlSpec)

    @property
    def n_total_nodes(self) -> int:
        return self.scale.n_ccs + self.scale.n_bss

    @property
    def horizon_macro_steps(self) -> int:
        return self.control.horizon_macro_steps


PRESETS: dict[str, NetworkScaleSpec] = {
    "toy": NetworkScaleSpec(
        preset_name="toy",
        n_ccs=2,
        n_bss=6,
        n_vans=2,
        van_pack_capacity=6,
        ccs_init_pool_per_class=16,
        city_box_km=12.0,
        knn_k=6,
    ),
    "small": NetworkScaleSpec(
        preset_name="small",
        n_ccs=3,
        n_bss=20,
        n_vans=2,
        van_pack_capacity=10,
        ccs_init_pool_per_class=28,
        city_box_km=18.0,
        knn_k=12,
    ),
    "medium": NetworkScaleSpec(
        preset_name="medium",
        n_ccs=5,
        n_bss=50,
        n_vans=4,
        van_pack_capacity=12,
        ccs_init_pool_per_class=40,
        city_box_km=25.0,
        knn_k=14,
    ),
    "large": NetworkScaleSpec(
        preset_name="large",
        n_ccs=8,
        n_bss=100,
        n_vans=6,
        van_pack_capacity=12,
        ccs_init_pool_per_class=52,
        city_box_km=32.0,
        knn_k=16,
    ),
}


def get_config(preset: str = "small", seed: int | None = None) -> ThesisConfig:
    """Return a validated ThesisConfig for the requested preset ('toy', 'small', 'medium', 'large')."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Available: {list(PRESETS.keys())}")
    cfg = ThesisConfig(scale=PRESETS[preset])
    if seed is not None:
        cfg.seed = int(seed)
    return cfg
