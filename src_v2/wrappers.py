"""External SMDP wrappers, running PID-Lagrangian controller, and telescoping potential shaping.

Strictly isolated in `src_v2/`: wraps unmodified `src.mdp_env.EVBatterySwapSMDPEnv`
without mutating any file in `src/`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from src.config import ThesisConfig
from src.mdp_env import EVBatterySwapSMDPEnv

__all__ = [
    "RunningPIDLagrangian",
    "TelescopingPotentialShaper",
    "V2SMDPWrapper",
]


class RunningPIDLagrangian:
    """Running PID-Lagrangian dual multiplier mirroring `src/uncertainty_physics.py` (Eq. 3-30).

    Used by off-policy learners (e.g., Candidate C) to dynamically apply the live
    `lambda_pid` penalty onto replay transitions storing `(raw_cost_no_pid, sigma_excess)`.
    """

    def __init__(
        self,
        cfg: ThesisConfig,
        max_lambda: float = 100.0,
    ) -> None:
        self.kp = float(cfg.control.pid_kp)
        self.ki = float(cfg.control.pid_ki)
        self.kd = float(cfg.control.pid_kd)
        self.sigma_limit = float(cfg.control.workload_sigma_limit)
        self.max_lambda = float(max_lambda)
        self.integral: float = 0.0
        self.prev_err: float = 0.0
        self.current_lambda: float = 0.0

    def reset(self) -> None:
        """Reset PID accumulator states."""
        self.integral = 0.0
        self.prev_err = 0.0
        self.current_lambda = 0.0

    def step(self, workload_std: float) -> float:
        """Update dual multiplier lambda_PID(t) from observed workload std-dev sigma(t)."""
        err = float(workload_std) - self.sigma_limit
        self.integral = max(0.0, self.integral + err)
        deriv = max(0.0, err - self.prev_err)
        self.prev_err = err
        lam = max(0.0, self.kp * max(0.0, err) + self.ki * self.integral + self.kd * deriv)
        self.current_lambda = min(lam, self.max_lambda)
        return self.current_lambda

    def update_from_batch(self, sigma_values: np.ndarray | Sequence[float]) -> float:
        """Update dual multiplier from a batch/episode sequence of `sigma_t` values."""
        arr = np.asarray(sigma_values, dtype=np.float64)
        if arr.size == 0:
            return self.current_lambda
        return self.step(float(np.mean(arr)))

    def compute_penalty(self, sigma_excess: Any) -> Any:
        """Compute `current_lambda * sigma_excess * 100.0` (works on float, ndarray, or Tensor)."""
        return self.current_lambda * sigma_excess * 100.0

    def state_dict(self) -> dict[str, float]:
        """Serialize PID controller state for checkpointing."""
        return {
            "integral": self.integral,
            "prev_err": self.prev_err,
            "current_lambda": self.current_lambda,
        }

    def load_state_dict(self, state: dict[str, float]) -> None:
        """Restore PID controller state from checkpoint."""
        self.integral = float(state["integral"])
        self.prev_err = float(state["prev_err"])
        self.current_lambda = float(state["current_lambda"])


class TelescopingPotentialShaper:
    """Algebraic telescoping potential shaper F(s, s') = beta * (gamma * Phi(s') - Phi(s)).

    Potential function (Section 3.0):
        Phi(s) = w1 * sum_{j,c} min(bss_full[j, c], dem_1h[j, c])
               + w2 * sum_{k,c} van_full[k, c]
        Phi(s_term) = 0.0

    For any complete episode, `sum_{t=0}^{T-1} gamma^t F(s_t, s_{t+1}) == -beta * Phi(s_0)`,
    independent of policy actions. Strictly returns 0.0 when `enabled=False` or `beta=0.0`.
    """

    def __init__(
        self,
        cfg: ThesisConfig,
        w1: float = 2.0,
        w2: float = 0.5,
        gamma: float = 1.0,
        beta: float = 1.0,
        enabled: bool = True,
    ) -> None:
        self.cfg = cfg
        self.w1 = float(w1)
        self.w2 = float(w2)
        self.gamma = float(gamma)
        self.beta = float(beta)
        self.enabled = bool(enabled)
        self._steps_1h = max(1, round(60.0 / float(cfg.control.macro_step_minutes)))
        self._cached_inst_id: int | None = None
        self._cached_inst_ref: dict[str, Any] | None = None
        self._cached_dem_1h: np.ndarray | None = None

    def _get_dem_1h(self, inst: dict[str, Any], macro_step: int) -> np.ndarray:
        if (
            self._cached_dem_1h is None
            or id(inst) != self._cached_inst_id
            or inst is not self._cached_inst_ref
        ):
            demand_mean = np.asarray(inst["demand_mean"], dtype=np.float32)
            n_bss, _, h_steps = demand_mean.shape
            csum = np.concatenate(
                [np.zeros((n_bss, 4, 1), dtype=np.float32), np.cumsum(demand_mean, axis=2)],
                axis=2,
            )
            end_idx = np.minimum(np.arange(h_steps) + self._steps_1h, h_steps)
            start_idx = np.arange(h_steps)
            self._cached_dem_1h = (csum[:, :, end_idx] - csum[:, :, start_idx]).astype(np.float32)
            self._cached_inst_id = id(inst)
            self._cached_inst_ref = inst
        h_steps = self._cached_dem_1h.shape[2]
        tau = min(int(macro_step), h_steps - 1)
        return self._cached_dem_1h[:, :, tau]

    def potential(
        self,
        obs: dict[str, Any],
        inst: dict[str, Any],
        done: bool = False,
    ) -> float:
        """Compute Phi(s), strictly 0.0 on terminal states."""
        if done:
            return 0.0
        dem_1h = self._get_dem_1h(inst, int(obs["macro_step"]))
        bss_full = np.asarray(obs["bss_full"], dtype=np.float32)
        van_full = np.asarray(obs["van_full"], dtype=np.float32)
        bss_term = float(np.minimum(bss_full, dem_1h).sum())
        van_term = float(van_full.sum())
        return self.w1 * bss_term + self.w2 * van_term

    def shaping_reward(
        self,
        obs_prev: dict[str, Any],
        obs_next: dict[str, Any],
        inst: dict[str, Any],
        done_next: bool = False,
        beta_override: float | None = None,
    ) -> float:
        """Compute telescoping shaping delta F(s, s') = beta * (gamma * Phi(s') - Phi(s))."""
        if not self.enabled:
            return 0.0
        beta = self.beta if beta_override is None else float(beta_override)
        if beta == 0.0:
            return 0.0
        phi_prev = self.potential(obs_prev, inst, done=False)
        phi_next = self.potential(obs_next, inst, done=done_next)
        return float(beta * (self.gamma * phi_next - phi_prev))

    def set_beta(self, beta: float) -> None:
        """Set shaping scale factor beta."""
        self.beta = float(max(0.0, beta))

    def anneal_beta(
        self,
        progress: float,
        start_anneal: float = 0.5,
        beta_init: float = 1.0,
    ) -> float:
        """Linearly anneal beta from `beta_init` to 0.0 over `[start_anneal, 1.0]`."""
        p = float(np.clip(progress, 0.0, 1.0))
        if p <= start_anneal:
            self.beta = float(beta_init)
        else:
            frac = (1.0 - p) / max(1.0 - start_anneal, 1e-8)
            self.beta = float(beta_init * max(0.0, frac))
        return self.beta


class V2SMDPWrapper:
    """Zero-edit wrapper around `EVBatterySwapSMDPEnv` exposing exact PID decomposition & shaping.

    On every `step(action)`, decomposes `info["step_cost"]` identically to `src/mdp_env.py`:
      - `sigma_t = float(info["sigma_t"])`
      - `sigma_excess = max(0.0, sigma_t - cfg.control.workload_sigma_limit)`
      - `pid_penalty_env = float(info["lambda_pid"]) * sigma_excess * 100.0`
      - `raw_cost_no_pid = float(info["step_cost"]) - pid_penalty_env`
      - `shaping_delta = 0.0` (at eval) or `F(s, s')` (during training with shaper)

    `shaping_delta` is strictly `0.0` whenever `eval_mode=True` or `shaper is None`.
    """

    def __init__(
        self,
        env: EVBatterySwapSMDPEnv,
        shaper: TelescopingPotentialShaper | None = None,
        eval_mode: bool = False,
        add_shaping_to_reward: bool = False,
    ) -> None:
        self._env = env
        self.shaper = shaper
        self.eval_mode = bool(eval_mode)
        self.add_shaping_to_reward = bool(add_shaping_to_reward)
        self._prev_obs: dict[str, Any] | None = None

    def set_eval_mode(self, eval_mode: bool) -> None:
        """Toggle strict evaluation purity (forces shaping_delta == 0.0)."""
        self.eval_mode = bool(eval_mode)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Reset underlying locked SMDP environment."""
        obs = self._env.reset(seed=seed)
        self._prev_obs = obs
        return obs

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Execute one step and attach exact PID decomposition and shaping delta to `info`."""
        if self._prev_obs is None:
            raise RuntimeError("V2SMDPWrapper must be reset before calling step().")

        obs_next, raw_reward, done, info = self._env.step(action)

        sigma_t = float(info["sigma_t"])
        sigma_limit = float(self._env.cfg.control.workload_sigma_limit)
        sigma_excess = max(0.0, sigma_t - sigma_limit)
        pid_penalty_env = float(info["lambda_pid"]) * sigma_excess * 100.0
        raw_cost_no_pid = float(info["step_cost"]) - pid_penalty_env

        if self.eval_mode or self.shaper is None:
            shaping_delta = 0.0
        else:
            shaping_delta = float(
                self.shaper.shaping_reward(
                    self._prev_obs,
                    obs_next,
                    self._env.inst,
                    done_next=done,
                )
            )

        out_info = dict(info)
        out_info["raw_cost_no_pid"] = raw_cost_no_pid
        out_info["sigma_excess"] = sigma_excess
        out_info["pid_penalty_env"] = pid_penalty_env
        out_info["shaping_delta"] = shaping_delta
        out_info["raw_reward"] = float(raw_reward)
        out_info["shaped_reward"] = float(raw_reward) + shaping_delta

        self._prev_obs = obs_next
        ret_reward = (
            float(raw_reward) + shaping_delta
            if (self.add_shaping_to_reward and not self.eval_mode)
            else float(raw_reward)
        )
        return obs_next, ret_reward, done, out_info

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)
