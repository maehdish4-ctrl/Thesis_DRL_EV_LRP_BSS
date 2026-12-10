"""
ppo_agent.py
============
Layer 4: Constrained Maskable PPO Agent for the 2E-CL-BSCS-LIRP (Mode 4) SMDP.

Features:
  - Exact invalid action logit masking (M = -1e8) in float32 prior to Categorical
    sampling / log-prob / entropy (NaN-free under fp16/bf16 AMP; Eq. 3-21).
  - Supports torch.amp.autocast on CUDA with graceful CPU fallback.
  - Undiscounted finite-horizon GAE (gamma = cfg.control.gamma_discount = 1.0; Eq. 3-28a..b).
  - Clipped Maskable PPO loss (Eq. 3-29), reward scaling (1e-3), batch advantage norm,
    gradient norm clipping (max_norm = 1.0), and environment-agnostic checkpoint save/load.
"""

import copy
import os
import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from .config import ThesisConfig
from .graph_encoder import EVBSSActorCritic, extract_obs_tensors
from .mdp_env import EVBatterySwapSMDPEnv

COLAB_CHECKPOINT_DIR = "/content/drive/MyDrive/Thesis_DRL_EV_LRP_BSS/checkpoints"


def masked_categorical_stats(
    raw_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    invalid_value: float = -1e8,
    actions: torch.Tensor | None = None,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    L4: NaN-safe masked Categorical distribution in float32 (Huang & Ontanon, 2022).
    Ensures zero probability and zero gradient on all invalid actions.
    """
    logits_f32 = raw_logits.float()
    mask_bool = valid_mask.bool()
    if not bool(mask_bool.any(dim=-1).all()):
        raise RuntimeError("Invalid mask with zero valid actions encountered!")

    masked_logits = logits_f32.masked_fill(~mask_bool, float(invalid_value))
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = torch.exp(log_probs)
    dist = Categorical(probs=probs)

    if actions is None:
        actions = masked_logits.argmax(dim=-1) if deterministic else dist.sample()

    action_log_prob = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    safe_log_p = log_probs.masked_fill(~mask_bool, 0.0)
    entropy = -(probs * safe_log_p).sum(dim=-1)
    return actions, action_log_prob, entropy


class RolloutBuffer:
    """In-memory trajectory storage for on-policy Maskable PPO updates."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        """Reset all stored trajectory buffers."""
        self.batches: list[dict[str, torch.Tensor]] = []
        self.actions: list[int] = []
        self.log_probs: list[float] = []
        self.values: list[float] = []
        self.rewards: list[float] = []
        self.dones: list[bool] = []

    def add(
        self,
        obs_tensors: dict[str, torch.Tensor],
        action: int,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
    ) -> None:
        """Append a single SMDP transition into the rollout buffer."""
        self.batches.append({k: v.detach().cpu() for k, v in obs_tensors.items()})
        self.actions.append(int(action))
        self.log_probs.append(float(log_prob))
        self.values.append(float(value))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))

    def __len__(self) -> int:
        return len(self.actions)


class MaskablePPOAgent:
    """Constrained Maskable PPO trainer with AMP, GAE (gamma=1.0), and checkpointing."""

    def __init__(
        self,
        cfg: ThesisConfig,
        lr: float = 3e-4,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        gae_lambda: float = 0.95,
        max_grad_norm: float = 1.0,
        device: str | None = None,
        checkpoint_dir: str | None = None,
    ):
        self.cfg = cfg
        self.clip_eps = clip_eps
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.gae_lambda = gae_lambda
        self.max_grad_norm = max_grad_norm
        self.gamma = float(cfg.control.gamma_discount)
        self.invalid_logit_mask = float(cfg.control.invalid_logit_mask)

        if checkpoint_dir is not None:
            self.checkpoint_dir = checkpoint_dir
        elif os.path.exists("/content/drive/MyDrive"):
            self.checkpoint_dir = COLAB_CHECKPOINT_DIR
        else:
            self.checkpoint_dir = "checkpoints"

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.use_amp = self.device.type == "cuda"
        self.amp_dtype = (
            torch.bfloat16
            if (self.use_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=(self.amp_dtype == torch.float16))
            if self.use_amp
            else None
        )

        self.policy = EVBSSActorCritic(d_h=128, n_heads=8, d_ff=256, n_layers=3).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr, eps=1e-5)
        self.buffer = RolloutBuffer()

    @torch.no_grad()
    def select_action(
        self,
        obs: dict[str, Any],
        inst: dict[str, Any],
        deterministic: bool = False,
    ) -> tuple[int, float, float, dict[str, torch.Tensor]]:
        """Select a valid node action using float32 masked Categorical distribution."""
        self.policy.eval()
        obs_tensors = extract_obs_tensors(obs, inst, self.cfg, self.device)
        with torch.amp.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            raw_logits, value = self.policy(obs_tensors)

        if not torch.isfinite(raw_logits).all() or not torch.isfinite(value).all():
            raise AssertionError("Non-finite logits or value detected during action selection!")

        action_t, log_prob_t, _ = masked_categorical_stats(
            raw_logits=raw_logits,
            valid_mask=obs_tensors["valid_mask"],
            invalid_value=self.invalid_logit_mask,
            deterministic=deterministic,
        )
        return (
            int(action_t.item()),
            float(log_prob_t.item()),
            float(value.squeeze().item()),
            obs_tensors,
        )

    def collect_rollout(
        self,
        env: EVBatterySwapSMDPEnv,
        n_episodes: int = 2,
        seed_start: int = 42,
        reward_scale: float = 1e-3,
    ) -> dict[str, float]:
        """Collect `n_episodes` full SMDP trajectories into the rollout buffer."""
        self.buffer.clear()
        ep_returns: list[float] = []
        ep_costs: list[float] = []
        max_sigmas: list[float] = []
        soc_violations = 0

        for ep in range(n_episodes):
            obs = env.reset(seed=seed_start + ep)
            done = False
            ep_ret = 0.0
            ep_max_sigma = 0.0
            info: dict[str, Any] = {"cum_cost": 0.0, "sigma_t": 0.0}
            while not done:
                action, log_p, val, obs_t = self.select_action(obs, env.inst, deterministic=False)
                try:
                    next_obs, reward, done, info = env.step(action)
                except AssertionError as exc:
                    if "Energy survival violated" not in str(exc):
                        raise
                    soc_violations += 1
                    rem_cost = 0.0
                    if hasattr(env, "advance_remaining_horizon"):
                        horizon_min = self.cfg.control.horizon_hours * 60.0
                        rem_cost, _ = env.advance_remaining_horizon(horizon_min)
                    penalty = float(rem_cost) + 500.0
                    reward = -penalty
                    done = True
                    info = {
                        "cum_cost": float(info.get("cum_cost", 0.0)) + penalty,
                        "sigma_t": float(info.get("sigma_t", 0.0)),
                    }
                    next_obs = obs
                scaled_r = float(reward) * reward_scale
                self.buffer.add(obs_t, action, log_p, val, scaled_r, done)
                ep_ret += reward
                ep_max_sigma = max(ep_max_sigma, float(info["sigma_t"]))
                obs = next_obs
            ep_returns.append(ep_ret)
            ep_costs.append(float(info["cum_cost"]))
            max_sigmas.append(ep_max_sigma)

        return {
            "mean_return": float(np.mean(ep_returns)),
            "mean_cost": float(np.mean(ep_costs)),
            "max_sigma_t": float(np.max(max_sigmas)),
            "num_steps": float(len(self.buffer)),
            "soc_violations": float(soc_violations),
        }

    def _compute_gae(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Generalized Advantage Estimation with gamma = cfg.control.gamma_discount (1.0)."""
        T = len(self.buffer)
        advantages = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(T)):
            next_non_term = 0.0 if self.buffer.dones[t] else 1.0
            next_val = (
                0.0 if (t == T - 1 or self.buffer.dones[t]) else self.buffer.values[t + 1]
            )
            delta = (
                self.buffer.rewards[t]
                + self.gamma * next_val * next_non_term
                - self.buffer.values[t]
            )
            last_gae = delta + self.gamma * self.gae_lambda * next_non_term * last_gae
            advantages[t] = last_gae
        returns = advantages + np.asarray(self.buffer.values, dtype=np.float32)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        if adv_t.numel() > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)
        return adv_t, ret_t

    def update(
        self,
        ppo_epochs: int = 3,
        mini_batch_size: int = 32,
        target_kl: float | None = 0.03,
    ) -> dict[str, float]:
        """Run clipped Maskable PPO updates (Eq. 3-29) with Huber value loss & KL early stop."""
        T = len(self.buffer)
        if T == 0:
            raise RuntimeError("RolloutBuffer is empty; call collect_rollout() first.")

        self.policy.train()
        advantages, returns = self._compute_gae()
        old_actions = torch.as_tensor(self.buffer.actions, dtype=torch.long, device=self.device)
        old_log_probs = torch.as_tensor(
            self.buffer.log_probs, dtype=torch.float32, device=self.device
        )

        keys = list(self.buffer.batches[0].keys())
        full_batch = {
            k: torch.cat([b[k] for b in self.buffer.batches], dim=0).to(self.device)
            for k in keys
        }

        total_pi_loss, total_v_loss, total_ent, total_kl = 0.0, 0.0, 0.0, 0.0
        n_updates = 0

        for _ in range(ppo_epochs):
            perm = torch.randperm(T, device=self.device)
            epoch_kl_sum = 0.0
            epoch_mb = 0
            for start in range(0, T, mini_batch_size):
                idx = perm[start : start + mini_batch_size]
                mb = {k: v[idx] for k, v in full_batch.items()}
                mb_actions = old_actions[idx]
                mb_old_lp = old_log_probs[idx]
                mb_adv = advantages[idx]
                mb_ret = returns[idx]

                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                ):
                    raw_logits, values = self.policy(mb)

                _, new_lp, entropy = masked_categorical_stats(
                    raw_logits=raw_logits,
                    valid_mask=mb["valid_mask"],
                    invalid_value=self.invalid_logit_mask,
                    actions=mb_actions,
                )
                values_f32 = values.float().squeeze(-1)

                log_ratio = (new_lp - mb_old_lp).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                pi_loss = -torch.min(surr1, surr2).mean()
                v_loss = F.smooth_l1_loss(values_f32, mb_ret, beta=1.0)
                ent_loss = entropy.mean()
                loss = pi_loss + self.vf_coef * v_loss - self.ent_coef * ent_loss

                if not torch.isfinite(loss):
                    raise AssertionError(f"Non-finite PPO loss detected: {loss.item()}")

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                    self.optimizer.step()

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                total_pi_loss += float(pi_loss.item())
                total_v_loss += float(v_loss.item())
                total_ent += float(ent_loss.item())
                total_kl += approx_kl
                epoch_kl_sum += approx_kl
                epoch_mb += 1
                n_updates += 1

            if target_kl is not None and epoch_mb > 0 and (epoch_kl_sum / epoch_mb) > target_kl:
                break

        denom = max(n_updates, 1)
        return {
            "policy_loss": total_pi_loss / denom,
            "value_loss": total_v_loss / denom,
            "entropy": total_ent / denom,
            "approx_kl": total_kl / denom,
        }

    @classmethod
    def _sanitize_checkpoint_extra(cls, value: Any) -> Any:
        """Ensure checkpoint metadata only contains types loadable under weights_only=True."""
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, os.PathLike):
            return os.fspath(value)
        if value is None or isinstance(value, (bool, int, float, str, bytes, torch.Tensor)):
            return value
        if isinstance(value, dict):
            return {
                str(k): cls._sanitize_checkpoint_extra(v)
                for k, v in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [cls._sanitize_checkpoint_extra(v) for v in value]
        raise TypeError(
            f"Unsupported checkpoint metadata type {type(value).__name__!r} for weights_only=True."
        )

    def save_checkpoint(
        self, filename: str = "ppo_latest.pt", extra: dict[str, Any] | None = None
    ) -> str:
        """Save policy, optimizer, and scaler states atomically with weights_only-safe metadata."""
        safe_extra = self._sanitize_checkpoint_extra(extra or {})
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        path = os.path.join(self.checkpoint_dir, filename)
        tmp_path = f"{path}.tmp.{os.getpid()}"
        payload = {
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict() if self.scaler is not None else None,
            "extra": safe_extra,
        }
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
        return path

    @staticmethod
    def _require_patched_torch_for_weights_only() -> None:
        """Reject PyTorch < 2.6.0 (CVE-2025-32434) before restricted checkpoint loading."""
        match = re.match(r"^(\d+)\.(\d+)", str(torch.__version__))
        if match is None:
            raise RuntimeError(f"Unrecognized PyTorch version: {torch.__version__!r}")
        major, minor = int(match.group(1)), int(match.group(2))
        if (major, minor) < (2, 6):
            raise RuntimeError(
                f"PyTorch >= 2.6.0 is required for safe weights_only=True loading "
                f"(CVE-2025-32434); found {torch.__version__}."
            )

    def load_checkpoint(self, filename: str = "ppo_latest.pt") -> dict[str, Any]:
        """Load policy, optimizer, and scaler states safely with rollback on failure."""
        self._require_patched_torch_for_weights_only()
        path = os.path.join(self.checkpoint_dir, filename)
        payload = torch.load(path, map_location=self.device, weights_only=True)
        prev_policy = copy.deepcopy(self.policy.state_dict())
        prev_opt = copy.deepcopy(self.optimizer.state_dict())
        prev_scaler = (
            copy.deepcopy(self.scaler.state_dict()) if self.scaler is not None else None
        )
        try:
            self.policy.load_state_dict(payload["policy_state_dict"])
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
            if self.scaler is not None and payload.get("scaler_state_dict") is not None:
                self.scaler.load_state_dict(payload["scaler_state_dict"])
        except BaseException:
            self.policy.load_state_dict(prev_policy)
            self.optimizer.load_state_dict(prev_opt)
            if self.scaler is not None and prev_scaler is not None:
                self.scaler.load_state_dict(prev_scaler)
            raise
        return payload.get("extra", {})
