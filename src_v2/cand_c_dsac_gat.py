"""Candidate C: ResEdgeGCN + Sigmoid-Gated GAT + Dual-Timescale Masked Discrete-SAC.

Strictly isolated in `src_v2/`: zero edits to `src/`, zero `InstanceNorm1d`/`BatchNorm`/`LayerNorm`,
dynamic `PID-Lagrangian` reward reconstruction in replay (NEVER frozen stale dual multipliers),
and drop-in compatibility with `src/baselines.py:evaluate_episode`.

Exact verified parameter budget (`d = 64`, `H = 2` GAT heads):
  - `SigmoidGatedResEdgeGAT`:       51,212 params per instance (0 norm layers)
  - `DualTimescaleMaskedActor`:     84,390 params (encoder 51,212 + heads 33,178)
  - `DualTimescaleMaskedDuelingQ`: 109,224 params (encoder 51,212 + V 24,834 + A 33,178)
  - Trainable total (`Actor + Q1 + Q2`): 302,838 params
  - Frozen EMA targets (`Q1_tgt + Q2_tgt`): 218,448 params
"""

from __future__ import annotations

import copy
import math
from collections import OrderedDict
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.config import ThesisConfig
from src.mdp_env import EVBatterySwapSMDPEnv
from src_v2.features import (
    StatefulV2FeatureExtractor,
    StaticEpisodeCache,
    fast_masked_argmax,
    safe_masked_categorical,
)
from src_v2.toy_oracle import SharpUrgencyPolicy
from src_v2.wrappers import (
    RunningPIDLagrangian,
    TelescopingPotentialShaper,
    V2SMDPWrapper,
)

__all__ = [
    "DualTimescaleDSACAgent",
    "DualTimescaleMaskedActor",
    "DualTimescaleMaskedDuelingQ",
    "DualTimescalePERBuffer",
    "DynamicMTLWeighter",
    "SigmoidGatedResEdgeGAT",
]

_MASK_FILL_VALUE: float = -1e8
_ATTN_MASK_VALUE: float = -1e9


class SigmoidGatedResEdgeGAT(nn.Module):
    """2-layer Static-Once ResEdgeGCN + Dynamic Sigmoid-Gated 2-Head Edge-GAT (`51,212` params).

    Architectural invariants:
      - ZERO `InstanceNorm1d`, `BatchNorm`, or `LayerNorm` modules (replaces Add&Norm
        with Sigmoid Residual Gating per Li et al., 2025 Eq. 11).
      - L1 runs Residual Energy/Time GCN on `adj_et` (Maity & Sarkar, 2025 Eqs. 10-12)
        and precomputes `e_att = gat_e(e_full)` ONCE per episode (`inst_id` cached in inference).
      - L2 runs dynamic 2-head edge-conditioned GAT over kNN neighbors, second Sigmoid
        Residual Gate, and Per-Type Attention Sum Pooling (Maity & Sarkar, 2025 Eq. 14).
    """

    def __init__(self, d_model: int = 64, n_heads: int = 2) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads

        # L1 Static-Once projections & Residual Energy/Time GCN (1,024 + 8,320 + 8,256 = 17,600)
        self.proj_ccs_s = nn.Linear(6, self.d_model)
        self.proj_bss_s = nn.Linear(8, self.d_model)
        self.gcn_nbr = nn.Linear(self.d_model, self.d_model)
        self.gcn_self = nn.Linear(self.d_model, self.d_model)
        self.gate1 = nn.Linear(2 * self.d_model, self.d_model)

        # L2 Dynamic projections & 2-head Edge-Conditioned GAT (4,416 + 8,458 + 8,256 = 21,130)
        self.proj_dyn_act = nn.Linear(32, self.d_model)
        self.proj_ctx = nn.Linear(35, self.d_model)
        self.gat_w = nn.Linear(self.d_model, self.d_model)
        self.gat_e = nn.Linear(4, self.n_heads)
        self.gat_a_src = nn.Parameter(torch.empty(self.n_heads, self.head_dim))
        self.gat_a_dst = nn.Parameter(torch.empty(self.n_heads, self.head_dim))
        self.gat_out = nn.Linear(self.d_model, self.d_model)
        self.gate2 = nn.Linear(2 * self.d_model, self.d_model)

        # Per-Type Attention Sum Pooling & Context Fusion (130 + 12,352 = 12,482)
        self.attn_pool = nn.Linear(self.d_model, 2)
        self.proj_z = nn.Linear(3 * self.d_model, self.d_model)

        self._reset_parameters()

        # Inference-only static cache keyed by (inst_id, device_str)
        self._single_cache_key: tuple[int, str] | None = None
        self._single_cache_val: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor
        ] | None = None

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.gat_a_src, gain=0.5)
        nn.init.xavier_uniform_(self.gat_a_dst, gain=0.5)
        nn.init.zeros_(self.gate1.bias)
        nn.init.zeros_(self.gate2.bias)

    def invalidate_static_cache(self) -> None:
        """Clear cached L1 static embeddings (call after weight updates or checkpoint loads)."""
        self._single_cache_key = None
        self._single_cache_val = None

    def encode_static(
        self,
        x_ccs_static: torch.Tensor,
        x_bss_static: torch.Tensor,
        adj_et: torch.Tensor,
        e_full: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched L1 Static Energy/Time Residual GCN + Sigmoid Gate + Edge Attention Projection.

        Args:
            x_ccs_static: `[B, N_ccs, 6]`
            x_bss_static: `[B, N_bss, 8]`
            adj_et:       `[B, N_total, N_total]`
            e_full:       `[B, N_total, N_total, 4]`
        Returns:
            h_stat: `[B, N_total, d]`
            e_att:  `[B, H, N_total, N_total]`
        """
        h0 = torch.cat(
            [self.proj_ccs_s(x_ccs_static), self.proj_bss_s(x_bss_static)],
            dim=1,
        )
        h1_raw = F.silu(torch.bmm(adj_et, self.gcn_nbr(h0)) + self.gcn_self(h0))
        g1 = torch.sigmoid(self.gate1(torch.cat([h1_raw, h0], dim=-1)))
        h_stat = (1.0 - g1) * h1_raw + g1 * h0
        e_att = self.gat_e(e_full).permute(0, 3, 1, 2)
        return h_stat, e_att

    def forward(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched forward pass supporting full autograd (`B >= 1`).

        Returns:
            h_out: `[B, N_total, d]`
            z:     `[B, d]`
            h_ctx: `[B, d]`
        """
        x_ccs_s = batch["x_ccs_static"]
        x_bss_s = batch["x_bss_static"]
        adj_et = batch["adj_et"]
        e_full = batch["e_full"]
        knn_mask = batch["knn_bool_mask"]
        x_dyn_act = batch["x_dyn_act"]
        x_ctx = batch["x_ctx"]

        bsz, n_total, _ = x_dyn_act.shape
        n_ccs = x_ccs_s.shape[1]

        h_stat, e_att = self.encode_static(x_ccs_s, x_bss_s, adj_et, e_full)

        # L2 dynamic fusion + 2-head edge-conditioned GAT
        h_in = h_stat + self.proj_dyn_act(x_dyn_act)
        h_ctx = F.silu(self.proj_ctx(x_ctx))

        wh = (
            self.gat_w(h_in)
            .view(bsz, n_total, self.n_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )  # [B, H, N, d_h]
        s_src = (wh * self.gat_a_src.view(1, self.n_heads, 1, self.head_dim)).sum(dim=-1)
        s_dst = (wh * self.gat_a_dst.view(1, self.n_heads, 1, self.head_dim)).sum(dim=-1)
        att = F.leaky_relu(
            s_dst.unsqueeze(-1) + s_src.unsqueeze(-2) + e_att,
            negative_slope=0.2,
        )
        att = att.masked_fill(knn_mask.unsqueeze(1), _ATTN_MASK_VALUE)
        alpha = F.softmax(att, dim=-1)

        msg = torch.matmul(alpha, wh).permute(0, 2, 1, 3).reshape(bsz, n_total, self.d_model)
        h_gat = F.silu(self.gat_out(msg))
        g2 = torch.sigmoid(self.gate2(torch.cat([h_gat, h_in], dim=-1)))
        h_out = (1.0 - g2) * h_gat + g2 * h_in

        # Per-Type Attention Sum Pooling (CCS & BSS)
        pool_logits = self.attn_pool(h_out)  # [B, N, 2]
        w_ccs = F.softmax(pool_logits[:, :n_ccs, 0], dim=1)
        z_ccs = torch.bmm(w_ccs.unsqueeze(1), h_out[:, :n_ccs, :]).squeeze(1)
        w_bss = F.softmax(pool_logits[:, n_ccs:, 1], dim=1)
        z_bss = torch.bmm(w_bss.unsqueeze(1), h_out[:, n_ccs:, :]).squeeze(1)
        z = F.silu(self.proj_z(torch.cat([z_ccs, z_bss, h_ctx], dim=-1)))

        return h_out, z, h_ctx

    def _build_fused_gat_proj(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Algebraically fuse `gat_w` with `gat_a_src` and `gat_a_dst` into one `[d+2H, d]` GEMM."""
        w_gat = self.gat_w.weight  # [d, d]
        b_gat = self.gat_w.bias    # [d]
        w_src_list: list[torch.Tensor] = []
        b_src_list: list[torch.Tensor] = []
        w_dst_list: list[torch.Tensor] = []
        b_dst_list: list[torch.Tensor] = []
        hd = self.head_dim
        for h in range(self.n_heads):
            sl = slice(h * hd, (h + 1) * hd)
            w_h = w_gat[sl]
            b_h = b_gat[sl]
            w_src_list.append(self.gat_a_src[h] @ w_h)
            b_src_list.append((self.gat_a_src[h] * b_h).sum())
            w_dst_list.append(self.gat_a_dst[h] @ w_h)
            b_dst_list.append((self.gat_a_dst[h] * b_h).sum())
        w_fused = torch.cat([w_gat, torch.stack(w_src_list, dim=0), torch.stack(w_dst_list, dim=0)], dim=0)
        b_fused = torch.cat([b_gat, torch.stack(b_src_list, dim=0), torch.stack(b_dst_list, dim=0)], dim=0)
        return w_fused, b_fused

    def _get_or_compute_static_2d(
        self,
        static_cache: StaticEpisodeCache,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]:
        """Compute L1 static embeddings + `e_att` + fused GAT proj once per `(inst_id, device)`."""
        cache_key = (static_cache.inst_id, str(device))
        if (
            not torch.is_grad_enabled()
            and self._single_cache_key == cache_key
            and self._single_cache_val is not None
        ):
            return self._single_cache_val

        st = static_cache.to(device)
        x_ccs_s = st["x_ccs_static"].squeeze(0)  # [N_ccs, 6]
        x_bss_s = st["x_bss_static"].squeeze(0)  # [N_bss, 8]
        adj_et = st["adj_et"].squeeze(0)         # [N, N]
        e_full = st["e_full"].squeeze(0)         # [N, N, 4]
        knn_mask = st["knn_bool_mask"].squeeze(0).unsqueeze(0)  # [1, N, N]

        h0 = torch.cat((self.proj_ccs_s(x_ccs_s), self.proj_bss_s(x_bss_s)), dim=0)
        h1_raw = F.silu(torch.mm(adj_et, self.gcn_nbr(h0)) + self.gcn_self(h0))
        g1 = torch.sigmoid(self.gate1(torch.cat((h1_raw, h0), dim=-1)))
        h_stat = (1.0 - g1) * h1_raw + g1 * h0
        e_att = self.gat_e(e_full).permute(2, 0, 1).contiguous()  # [H, N, N]
        w_gf, b_gf = self._build_fused_gat_proj()
        val = (h_stat, e_att, knn_mask, static_cache.n_ccs, w_gf, b_gf)

        if not torch.is_grad_enabled():
            self._single_cache_key = cache_key
            self._single_cache_val = val
        return val

    def forward_single(
        self,
        static_cache: StaticEpisodeCache,
        x_dyn_act: torch.Tensor,
        x_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast unbatched 2D `B = 1` forward pass reusing cached L1 static representations.

        Args:
            static_cache: Episode `StaticEpisodeCache`
            x_dyn_act:    `[N_total, 32]` float32 on model device
            x_ctx:        `[35]` float32 on model device
        Returns:
            h_out: `[N_total, d]`, z: `[d]`, h_ctx: `[d]`
        """
        device = x_dyn_act.device
        n_total = x_dyn_act.shape[0]
        h_stat, e_att, knn_mask, n_ccs, w_gf, b_gf = self._get_or_compute_static_2d(
            static_cache, device
        )

        h_in = h_stat + F.linear(x_dyn_act, self.proj_dyn_act.weight, self.proj_dyn_act.bias)
        h_ctx = F.silu(F.linear(x_ctx, self.proj_ctx.weight, self.proj_ctx.bias))

        gf = F.linear(h_in, w_gf, b_gf)  # [N, d + 2*H]
        d = self.d_model
        nh = self.n_heads
        wh = gf[:, :d].view(n_total, nh, self.head_dim).transpose(0, 1)  # [H, N, d_h]
        s_src = gf[:, d : d + nh].transpose(0, 1)  # [H, N]
        s_dst = gf[:, d + nh :].transpose(0, 1)    # [H, N]

        att = F.leaky_relu(
            s_dst.unsqueeze(2) + s_src.unsqueeze(1) + e_att,
            negative_slope=0.2,
        )
        att.masked_fill_(knn_mask, _ATTN_MASK_VALUE)
        alpha = F.softmax(att, dim=-1)  # [H, N, N]

        msg = torch.bmm(alpha, wh).transpose(0, 1).reshape(n_total, d)
        h_gat = F.silu(F.linear(msg, self.gat_out.weight, self.gat_out.bias))
        g2 = torch.sigmoid(
            F.linear(torch.cat((h_gat, h_in), dim=-1), self.gate2.weight, self.gate2.bias)
        )
        h_out = (1.0 - g2) * h_gat + g2 * h_in

        pool_logits = F.linear(h_out, self.attn_pool.weight, self.attn_pool.bias)  # [N, 2]
        w_ccs = F.softmax(pool_logits[:n_ccs, 0], dim=0)
        z_ccs = torch.mv(h_out[:n_ccs].t(), w_ccs)
        w_bss = F.softmax(pool_logits[n_ccs:, 1], dim=0)
        z_bss = torch.mv(h_out[n_ccs:].t(), w_bss)
        z = F.silu(
            F.linear(
                torch.cat((z_ccs, z_bss, h_ctx), dim=0),
                self.proj_z.weight,
                self.proj_z.bias,
            )
        )
        return h_out, z, h_ctx


class DualTimescaleMaskedActor(nn.Module):
    """Dual-Timescale Macro/Micro Masked Pointer Actor (`84,390` trainable params).

    Owns its own independent `SigmoidGatedResEdgeGAT` (`51,212`) + Macro (`I^t=1`) and
    Micro (`I^t=0`) pointer heads (`33,178`), outputting `10.0 * tanh(...)` raw logits.
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 2,
        logit_clip: float = 10.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.logit_clip = float(logit_clip)
        self._inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))

        self.encoder = SigmoidGatedResEdgeGAT(d_model=self.d_model, n_heads=n_heads)

        # Dual-Timescale Policy heads (8,256 + 16,448 + 4,160 + 4,160 + 77 + 77 = 33,178)
        self.q_macro = nn.Linear(2 * self.d_model, self.d_model)
        self.q_micro = nn.Linear(4 * self.d_model, self.d_model)
        self.k_macro = nn.Linear(self.d_model, self.d_model)
        self.k_micro = nn.Linear(self.d_model, self.d_model)
        self.b_macro = nn.Linear(self.d_model + 12, 1)
        self.b_micro = nn.Linear(self.d_model + 12, 1)

        # Cached NumPy BLAS fast-inference mirror (zero extra nn.Module parameters)
        self._np_cache_inst_id: int | None = None
        self._np_cache: dict[str, Any] | None = None

    def invalidate_static_cache(self) -> None:
        """Invalidate encoder static episode cache and fast NumPy inference mirror."""
        self.encoder.invalidate_static_cache()
        self._np_cache_inst_id = None
        self._np_cache = None

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        phase: str | None = None,
    ) -> torch.Tensor:
        """Compute raw pointer logits `[B, N_total]` (`10.0 * tanh(...)`).

        Args:
            batch: Feature batch dict.
            phase: Optional `"macro"` or `"micro"` fast-branch hint when the batch is homogeneous;
                   if `None`, blends smoothly via `batch["stage_I"]`.
        """
        h_out, z, h_ctx = self.encoder(batch)
        bsz = h_out.shape[0]
        a_feat = batch.get("a_feat", batch["x_dyn_act"][:, :, 20:])
        ha = torch.cat([h_out, a_feat], dim=-1)  # [B, N, d + 12]

        if phase == "macro":
            q_mac = self.q_macro(torch.cat([z, h_ctx], dim=-1))
            k_mac = self.k_macro(h_out)
            b_mac = self.b_macro(ha).squeeze(-1)
            scores = torch.bmm(k_mac, q_mac.unsqueeze(-1)).squeeze(-1) * self._inv_sqrt_d + b_mac
            return self.logit_clip * torch.tanh(scores)

        if phase == "micro":
            idx_orig = batch["origin_ccs_idx"].view(bsz, 1, 1).expand(bsz, 1, self.d_model)
            idx_cur = batch["cur_node_idx"].view(bsz, 1, 1).expand(bsz, 1, self.d_model)
            h_orig = h_out.gather(1, idx_orig).squeeze(1)
            h_cur = h_out.gather(1, idx_cur).squeeze(1)
            q_mic = self.q_micro(torch.cat([z, h_orig, h_cur, h_ctx], dim=-1))
            k_mic = self.k_micro(h_out)
            b_mic = self.b_micro(ha).squeeze(-1)
            scores = torch.bmm(k_mic, q_mic.unsqueeze(-1)).squeeze(-1) * self._inv_sqrt_d + b_mic
            return self.logit_clip * torch.tanh(scores)

        # General mixed-phase batch path
        q_mac = self.q_macro(torch.cat([z, h_ctx], dim=-1))
        k_mac = self.k_macro(h_out)
        b_mac = self.b_macro(ha).squeeze(-1)
        logits_mac = self.logit_clip * torch.tanh(
            torch.bmm(k_mac, q_mac.unsqueeze(-1)).squeeze(-1) * self._inv_sqrt_d + b_mac
        )

        idx_orig = batch["origin_ccs_idx"].view(bsz, 1, 1).expand(bsz, 1, self.d_model)
        idx_cur = batch["cur_node_idx"].view(bsz, 1, 1).expand(bsz, 1, self.d_model)
        h_orig = h_out.gather(1, idx_orig).squeeze(1)
        h_cur = h_out.gather(1, idx_cur).squeeze(1)
        q_mic = self.q_micro(torch.cat([z, h_orig, h_cur, h_ctx], dim=-1))
        k_mic = self.k_micro(h_out)
        b_mic = self.b_micro(ha).squeeze(-1)
        logits_mic = self.logit_clip * torch.tanh(
            torch.bmm(k_mic, q_mic.unsqueeze(-1)).squeeze(-1) * self._inv_sqrt_d + b_mic
        )

        stage_i = batch["stage_I"].reshape(bsz, 1)
        return stage_i * logits_mac + (1.0 - stage_i) * logits_mic

    def forward_single(
        self,
        static_cache: StaticEpisodeCache,
        x_dyn_act: torch.Tensor,
        x_ctx: torch.Tensor,
        stage_i: int,
        cur_node_idx: int,
        origin_ccs_idx: int,
    ) -> torch.Tensor:
        """Fast unbatched 2D `B = 1` inference branching on scalar `stage_i`."""
        h_out, z, h_ctx = self.encoder.forward_single(static_cache, x_dyn_act, x_ctx)
        a_feat = x_dyn_act[:, 20:]
        ha = torch.cat((h_out, a_feat), dim=-1)

        if stage_i == 1:
            q = F.linear(torch.cat((z, h_ctx), dim=0), self.q_macro.weight, self.q_macro.bias)
            k = F.linear(h_out, self.k_macro.weight, self.k_macro.bias)
            b = F.linear(ha, self.b_macro.weight, self.b_macro.bias).squeeze(-1)
        else:
            q_in = torch.cat((z, h_out[origin_ccs_idx], h_out[cur_node_idx], h_ctx), dim=0)
            q = F.linear(q_in, self.q_micro.weight, self.q_micro.bias)
            k = F.linear(h_out, self.k_micro.weight, self.k_micro.bias)
            b = F.linear(ha, self.b_micro.weight, self.b_micro.bias).squeeze(-1)

        scores = torch.mv(k, q) * self._inv_sqrt_d + b
        return self.logit_clip * torch.tanh(scores)

    def _build_numpy_cache(self, static_cache: StaticEpisodeCache) -> dict[str, Any]:
        """Extract contiguous float32 NumPy weight views + L1 static embeddings once per episode."""
        with torch.no_grad():
            enc = self.encoder
            w_gf, b_gf = enc._build_fused_gat_proj()

            def _np_t(t: torch.Tensor) -> np.ndarray:
                return np.ascontiguousarray(t.detach().cpu().numpy().T, dtype=np.float32)

            def _np_v(t: torch.Tensor) -> np.ndarray:
                return np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)

            # L1 static once in NumPy
            h0 = np.concatenate(
                (
                    static_cache.x_ccs_static @ _np_t(enc.proj_ccs_s.weight) + _np_v(enc.proj_ccs_s.bias),
                    static_cache.x_bss_static @ _np_t(enc.proj_bss_s.weight) + _np_v(enc.proj_bss_s.bias),
                ),
                axis=0,
            )
            h1_lin = static_cache.adj_et @ (
                h0 @ _np_t(enc.gcn_nbr.weight) + _np_v(enc.gcn_nbr.bias)
            ) + (h0 @ _np_t(enc.gcn_self.weight) + _np_v(enc.gcn_self.bias))
            h1_raw = h1_lin / (1.0 + np.exp(-np.clip(h1_lin, -30.0, 30.0)))
            g1_lin = np.concatenate((h1_raw, h0), axis=-1) @ _np_t(enc.gate1.weight) + _np_v(enc.gate1.bias)
            g1 = 1.0 / (1.0 + np.exp(-np.clip(g1_lin, -30.0, 30.0)))
            h_stat = (1.0 - g1) * h1_raw + g1 * h0
            e_att = np.ascontiguousarray(
                (static_cache.e_full @ _np_t(enc.gat_e.weight) + _np_v(enc.gat_e.bias)).transpose(2, 0, 1)
            )

            w_bmac = _np_v(self.b_macro.weight)[0]
            w_bmic = _np_v(self.b_micro.weight)[0]
            d = self.d_model
            cache = {
                "h_stat": h_stat,
                "e_att": e_att,
                "knn_mask": static_cache.knn_bool_mask[None, :, :],
                "n_ccs": static_cache.n_ccs,
                "w_dyn": _np_t(enc.proj_dyn_act.weight),
                "b_dyn": _np_v(enc.proj_dyn_act.bias),
                "w_ctx": _np_t(enc.proj_ctx.weight),
                "b_ctx": _np_v(enc.proj_ctx.bias),
                "w_gf": _np_t(w_gf),
                "b_gf": _np_v(b_gf),
                "w_go": _np_t(enc.gat_out.weight),
                "b_go": _np_v(enc.gat_out.bias),
                "w_g2": _np_t(enc.gate2.weight),
                "b_g2": _np_v(enc.gate2.bias),
                "w_pl": _np_t(enc.attn_pool.weight),
                "b_pl": _np_v(enc.attn_pool.bias),
                "w_z": _np_t(enc.proj_z.weight),
                "b_z": _np_v(enc.proj_z.bias),
                "w_qmac": _np_t(self.q_macro.weight),
                "b_qmac": _np_v(self.q_macro.bias),
                "w_kmac": _np_t(self.k_macro.weight),
                "b_kmac": _np_v(self.k_macro.bias),
                "w_bmac_h": np.ascontiguousarray(w_bmac[:d]),
                "w_bmac_a": np.ascontiguousarray(w_bmac[d:]),
                "b_bmac": float(self.b_macro.bias.detach().cpu().item()),
                "w_qmic": _np_t(self.q_micro.weight),
                "b_qmic": _np_v(self.q_micro.bias),
                "w_kmic": _np_t(self.k_micro.weight),
                "b_kmic": _np_v(self.k_micro.bias),
                "w_bmic_h": np.ascontiguousarray(w_bmic[:d]),
                "w_bmic_a": np.ascontiguousarray(w_bmic[d:]),
                "b_bmic": float(self.b_micro.bias.detach().cpu().item()),
            }
        self._np_cache_inst_id = static_cache.inst_id
        self._np_cache = cache
        return cache

    def forward_single_numpy(
        self,
        static_cache: StaticEpisodeCache,
        x_dyn_act: np.ndarray,
        x_ctx: np.ndarray,
        stage_i: int,
        cur_node_idx: int,
        origin_ccs_idx: int,
    ) -> np.ndarray:
        """Ultra-fast exact-weight NumPy BLAS 2D inference (`< 70 ms` / 300 steps on `small`)."""
        c = (
            self._np_cache
            if (self._np_cache is not None and self._np_cache_inst_id == static_cache.inst_id)
            else self._build_numpy_cache(static_cache)
        )
        n = x_dyn_act.shape[0]
        d = self.d_model
        nh = self.encoder.n_heads
        hd = self.encoder.head_dim
        n_ccs = c["n_ccs"]

        h_in = c["h_stat"] + (x_dyn_act @ c["w_dyn"] + c["b_dyn"])
        ctx_lin = x_ctx @ c["w_ctx"] + c["b_ctx"]
        h_ctx = ctx_lin / (1.0 + np.exp(-np.clip(ctx_lin, -30.0, 30.0)))

        gf = h_in @ c["w_gf"] + c["b_gf"]
        wh = gf[:, :d].reshape(n, nh, hd).transpose(1, 0, 2)
        att = gf[:, d + nh :].T[:, :, None] + gf[:, d : d + nh].T[:, None, :] + c["e_att"]
        np.maximum(att, 0.2 * att, out=att)
        att = np.where(c["knn_mask"], _ATTN_MASK_VALUE, att)
        att -= att.max(axis=-1, keepdims=True)
        np.exp(att, out=att)
        att /= att.sum(axis=-1, keepdims=True)

        msg = np.matmul(att, wh).transpose(1, 0, 2).reshape(n, d)
        gat_lin = msg @ c["w_go"] + c["b_go"]
        h_gat = gat_lin / (1.0 + np.exp(-np.clip(gat_lin, -30.0, 30.0)))
        g2_lin = np.concatenate((h_gat, h_in), axis=-1) @ c["w_g2"] + c["b_g2"]
        g2 = 1.0 / (1.0 + np.exp(-np.clip(g2_lin, -30.0, 30.0)))
        h_out = (1.0 - g2) * h_gat + g2 * h_in

        pl = h_out @ c["w_pl"] + c["b_pl"]
        p0 = pl[:n_ccs, 0]
        p0 = np.exp(p0 - p0.max())
        z_ccs = (p0 / p0.sum()) @ h_out[:n_ccs]
        p1 = pl[n_ccs:, 1]
        p1 = np.exp(p1 - p1.max())
        z_bss = (p1 / p1.sum()) @ h_out[n_ccs:]
        z_lin = np.concatenate((z_ccs, z_bss, h_ctx)) @ c["w_z"] + c["b_z"]
        z = z_lin / (1.0 + np.exp(-np.clip(z_lin, -30.0, 30.0)))

        a_feat = x_dyn_act[:, 20:]
        if stage_i == 1:
            q = np.concatenate((z, h_ctx)) @ c["w_qmac"] + c["b_qmac"]
            k = h_out @ c["w_kmac"] + c["b_kmac"]
            b = h_out @ c["w_bmac_h"] + a_feat @ c["w_bmac_a"] + c["b_bmac"]
        else:
            q = (
                np.concatenate((z, h_out[origin_ccs_idx], h_out[cur_node_idx], h_ctx))
                @ c["w_qmic"]
                + c["b_qmic"]
            )
            k = h_out @ c["w_kmic"] + c["b_kmic"]
            b = h_out @ c["w_bmic_h"] + a_feat @ c["w_bmic_a"] + c["b_bmic"]

        return (self.logit_clip * np.tanh((k @ q) * self._inv_sqrt_d + b)).astype(np.float32)


class DualTimescaleMaskedDuelingQ(nn.Module):
    """Dual-Timescale Strictly Valid-Masked Dueling Q-Network (`109,224` params).

    Enforces strict valid-set advantage centering:
        Q(s, a) = V_phase(s) + A_phase(s, a) - mean_{a' in valid(s)} A_phase(s, a')
    so invalid actions contribute exact `0.0` to `mean(A)` and receive exact `0.0` gradient.
    """

    def __init__(self, d_model: int = 64, n_heads: int = 2) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self._inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))

        self.encoder = SigmoidGatedResEdgeGAT(d_model=self.d_model, n_heads=n_heads)

        # Dual-Timescale Value heads (8,321 + 16,513 = 24,834)
        self.v_macro = nn.Sequential(
            nn.Linear(2 * self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, 1),
        )
        self.v_micro = nn.Sequential(
            nn.Linear(4 * self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, 1),
        )

        # Dual-Timescale Advantage heads (8,256 + 16,448 + 4,160 + 4,160 + 77 + 77 = 33,178)
        self.q_macro = nn.Linear(2 * self.d_model, self.d_model)
        self.q_micro = nn.Linear(4 * self.d_model, self.d_model)
        self.k_macro = nn.Linear(self.d_model, self.d_model)
        self.k_micro = nn.Linear(self.d_model, self.d_model)
        self.b_macro = nn.Linear(self.d_model + 12, 1)
        self.b_micro = nn.Linear(self.d_model + 12, 1)

    def invalidate_static_cache(self) -> None:
        """Invalidate encoder static episode cache."""
        self.encoder.invalidate_static_cache()

    @staticmethod
    def combine_masked_dueling(
        val: torch.Tensor,
        raw_adv: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Combine `V(s)` and `A(s, a)` using strictly valid-masked mean centering.

        Args:
            val:        `[B, 1]` state value
            raw_adv:    `[B, N]` raw action advantages
            valid_mask: `[B, N]` boolean feasibility mask (`True` = valid)
        Returns:
            q_values: `[B, N]` valid-masked Q-values (exact `0.0` on invalid actions).
        """
        mask_f = valid_mask.to(dtype=raw_adv.dtype)
        valid_count = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        adv_valid = raw_adv * mask_f
        adv_mean = adv_valid.sum(dim=-1, keepdim=True) / valid_count
        return (val + adv_valid - adv_mean) * mask_f

    def forward_components(
        self,
        batch: dict[str, torch.Tensor],
        phase: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(V_phase, raw_A_phase, masked_Q)` for inspection or masked Dueling tests."""
        h_out, z, h_ctx = self.encoder(batch)
        bsz = h_out.shape[0]
        a_feat = batch.get("a_feat", batch["x_dyn_act"][:, :, 20:])
        ha = torch.cat([h_out, a_feat], dim=-1)
        valid_mask = batch["valid_mask"].bool()

        if phase == "macro":
            ctx_mac = torch.cat([z, h_ctx], dim=-1)
            val = self.v_macro(ctx_mac)  # [B, 1]
            q_mac = self.q_macro(ctx_mac)
            k_mac = self.k_macro(h_out)
            b_mac = self.b_macro(ha).squeeze(-1)
            raw_adv = torch.bmm(k_mac, q_mac.unsqueeze(-1)).squeeze(-1) * self._inv_sqrt_d + b_mac
        elif phase == "micro":
            idx_orig = batch["origin_ccs_idx"].view(bsz, 1, 1).expand(bsz, 1, self.d_model)
            idx_cur = batch["cur_node_idx"].view(bsz, 1, 1).expand(bsz, 1, self.d_model)
            h_orig = h_out.gather(1, idx_orig).squeeze(1)
            h_cur = h_out.gather(1, idx_cur).squeeze(1)
            ctx_mic = torch.cat([z, h_orig, h_cur, h_ctx], dim=-1)
            val = self.v_micro(ctx_mic)  # [B, 1]
            q_mic = self.q_micro(ctx_mic)
            k_mic = self.k_micro(h_out)
            b_mic = self.b_micro(ha).squeeze(-1)
            raw_adv = torch.bmm(k_mic, q_mic.unsqueeze(-1)).squeeze(-1) * self._inv_sqrt_d + b_mic
        else:
            ctx_mac = torch.cat([z, h_ctx], dim=-1)
            val_mac = self.v_macro(ctx_mac)
            q_mac = self.q_macro(ctx_mac)
            k_mac = self.k_macro(h_out)
            b_mac = self.b_macro(ha).squeeze(-1)
            adv_mac = torch.bmm(k_mac, q_mac.unsqueeze(-1)).squeeze(-1) * self._inv_sqrt_d + b_mac

            idx_orig = batch["origin_ccs_idx"].view(bsz, 1, 1).expand(bsz, 1, self.d_model)
            idx_cur = batch["cur_node_idx"].view(bsz, 1, 1).expand(bsz, 1, self.d_model)
            h_orig = h_out.gather(1, idx_orig).squeeze(1)
            h_cur = h_out.gather(1, idx_cur).squeeze(1)
            ctx_mic = torch.cat([z, h_orig, h_cur, h_ctx], dim=-1)
            val_mic = self.v_micro(ctx_mic)
            q_mic = self.q_micro(ctx_mic)
            k_mic = self.k_micro(h_out)
            b_mic = self.b_micro(ha).squeeze(-1)
            adv_mic = torch.bmm(k_mic, q_mic.unsqueeze(-1)).squeeze(-1) * self._inv_sqrt_d + b_mic

            stage_i = batch["stage_I"].reshape(bsz, 1)
            val = stage_i * val_mac + (1.0 - stage_i) * val_mic
            raw_adv = stage_i * adv_mac + (1.0 - stage_i) * adv_mic

        q_vals = self.combine_masked_dueling(val, raw_adv, valid_mask)
        return val, raw_adv, q_vals

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        phase: str | None = None,
    ) -> torch.Tensor:
        """Compute strictly valid-masked Dueling Q-values `[B, N_total]`."""
        _, _, q_vals = self.forward_components(batch, phase=phase)
        return q_vals


class _SingleTimescalePERStore:
    """Compact CPU RAM ring buffer with float16 dynamic features & stratified PER.

    Stores discounted `disc_raw_cost_no_pid`, `disc_sigma_excess`, and `disc_shaping_delta`
    SEPARATELY so `lambda_pid` is NEVER frozen at transition collection time.
    """

    def __init__(self, capacity: int, alpha_per: float = 0.6) -> None:
        self.capacity = int(capacity)
        self.alpha_per = float(alpha_per)
        self.size: int = 0
        self.ptr: int = 0
        self.max_priority: float = 1.0
        self._n_total: int | None = None

        # Lazily allocated contiguous NumPy arrays once n_total is observed
        self.x_dyn_act: np.ndarray | None = None
        self.next_x_dyn_act: np.ndarray | None = None
        self.x_ctx: np.ndarray | None = None
        self.next_x_ctx: np.ndarray | None = None
        self.valid_mask: np.ndarray | None = None
        self.next_valid_mask: np.ndarray | None = None
        self.action: np.ndarray | None = None
        self.stage_I: np.ndarray | None = None
        self.next_stage_I: np.ndarray | None = None
        self.cur_node_idx: np.ndarray | None = None
        self.next_cur_node_idx: np.ndarray | None = None
        self.origin_ccs_idx: np.ndarray | None = None
        self.next_origin_ccs_idx: np.ndarray | None = None
        self.done: np.ndarray | None = None
        self.gamma_pow: np.ndarray | None = None
        self.inst_id: np.ndarray | None = None
        # Separate cost components for exact O(1) dynamic PID-Lagrangian reward reconstruction
        self.disc_raw_cost_no_pid: np.ndarray | None = None
        self.disc_sigma_excess: np.ndarray | None = None
        self.disc_shaping_delta: np.ndarray | None = None
        self.priorities: np.ndarray = np.zeros(self.capacity, dtype=np.float64)

    def _allocate(self, n_total: int) -> None:
        cap = self.capacity
        self._n_total = int(n_total)
        self.x_dyn_act = np.zeros((cap, n_total, 32), dtype=np.float16)
        self.next_x_dyn_act = np.zeros((cap, n_total, 32), dtype=np.float16)
        self.x_ctx = np.zeros((cap, 35), dtype=np.float32)
        self.next_x_ctx = np.zeros((cap, 35), dtype=np.float32)
        self.valid_mask = np.zeros((cap, n_total), dtype=np.bool_)
        self.next_valid_mask = np.zeros((cap, n_total), dtype=np.bool_)
        self.action = np.zeros(cap, dtype=np.int64)
        self.stage_I = np.zeros(cap, dtype=np.float32)
        self.next_stage_I = np.zeros(cap, dtype=np.float32)
        self.cur_node_idx = np.zeros(cap, dtype=np.int64)
        self.next_cur_node_idx = np.zeros(cap, dtype=np.int64)
        self.origin_ccs_idx = np.zeros(cap, dtype=np.int64)
        self.next_origin_ccs_idx = np.zeros(cap, dtype=np.int64)
        self.done = np.zeros(cap, dtype=np.float32)
        self.gamma_pow = np.zeros(cap, dtype=np.float32)
        self.inst_id = np.zeros(cap, dtype=np.int64)
        self.disc_raw_cost_no_pid = np.zeros(cap, dtype=np.float64)
        self.disc_sigma_excess = np.zeros(cap, dtype=np.float64)
        self.disc_shaping_delta = np.zeros(cap, dtype=np.float64)

    def __len__(self) -> int:
        return self.size

    def active_count(self) -> int:
        """Number of currently sampleable (non-evicted) transitions."""
        if self.size == 0:
            return 0
        return int(np.count_nonzero(self.priorities[: self.size] > 0.0))

    def invalidate_inst(self, evicted_inst_id: int) -> None:
        """Zero PER priorities for any slot referencing an evicted static instance."""
        if self.size == 0 or self.inst_id is None:
            return
        mask = self.inst_id[: self.size] == int(evicted_inst_id)
        if np.any(mask):
            self.priorities[: self.size][mask] = 0.0

    def add(
        self,
        *,
        inst_id: int,
        x_dyn_act: np.ndarray,
        x_ctx: np.ndarray,
        valid_mask: np.ndarray,
        stage_i: float,
        cur_node_idx: int,
        origin_ccs_idx: int,
        action: int,
        next_x_dyn_act: np.ndarray,
        next_x_ctx: np.ndarray,
        next_valid_mask: np.ndarray,
        next_stage_i: float,
        next_cur_node_idx: int,
        next_origin_ccs_idx: int,
        done: float,
        gamma_pow: float,
        disc_raw_cost_no_pid: float,
        disc_sigma_excess: float,
        disc_shaping_delta: float = 0.0,
    ) -> int:
        n_total = int(x_dyn_act.shape[0])
        if self._n_total is None:
            self._allocate(n_total)
        elif self._n_total != n_total:
            raise ValueError(
                f"Replay buffer initialized for n_total={self._n_total}, got {n_total}."
            )

        assert self.x_dyn_act is not None
        assert self.next_x_dyn_act is not None
        assert self.x_ctx is not None
        assert self.next_x_ctx is not None
        assert self.valid_mask is not None
        assert self.next_valid_mask is not None
        assert self.action is not None
        assert self.stage_I is not None
        assert self.next_stage_I is not None
        assert self.cur_node_idx is not None
        assert self.next_cur_node_idx is not None
        assert self.origin_ccs_idx is not None
        assert self.next_origin_ccs_idx is not None
        assert self.done is not None
        assert self.gamma_pow is not None
        assert self.inst_id is not None
        assert self.disc_raw_cost_no_pid is not None
        assert self.disc_sigma_excess is not None
        assert self.disc_shaping_delta is not None

        idx = self.ptr
        self.x_dyn_act[idx] = np.asarray(x_dyn_act, dtype=np.float16)
        self.next_x_dyn_act[idx] = np.asarray(next_x_dyn_act, dtype=np.float16)
        self.x_ctx[idx] = np.asarray(x_ctx, dtype=np.float32)
        self.next_x_ctx[idx] = np.asarray(next_x_ctx, dtype=np.float32)
        self.valid_mask[idx] = np.asarray(valid_mask, dtype=np.bool_)
        self.next_valid_mask[idx] = np.asarray(next_valid_mask, dtype=np.bool_)
        self.action[idx] = int(action)
        self.stage_I[idx] = float(stage_i)
        self.next_stage_I[idx] = float(next_stage_i)
        self.cur_node_idx[idx] = int(cur_node_idx)
        self.next_cur_node_idx[idx] = int(next_cur_node_idx)
        self.origin_ccs_idx[idx] = int(origin_ccs_idx)
        self.next_origin_ccs_idx[idx] = int(next_origin_ccs_idx)
        self.done[idx] = float(done)
        self.gamma_pow[idx] = float(gamma_pow)
        self.inst_id[idx] = int(inst_id)
        self.disc_raw_cost_no_pid[idx] = float(disc_raw_cost_no_pid)
        self.disc_sigma_excess[idx] = float(disc_sigma_excess)
        self.disc_shaping_delta[idx] = float(disc_shaping_delta)
        self.priorities[idx] = max(self.max_priority, 1e-5)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return idx

    def sample_indices(
        self,
        batch_size: int,
        beta_is: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stratified PER index sampling returning `(indices, normalized_is_weights)`."""
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty PER buffer.")
        prios = self.priorities[: self.size]
        scaled = np.power(np.maximum(prios, 0.0), self.alpha_per)
        total = float(scaled.sum())
        if total <= 0.0:
            raise RuntimeError("PER buffer has zero positive-priority transitions.")

        cdf = np.cumsum(scaled)
        cdf[-1] = total
        seg = total / float(batch_size)
        u = (np.arange(batch_size, dtype=np.float64) + rng.random(batch_size)) * seg
        indices = np.searchsorted(cdf, u, side="right")
        indices = np.clip(indices, 0, self.size - 1).astype(np.int64)

        probs = np.maximum(scaled[indices] / total, 1e-12)
        n_active = max(self.active_count(), 1)
        weights = np.power(n_active * probs, -float(beta_is))
        weights = (weights / max(float(weights.max()), 1e-8)).astype(np.float32)
        return indices, weights

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        idx_arr = np.asarray(indices, dtype=np.int64)
        p_arr = np.maximum(np.asarray(priorities, dtype=np.float64), 1e-5)
        self.priorities[idx_arr] = p_arr
        self.max_priority = max(self.max_priority, float(p_arr.max()))


class DualTimescalePERBuffer:
    """Dual-timescale PER buffer (`D_micro` 50k + `D_macro` 15k) with Dynamic PID-Lagrangian.

    MANDATORY GUARDRAIL:
      Never stores rewards computed with a frozen `lambda_pid`. Both `D_micro` (n-step) and
      `D_macro` (subtour-aggregated) store discounted `raw_cost_no_pid`, `sigma_excess`, and
      `shaping_delta` separately. Calling `sample_batch(..., current_lambda_pid, ...)`
      reconstructs the exact Lagrangian return dynamically in O(1) vectorized arithmetic.
    """

    def __init__(
        self,
        micro_capacity: int = 50_000,
        macro_capacity: int = 15_000,
        alpha_per: float = 0.6,
        n_step_micro: int = 5,
        gamma_micro: float = 0.995,
        gamma_macro: float = 0.99,
        max_cached_instances: int = 256,
        seed: int = 42,
    ) -> None:
        self.micro = _SingleTimescalePERStore(capacity=micro_capacity, alpha_per=alpha_per)
        self.macro = _SingleTimescalePERStore(capacity=macro_capacity, alpha_per=alpha_per)
        self.alpha_per = float(alpha_per)
        self.n_step_micro = int(n_step_micro)
        self.gamma_micro = float(gamma_micro)
        self.gamma_macro = float(gamma_macro)
        self.max_cached_instances = int(max_cached_instances)
        self.rng = np.random.default_rng(seed)

        # Bounded LRU static graph cache in CPU RAM (0 MB persistent VRAM)
        self._static_lru: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()

    def register_static_cache(self, static_cache: StaticEpisodeCache) -> int:
        """Register an immutable episode static graph dictionary into the bounded CPU LRU."""
        inst_id = int(static_cache.inst_id)
        if inst_id in self._static_lru:
            self._static_lru.move_to_end(inst_id)
            return inst_id

        static_dict = {k: v.copy() for k, v in static_cache.as_numpy_dict().items()}
        self._static_lru[inst_id] = static_dict
        while len(self._static_lru) > self.max_cached_instances:
            evicted_id, _ = self._static_lru.popitem(last=False)
            self.micro.invalidate_inst(evicted_id)
            self.macro.invalidate_inst(evicted_id)
        return inst_id

    def add_micro_transition(
        self,
        *,
        static_cache: StaticEpisodeCache,
        feat: dict[str, Any],
        action: int,
        next_feat: dict[str, Any],
        done: bool,
        gamma_pow: float,
        disc_raw_cost_no_pid: float,
        disc_sigma_excess: float,
        disc_shaping_delta: float = 0.0,
    ) -> int:
        """Add one pre-aggregated Micro `n`-step transition with separated cost components."""
        inst_id = self.register_static_cache(static_cache)
        next_valid = np.asarray(next_feat["valid_mask"], dtype=np.bool_)
        if done or not bool(next_valid.any()):
            next_valid = np.asarray(feat["valid_mask"], dtype=np.bool_)
        return self.micro.add(
            inst_id=inst_id,
            x_dyn_act=feat["x_dyn_act"],
            x_ctx=feat["x_ctx"],
            valid_mask=feat["valid_mask"],
            stage_i=float(np.asarray(feat["stage_I"]).item()),
            cur_node_idx=int(feat["cur_node_idx"]),
            origin_ccs_idx=int(feat["origin_ccs_idx"]),
            action=int(action),
            next_x_dyn_act=next_feat["x_dyn_act"],
            next_x_ctx=next_feat["x_ctx"],
            next_valid_mask=next_valid,
            next_stage_i=float(np.asarray(next_feat["stage_I"]).item()),
            next_cur_node_idx=int(next_feat["cur_node_idx"]),
            next_origin_ccs_idx=int(next_feat["origin_ccs_idx"]),
            done=1.0 if done else 0.0,
            gamma_pow=float(gamma_pow),
            disc_raw_cost_no_pid=float(disc_raw_cost_no_pid),
            disc_sigma_excess=float(disc_sigma_excess),
            disc_shaping_delta=float(disc_shaping_delta),
        )

    def add_macro_transition(
        self,
        *,
        static_cache: StaticEpisodeCache,
        feat: dict[str, Any],
        action: int,
        next_feat: dict[str, Any],
        done: bool,
        macro_raw_cost_no_pid: float,
        macro_sigma_excess: float,
        macro_shaping_delta: float = 0.0,
        gamma_pow: float | None = None,
    ) -> int:
        """Add one Macro subtour-aggregated transition with separated cost components."""
        inst_id = self.register_static_cache(static_cache)
        next_valid = np.asarray(next_feat["valid_mask"], dtype=np.bool_)
        if done or not bool(next_valid.any()):
            next_valid = np.asarray(feat["valid_mask"], dtype=np.bool_)
        g_pow = self.gamma_macro if gamma_pow is None else float(gamma_pow)
        return self.macro.add(
            inst_id=inst_id,
            x_dyn_act=feat["x_dyn_act"],
            x_ctx=feat["x_ctx"],
            valid_mask=feat["valid_mask"],
            stage_i=float(np.asarray(feat["stage_I"]).item()),
            cur_node_idx=int(feat["cur_node_idx"]),
            origin_ccs_idx=int(feat["origin_ccs_idx"]),
            action=int(action),
            next_x_dyn_act=next_feat["x_dyn_act"],
            next_x_ctx=next_feat["x_ctx"],
            next_valid_mask=next_valid,
            next_stage_i=float(np.asarray(next_feat["stage_I"]).item()),
            next_cur_node_idx=int(next_feat["cur_node_idx"]),
            next_origin_ccs_idx=int(next_feat["origin_ccs_idx"]),
            done=1.0 if done else 0.0,
            gamma_pow=g_pow,
            disc_raw_cost_no_pid=float(macro_raw_cost_no_pid),
            disc_sigma_excess=float(macro_sigma_excess),
            disc_shaping_delta=float(macro_shaping_delta),
        )

    def add_episode(
        self,
        static_cache: StaticEpisodeCache,
        steps: list[dict[str, Any]],
    ) -> tuple[int, int]:
        """Convert a full episode trajectory into Micro `n`-step & Macro subtour transitions.

        Each item in `steps` must contain:
            `feat`, `action`, `stage_I`, `active_van`, `raw_cost_no_pid`,
            `sigma_excess`, `shaping_delta`, `done`, `next_feat`.
        Returns:
            `(n_micro_added, n_macro_added)`
        """
        n_steps = len(steps)
        if n_steps == 0:
            return 0, 0

        self.register_static_cache(static_cache)
        n_micro_added = 0
        n_macro_added = 0

        # 1. Micro n-step transitions for every routing step (stage_I == 0)
        n_horizon = self.n_step_micro
        g_mic = self.gamma_micro
        for t in range(n_steps):
            if int(steps[t]["stage_I"]) != 0:
                continue
            disc_raw = 0.0
            disc_sig = 0.0
            disc_shp = 0.0
            g_k = 1.0
            actual_k = 0
            done_n = False
            next_feat = steps[t]["feat"]

            for offset in range(n_horizon):
                u = t + offset
                if u >= n_steps:
                    break
                st_u = steps[u]
                disc_raw += g_k * float(st_u["raw_cost_no_pid"])
                disc_sig += g_k * float(st_u["sigma_excess"])
                disc_shp += g_k * float(st_u["shaping_delta"])
                g_k *= g_mic
                actual_k += 1
                if bool(st_u["done"]):
                    done_n = True
                    next_feat = st_u["feat"]
                    break
                if offset == n_horizon - 1 or u + 1 == n_steps:
                    if u + 1 < n_steps:
                        next_feat = steps[u + 1]["feat"]
                    else:
                        done_n = True
                        next_feat = st_u["feat"]

            self.add_micro_transition(
                static_cache=static_cache,
                feat=steps[t]["feat"],
                action=int(steps[t]["action"]),
                next_feat=next_feat,
                done=done_n,
                gamma_pow=g_mic**actual_k,
                disc_raw_cost_no_pid=disc_raw,
                disc_sigma_excess=disc_sig,
                disc_shaping_delta=disc_shp,
            )
            n_micro_added += 1

        # 2. Macro subtour-aggregated transitions for every siting step (stage_I == 1)
        #    from t0 until the active van's next stage_I == 1 step t1 (or episode end).
        for t0 in range(n_steps):
            if int(steps[t0]["stage_I"]) != 1:
                continue
            van_k = int(steps[t0]["active_van"])
            t1: int | None = None
            for u in range(t0 + 1, n_steps):
                if int(steps[u]["stage_I"]) == 1 and int(steps[u]["active_van"]) == van_k:
                    t1 = u
                    break

            end_u = n_steps if t1 is None else t1
            done_m = t1 is None
            macro_raw = 0.0
            macro_sig = 0.0
            macro_shp = 0.0
            for u in range(t0, end_u):
                st_u = steps[u]
                macro_raw += float(st_u["raw_cost_no_pid"])
                macro_sig += float(st_u["sigma_excess"])
                macro_shp += float(st_u["shaping_delta"])

            next_feat_m = steps[t0]["feat"] if done_m else steps[t1]["feat"]
            self.add_macro_transition(
                static_cache=static_cache,
                feat=steps[t0]["feat"],
                action=int(steps[t0]["action"]),
                next_feat=next_feat_m,
                done=done_m,
                macro_raw_cost_no_pid=macro_raw,
                macro_sigma_excess=macro_sig,
                macro_shaping_delta=macro_shp,
                gamma_pow=self.gamma_macro,
            )
            n_macro_added += 1

        return n_micro_added, n_macro_added

    def sample_batch(
        self,
        batch_size: int,
        current_lambda_pid: float,
        reward_scale: float = 1e-3,
        use_shaping: bool = False,
        *,
        phase: str = "micro",
        beta_is: float = 0.4,
        beta_shaping: float = 1.0,
        device: torch.device | str = "cpu",
        indices: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Sample a PER minibatch and dynamically reconstruct Lagrangian rewards with `current_lambda_pid`.

        Exact dynamic reward formula:
            r = -reward_scale * (disc_raw_cost_no_pid + current_lambda_pid * disc_sigma_excess * 100.0)
                + (beta_shaping * disc_shaping_delta if use_shaping else 0.0)
        """
        store = self.macro if phase == "macro" else self.micro
        if indices is None:
            idx, is_weights_np = store.sample_indices(batch_size, beta_is, self.rng)
        else:
            idx = np.asarray(indices, dtype=np.int64)
            is_weights_np = np.ones(idx.shape[0], dtype=np.float32)

        assert store.x_dyn_act is not None
        assert store.next_x_dyn_act is not None
        assert store.x_ctx is not None
        assert store.next_x_ctx is not None
        assert store.valid_mask is not None
        assert store.next_valid_mask is not None
        assert store.action is not None
        assert store.stage_I is not None
        assert store.next_stage_I is not None
        assert store.cur_node_idx is not None
        assert store.next_cur_node_idx is not None
        assert store.origin_ccs_idx is not None
        assert store.next_origin_ccs_idx is not None
        assert store.done is not None
        assert store.gamma_pow is not None
        assert store.inst_id is not None
        assert store.disc_raw_cost_no_pid is not None
        assert store.disc_sigma_excess is not None
        assert store.disc_shaping_delta is not None

        dev = torch.device(device)
        batch_inst_ids = store.inst_id[idx]

        # Reconstruct static tensors from LRU cache (fast broadcast when single inst_id)
        unique_ids = np.unique(batch_inst_ids)
        bsz = int(idx.shape[0])
        if unique_ids.size == 1:
            st0 = self._static_lru[int(unique_ids[0])]
            x_ccs_s = torch.as_tensor(st0["x_ccs_static"], dtype=torch.float32, device=dev).unsqueeze(0).expand(bsz, -1, -1)
            x_bss_s = torch.as_tensor(st0["x_bss_static"], dtype=torch.float32, device=dev).unsqueeze(0).expand(bsz, -1, -1)
            e_full = torch.as_tensor(st0["e_full"], dtype=torch.float32, device=dev).unsqueeze(0).expand(bsz, -1, -1, -1)
            knn_mask = torch.as_tensor(st0["knn_bool_mask"], dtype=torch.bool, device=dev).unsqueeze(0).expand(bsz, -1, -1)
            adj_et = torch.as_tensor(st0["adj_et"], dtype=torch.float32, device=dev).unsqueeze(0).expand(bsz, -1, -1)
        else:
            st_list = [self._static_lru[int(iid)] for iid in batch_inst_ids]
            x_ccs_s = torch.as_tensor(
                np.stack([s["x_ccs_static"] for s in st_list], axis=0),
                dtype=torch.float32,
                device=dev,
            )
            x_bss_s = torch.as_tensor(
                np.stack([s["x_bss_static"] for s in st_list], axis=0),
                dtype=torch.float32,
                device=dev,
            )
            e_full = torch.as_tensor(
                np.stack([s["e_full"] for s in st_list], axis=0),
                dtype=torch.float32,
                device=dev,
            )
            knn_mask = torch.as_tensor(
                np.stack([s["knn_bool_mask"] for s in st_list], axis=0),
                dtype=torch.bool,
                device=dev,
            )
            adj_et = torch.as_tensor(
                np.stack([s["adj_et"] for s in st_list], axis=0),
                dtype=torch.float32,
                device=dev,
            )

        # Dynamic O(1) vectorized PID-Lagrangian reward reconstruction (float64 -> float32)
        raw_cost = store.disc_raw_cost_no_pid[idx]
        sig_exc = store.disc_sigma_excess[idx]
        shp_del = store.disc_shaping_delta[idx]
        lagrangian_cost = raw_cost + float(current_lambda_pid) * sig_exc * 100.0
        rewards_np = -float(reward_scale) * lagrangian_cost
        if use_shaping and beta_shaping != 0.0:
            rewards_np = rewards_np + float(beta_shaping) * shp_del

        curr_x_dyn = torch.as_tensor(
            store.x_dyn_act[idx].astype(np.float32), dtype=torch.float32, device=dev
        )
        next_x_dyn = torch.as_tensor(
            store.next_x_dyn_act[idx].astype(np.float32), dtype=torch.float32, device=dev
        )

        curr_obs = {
            "x_ccs_static": x_ccs_s,
            "x_bss_static": x_bss_s,
            "e_full": e_full,
            "knn_bool_mask": knn_mask,
            "adj_et": adj_et,
            "x_dyn_act": curr_x_dyn,
            "a_feat": curr_x_dyn[:, :, 20:],
            "x_ctx": torch.as_tensor(store.x_ctx[idx], dtype=torch.float32, device=dev),
            "stage_I": torch.as_tensor(store.stage_I[idx], dtype=torch.float32, device=dev).unsqueeze(-1),
            "cur_node_idx": torch.as_tensor(store.cur_node_idx[idx], dtype=torch.long, device=dev),
            "origin_ccs_idx": torch.as_tensor(store.origin_ccs_idx[idx], dtype=torch.long, device=dev),
            "valid_mask": torch.as_tensor(store.valid_mask[idx], dtype=torch.bool, device=dev),
        }
        next_obs = {
            "x_ccs_static": x_ccs_s,
            "x_bss_static": x_bss_s,
            "e_full": e_full,
            "knn_bool_mask": knn_mask,
            "adj_et": adj_et,
            "x_dyn_act": next_x_dyn,
            "a_feat": next_x_dyn[:, :, 20:],
            "x_ctx": torch.as_tensor(store.next_x_ctx[idx], dtype=torch.float32, device=dev),
            "stage_I": torch.as_tensor(store.next_stage_I[idx], dtype=torch.float32, device=dev).unsqueeze(-1),
            "cur_node_idx": torch.as_tensor(store.next_cur_node_idx[idx], dtype=torch.long, device=dev),
            "origin_ccs_idx": torch.as_tensor(store.next_origin_ccs_idx[idx], dtype=torch.long, device=dev),
            "valid_mask": torch.as_tensor(store.next_valid_mask[idx], dtype=torch.bool, device=dev),
        }

        return {
            "obs": curr_obs,
            "next_obs": next_obs,
            "actions": torch.as_tensor(store.action[idx], dtype=torch.long, device=dev),
            "rewards": torch.as_tensor(rewards_np, dtype=torch.float32, device=dev),
            "done": torch.as_tensor(store.done[idx], dtype=torch.float32, device=dev),
            "gamma_pow": torch.as_tensor(store.gamma_pow[idx], dtype=torch.float32, device=dev),
            "is_weights": torch.as_tensor(is_weights_np, dtype=torch.float32, device=dev),
            "indices": idx,
            "disc_raw_cost_no_pid": raw_cost,
            "disc_sigma_excess": sig_exc,
            "disc_shaping_delta": shp_del,
        }

    def update_priorities(self, phase: str, indices: np.ndarray, priorities: np.ndarray) -> None:
        """Update PER priorities for `phase in {'macro', 'micro'}`."""
        store = self.macro if phase == "macro" else self.micro
        store.update_priorities(indices, priorities)

    def memory_bytes(self) -> int:
        """Estimate exact CPU RAM footprint of both PER stores and static LRU cache."""
        total = 0
        for store in (self.micro, self.macro):
            total += int(store.priorities.nbytes)
            for attr in (
                "x_dyn_act",
                "next_x_dyn_act",
                "x_ctx",
                "next_x_ctx",
                "valid_mask",
                "next_valid_mask",
                "action",
                "stage_I",
                "next_stage_I",
                "cur_node_idx",
                "next_cur_node_idx",
                "origin_ccs_idx",
                "next_origin_ccs_idx",
                "done",
                "gamma_pow",
                "inst_id",
                "disc_raw_cost_no_pid",
                "disc_sigma_excess",
                "disc_shaping_delta",
            ):
                arr = getattr(store, attr)
                if arr is not None:
                    total += int(arr.nbytes)
        for st_dict in self._static_lru.values():
            for arr in st_dict.values():
                total += int(arr.nbytes)
        return total


class DynamicMTLWeighter:
    """Dynamic Multi-Task Loss Weighting (`MTL-DW`, Zhang et al., 2025 Eqs. 42-45).

    Balances Macro (siting) and Micro (routing) losses based on their relative descent rates:
        r_m(t-1) = L_m(t-1) / (L_m(t-2) + eps)
        w_m(t)   = 2 * exp(r_m / T) / sum_j exp(r_j / T)
    """

    def __init__(self, temperature: float = 2.0, ema_decay: float = 0.8) -> None:
        self.temperature = float(temperature)
        self.ema_decay = float(ema_decay)
        self._ema_prev: tuple[float, float] | None = None
        self._ema_curr: tuple[float, float] | None = None
        self.weights: tuple[float, float] = (1.0, 1.0)

    def get_weights(self) -> tuple[float, float]:
        """Return current `(w_macro, w_micro)` summing to `2.0`."""
        return self.weights

    def update(self, loss_macro: float, loss_micro: float) -> tuple[float, float]:
        """Update smoothed task loss history and recompute dynamic `(w_macro, w_micro)`."""
        lm = max(abs(float(loss_macro)), 1e-6)
        li = max(abs(float(loss_micro)), 1e-6)
        if self._ema_curr is None:
            self._ema_curr = (lm, li)
            self.weights = (1.0, 1.0)
            return self.weights

        self._ema_prev = self._ema_curr
        d = self.ema_decay
        self._ema_curr = (
            d * self._ema_curr[0] + (1.0 - d) * lm,
            d * self._ema_curr[1] + (1.0 - d) * li,
        )
        r_mac = min(max(self._ema_curr[0] / (self._ema_prev[0] + 1e-6), 0.1), 10.0)
        r_mic = min(max(self._ema_curr[1] / (self._ema_prev[1] + 1e-6), 0.1), 10.0)
        inv_t = 1.0 / max(self.temperature, 1e-3)
        m = max(r_mac * inv_t, r_mic * inv_t)
        e_mac = math.exp(r_mac * inv_t - m)
        e_mic = math.exp(r_mic * inv_t - m)
        denom = e_mac + e_mic
        self.weights = (2.0 * e_mac / denom, 2.0 * e_mic / denom)
        return self.weights


class DualTimescaleDSACAgent:
    """Candidate C: Dual-Timescale Masked Discrete-SAC Agent with PER, Auto-Alpha, and MTL-DW.

    100% drop-in compatible with `src/baselines.py:evaluate_episode` via `select_action(obs, inst)`.
    """

    def __init__(
        self,
        cfg: ThesisConfig,
        *,
        device: torch.device | str | None = None,
        d_model: int = 64,
        n_heads: int = 2,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        init_alpha_macro: float = 0.2,
        init_alpha_micro: float = 0.2,
        kappa_start: float = 0.35,
        kappa_end: float = 0.10,
        tau_ema: float = 0.005,
        gamma_micro: float = 0.995,
        gamma_macro: float = 0.99,
        n_step_micro: int = 5,
        reward_scale: float = 1e-3,
        micro_capacity: int = 50_000,
        macro_capacity: int = 15_000,
        alpha_per: float = 0.6,
        beta_is_start: float = 0.4,
        beta_is_end: float = 1.0,
        use_shaping: bool = False,
        use_bc_warmstart: bool = False,
        max_grad_norm: float = 1.0,
        eval_on_cpu: bool = True,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.tau_ema = float(tau_ema)
        self.gamma_micro = float(gamma_micro)
        self.gamma_macro = float(gamma_macro)
        self.n_step_micro = int(n_step_micro)
        self.reward_scale = float(reward_scale)
        self.kappa_start = float(kappa_start)
        self.kappa_end = float(kappa_end)
        self.kappa = float(kappa_start)
        self.beta_is_start = float(beta_is_start)
        self.beta_is_end = float(beta_is_end)
        self.beta_is = float(beta_is_start)
        self.use_shaping = bool(use_shaping)
        self.use_bc_warmstart = bool(use_bc_warmstart)
        self.max_grad_norm = float(max_grad_norm)
        self.eval_on_cpu = bool(eval_on_cpu)

        # Networks: 3 trainable (302,838 params) + 2 frozen EMA targets (218,448 params)
        self.actor = DualTimescaleMaskedActor(d_model=self.d_model, n_heads=self.n_heads).to(
            self.device
        )
        self.q1 = DualTimescaleMaskedDuelingQ(d_model=self.d_model, n_heads=self.n_heads).to(
            self.device
        )
        self.q2 = DualTimescaleMaskedDuelingQ(d_model=self.d_model, n_heads=self.n_heads).to(
            self.device
        )
        self.q1_tgt = copy.deepcopy(self.q1).to(self.device)
        self.q2_tgt = copy.deepcopy(self.q2).to(self.device)
        for tgt in (self.q1_tgt, self.q2_tgt):
            tgt.eval()
            for p in tgt.parameters():
                p.requires_grad_(False)

        # Optional lazy CPU mirror for sub-0.15s B=1 inference when training on GPU
        self._cpu_actor: DualTimescaleMaskedActor | None = None
        self._actor_version: int = 0
        self._cpu_actor_version: int = -1

        # Optimizers
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=critic_lr)
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=critic_lr)

        # Separate Automatic Entropy Temperatures (macro & micro)
        self.log_alpha_macro = torch.tensor(
            math.log(max(init_alpha_macro, 1e-4)),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        self.log_alpha_micro = torch.tensor(
            math.log(max(init_alpha_micro, 1e-4)),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        self.alpha_macro_opt = torch.optim.Adam([self.log_alpha_macro], lr=alpha_lr)
        self.alpha_micro_opt = torch.optim.Adam([self.log_alpha_micro], lr=alpha_lr)

        # Dynamic PID-Lagrangian controller, optional telescoping shaper (unit-scaled), MTL-DW, PER buffer
        self.pid = RunningPIDLagrangian(cfg)
        self.shaper = TelescopingPotentialShaper(
            cfg,
            w1=2.0 * self.reward_scale,
            w2=0.5 * self.reward_scale,
            gamma=self.gamma_micro,
            beta=1.0 if self.use_shaping else 0.0,
            enabled=self.use_shaping,
        )
        self.mtl_critic = DynamicMTLWeighter(temperature=2.0)
        self.mtl_actor = DynamicMTLWeighter(temperature=2.0)
        self.replay = DualTimescalePERBuffer(
            micro_capacity=micro_capacity,
            macro_capacity=macro_capacity,
            alpha_per=alpha_per,
            n_step_micro=self.n_step_micro,
            gamma_micro=self.gamma_micro,
            gamma_macro=self.gamma_macro,
            seed=seed,
        )

        # Zero-edit stateful feature extractor for drop-in select_action & rollouts
        self.feature_extractor = StatefulV2FeatureExtractor(cfg)
        self.total_updates: int = 0

    @property
    def alpha_macro(self) -> torch.Tensor:
        return self.log_alpha_macro.exp()

    @property
    def alpha_micro(self) -> torch.Tensor:
        return self.log_alpha_micro.exp()

    def set_progress(self, progress: float) -> None:
        """Anneal `kappa` (0.35->0.10), PER IS `beta` (0.4->1.0), and optional shaper `beta`."""
        p = float(np.clip(progress, 0.0, 1.0))
        self.kappa = self.kappa_start + p * (self.kappa_end - self.kappa_start)
        self.beta_is = self.beta_is_start + p * (self.beta_is_end - self.beta_is_start)
        if self.use_shaping:
            self.shaper.anneal_beta(p)

    def _invalidate_caches(self) -> None:
        self._actor_version += 1
        self.actor.invalidate_static_cache()
        self.q1.invalidate_static_cache()
        self.q2.invalidate_static_cache()
        self.q1_tgt.invalidate_static_cache()
        self.q2_tgt.invalidate_static_cache()
        if self._cpu_actor is not None:
            self._cpu_actor.invalidate_static_cache()

    def _get_inference_actor(self) -> tuple[DualTimescaleMaskedActor, torch.device]:
        """Return actor and device for fast `B=1` inference (uses CPU mirror when on CUDA)."""
        if self.device.type == "cpu" or not self.eval_on_cpu:
            return self.actor, self.device
        if self._cpu_actor is None:
            self._cpu_actor = DualTimescaleMaskedActor(
                d_model=self.d_model, n_heads=self.n_heads
            ).to("cpu")
            self._cpu_actor.eval()
        if self._cpu_actor_version != self._actor_version:
            self._cpu_actor.load_state_dict(
                {k: v.detach().to("cpu") for k, v in self.actor.state_dict().items()}
            )
            self._cpu_actor.invalidate_static_cache()
            self._cpu_actor_version = self._actor_version
        return self._cpu_actor, torch.device("cpu")

    def select_action(
        self,
        obs: dict[str, Any],
        inst: dict[str, Any],
        deterministic: bool = True,
    ) -> tuple[int, float, float, dict[str, Any]]:
        """Drop-in policy action selector compatible with `src/baselines.py:evaluate_episode`.

        Uses `Actor` only + `StatefulV2FeatureExtractor` + fast masked argmax at `deterministic=True`.
        """
        valid_mask_raw = np.asarray(obs["valid_mask"], dtype=np.bool_)
        if deterministic and int(np.count_nonzero(valid_mask_raw)) == 1:
            self.feature_extractor._ensure_initialized(inst)
            self.feature_extractor._sync_implicit_transition(obs, inst)
            action = int(np.flatnonzero(valid_mask_raw)[0])
            self.feature_extractor.observe_action(action, obs, inst)
            return action, 0.0, 0.0, {}

        np_feat = self.feature_extractor.extract_numpy(obs, inst)
        static_cache = self.feature_extractor.static_cache
        assert static_cache is not None

        actor_net, inf_dev = self._get_inference_actor()
        stage_i = int(obs["stage_I"])
        cur_node_idx = int(np_feat["cur_node_idx"])
        origin_ccs_idx = int(np_feat["origin_ccs_idx"])

        if inf_dev.type == "cpu":
            logits_np = actor_net.forward_single_numpy(
                static_cache=static_cache,
                x_dyn_act=np_feat["x_dyn_act"],
                x_ctx=np_feat["x_ctx"],
                stage_i=stage_i,
                cur_node_idx=cur_node_idx,
                origin_ccs_idx=origin_ccs_idx,
            )
            if deterministic:
                masked_np = np.where(np_feat["valid_mask"], logits_np, np.float32(_MASK_FILL_VALUE))
                action = int(np.argmax(masked_np))
                log_prob = 0.0
            else:
                with torch.inference_mode():
                    act_t, lp_t, _ = safe_masked_categorical(
                        torch.from_numpy(logits_np),
                        torch.from_numpy(np_feat["valid_mask"]),
                        deterministic=False,
                    )
                    action = int(act_t.item())
                    log_prob = float(lp_t.item())
        else:
            with torch.inference_mode():
                x_dyn_t = torch.from_numpy(np_feat["x_dyn_act"]).to(inf_dev, non_blocking=True)
                x_ctx_t = torch.from_numpy(np_feat["x_ctx"]).to(inf_dev, non_blocking=True)
                valid_t = torch.from_numpy(np_feat["valid_mask"]).to(inf_dev, non_blocking=True)
                logits = actor_net.forward_single(
                    static_cache=static_cache,
                    x_dyn_act=x_dyn_t,
                    x_ctx=x_ctx_t,
                    stage_i=stage_i,
                    cur_node_idx=cur_node_idx,
                    origin_ccs_idx=origin_ccs_idx,
                )
                if deterministic:
                    action = int(fast_masked_argmax(logits, valid_t).item())
                    log_prob = 0.0
                else:
                    act_t, lp_t, _ = safe_masked_categorical(logits, valid_t, deterministic=False)
                    action = int(act_t.item())
                    log_prob = float(lp_t.item())

        self.feature_extractor.observe_action(action, obs, inst)
        return action, log_prob, 0.0, {}

    def collect_episode(
        self,
        env: EVBatterySwapSMDPEnv | V2SMDPWrapper,
        *,
        seed: int = 42,
        deterministic: bool = False,
        explore_random_prob: float = 0.0,
        update_pid: bool = True,
        store_in_replay: bool = True,
    ) -> dict[str, float]:
        """Roll out one full episode via `V2SMDPWrapper`, push Macro & Micro transitions, update PID."""
        wrapped = (
            env
            if isinstance(env, V2SMDPWrapper)
            else V2SMDPWrapper(env, shaper=self.shaper if self.use_shaping else None, eval_mode=False)
        )
        obs = wrapped.reset(seed=seed)
        inst = wrapped.inst
        static_cache = self.feature_extractor.reset(inst)

        done = False
        steps_log: list[dict[str, Any]] = []
        sigma_values: list[float] = []
        cum_cost = 0.0
        stockouts = 0.0

        actor_net, inf_dev = self._get_inference_actor()
        actor_net.eval()

        while not done:
            feat = self.feature_extractor.extract_numpy(obs, inst)
            valid_mask = np.asarray(feat["valid_mask"], dtype=np.bool_)
            stage_i = int(obs["stage_I"])
            active_van = int(obs["active_van"])

            if explore_random_prob > 0.0 and self.replay.rng.random() < explore_random_prob:
                valid_idx = np.flatnonzero(valid_mask)
                action = int(self.replay.rng.choice(valid_idx))
            else:
                with torch.inference_mode():
                    if inf_dev.type == "cpu":
                        logits_np = actor_net.forward_single_numpy(
                            static_cache=static_cache,
                            x_dyn_act=feat["x_dyn_act"],
                            x_ctx=feat["x_ctx"],
                            stage_i=stage_i,
                            cur_node_idx=int(feat["cur_node_idx"]),
                            origin_ccs_idx=int(feat["origin_ccs_idx"]),
                        )
                        logits = torch.from_numpy(logits_np)
                        valid_t = torch.from_numpy(valid_mask)
                    else:
                        x_dyn_t = torch.from_numpy(feat["x_dyn_act"]).to(inf_dev, non_blocking=True)
                        x_ctx_t = torch.from_numpy(feat["x_ctx"]).to(inf_dev, non_blocking=True)
                        valid_t = torch.from_numpy(valid_mask).to(inf_dev, non_blocking=True)
                        logits = actor_net.forward_single(
                            static_cache=static_cache,
                            x_dyn_act=x_dyn_t,
                            x_ctx=x_ctx_t,
                            stage_i=stage_i,
                            cur_node_idx=int(feat["cur_node_idx"]),
                            origin_ccs_idx=int(feat["origin_ccs_idx"]),
                        )
                    if deterministic:
                        action = int(fast_masked_argmax(logits, valid_t).item())
                    else:
                        act_t, _, _ = safe_masked_categorical(logits, valid_t, deterministic=False)
                        action = int(act_t.item())

            self.feature_extractor.observe_action(action, obs, inst)
            obs_next, _, done, info = wrapped.step(action)

            sigma_values.append(float(info["sigma_t"]))
            cum_cost = float(info["cum_cost"])
            stockouts = float(info["total_stockouts"])

            steps_log.append(
                {
                    "feat": feat,
                    "action": action,
                    "stage_I": stage_i,
                    "active_van": active_van,
                    "raw_cost_no_pid": float(info["raw_cost_no_pid"]),
                    "sigma_excess": float(info["sigma_excess"]),
                    "shaping_delta": float(info["shaping_delta"]),
                    "done": bool(done),
                }
            )
            obs = obs_next

        n_micro, n_macro = (0, 0)
        if store_in_replay:
            n_micro, n_macro = self.replay.add_episode(static_cache, steps_log)

        if update_pid and sigma_values:
            self.pid.update_from_batch(sigma_values)

        return {
            "cum_cost": cum_cost,
            "stockouts": stockouts,
            "steps": float(len(steps_log)),
            "n_micro_added": float(n_micro),
            "n_macro_added": float(n_macro),
            "lambda_pid": float(self.pid.current_lambda),
            "max_sigma_t": float(max(sigma_values)) if sigma_values else 0.0,
        }

    def _compute_phase_losses(
        self,
        batch: dict[str, Any],
        phase: str,
    ) -> dict[str, Any]:
        """Compute exact masked Soft-Bellman critic, actor, and adaptive alpha losses for one phase."""
        curr_obs = batch["obs"]
        next_obs = batch["next_obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        done = batch["done"]
        gamma_pow = batch["gamma_pow"]
        is_weights = batch["is_weights"]

        valid_mask = curr_obs["valid_mask"]
        next_valid_mask = next_obs["valid_mask"]

        # 1. Exact Masked Soft-Bellman Target over A_valid(s')
        with torch.no_grad():
            next_logits = self.actor(next_obs)  # Mixed-safe (s' may be macro or micro)
            next_masked = next_logits.float().masked_fill(~next_valid_mask, _MASK_FILL_VALUE)
            next_log_p = F.log_softmax(next_masked, dim=-1)
            next_probs = torch.exp(next_log_p).masked_fill(~next_valid_mask, 0.0)
            next_safe_log_p = next_log_p.masked_fill(~next_valid_mask, 0.0)

            next_q1 = self.q1_tgt(next_obs)
            next_q2 = self.q2_tgt(next_obs)
            next_q_min = torch.minimum(next_q1, next_q2)

            next_stage = next_obs["stage_I"]  # [B, 1]
            alpha_next = next_stage * self.alpha_macro.detach() + (1.0 - next_stage) * self.alpha_micro.detach()
            v_soft_next = (next_probs * (next_q_min - alpha_next * next_safe_log_p)).sum(dim=-1)
            td_target = rewards + (1.0 - done) * gamma_pow * v_soft_next

        # 2. Twin Masked Dueling Q-Critics (Huber loss weighted by PER IS weights)
        q1_all = self.q1(curr_obs, phase=phase)
        q2_all = self.q2(curr_obs, phase=phase)
        q1_a = q1_all.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        q2_a = q2_all.gather(1, actions.unsqueeze(-1)).squeeze(-1)

        loss_q1 = (is_weights * F.smooth_l1_loss(q1_a, td_target, beta=1.0, reduction="none")).mean()
        loss_q2 = (is_weights * F.smooth_l1_loss(q2_a, td_target, beta=1.0, reduction="none")).mean()
        td_err_np = (
            0.5 * ((q1_a - td_target).abs() + (q2_a - td_target).abs())
        ).detach().cpu().numpy()

        # 3. Exact Masked Policy Loss & Adaptive Target Entropy Alpha Loss
        logits = self.actor(curr_obs, phase=phase)
        masked_logits = logits.float().masked_fill(~valid_mask, _MASK_FILL_VALUE)
        log_p = F.log_softmax(masked_logits, dim=-1)
        probs = torch.exp(log_p).masked_fill(~valid_mask, 0.0)
        safe_log_p = log_p.masked_fill(~valid_mask, 0.0)

        q_min_det = torch.minimum(q1_all, q2_all).detach()
        alpha_val = self.alpha_macro.detach() if phase == "macro" else self.alpha_micro.detach()
        loss_pi = (probs * (alpha_val * safe_log_p - q_min_det)).sum(dim=-1).mean()

        entropy = -(probs * safe_log_p).sum(dim=-1)
        valid_count = valid_mask.float().sum(dim=-1)
        nontrivial = valid_count > 1.5
        log_alpha = self.log_alpha_macro if phase == "macro" else self.log_alpha_micro
        if bool(nontrivial.any()):
            h_target = self.kappa * torch.log(valid_count[nontrivial])
            loss_alpha = (log_alpha * (entropy[nontrivial].detach() - h_target)).mean()
        else:
            loss_alpha = log_alpha * 0.0

        return {
            "loss_q1": loss_q1,
            "loss_q2": loss_q2,
            "loss_pi": loss_pi,
            "loss_alpha": loss_alpha,
            "td_err_np": td_err_np,
            "entropy_mean": float(entropy.mean().item()),
        }

    def _soft_update_targets(self) -> None:
        tau = self.tau_ema
        with torch.no_grad():
            for p_src, p_tgt in zip(self.q1.parameters(), self.q1_tgt.parameters()):
                p_tgt.data.lerp_(p_src.data, tau)
            for p_src, p_tgt in zip(self.q2.parameters(), self.q2_tgt.parameters()):
                p_tgt.data.lerp_(p_src.data, tau)

    def update(
        self,
        *,
        batch_size: int = 64,
        macro_batch_size: int | None = None,
        min_micro_samples: int = 16,
        min_macro_samples: int = 4,
        update_actor: bool = True,
    ) -> dict[str, float]:
        """Perform one Dual-Timescale Masked Discrete-SAC gradient update with MTL-DW & EMA."""
        has_micro = self.replay.micro.active_count() >= min_micro_samples
        has_macro = self.replay.macro.active_count() >= min_macro_samples
        if not has_micro and not has_macro:
            return {"updated": 0.0}

        self.actor.train()
        self.q1.train()
        self.q2.train()

        lam_pid = float(self.pid.current_lambda)
        beta_shp = float(self.shaper.beta) if self.use_shaping else 0.0

        mic_res: dict[str, Any] | None = None
        mac_res: dict[str, Any] | None = None
        mic_batch: dict[str, Any] | None = None
        mac_batch: dict[str, Any] | None = None

        if has_micro:
            bs_mic = min(batch_size, self.replay.micro.active_count())
            mic_batch = self.replay.sample_batch(
                batch_size=bs_mic,
                current_lambda_pid=lam_pid,
                reward_scale=self.reward_scale,
                use_shaping=self.use_shaping,
                phase="micro",
                beta_is=self.beta_is,
                beta_shaping=beta_shp,
                device=self.device,
            )
            mic_res = self._compute_phase_losses(mic_batch, phase="micro")

        if has_macro:
            bs_mac = min(
                batch_size if macro_batch_size is None else macro_batch_size,
                self.replay.macro.active_count(),
            )
            mac_batch = self.replay.sample_batch(
                batch_size=bs_mac,
                current_lambda_pid=lam_pid,
                reward_scale=self.reward_scale,
                use_shaping=self.use_shaping,
                phase="macro",
                beta_is=self.beta_is,
                beta_shaping=beta_shp,
                device=self.device,
            )
            mac_res = self._compute_phase_losses(mac_batch, phase="macro")

        # Dynamic Multi-Task Loss Weighting (MTL-DW)
        w_q_mac, w_q_mic = self.mtl_critic.get_weights()
        w_pi_mac, w_pi_mic = self.mtl_actor.get_weights()

        if mac_res is not None and mic_res is not None:
            total_q1 = w_q_mac * mac_res["loss_q1"] + w_q_mic * mic_res["loss_q1"]
            total_q2 = w_q_mac * mac_res["loss_q2"] + w_q_mic * mic_res["loss_q2"]
            total_pi = w_pi_mac * mac_res["loss_pi"] + w_pi_mic * mic_res["loss_pi"]
            self.mtl_critic.update(
                0.5 * (float(mac_res["loss_q1"].item()) + float(mac_res["loss_q2"].item())),
                0.5 * (float(mic_res["loss_q1"].item()) + float(mic_res["loss_q2"].item())),
            )
            self.mtl_actor.update(
                float(mac_res["loss_pi"].item()),
                float(mic_res["loss_pi"].item()),
            )
        elif mic_res is not None:
            total_q1 = mic_res["loss_q1"]
            total_q2 = mic_res["loss_q2"]
            total_pi = mic_res["loss_pi"]
        else:
            assert mac_res is not None
            total_q1 = mac_res["loss_q1"]
            total_q2 = mac_res["loss_q2"]
            total_pi = mac_res["loss_pi"]

        # Step Q1, Q2, and Actor with gradient clipping
        self.q1_opt.zero_grad(set_to_none=True)
        total_q1.backward()
        nn.utils.clip_grad_norm_(self.q1.parameters(), self.max_grad_norm)
        self.q1_opt.step()

        self.q2_opt.zero_grad(set_to_none=True)
        total_q2.backward()
        nn.utils.clip_grad_norm_(self.q2.parameters(), self.max_grad_norm)
        self.q2_opt.step()

        if update_actor:
            self.actor_opt.zero_grad(set_to_none=True)
            total_pi.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            self.actor_opt.step()

            # Step separate macro & micro entropy temperatures
            if mac_res is not None:
                self.alpha_macro_opt.zero_grad(set_to_none=True)
                mac_res["loss_alpha"].backward()
                self.alpha_macro_opt.step()
                with torch.no_grad():
                    self.log_alpha_macro.clamp_(-6.0, 2.0)

            if mic_res is not None:
                self.alpha_micro_opt.zero_grad(set_to_none=True)
                mic_res["loss_alpha"].backward()
                self.alpha_micro_opt.step()
                with torch.no_grad():
                    self.log_alpha_micro.clamp_(-6.0, 2.0)

        # Update PER priorities
        if mic_res is not None and mic_batch is not None:
            self.replay.update_priorities("micro", mic_batch["indices"], mic_res["td_err_np"] + 1e-5)
        if mac_res is not None and mac_batch is not None:
            self.replay.update_priorities("macro", mac_batch["indices"], mac_res["td_err_np"] + 1e-5)

        # EMA target smoothing & static cache invalidation
        self._soft_update_targets()
        self._invalidate_caches()
        self.total_updates += 1

        w_q_next = self.mtl_critic.get_weights()
        w_pi_next = self.mtl_actor.get_weights()
        return {
            "updated": 1.0,
            "loss_q1": float(total_q1.item()),
            "loss_q2": float(total_q2.item()),
            "loss_pi": float(total_pi.item()),
            "alpha_macro": float(self.alpha_macro.item()),
            "alpha_micro": float(self.alpha_micro.item()),
            "mtl_w_q_macro": float(w_q_next[0]),
            "mtl_w_q_micro": float(w_q_next[1]),
            "mtl_w_pi_macro": float(w_pi_next[0]),
            "mtl_w_pi_micro": float(w_pi_next[1]),
            "entropy_macro": mac_res["entropy_mean"] if mac_res is not None else 0.0,
            "entropy_micro": mic_res["entropy_mean"] if mic_res is not None else 0.0,
            "lambda_pid": lam_pid,
        }

    def warm_start_bc(
        self,
        env: EVBatterySwapSMDPEnv | V2SMDPWrapper,
        *,
        n_episodes: int = 4,
        n_steps: int = 30,
        batch_size: int = 64,
        seed_start: int = 100,
        teacher_policy: Any | None = None,
        seed_replay: bool = True,
        pretrain_q_steps: int = 0,
    ) -> dict[str, float]:
        """Optional ablatable Stage-1 Behavior-Cloning warm-start on `SharpUrgencyPolicy`."""
        teacher = SharpUrgencyPolicy(self.cfg) if teacher_policy is None else teacher_policy
        wrapped = (
            env
            if isinstance(env, V2SMDPWrapper)
            else V2SMDPWrapper(env, shaper=self.shaper if self.use_shaping else None, eval_mode=False)
        )

        bc_samples: list[tuple[StaticEpisodeCache, dict[str, Any], int]] = []
        for ep in range(n_episodes):
            obs = wrapped.reset(seed=seed_start + ep)
            inst = wrapped.inst
            static_cache = self.feature_extractor.reset(inst)
            done = False
            ep_steps: list[dict[str, Any]] = []
            sigma_vals: list[float] = []

            while not done:
                feat = self.feature_extractor.extract_numpy(obs, inst)
                action, _, _, _ = teacher.select_action(obs, inst, deterministic=True)
                self.feature_extractor.observe_action(action, obs, inst)
                obs_next, _, done, info = wrapped.step(action)

                bc_samples.append((static_cache, feat, int(action)))
                sigma_vals.append(float(info["sigma_t"]))
                ep_steps.append(
                    {
                        "feat": feat,
                        "action": int(action),
                        "stage_I": int(obs["stage_I"]),
                        "active_van": int(obs["active_van"]),
                        "raw_cost_no_pid": float(info["raw_cost_no_pid"]),
                        "sigma_excess": float(info["sigma_excess"]),
                        "shaping_delta": float(info["shaping_delta"]),
                        "done": bool(done),
                    }
                )
                obs = obs_next

            if seed_replay:
                self.replay.add_episode(static_cache, ep_steps)
            if sigma_vals:
                self.pid.update_from_batch(sigma_vals)

        if not bc_samples:
            return {"bc_loss": 0.0, "bc_acc": 0.0, "bc_steps": 0.0, "bc_samples": 0.0}

        self.actor.train()
        last_loss = 0.0
        last_acc = 0.0
        n_tot = len(bc_samples)

        for _ in range(n_steps):
            sel = self.replay.rng.integers(0, n_tot, size=min(batch_size, n_tot))
            chosen = [bc_samples[int(i)] for i in sel]
            x_ccs_s = torch.as_tensor(
                np.stack([c[0].x_ccs_static for c in chosen], axis=0),
                dtype=torch.float32,
                device=self.device,
            )
            x_bss_s = torch.as_tensor(
                np.stack([c[0].x_bss_static for c in chosen], axis=0),
                dtype=torch.float32,
                device=self.device,
            )
            e_full = torch.as_tensor(
                np.stack([c[0].e_full for c in chosen], axis=0),
                dtype=torch.float32,
                device=self.device,
            )
            knn_mask = torch.as_tensor(
                np.stack([c[0].knn_bool_mask for c in chosen], axis=0),
                dtype=torch.bool,
                device=self.device,
            )
            adj_et = torch.as_tensor(
                np.stack([c[0].adj_et for c in chosen], axis=0),
                dtype=torch.float32,
                device=self.device,
            )
            x_dyn = torch.as_tensor(
                np.stack([c[1]["x_dyn_act"] for c in chosen], axis=0),
                dtype=torch.float32,
                device=self.device,
            )
            valid_mask = torch.as_tensor(
                np.stack([c[1]["valid_mask"] for c in chosen], axis=0),
                dtype=torch.bool,
                device=self.device,
            )
            batch = {
                "x_ccs_static": x_ccs_s,
                "x_bss_static": x_bss_s,
                "e_full": e_full,
                "knn_bool_mask": knn_mask,
                "adj_et": adj_et,
                "x_dyn_act": x_dyn,
                "a_feat": x_dyn[:, :, 20:],
                "x_ctx": torch.as_tensor(
                    np.stack([c[1]["x_ctx"] for c in chosen], axis=0),
                    dtype=torch.float32,
                    device=self.device,
                ),
                "stage_I": torch.as_tensor(
                    np.stack([c[1]["stage_I"] for c in chosen], axis=0),
                    dtype=torch.float32,
                    device=self.device,
                ),
                "cur_node_idx": torch.as_tensor(
                    [int(c[1]["cur_node_idx"]) for c in chosen],
                    dtype=torch.long,
                    device=self.device,
                ),
                "origin_ccs_idx": torch.as_tensor(
                    [int(c[1]["origin_ccs_idx"]) for c in chosen],
                    dtype=torch.long,
                    device=self.device,
                ),
                "valid_mask": valid_mask,
            }
            targets = torch.as_tensor([c[2] for c in chosen], dtype=torch.long, device=self.device)

            logits = self.actor(batch)
            masked_logits = logits.float().masked_fill(~valid_mask, _MASK_FILL_VALUE)
            loss = F.cross_entropy(masked_logits, targets)

            self.actor_opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            self.actor_opt.step()

            with torch.no_grad():
                preds = masked_logits.argmax(dim=-1)
                last_acc = float((preds == targets).float().mean().item())
                last_loss = float(loss.item())

        q_loss_last = 0.0
        if pretrain_q_steps > 0 and seed_replay:
            for _ in range(pretrain_q_steps):
                q_stats = self.update(batch_size=batch_size, update_actor=False)
                q_loss_last = 0.5 * (
                    q_stats.get("loss_q1", 0.0) + q_stats.get("loss_q2", 0.0)
                )

        self._invalidate_caches()
        return {
            "bc_loss": last_loss,
            "bc_acc": last_acc,
            "bc_steps": float(n_steps),
            "bc_samples": float(n_tot),
            "q_pretrain_loss": q_loss_last,
        }

    def state_dict(self) -> dict[str, Any]:
        """Serialize full agent state for safe checkpointing."""
        return {
            "actor": self.actor.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "q1_tgt": self.q1_tgt.state_dict(),
            "q2_tgt": self.q2_tgt.state_dict(),
            "log_alpha_macro": float(self.log_alpha_macro.item()),
            "log_alpha_micro": float(self.log_alpha_micro.item()),
            "pid": self.pid.state_dict(),
            "total_updates": self.total_updates,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore full agent state and invalidate static caches."""
        self.actor.load_state_dict(state["actor"])
        self.q1.load_state_dict(state["q1"])
        self.q2.load_state_dict(state["q2"])
        self.q1_tgt.load_state_dict(state["q1_tgt"])
        self.q2_tgt.load_state_dict(state["q2_tgt"])
        with torch.no_grad():
            self.log_alpha_macro.fill_(float(state["log_alpha_macro"]))
            self.log_alpha_micro.fill_(float(state["log_alpha_micro"]))
        self.pid.load_state_dict(state["pid"])
        self.total_updates = int(state.get("total_updates", 0))
        self._invalidate_caches()
