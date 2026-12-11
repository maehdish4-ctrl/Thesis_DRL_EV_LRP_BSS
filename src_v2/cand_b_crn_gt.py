"""Candidate B: StaticEdgeGT + Dynamic SRU-Pointer + Critic-Free CRN-REINFORCE.

Strictly isolated in `src_v2/`: accesses ZERO private `env.state` attributes and makes
ZERO edits to locked `src/` modules.

Architecture (Section 3.2 of `docs/v2_redesign/diagnosis_and_proposals.md`):
  - `EdgeBiasedGTLayer`: Pre-LN feature `LayerNorm(96)` (ZERO `InstanceNorm1d`),
    4-head MHA with additive per-head pairwise edge bias `B_edge [B, 4, N, N]`
    and `knn_bool_mask`, plus `SiLU` FFN `96 -> 192 -> 96`.
  - `StaticEdgeGTEncoder`: Runs ONCE per episode (`t=0`) keyed by `inst_id` during
    inference, caching `(H_stat_proj [1, N, 96], h_bar_stat [1, 96])`.
  - `DynamicSRUPointerDecoder`: Per-step `32 -> 96` dynamic+action fusion, `35 -> 96`
    non-aliased context projection, per-van SRU gate (Huang et al., 2025 Eqs. 42-45),
    dual-phase `q_loc(384->96)` / `q_route(480->96)` query switch, valid-masked
    cross-attention glimpse, and `10.0 * tanh(...)` pointer with `act_bias(12->1)`.
  - `StaticEdgeGTCRNPolicy`: Exact `297,569` trainable parameters (`0` critic params,
    `0` `InstanceNorm1d` modules).
  - `CRNReinforceAgent`: Critic-free Common-Random-Numbers (CRN) Leave-One-Out
    multi-trajectory REINFORCE with optional time-aligned causal RLOO, forced-diverse
    `t=0` CCS starts, `K=2` PPO-style clipped importance-ratio reuse, cosine-decayed
    entropy regularization, exact PID-Lagrangian return preservation, and zero-leakage
    single-pass online `select_action` compatible with `src/baselines.py:evaluate_episode`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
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
    build_static_episode_cache,
    fast_masked_argmax,
    safe_masked_categorical,
)

__all__ = [
    "CRNReinforceAgent",
    "DynamicSRUPointerDecoder",
    "EdgeBiasedGTLayer",
    "StaticEdgeGTCRNPolicy",
    "StaticEdgeGTEncoder",
]

_LOGIT_CLIP: float = 10.0
_ATTN_MASK_FILL: float = -1e9
_INVALID_LOGIT_FILL: float = -1e8


@torch.jit.script
def _jit_decode_single(
    h_stat_proj: torch.Tensor,
    h_bar_stat: torch.Tensor,
    x_dyn_act: torch.Tensor,
    x_ctx: torch.Tensor,
    valid_mask: torch.Tensor,
    c_prev: torch.Tensor,
    stage_i: int,
    cur_node_idx: int,
    origin_ccs_idx: int,
    w_dyn: torch.Tensor,
    b_dyn: torch.Tensor,
    w_ctx: torch.Tensor,
    b_ctx: torch.Tensor,
    w_sru: torch.Tensor,
    b_sru: torch.Tensor,
    sru_vf: torch.Tensor,
    sru_vr: torch.Tensor,
    w_qloc: torch.Tensor,
    b_qloc: torch.Tensor,
    w_qroute: torch.Tensor,
    b_qroute: torch.Tensor,
    w_gk: torch.Tensor,
    b_gk: torch.Tensor,
    w_pk: torch.Tensor,
    b_pk: torch.Tensor,
    w_ab: torch.Tensor,
    b_ab: torch.Tensor,
    inv_sqrt_d: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """TorchScript-fused 2D `B=1` decoder step eliminating Python dispatch overhead."""
    h_cand = F.silu(h_stat_proj + F.linear(x_dyn_act, w_dyn, b_dyn))
    h_ctx = F.silu(F.linear(x_ctx, w_ctx, b_ctx))
    h_bar_dyn = h_cand.mean(dim=0)
    h_cur = h_cand[cur_node_idx]

    u_t = h_ctx + h_cur
    gates = F.linear(u_t, w_sru, b_sru)
    x_tilde, f_g, r_g = gates.chunk(3, dim=0)
    f_t = torch.sigmoid(f_g + sru_vf * c_prev)
    r_t = torch.sigmoid(r_g + sru_vr * c_prev)
    c_next = f_t * c_prev + (1.0 - f_t) * x_tilde
    h_sru = r_t * torch.tanh(c_next) + (1.0 - r_t) * u_t

    if stage_i == 1:
        q_t = F.linear(torch.cat((h_bar_stat, h_bar_dyn, h_sru, h_ctx), dim=0), w_qloc, b_qloc)
    else:
        h_orig = h_cand[origin_ccs_idx]
        q_t = F.linear(
            torch.cat((h_bar_dyn, h_orig, h_cur, h_sru, h_ctx), dim=0), w_qroute, b_qroute
        )

    k_g = F.linear(h_cand, w_gk, b_gk)
    g_scores = torch.mv(k_g, q_t) * inv_sqrt_d
    g_scores = g_scores.masked_fill(~valid_mask, -1e9)
    alpha = F.softmax(g_scores, dim=0)
    q_final = q_t + torch.mv(h_cand.t(), alpha)

    k_p = F.linear(h_cand, w_pk, b_pk)
    ptr_scores = torch.mv(k_p, q_final) * inv_sqrt_d
    bias_scores = F.linear(x_dyn_act[:, 20:], w_ab, b_ab).squeeze(-1)
    raw_logits = 10.0 * torch.tanh(ptr_scores + bias_scores)
    return raw_logits, c_next


class EdgeBiasedGTLayer(nn.Module):
    """Pre-LN Edge-Biased Graph Transformer layer with feature LayerNorm (ZERO InstanceNorm1d)."""

    def __init__(
        self,
        d_model: int = 96,
        n_heads: int = 4,
        d_ff: int = 192,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_bias: torch.Tensor,
        knn_bool_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Pre-LN edge-biased multi-head self-attention + SiLU FFN.

        Args:
            x: `[B, N, D]` node representations.
            edge_bias: `[B, H, N, N]` additive per-head pairwise edge bias.
            knn_bool_mask: `[B, N, N]` bool mask (`True` = blocked, `False` = allowed).
        """
        bsz, n_nodes, d_model = x.shape
        x_norm = self.norm1(x)
        qkv = self.qkv(x_norm).view(bsz, n_nodes, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # [B, H, N, d_h]
        k = qkv[:, :, 1].permute(0, 2, 1, 3)  # [B, H, N, d_h]
        v = qkv[:, :, 2].permute(0, 2, 1, 3)  # [B, H, N, d_h]

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + edge_bias
        attn_scores = attn_scores.masked_fill(knn_bool_mask.unsqueeze(1), _ATTN_MASK_FILL)
        attn_probs = F.softmax(attn_scores, dim=-1)

        attn_out = torch.matmul(attn_probs, v).permute(0, 2, 1, 3).contiguous()
        attn_out = attn_out.view(bsz, n_nodes, d_model)

        x = x + self.out_proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class StaticEdgeGTEncoder(nn.Module):
    """Static-once 2-layer Pre-LN Edge-Biased Graph Transformer encoder (`t=0` cached)."""

    def __init__(
        self,
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 192,
        d_ccs_static: int = 6,
        d_bss_static: int = 8,
        d_edge: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff

        self.proj_ccs_s = nn.Linear(d_ccs_static, d_model)
        self.proj_bss_s = nn.Linear(d_bss_static, d_model)
        self.proj_edge_node = nn.Linear(d_edge, d_model)
        self.proj_edge_bias = nn.Sequential(
            nn.Linear(d_edge, 16),
            nn.SiLU(),
            nn.Linear(16, n_heads),
        )
        self.layers = nn.ModuleList(
            [
                EdgeBiasedGTLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff)
                for _ in range(n_layers)
            ]
        )
        self.stat_proj = nn.Linear(d_model, d_model)

        # Inference-only static episode cache keyed by (inst_id, device_str, version)
        self._cache_key: tuple[int, str, int] | None = None
        self._cache_val: tuple[torch.Tensor, torch.Tensor] | None = None
        self._cache_version: int = 0
        self.encode_call_count: int = 0

    def clear_cache(self) -> None:
        """Invalidate cached static embeddings (e.g., after weight updates)."""
        self._cache_key = None
        self._cache_val = None
        self._cache_version += 1

    def encode_uncached(
        self,
        x_ccs_static: torch.Tensor,
        x_bss_static: torch.Tensor,
        e_full: torch.Tensor,
        e_mean_out: torch.Tensor,
        knn_bool_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run full 2-layer Edge-Biased GT forward pass without caching."""
        self.encode_call_count += 1
        h_ccs = self.proj_ccs_s(x_ccs_static)
        h_bss = self.proj_bss_s(x_bss_static)
        h = torch.cat([h_ccs, h_bss], dim=1) + self.proj_edge_node(e_mean_out)

        edge_bias = self.proj_edge_bias(e_full).permute(0, 3, 1, 2).contiguous()  # [B, H, N, N]
        mask_bool = knn_bool_mask.bool()
        for layer in self.layers:
            h = layer(h, edge_bias, mask_bool)

        h_stat_proj = self.stat_proj(h)  # [B, N, D]
        h_bar_stat = h.mean(dim=1)  # [B, D]
        return h_stat_proj, h_bar_stat

    def forward(
        self,
        x_ccs_static: torch.Tensor,
        x_bss_static: torch.Tensor,
        e_full: torch.Tensor,
        e_mean_out: torch.Tensor,
        knn_bool_mask: torch.Tensor,
        inst_id: int | None = None,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode static episode topology, caching `(H_stat_proj, h_bar_stat)` at inference."""
        can_cache = (
            use_cache
            and inst_id is not None
            and x_ccs_static.shape[0] == 1
            and not torch.is_grad_enabled()
        )
        if can_cache:
            key = (int(inst_id), str(x_ccs_static.device), self._cache_version)
            if self._cache_key == key and self._cache_val is not None:
                return self._cache_val
            out = self.encode_uncached(
                x_ccs_static, x_bss_static, e_full, e_mean_out, knn_bool_mask
            )
            self._cache_key = key
            self._cache_val = out
            return out

        return self.encode_uncached(x_ccs_static, x_bss_static, e_full, e_mean_out, knn_bool_mask)


class DynamicSRUPointerDecoder(nn.Module):
    """Per-step lightweight dynamic fusion + per-van SRU + cross-attention pointer decoder."""

    def __init__(
        self,
        d_model: int = 96,
        d_dyn_act: int = 32,
        d_ctx: int = 35,
        d_act: int = 12,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.inv_sqrt_d = 1.0 / math.sqrt(float(d_model))

        self.proj_dyn_act = nn.Linear(d_dyn_act, d_model)
        self.proj_ctx = nn.Linear(d_ctx, d_model)

        # Per-van SRU context gate (Huang et al., 2025 Eqs. 42-45)
        self.sru_proj = nn.Linear(d_model, 3 * d_model)
        self.sru_vf = nn.Parameter(torch.zeros(d_model))
        self.sru_vr = nn.Parameter(torch.zeros(d_model))

        # Dual-phase heterogeneous query switch:
        #   q_loc:   [h_bar_stat(96); h_bar_dyn(96); h_sru(96); h_ctx(96)] = 384 -> 96
        #   q_route: [h_bar_dyn(96); h_orig(96); h_cur(96); h_sru(96); h_ctx(96)] = 480 -> 96
        self.q_loc = nn.Linear(4 * d_model, d_model)
        self.q_route = nn.Linear(5 * d_model, d_model)

        # Masked cross-attention glimpse + single-head pointer + lookahead action bias
        self.glimpse_k = nn.Linear(d_model, d_model)
        self.ptr_k = nn.Linear(d_model, d_model)
        self.act_bias = nn.Linear(d_act, 1)

    def _sru_step(
        self,
        u_t: torch.Tensor,
        c_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute one SRU gate step (Huang et al., 2025 Eqs. 42-45)."""
        gates = self.sru_proj(u_t)
        x_tilde, f_g, r_g = gates.chunk(3, dim=-1)
        f_t = torch.sigmoid(f_g + self.sru_vf * c_prev)
        r_t = torch.sigmoid(r_g + self.sru_vr * c_prev)
        c_next = f_t * c_prev + (1.0 - f_t) * x_tilde
        h_sru = r_t * torch.tanh(c_next) + (1.0 - r_t) * u_t
        return h_sru, c_next

    def forward_single(
        self,
        h_stat_proj_2d: torch.Tensor,
        h_bar_stat_1d: torch.Tensor,
        x_dyn_act_2d: torch.Tensor,
        a_feat_2d: torch.Tensor,
        x_ctx_1d: torch.Tensor,
        stage_i: int,
        cur_node_idx: int,
        origin_ccs_idx: int,
        valid_mask_1d: torch.Tensor,
        c_prev_1d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ultra-fast 2D `B=1` inference branch using TorchScript fusion on CPU."""
        if not torch.is_grad_enabled() and x_dyn_act_2d.device.type == "cpu":
            return _jit_decode_single(
                h_stat_proj_2d,
                h_bar_stat_1d,
                x_dyn_act_2d,
                x_ctx_1d,
                valid_mask_1d,
                c_prev_1d,
                stage_i,
                cur_node_idx,
                origin_ccs_idx,
                self.proj_dyn_act.weight,
                self.proj_dyn_act.bias,
                self.proj_ctx.weight,
                self.proj_ctx.bias,
                self.sru_proj.weight,
                self.sru_proj.bias,
                self.sru_vf,
                self.sru_vr,
                self.q_loc.weight,
                self.q_loc.bias,
                self.q_route.weight,
                self.q_route.bias,
                self.glimpse_k.weight,
                self.glimpse_k.bias,
                self.ptr_k.weight,
                self.ptr_k.bias,
                self.act_bias.weight,
                self.act_bias.bias,
                self.inv_sqrt_d,
            )

        h_cand = F.silu(h_stat_proj_2d + self.proj_dyn_act(x_dyn_act_2d))  # [N, 96]
        h_ctx = F.silu(self.proj_ctx(x_ctx_1d))  # [96]
        h_bar_dyn = h_cand.mean(dim=0)  # [96]
        h_cur = h_cand[cur_node_idx]  # [96]

        u_t = h_ctx + h_cur
        h_sru, c_next = self._sru_step(u_t, c_prev_1d)

        if stage_i == 1:
            q_t = self.q_loc(torch.cat((h_bar_stat_1d, h_bar_dyn, h_sru, h_ctx), dim=0))
        else:
            h_orig = h_cand[origin_ccs_idx]
            q_t = self.q_route(torch.cat((h_bar_dyn, h_orig, h_cur, h_sru, h_ctx), dim=0))

        # Masked cross-attention glimpse over valid candidates
        k_g = self.glimpse_k(h_cand)  # [N, 96]
        g_scores = torch.mv(k_g, q_t) * self.inv_sqrt_d  # [N]
        g_scores = g_scores.masked_fill(~valid_mask_1d, _ATTN_MASK_FILL)
        alpha = F.softmax(g_scores, dim=0)  # [N]
        q_final = q_t + torch.mv(h_cand.t(), alpha)  # [96]

        # Single-head pointer + lookahead bias + 10*tanh clipping
        k_p = self.ptr_k(h_cand)  # [N, 96]
        ptr_scores = torch.mv(k_p, q_final) * self.inv_sqrt_d  # [N]
        bias_scores = self.act_bias(a_feat_2d).squeeze(-1)  # [N]
        raw_logits = _LOGIT_CLIP * torch.tanh(ptr_scores + bias_scores)
        return raw_logits, c_next

    def forward(
        self,
        h_stat_proj: torch.Tensor,
        h_bar_stat: torch.Tensor,
        x_dyn_act: torch.Tensor,
        a_feat: torch.Tensor,
        x_ctx: torch.Tensor,
        stage_I: torch.Tensor,
        cur_node_idx: torch.Tensor,
        origin_ccs_idx: torch.Tensor,
        valid_mask: torch.Tensor,
        c_prev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched decoder forward pass returning `(raw_logits [B, N], c_next [B, 96])`."""
        bsz = x_dyn_act.shape[0]
        device = x_dyn_act.device
        dtype = x_dyn_act.dtype

        if c_prev is None:
            c_prev = torch.zeros((bsz, self.d_model), dtype=dtype, device=device)

        # Fast B=1 branch when autograd is disabled (online eval / rollout inference)
        if bsz == 1 and not torch.is_grad_enabled():
            stage_scalar = int(stage_I.view(-1)[0].item() >= 0.5)
            cur_scalar = int(cur_node_idx.view(-1)[0].item())
            orig_scalar = int(origin_ccs_idx.view(-1)[0].item())
            logits_1d, c_next_1d = self.forward_single(
                h_stat_proj_2d=h_stat_proj[0],
                h_bar_stat_1d=h_bar_stat[0],
                x_dyn_act_2d=x_dyn_act[0],
                a_feat_2d=a_feat[0],
                x_ctx_1d=x_ctx[0],
                stage_i=stage_scalar,
                cur_node_idx=cur_scalar,
                origin_ccs_idx=orig_scalar,
                valid_mask_1d=valid_mask[0].bool(),
                c_prev_1d=c_prev[0],
            )
            return logits_1d.unsqueeze(0), c_next_1d.unsqueeze(0)

        h_cand = F.silu(h_stat_proj + self.proj_dyn_act(x_dyn_act))  # [B, N, 96]
        h_ctx = F.silu(self.proj_ctx(x_ctx))  # [B, 96]
        h_bar_dyn = h_cand.mean(dim=1)  # [B, 96]

        b_idx = torch.arange(bsz, device=device)
        cur_idx = cur_node_idx.view(bsz).long()
        orig_idx = origin_ccs_idx.view(bsz).long()
        h_cur = h_cand[b_idx, cur_idx]  # [B, 96]
        h_orig = h_cand[b_idx, orig_idx]  # [B, 96]

        u_t = h_ctx + h_cur
        h_sru, c_next = self._sru_step(u_t, c_prev)

        q_l = self.q_loc(torch.cat((h_bar_stat, h_bar_dyn, h_sru, h_ctx), dim=-1))
        q_r = self.q_route(torch.cat((h_bar_dyn, h_orig, h_cur, h_sru, h_ctx), dim=-1))
        stage_w = stage_I.view(bsz, 1).to(dtype)
        q_t = stage_w * q_l + (1.0 - stage_w) * q_r  # [B, 96]

        # Valid-masked cross-attention glimpse
        k_g = self.glimpse_k(h_cand)  # [B, N, 96]
        g_scores = torch.bmm(k_g, q_t.unsqueeze(-1)).squeeze(-1) * self.inv_sqrt_d  # [B, N]
        g_scores = g_scores.masked_fill(~valid_mask.bool(), _ATTN_MASK_FILL)
        alpha = F.softmax(g_scores, dim=-1)  # [B, N]
        glimpse_ctx = torch.bmm(alpha.unsqueeze(1), h_cand).squeeze(1)  # [B, 96]
        q_final = q_t + glimpse_ctx  # [B, 96]

        # Single-head pointer + direct action-lookahead bias + 10*tanh clipping
        k_p = self.ptr_k(h_cand)  # [B, N, 96]
        ptr_scores = torch.bmm(k_p, q_final.unsqueeze(-1)).squeeze(-1) * self.inv_sqrt_d
        bias_scores = self.act_bias(a_feat).squeeze(-1)
        raw_logits = _LOGIT_CLIP * torch.tanh(ptr_scores + bias_scores)
        return raw_logits, c_next


class _CUDASingleStepRunner:
    """Pinned-memory CUDA-Graph `B=1` single-pass decoder runner on live GPU weights.

    Eliminates ~28 tiny eager CUDA kernel launches and double WDDM syncs per step by
    streaming 1 pinned DMA buffer and replaying a single captured `torch.cuda.CUDAGraph`
    directly over live `DynamicSRUPointerDecoder` parameters (including per-van SRU state).
    """

    def __init__(
        self,
        decoder: DynamicSRUPointerDecoder,
        n_total: int,
        n_vans: int,
        device: torch.device,
    ) -> None:
        self.decoder = decoder
        self.n_total = int(n_total)
        self.n_vans = max(int(n_vans), 1)
        self.d_model = int(decoder.d_model)
        self.device = device
        self.dyn_len = self.n_total * 32
        self.ctx_len = 35
        self.mask_len = self.n_total
        # Packed host->device float32 vector:
        # [x_dyn_act (N*32), x_ctx (35), valid_mask (N), stage_i (1), cur_idx (1), orig_idx (1), active_k (1)]
        self.pack_len = self.dyn_len + self.ctx_len + self.mask_len + 4
        self.host_pinned = torch.empty((self.pack_len,), dtype=torch.float32, pin_memory=True)
        self.host_buf = self.host_pinned.numpy()

        self.buf_h_stat = torch.empty(
            (self.n_total, self.d_model), dtype=torch.float32, device=device
        )
        self.buf_h_bar = torch.empty((self.d_model,), dtype=torch.float32, device=device)
        self.buf_packed = torch.zeros((self.pack_len,), dtype=torch.float32, device=device)
        self.buf_packed[
            self.dyn_len + self.ctx_len : self.dyn_len + self.ctx_len + self.mask_len
        ] = 1.0
        self.buf_c_all = torch.zeros((self.n_vans, self.d_model), dtype=torch.float32, device=device)
        self._loaded_inst_key: tuple[int, int] | None = None

        self.out_logits = torch.empty((self.n_total,), dtype=torch.float32, device=device)
        self.out_c_next = torch.empty((self.d_model,), dtype=torch.float32, device=device)
        self.out_action = torch.empty((), dtype=torch.long, device=device)
        self.graph = torch.cuda.CUDAGraph()
        self._capture()

    def _run_body(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d0 = self.dyn_len
        d1 = d0 + self.ctx_len
        d2 = d1 + self.mask_len
        x_dyn_2d = self.buf_packed[:d0].view(self.n_total, 32)
        x_ctx_1d = self.buf_packed[d0:d1]
        valid_mask_1d = self.buf_packed[d1:d2] > 0.5
        stage_w = self.buf_packed[d2]
        cur_t = self.buf_packed[d2 + 1].long().view(1)
        orig_t = self.buf_packed[d2 + 2].long().view(1)
        van_t = self.buf_packed[d2 + 3].long().view(1)

        dec = self.decoder
        h_cand = F.silu(self.buf_h_stat + dec.proj_dyn_act(x_dyn_2d))
        h_ctx = F.silu(dec.proj_ctx(x_ctx_1d))
        h_bar_dyn = h_cand.mean(dim=0)
        h_cur = h_cand.index_select(0, cur_t).squeeze(0)
        h_orig = h_cand.index_select(0, orig_t).squeeze(0)
        c_prev = self.buf_c_all.index_select(0, van_t).squeeze(0)

        h_sru, c_next = dec._sru_step(h_ctx + h_cur, c_prev)
        self.buf_c_all.index_copy_(0, van_t, c_next.unsqueeze(0))

        q_l = dec.q_loc(torch.cat((self.buf_h_bar, h_bar_dyn, h_sru, h_ctx), dim=0))
        q_r = dec.q_route(torch.cat((h_bar_dyn, h_orig, h_cur, h_sru, h_ctx), dim=0))
        q_t = stage_w * q_l + (1.0 - stage_w) * q_r

        k_g = dec.glimpse_k(h_cand)
        g_scores = torch.mv(k_g, q_t) * dec.inv_sqrt_d
        g_scores = g_scores.masked_fill(~valid_mask_1d, _ATTN_MASK_FILL)
        alpha = F.softmax(g_scores, dim=0)
        q_final = q_t + torch.mv(h_cand.t(), alpha)

        k_p = dec.ptr_k(h_cand)
        ptr_scores = torch.mv(k_p, q_final) * dec.inv_sqrt_d
        bias_scores = dec.act_bias(x_dyn_2d[:, 20:]).squeeze(-1)
        raw_logits = _LOGIT_CLIP * torch.tanh(ptr_scores + bias_scores)
        act_idx = raw_logits.masked_fill(~valid_mask_1d, _INVALID_LOGIT_FILL).argmax(dim=0)
        return raw_logits, c_next, act_idx

    def _capture(self) -> None:
        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(side_stream), torch.no_grad():
            for _ in range(3):
                self._run_body()
        torch.cuda.current_stream(device=self.device).wait_stream(side_stream)

        self.buf_c_all.zero_()
        with torch.cuda.graph(self.graph), torch.no_grad():
            logits, c_next, act_idx = self._run_body()
            self.out_logits.copy_(logits)
            self.out_c_next.copy_(c_next)
            self.out_action.copy_(act_idx)
        self.buf_c_all.zero_()

    def reset_sru(self) -> None:
        """Zero persistent per-van SRU state on new episode."""
        self.buf_c_all.zero_()

    def ensure_static_loaded(
        self,
        h_stat_proj_2d: torch.Tensor,
        h_bar_stat_1d: torch.Tensor,
        inst_id: int,
        cache_version: int,
    ) -> None:
        key = (int(inst_id), int(cache_version))
        if self._loaded_inst_key != key:
            self.buf_h_stat.copy_(h_stat_proj_2d)
            self.buf_h_bar.copy_(h_bar_stat_1d)
            self._loaded_inst_key = key

    def step(
        self,
        x_dyn_np: np.ndarray,
        x_ctx_np: np.ndarray,
        valid_mask_np: np.ndarray,
        stage_i: int,
        cur_node_idx: int,
        origin_ccs_idx: int,
        active_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d0 = self.dyn_len
        d1 = d0 + self.ctx_len
        d2 = d1 + self.mask_len
        buf = self.host_buf
        buf[:d0] = x_dyn_np.reshape(-1)
        buf[d0:d1] = x_ctx_np
        buf[d1:d2] = valid_mask_np
        buf[d2] = float(stage_i)
        buf[d2 + 1] = float(cur_node_idx)
        buf[d2 + 2] = float(origin_ccs_idx)
        buf[d2 + 3] = float(active_k)

        with torch.no_grad():
            self.buf_packed.copy_(self.host_pinned, non_blocking=True)
            self.graph.replay()
        return self.out_logits, self.out_c_next, self.out_action


def _extract_numpy_decoder_weights(decoder: DynamicSRUPointerDecoder) -> dict[str, Any]:
    """Extract contiguous float32 NumPy weight views once per `_cache_version`."""
    def _t(p: torch.Tensor) -> np.ndarray:
        return np.ascontiguousarray(p.detach().cpu().numpy().T, dtype=np.float32)

    def _v(p: torch.Tensor) -> np.ndarray:
        return np.ascontiguousarray(p.detach().cpu().numpy(), dtype=np.float32)

    return {
        "w_dyn": _t(decoder.proj_dyn_act.weight),
        "b_dyn": _v(decoder.proj_dyn_act.bias),
        "w_ctx": _t(decoder.proj_ctx.weight),
        "b_ctx": _v(decoder.proj_ctx.bias),
        "w_sru": _t(decoder.sru_proj.weight),
        "b_sru": _v(decoder.sru_proj.bias),
        "vf": _v(decoder.sru_vf),
        "vr": _v(decoder.sru_vr),
        "w_ql": _t(decoder.q_loc.weight),
        "b_ql": _v(decoder.q_loc.bias),
        "w_qr": _t(decoder.q_route.weight),
        "b_qr": _v(decoder.q_route.bias),
        "w_gk": _t(decoder.glimpse_k.weight),
        "b_gk": _v(decoder.glimpse_k.bias),
        "w_pk": _t(decoder.ptr_k.weight),
        "b_pk": _v(decoder.ptr_k.bias),
        "w_ab": np.ascontiguousarray(decoder.act_bias.weight.detach().cpu().numpy().reshape(-1), dtype=np.float32),
        "b_ab": np.float32(decoder.act_bias.bias.detach().cpu().numpy()[0]),
        "inv_sd": np.float32(decoder.inv_sqrt_d),
        "d": int(decoder.d_model),
    }


def _numpy_decode_single(
    decoder: DynamicSRUPointerDecoder,
    h_stat_proj_np: np.ndarray,
    h_bar_stat_np: np.ndarray,
    x_dyn_np: np.ndarray,
    x_ctx_np: np.ndarray,
    valid_mask_np: np.ndarray,
    c_prev_np: np.ndarray,
    stage_i: int,
    cur_node_idx: int,
    origin_ccs_idx: int,
    weights_cache: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-copy NumPy float32 BLAS `B=1` CPU decoder step (eliminates PyTorch dispatch overhead)."""
    w = _extract_numpy_decoder_weights(decoder) if weights_cache is None else weights_cache
    inv_sd = w["inv_sd"]
    d = w["d"]

    z = h_stat_proj_np + (x_dyn_np @ w["w_dyn"] + w["b_dyn"])
    h_cand = z / (np.float32(1.0) + np.exp(-np.clip(z, -20.0, 20.0)))
    zc = x_ctx_np @ w["w_ctx"] + w["b_ctx"]
    h_ctx = zc / (np.float32(1.0) + np.exp(-np.clip(zc, -20.0, 20.0)))
    h_bar_dyn = h_cand.mean(axis=0)
    h_cur = h_cand[cur_node_idx]

    u_t = h_ctx + h_cur
    gates = u_t @ w["w_sru"] + w["b_sru"]
    x_tilde = gates[:d]
    f_g = gates[d : 2 * d]
    r_g = gates[2 * d :]
    f_t = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(f_g + w["vf"] * c_prev_np, -20.0, 20.0)))
    r_t = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(r_g + w["vr"] * c_prev_np, -20.0, 20.0)))
    c_next = f_t * c_prev_np + (np.float32(1.0) - f_t) * x_tilde
    h_sru = r_t * np.tanh(c_next) + (np.float32(1.0) - r_t) * u_t

    if stage_i == 1:
        q_t = np.concatenate((h_bar_stat_np, h_bar_dyn, h_sru, h_ctx)) @ w["w_ql"] + w["b_ql"]
    else:
        h_orig = h_cand[origin_ccs_idx]
        q_t = np.concatenate((h_bar_dyn, h_orig, h_cur, h_sru, h_ctx)) @ w["w_qr"] + w["b_qr"]

    k_g = h_cand @ w["w_gk"] + w["b_gk"]
    g_scores = (k_g @ q_t) * inv_sd
    g_scores = np.where(valid_mask_np, g_scores, np.float32(_ATTN_MASK_FILL))
    g_scores = g_scores - g_scores.max()
    exp_g = np.exp(g_scores)
    alpha = exp_g / np.maximum(exp_g.sum(), np.float32(1e-12))
    q_final = q_t + alpha @ h_cand

    k_p = h_cand @ w["w_pk"] + w["b_pk"]
    ptr_scores = (k_p @ q_final) * inv_sd
    bias_scores = x_dyn_np[:, 20:] @ w["w_ab"] + w["b_ab"]
    raw_logits = np.float32(_LOGIT_CLIP) * np.tanh(ptr_scores + bias_scores)
    return raw_logits, c_next


class StaticEdgeGTCRNPolicy(nn.Module):
    """Critic-free StaticEdgeGT + Dynamic SRU-Pointer policy (exact `297,569` parameters)."""

    def __init__(
        self,
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 192,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.encoder = StaticEdgeGTEncoder(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
        )
        self.decoder = DynamicSRUPointerDecoder(d_model=d_model)

        # Managed per-van SRU cell state `[1, K, 96]` for sequential single-episode decoding
        self._sru_inst_id: int | None = None
        self._c_sru: torch.Tensor | None = None

    def count_parameters(self) -> int:
        """Return total trainable parameter count (verified exact 297,569)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def clear_static_cache(self) -> None:
        """Invalidate static encoder cache (call after every optimizer step)."""
        self.encoder.clear_cache()

    def reset_sru_state(
        self,
        n_vans: int,
        inst_id: int | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Reset per-van SRU cell state `[1, n_vans, 96]` to zeros."""
        dev = (
            torch.device(device)
            if device is not None
            else next(self.parameters()).device
        )
        self._c_sru = torch.zeros((1, int(n_vans), self.d_model), dtype=torch.float32, device=dev)
        self._sru_inst_id = inst_id
        return self._c_sru

    def _ensure_sru_state(
        self,
        inst_id: int | None,
        active_van_idx: int,
        n_vans: int | None,
        device: torch.device,
    ) -> torch.Tensor:
        min_vans = max(int(n_vans or 0), active_van_idx + 1)
        need_reset = (
            self._c_sru is None
            or self._c_sru.device != device
            or self._c_sru.shape[1] < min_vans
            or (inst_id is not None and inst_id != self._sru_inst_id)
        )
        if need_reset:
            return self.reset_sru_state(n_vans=min_vans, inst_id=inst_id, device=device)
        assert self._c_sru is not None
        return self._c_sru

    def encode_static(
        self,
        x_ccs_static: torch.Tensor,
        x_bss_static: torch.Tensor,
        e_full: torch.Tensor,
        e_mean_out: torch.Tensor,
        knn_bool_mask: torch.Tensor,
        inst_id: int | None = None,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode static graph topology (cached once at `t=0` during inference)."""
        return self.encoder(
            x_ccs_static=x_ccs_static,
            x_bss_static=x_bss_static,
            e_full=e_full,
            e_mean_out=e_mean_out,
            knn_bool_mask=knn_bool_mask,
            inst_id=inst_id,
            use_cache=use_cache,
        )

    def decode_step(
        self,
        h_stat_proj: torch.Tensor,
        h_bar_stat: torch.Tensor,
        x_dyn_act: torch.Tensor,
        a_feat: torch.Tensor,
        x_ctx: torch.Tensor,
        stage_I: torch.Tensor,
        cur_node_idx: torch.Tensor,
        origin_ccs_idx: torch.Tensor,
        valid_mask: torch.Tensor,
        c_prev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run dynamic SRU-Pointer decoder given precomputed static embeddings."""
        return self.decoder(
            h_stat_proj=h_stat_proj,
            h_bar_stat=h_bar_stat,
            x_dyn_act=x_dyn_act,
            a_feat=a_feat,
            x_ctx=x_ctx,
            stage_I=stage_I,
            cur_node_idx=cur_node_idx,
            origin_ccs_idx=origin_ccs_idx,
            valid_mask=valid_mask,
            c_prev=c_prev,
        )

    def forward(
        self,
        batch: dict[str, Any],
        c_prev: torch.Tensor | None = None,
        update_internal_sru: bool = False,
        n_vans: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full policy forward pass supporting both batched training and `B=1` inference."""
        inst_id_val = batch.get("inst_id", None)
        inst_id = int(inst_id_val) if isinstance(inst_id_val, (int, np.integer)) else None

        h_stat_proj, h_bar_stat = self.encode_static(
            x_ccs_static=batch["x_ccs_static"],
            x_bss_static=batch["x_bss_static"],
            e_full=batch["e_full"],
            e_mean_out=batch["e_mean_out"],
            knn_bool_mask=batch["knn_bool_mask"],
            inst_id=inst_id,
            use_cache=not torch.is_grad_enabled(),
        )

        x_dyn_act = batch["x_dyn_act"]
        a_feat = batch.get("a_feat", x_dyn_act[:, :, 20:])
        bsz = x_dyn_act.shape[0]
        if h_stat_proj.shape[0] == 1 and bsz > 1:
            h_stat_proj = h_stat_proj.expand(bsz, -1, -1)
            h_bar_stat = h_bar_stat.expand(bsz, -1)

        if c_prev is None and "c_sru_in" in batch:
            c_prev = batch["c_sru_in"]

        active_k: int | None = None
        if c_prev is None and update_internal_sru and bsz == 1:
            active_k = int(batch["active_van_idx"].view(-1)[0].item())
            c_all = self._ensure_sru_state(
                inst_id=inst_id,
                active_van_idx=active_k,
                n_vans=n_vans,
                device=x_dyn_act.device,
            )
            c_prev = c_all[:, active_k, :]

        raw_logits, c_next = self.decode_step(
            h_stat_proj=h_stat_proj,
            h_bar_stat=h_bar_stat,
            x_dyn_act=x_dyn_act,
            a_feat=a_feat,
            x_ctx=batch["x_ctx"],
            stage_I=batch["stage_I"],
            cur_node_idx=batch["cur_node_idx"],
            origin_ccs_idx=batch["origin_ccs_idx"],
            valid_mask=batch["valid_mask"],
            c_prev=c_prev,
        )

        if update_internal_sru and bsz == 1 and active_k is not None and self._c_sru is not None:
            self._c_sru[:, active_k, :] = c_next.detach()

        return raw_logits, c_next


def _compute_crn_rloo_advantages(
    trajectories: list[dict[str, Any]],
    horizon_macro_steps: int,
    use_causal_rloo: bool = True,
) -> tuple[list[np.ndarray], dict[str, float]]:
    """Compute strictly unbiased critic-free CRN Leave-One-Out (or causal RLOO) advantages.

    Guarantees:
      - Exact `PID-Lagrangian` preservation (`R_m = sum_t reward_t = -cum_cost_m`).
      - Zero learned critic parameters.
      - At `t = 0` (`macro_step = 0`), causal RLOO equals exact undiluted `gamma = 1.0`
        episode-level RLOO `R_m - mean_{j != m}(R_j)`.
    """
    m_count = len(trajectories)
    if m_count == 0:
        raise ValueError("Cannot compute CRN RLOO advantages for an empty trajectory list.")

    ep_returns = np.array([float(tr["ep_return"]) for tr in trajectories], dtype=np.float64)
    if m_count == 1:
        advs = [np.zeros(len(tr["rewards"]), dtype=np.float32) for tr in trajectories]
        return advs, {
            "ep_return_mean": float(ep_returns[0]),
            "ep_return_std": 0.0,
            "adv_mean": 0.0,
            "adv_std": 0.0,
        }

    ep_sum = float(ep_returns.sum())
    ep_std = float(np.std(ep_returns))
    denom = ep_std + 1e-6

    if not use_causal_rloo:
        adv_list: list[np.ndarray] = []
        for m, tr in enumerate(trajectories):
            b_minus_m = (ep_sum - ep_returns[m]) / float(m_count - 1)
            a_m = float((ep_returns[m] - b_minus_m) / denom)
            adv_list.append(np.full(len(tr["rewards"]), a_m, dtype=np.float32))
        flat = np.concatenate(adv_list) if adv_list else np.zeros(1, dtype=np.float32)
        return adv_list, {
            "ep_return_mean": float(ep_returns.mean()),
            "ep_return_std": ep_std,
            "adv_mean": float(flat.mean()),
            "adv_std": float(flat.std()),
        }

    # Time-aligned causal RLOO: G_j^macro(tau) is remaining return from first step >= tau.
    # For tau = 0, G_j^macro(0) == R_j identically (exact undiluted gamma=1.0 on t=0 siting).
    h_steps = max(int(horizon_macro_steps), 1)
    g_macro = np.zeros((m_count, h_steps), dtype=np.float64)
    rtg_per_traj: list[np.ndarray] = []

    for m, tr in enumerate(trajectories):
        rewards = np.asarray(tr["rewards"], dtype=np.float64)
        macros = np.asarray(tr["macro_steps"], dtype=np.int64)
        rtg = np.cumsum(rewards[::-1])[::-1]
        rtg_per_traj.append(rtg)

        n_steps = len(rewards)
        if n_steps == 0:
            continue
        first_idx_for_tau = np.full(h_steps, -1, dtype=np.int64)
        for idx in range(n_steps):
            tau_i = int(np.clip(macros[idx], 0, h_steps - 1))
            if first_idx_for_tau[tau_i] == -1:
                first_idx_for_tau[tau_i] = idx

        next_valid_rtg = 0.0
        for tau in range(h_steps - 1, -1, -1):
            idx = int(first_idx_for_tau[tau])
            if idx != -1:
                next_valid_rtg = float(rtg[idx])
            g_macro[m, tau] = next_valid_rtg

    g_macro_sum = g_macro.sum(axis=0)  # [H]
    raw_adv_list: list[np.ndarray] = []
    for m, tr in enumerate(trajectories):
        macros = np.clip(np.asarray(tr["macro_steps"], dtype=np.int64), 0, h_steps - 1)
        rtg = rtg_per_traj[m]
        b_minus_m_t = (g_macro_sum[macros] - g_macro[m, macros]) / float(m_count - 1)
        raw_adv_list.append(rtg - b_minus_m_t)

    adv_list = [(raw_a / denom).astype(np.float32) for raw_a in raw_adv_list]
    flat = np.concatenate(adv_list) if adv_list else np.zeros(1, dtype=np.float32)
    return adv_list, {
        "ep_return_mean": float(ep_returns.mean()),
        "ep_return_std": ep_std,
        "adv_mean": float(flat.mean()),
        "adv_std": float(flat.std()),
    }


class CRNReinforceAgent:
    """Critic-free CRN-REINFORCE agent with zero-leakage drop-in evaluation interface."""

    def __init__(
        self,
        cfg: ThesisConfig,
        device: torch.device | str | None = None,
        lr: float = 3e-4,
        num_trajectories: int = 8,
        ppo_epochs: int = 2,
        clip_eps: float = 0.2,
        target_kl: float = 0.03,
        ent_coef_start: float = 0.01,
        ent_coef_end: float = 0.002,
        max_grad_norm: float = 1.0,
        use_causal_rloo: bool = True,
        force_diverse_start: bool = True,
        max_steps_per_chunk: int = 1024,
        mini_batch_size: int | None = None,
        use_cuda_graph_eval: bool = True,
        eval_on_cpu_numpy: bool = True,
        use_cpu_rollout_inference: bool = True,
        use_bc_warmstart: bool = False,
    ) -> None:
        self.cfg = cfg
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.policy = StaticEdgeGTCRNPolicy(d_model=96, n_layers=2, n_heads=4, d_ff=192).to(
            self.device
        )
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=float(lr), eps=1e-5)

        self.num_trajectories = int(num_trajectories)
        self.ppo_epochs = int(ppo_epochs)
        self.clip_eps = float(clip_eps)
        self.target_kl = float(target_kl)
        self.ent_coef_start = float(ent_coef_start)
        self.ent_coef_end = float(ent_coef_end)
        self.max_grad_norm = float(max_grad_norm)
        self.use_causal_rloo = bool(use_causal_rloo)
        self.force_diverse_start = bool(force_diverse_start)
        self.max_steps_per_chunk = int(max_steps_per_chunk)
        self.mini_batch_size = None if mini_batch_size is None else int(mini_batch_size)
        self.use_cuda_graph_eval = bool(use_cuda_graph_eval)
        self.eval_on_cpu_numpy = bool(eval_on_cpu_numpy)
        self.use_cpu_rollout_inference = bool(use_cpu_rollout_inference)
        self.use_bc_warmstart = bool(use_bc_warmstart)

        # Online single-episode evaluation state (zero leakage, auto-reset on new inst)
        self.feature_extractor = StatefulV2FeatureExtractor(cfg)
        self._eval_inst_ref: dict[str, Any] | None = None
        self._eval_inst_id: int | None = None
        self._eval_last_obs_ref: dict[str, Any] | None = None
        self._eval_h_stat_np: np.ndarray | None = None
        self._eval_h_bar_np: np.ndarray | None = None
        self._eval_h_stat_t: torch.Tensor | None = None
        self._eval_h_bar_t: torch.Tensor | None = None
        self._eval_np_weights: dict[str, Any] | None = None
        self._eval_np_weights_ver: int = -1
        self._eval_c_sru_np: np.ndarray | None = None
        self._eval_cache_version: int = -1
        self._eval_n_vans: int = 0
        self._cuda_runners: dict[tuple[int, int, str], _CUDASingleStepRunner] = {}

        # Optional CPU shadow policy for ultra-fast lockstep rollout collection on Windows CUDA
        self._cpu_rollout_policy: StaticEdgeGTCRNPolicy | None = None
        self._cpu_rollout_version: int = -1

        # Reusable lockstep rollout environment pool for fast CRN collection
        self._rollout_env_pool: list[EVBatterySwapSMDPEnv] = []
        self._rollout_pool_sig: tuple[Any, ...] | None = None

    def current_ent_coef(self, progress: float) -> float:
        """Cosine-decayed entropy bonus coefficient `ent_coef_start -> ent_coef_end`."""
        p = float(np.clip(progress, 0.0, 1.0))
        return self.ent_coef_end + 0.5 * (self.ent_coef_start - self.ent_coef_end) * (
            1.0 + math.cos(math.pi * p)
        )

    def reset_eval_state(self) -> None:
        """Explicitly clear online evaluation caches and per-van SRU state."""
        self._eval_inst_ref = None
        self._eval_inst_id = None
        self._eval_last_obs_ref = None
        self._eval_h_stat_np = None
        self._eval_h_bar_np = None
        self._eval_h_stat_t = None
        self._eval_h_bar_t = None
        self._eval_np_weights = None
        self._eval_np_weights_ver = -1
        self._eval_c_sru_np = None
        self._eval_cache_version = -1
        self._eval_n_vans = 0
        self.policy._sru_inst_id = None
        self.policy._c_sru = None

    def _get_rollout_policy(self) -> tuple[StaticEdgeGTCRNPolicy, torch.device]:
        """Return inference policy for CRN rollout collection (CPU shadow avoids WDDM B<=8 overhead)."""
        if self.device.type == "cpu" or not self.use_cpu_rollout_inference:
            return self.policy, self.device
        ver = self.policy.encoder._cache_version
        if self._cpu_rollout_policy is None:
            self._cpu_rollout_policy = StaticEdgeGTCRNPolicy(
                d_model=self.policy.d_model,
                n_layers=self.policy.encoder.n_layers,
                n_heads=self.policy.encoder.n_heads,
                d_ff=self.policy.encoder.d_ff,
            ).eval()
            self._cpu_rollout_version = -1
        if self._cpu_rollout_version != ver:
            with torch.no_grad():
                for p_dst, p_src in zip(
                    self._cpu_rollout_policy.parameters(), self.policy.parameters(), strict=True
                ):
                    p_dst.copy_(p_src, non_blocking=False)
            self._cpu_rollout_policy.clear_static_cache()
            self._cpu_rollout_version = ver
        return self._cpu_rollout_policy, torch.device("cpu")

    def _ensure_eval_episode(self, inst: dict[str, Any]) -> StaticEpisodeCache:
        inst_id = id(inst)
        cur_ver = self.policy.encoder._cache_version
        is_new_inst = inst is not self._eval_inst_ref or inst_id != self._eval_inst_id
        if is_new_inst or self._eval_cache_version != cur_ver:
            cache = (
                self.feature_extractor.reset(inst)
                if is_new_inst
                else self.feature_extractor._ensure_initialized(inst)
            )
            n_vans = int(inst["n_vans"])
            if self.device.type == "cuda" and self.eval_on_cpu_numpy:
                cpu_pol, _ = self._get_rollout_policy()
                static_t = cache.to("cpu")
                with torch.no_grad():
                    h_stat_proj, h_bar_stat = cpu_pol.encode_static(
                        x_ccs_static=static_t["x_ccs_static"],
                        x_bss_static=static_t["x_bss_static"],
                        e_full=static_t["e_full"],
                        e_mean_out=static_t["e_mean_out"],
                        knn_bool_mask=static_t["knn_bool_mask"],
                        inst_id=cache.inst_id,
                        use_cache=True,
                    )
                self.policy.encoder.encode_call_count += 1
                self._eval_h_stat_t = h_stat_proj[0]
                self._eval_h_bar_t = h_bar_stat[0]
                self._eval_h_stat_np = np.ascontiguousarray(
                    h_stat_proj[0].detach().numpy(), dtype=np.float32
                )
                self._eval_h_bar_np = np.ascontiguousarray(
                    h_bar_stat[0].detach().numpy(), dtype=np.float32
                )
                if self._eval_np_weights is None or self._eval_np_weights_ver != cur_ver:
                    self._eval_np_weights = _extract_numpy_decoder_weights(cpu_pol.decoder)
                    self._eval_np_weights_ver = cur_ver
            else:
                static_t = cache.to(self.device)
                with torch.no_grad():
                    h_stat_proj, h_bar_stat = self.policy.encode_static(
                        x_ccs_static=static_t["x_ccs_static"],
                        x_bss_static=static_t["x_bss_static"],
                        e_full=static_t["e_full"],
                        e_mean_out=static_t["e_mean_out"],
                        knn_bool_mask=static_t["knn_bool_mask"],
                        inst_id=cache.inst_id,
                        use_cache=True,
                    )
                self._eval_h_stat_t = h_stat_proj[0]
                self._eval_h_bar_t = h_bar_stat[0]
                if self.device.type == "cpu" or self.eval_on_cpu_numpy:
                    self._eval_h_stat_np = np.ascontiguousarray(
                        h_stat_proj[0].detach().cpu().numpy(), dtype=np.float32
                    )
                    self._eval_h_bar_np = np.ascontiguousarray(
                        h_bar_stat[0].detach().cpu().numpy(), dtype=np.float32
                    )
                    if self._eval_np_weights is None or self._eval_np_weights_ver != cur_ver:
                        self._eval_np_weights = _extract_numpy_decoder_weights(self.policy.decoder)
                        self._eval_np_weights_ver = cur_ver
            if is_new_inst:
                self._eval_c_sru_np = np.zeros(
                    (n_vans, self.policy.d_model), dtype=np.float32
                )
                self.policy.reset_sru_state(
                    n_vans=n_vans,
                    inst_id=inst_id,
                    device=self.device,
                )
                if (
                    self.device.type == "cuda"
                    and self.use_cuda_graph_eval
                    and not self.eval_on_cpu_numpy
                ):
                    runner = self._get_cuda_runner(cache.n_total, n_vans)
                    runner.reset_sru()
                    runner.ensure_static_loaded(
                        h_stat_proj[0],
                        h_bar_stat[0],
                        inst_id=cache.inst_id,
                        cache_version=cur_ver,
                    )
                self._eval_last_obs_ref = None
            elif (
                self.device.type == "cuda"
                and self.use_cuda_graph_eval
                and not self.eval_on_cpu_numpy
            ):
                runner = self._get_cuda_runner(cache.n_total, n_vans)
                runner.ensure_static_loaded(
                    h_stat_proj[0],
                    h_bar_stat[0],
                    inst_id=cache.inst_id,
                    cache_version=cur_ver,
                )
            self._eval_inst_ref = inst
            self._eval_inst_id = inst_id
            self._eval_cache_version = cur_ver
            self._eval_n_vans = n_vans
            return cache
        assert self.feature_extractor.static_cache is not None
        return self.feature_extractor.static_cache

    def _get_cuda_runner(self, n_total: int, n_vans: int) -> _CUDASingleStepRunner:
        key = (int(n_total), int(n_vans), str(self.device))
        runner = self._cuda_runners.get(key)
        if runner is None:
            runner = _CUDASingleStepRunner(
                self.policy.decoder, n_total=n_total, n_vans=n_vans, device=self.device
            )
            self._cuda_runners[key] = runner
        return runner

    def select_action(
        self,
        obs: dict[str, Any],
        inst: dict[str, Any],
        deterministic: bool = True,
    ) -> tuple[int, float, float, dict[str, Any]]:
        """Drop-in single-pass online masked decoding (ZERO test-time leakage).

        100% compatible with unmodified `src/baselines.py:evaluate_episode`.
        Note: `StaticEdgeGTCRNPolicy` uses only `Linear`, `LayerNorm`, `SiLU`, and
        `Parameter` (zero Dropout/BatchNorm), so no costly per-step `.eval()/.train()`
        submodule traversal is needed.
        """
        cache = self._ensure_eval_episode(inst)
        is_new_obs = obs is not self._eval_last_obs_ref

        if deterministic:
            valid_mask_obs = np.asarray(obs["valid_mask"], dtype=bool)
            valid_idx = np.flatnonzero(valid_mask_obs)
            if valid_idx.size == 0:
                raise RuntimeError("Invalid mask with zero valid actions encountered!")
            if valid_idx.size == 1:
                only_act = int(valid_idx[0])
                if is_new_obs:
                    self.feature_extractor.observe_action(only_act, obs, inst)
                    self._eval_last_obs_ref = obs
                return only_act, 0.0, 0.0, {}

        np_out = self.feature_extractor.extract_numpy(obs, inst)

        n_total = cache.n_total
        n_vans = self._eval_n_vans
        stage_i = int(np_out["stage_I"][0] >= 0.5)
        cur_node_idx = int(np_out["cur_node_idx"])
        origin_ccs_idx = int(np_out["origin_ccs_idx"])
        active_k = int(np_out["active_van_idx"])
        valid_mask_np = np_out["valid_mask"]

        if not bool(valid_mask_np.any()):
            raise RuntimeError("Invalid mask with zero valid actions encountered!")

        if self.device.type == "cpu" or self.eval_on_cpu_numpy:
            assert self._eval_h_stat_np is not None and self._eval_h_bar_np is not None
            assert self._eval_c_sru_np is not None
            raw_logits_np, c_next_np = _numpy_decode_single(
                decoder=self.policy.decoder,
                h_stat_proj_np=self._eval_h_stat_np,
                h_bar_stat_np=self._eval_h_bar_np,
                x_dyn_np=np_out["x_dyn_act"],
                x_ctx_np=np_out["x_ctx"],
                valid_mask_np=valid_mask_np,
                c_prev_np=self._eval_c_sru_np[active_k],
                stage_i=stage_i,
                cur_node_idx=cur_node_idx,
                origin_ccs_idx=origin_ccs_idx,
                weights_cache=self._eval_np_weights,
            )
            if is_new_obs:
                self._eval_c_sru_np[active_k] = c_next_np

            if deterministic:
                masked_np = np.where(valid_mask_np, raw_logits_np, np.float32(_INVALID_LOGIT_FILL))
                chosen_act = int(np.argmax(masked_np))
                lp_val = 0.0
            else:
                act_t, lp_t, _ = safe_masked_categorical(
                    torch.from_numpy(raw_logits_np),
                    torch.from_numpy(valid_mask_np),
                    invalid_value=_INVALID_LOGIT_FILL,
                    deterministic=False,
                )
                chosen_act = int(act_t.item())
                lp_val = float(lp_t.item())

            if is_new_obs:
                self.feature_extractor.observe_action(chosen_act, obs, inst)
                self._eval_last_obs_ref = obs
            return chosen_act, lp_val, 0.0, {}

        if self.device.type == "cuda" and self.use_cuda_graph_eval:
            runner = self._get_cuda_runner(n_total, n_vans)
            raw_logits_1d, _, act_argmax_t = runner.step(
                x_dyn_np=np_out["x_dyn_act"],
                x_ctx_np=np_out["x_ctx"],
                valid_mask_np=valid_mask_np,
                stage_i=stage_i,
                cur_node_idx=cur_node_idx,
                origin_ccs_idx=origin_ccs_idx,
                active_k=active_k,
            )

            if deterministic:
                chosen_act = int(act_argmax_t.item())
                lp_val = 0.0
            else:
                with torch.no_grad():
                    valid_mask_1d = torch.as_tensor(
                        valid_mask_np, dtype=torch.bool, device=self.device
                    )
                    act_t, lp_t, _ = safe_masked_categorical(
                        raw_logits_1d,
                        valid_mask_1d,
                        invalid_value=_INVALID_LOGIT_FILL,
                        deterministic=False,
                    )
                chosen_act = int(act_t.item())
                lp_val = float(lp_t.item())

            if is_new_obs:
                self.feature_extractor.observe_action(chosen_act, obs, inst)
                self._eval_last_obs_ref = obs
            return chosen_act, lp_val, 0.0, {}

        # Eager CUDA fallback (when use_cuda_graph_eval=False)
        assert self._eval_h_stat_t is not None and self._eval_h_bar_t is not None
        with torch.no_grad():
            x_dyn_act_2d = torch.as_tensor(
                np_out["x_dyn_act"], dtype=torch.float32, device=self.device
            )
            x_ctx_1d = torch.as_tensor(np_out["x_ctx"], dtype=torch.float32, device=self.device)
            valid_mask_1d = torch.as_tensor(valid_mask_np, dtype=torch.bool, device=self.device)
            c_all = self.policy._c_sru
            assert c_all is not None

            raw_logits_1d, c_next_1d = self.policy.decoder.forward_single(
                h_stat_proj_2d=self._eval_h_stat_t,
                h_bar_stat_1d=self._eval_h_bar_t,
                x_dyn_act_2d=x_dyn_act_2d,
                a_feat_2d=x_dyn_act_2d[:, 20:],
                x_ctx_1d=x_ctx_1d,
                stage_i=stage_i,
                cur_node_idx=cur_node_idx,
                origin_ccs_idx=origin_ccs_idx,
                valid_mask_1d=valid_mask_1d,
                c_prev_1d=c_all[0, active_k],
            )
            if is_new_obs:
                c_all[0, active_k].copy_(c_next_1d)

            if deterministic:
                act_t = fast_masked_argmax(raw_logits_1d, valid_mask_1d, _INVALID_LOGIT_FILL)
                chosen_act = int(act_t.item())
                lp_val = 0.0
            else:
                act_t, lp_t, _ = safe_masked_categorical(
                    raw_logits_1d,
                    valid_mask_1d,
                    invalid_value=_INVALID_LOGIT_FILL,
                    deterministic=False,
                )
                chosen_act = int(act_t.item())
                lp_val = float(lp_t.item())

            if is_new_obs:
                self.feature_extractor.observe_action(chosen_act, obs, inst)
                self._eval_last_obs_ref = obs
            return chosen_act, lp_val, 0.0, {}

    def _get_rollout_envs(
        self,
        env: EVBatterySwapSMDPEnv,
        m_count: int,
    ) -> list[EVBatterySwapSMDPEnv]:
        sig = (
            id(env.cfg),
            env.use_worst_case_gamma,
            env.env_energy_bound_alpha,
            env.deterministic_demand,
            m_count,
        )
        if self._rollout_pool_sig != sig or len(self._rollout_env_pool) != m_count:
            self._rollout_env_pool = [
                EVBatterySwapSMDPEnv(
                    env.cfg,
                    use_worst_case_gamma=env.use_worst_case_gamma,
                    env_energy_bound_alpha=env.env_energy_bound_alpha,
                    deterministic_demand=env.deterministic_demand,
                )
                for _ in range(m_count)
            ]
            self._rollout_pool_sig = sig
        return self._rollout_env_pool

    def collect_crn_batch(
        self,
        env: EVBatterySwapSMDPEnv,
        seed: int,
        num_trajectories: int | None = None,
        force_diverse_start: bool | None = None,
    ) -> dict[str, Any]:
        """Collect `M` CRN trajectories on identical `env.reset(seed=seed)` with shared static cache."""
        m_count = self.num_trajectories if num_trajectories is None else int(num_trajectories)
        diverse = self.force_diverse_start if force_diverse_start is None else bool(force_diverse_start)
        if m_count < 2:
            raise ValueError(f"CRN RLOO requires num_trajectories >= 2, got {m_count}.")

        was_training = self.policy.training
        self.policy.eval()

        roll_policy, roll_dev = self._get_rollout_policy()

        use_lockstep = type(env) is EVBatterySwapSMDPEnv
        if use_lockstep:
            envs = self._get_rollout_envs(env, m_count)
            obs_list = [e.reset(seed=seed) for e in envs]
            inst_ref = envs[0].inst
        else:
            return self._collect_crn_sequential(
                env, seed, m_count, diverse, was_training, roll_policy, roll_dev
            )

        static_cache = build_static_episode_cache(inst_ref, env.cfg)
        static_t = static_cache.to(roll_dev)
        n_ccs = static_cache.n_ccs
        n_vans = int(inst_ref["n_vans"])
        d_model = roll_policy.d_model

        extractors: list[StatefulV2FeatureExtractor] = []
        for m in range(m_count):
            ex = StatefulV2FeatureExtractor(env.cfg)
            ex.static_cache = static_cache
            ex._last_inst_ref = envs[m].inst
            ex._last_inst_id = id(envs[m].inst)
            ex.reset(envs[m].inst)
            extractors.append(ex)

        with torch.inference_mode():
            h_stat_proj_1, h_bar_stat_1 = roll_policy.encode_static(
                x_ccs_static=static_t["x_ccs_static"],
                x_bss_static=static_t["x_bss_static"],
                e_full=static_t["e_full"],
                e_mean_out=static_t["e_mean_out"],
                knn_bool_mask=static_t["knn_bool_mask"],
                inst_id=static_cache.inst_id,
                use_cache=True,
            )

        c_sru_all = torch.zeros((m_count, n_vans, d_model), dtype=torch.float32, device=roll_dev)
        done_flags = [False] * m_count
        step_counts = [0] * m_count

        trajectories: list[dict[str, Any]] = [
            {
                "x_dyn_act": [],
                "x_ctx": [],
                "stage_I": [],
                "cur_node_idx": [],
                "origin_ccs_idx": [],
                "active_van_idx": [],
                "valid_mask": [],
                "c_sru_in": [],
                "actions": [],
                "old_log_probs": [],
                "rewards": [],
                "macro_steps": [],
                "ep_return": 0.0,
                "cum_cost": 0.0,
                "stockouts": 0.0,
                "max_sigma_t": 0.0,
            }
            for _ in range(m_count)
        ]

        with torch.inference_mode():
            while not all(done_flags):
                alive = [m for m in range(m_count) if not done_flags[m]]
                b_alive = len(alive)

                np_outs = [extractors[m].extract_numpy(obs_list[m], envs[m].inst) for m in alive]
                x_dyn_batch_np = np.stack([o["x_dyn_act"] for o in np_outs], axis=0)
                x_ctx_batch_np = np.stack([o["x_ctx"] for o in np_outs], axis=0)
                stage_batch_np = np.stack([o["stage_I"] for o in np_outs], axis=0)
                cur_batch_np = np.array([o["cur_node_idx"] for o in np_outs], dtype=np.int64)
                orig_batch_np = np.array([o["origin_ccs_idx"] for o in np_outs], dtype=np.int64)
                van_batch_np = np.array([o["active_van_idx"] for o in np_outs], dtype=np.int64)
                mask_batch_np = np.stack([o["valid_mask"] for o in np_outs], axis=0)

                alive_t = torch.tensor(alive, dtype=torch.long, device=roll_dev)
                van_t = torch.as_tensor(van_batch_np, dtype=torch.long, device=roll_dev)
                c_prev_t = c_sru_all[alive_t, van_t]  # [b_alive, 96]
                c_prev_np = c_prev_t.cpu().numpy() if roll_dev.type != "cpu" else c_prev_t.numpy().copy()

                x_dyn_t = torch.as_tensor(x_dyn_batch_np, dtype=torch.float32, device=roll_dev)
                x_ctx_t = torch.as_tensor(x_ctx_batch_np, dtype=torch.float32, device=roll_dev)
                stage_t = torch.as_tensor(stage_batch_np, dtype=torch.float32, device=roll_dev)
                cur_t = torch.as_tensor(cur_batch_np, dtype=torch.long, device=roll_dev)
                orig_t = torch.as_tensor(orig_batch_np, dtype=torch.long, device=roll_dev)
                mask_t = torch.as_tensor(mask_batch_np, dtype=torch.bool, device=roll_dev)

                raw_logits_t, c_next_t = roll_policy.decode_step(
                    h_stat_proj=h_stat_proj_1.expand(b_alive, -1, -1),
                    h_bar_stat=h_bar_stat_1.expand(b_alive, -1),
                    x_dyn_act=x_dyn_t,
                    a_feat=x_dyn_t[:, :, 20:],
                    x_ctx=x_ctx_t,
                    stage_I=stage_t,
                    cur_node_idx=cur_t,
                    origin_ccs_idx=orig_t,
                    valid_mask=mask_t,
                    c_prev=c_prev_t,
                )
                c_sru_all[alive_t, van_t] = c_next_t

                forced_actions: list[int | None] = [None] * b_alive
                has_forced = False
                if diverse:
                    for bi, m in enumerate(alive):
                        if (
                            step_counts[m] == 0
                            and int(obs_list[m]["stage_I"]) == 1
                            and m < n_ccs
                            and bool(mask_batch_np[bi, m])
                        ):
                            forced_actions[bi] = m
                            has_forced = True

                act_t, lp_t, _ = safe_masked_categorical(
                    raw_logits_t,
                    mask_t,
                    invalid_value=_INVALID_LOGIT_FILL,
                    deterministic=False,
                )
                if has_forced:
                    act_override = act_t.clone()
                    for bi, fa in enumerate(forced_actions):
                        if fa is not None:
                            act_override[bi] = fa
                    _, lp_t, _ = safe_masked_categorical(
                        raw_logits_t,
                        mask_t,
                        invalid_value=_INVALID_LOGIT_FILL,
                        actions=act_override,
                    )
                    act_t = act_override

                actions_np = act_t.cpu().numpy() if roll_dev.type != "cpu" else act_t.numpy()
                lps_np = lp_t.cpu().numpy() if roll_dev.type != "cpu" else lp_t.numpy()

                for bi, m in enumerate(alive):
                    obs_before = obs_list[m]
                    act_int = int(actions_np[bi])
                    extractors[m].observe_action(act_int, obs_before, envs[m].inst)
                    obs_next, reward, done, info = envs[m].step(act_int)
                    obs_list[m] = obs_next
                    done_flags[m] = bool(done)
                    step_counts[m] += 1

                    tr = trajectories[m]
                    tr["x_dyn_act"].append(x_dyn_batch_np[bi])
                    tr["x_ctx"].append(x_ctx_batch_np[bi])
                    tr["stage_I"].append(stage_batch_np[bi])
                    tr["cur_node_idx"].append(cur_batch_np[bi])
                    tr["origin_ccs_idx"].append(orig_batch_np[bi])
                    tr["active_van_idx"].append(van_batch_np[bi])
                    tr["valid_mask"].append(mask_batch_np[bi])
                    tr["c_sru_in"].append(c_prev_np[bi])
                    tr["actions"].append(act_int)
                    tr["old_log_probs"].append(float(lps_np[bi]))
                    tr["rewards"].append(float(reward))
                    tr["macro_steps"].append(int(obs_before["macro_step"]))
                    tr["ep_return"] += float(reward)
                    tr["cum_cost"] = float(info.get("cum_cost", -tr["ep_return"]))
                    tr["stockouts"] = float(info.get("total_stockouts", tr["stockouts"]))
                    tr["max_sigma_t"] = max(tr["max_sigma_t"], float(info.get("sigma_t", 0.0)))

        if was_training:
            self.policy.train()

        return self._pack_crn_batch(
            trajectories=trajectories,
            static_cache=static_cache,
            horizon_macro_steps=int(env.cfg.horizon_macro_steps),
            seed=seed,
        )

    def _collect_crn_sequential(
        self,
        env: EVBatterySwapSMDPEnv,
        seed: int,
        m_count: int,
        diverse: bool,
        was_training: bool,
        roll_policy: StaticEdgeGTCRNPolicy,
        roll_dev: torch.device,
    ) -> dict[str, Any]:
        """Sequential CRN fallback for custom/wrapped environments."""
        trajectories: list[dict[str, Any]] = []
        static_cache: StaticEpisodeCache | None = None
        h_stat_proj_1: torch.Tensor | None = None
        h_bar_stat_1: torch.Tensor | None = None

        with torch.inference_mode():
            for m in range(m_count):
                obs = env.reset(seed=seed)
                if static_cache is None:
                    static_cache = build_static_episode_cache(env.inst, env.cfg)
                    static_t = static_cache.to(roll_dev)
                    h_stat_proj_1, h_bar_stat_1 = roll_policy.encode_static(
                        x_ccs_static=static_t["x_ccs_static"],
                        x_bss_static=static_t["x_bss_static"],
                        e_full=static_t["e_full"],
                        e_mean_out=static_t["e_mean_out"],
                        knn_bool_mask=static_t["knn_bool_mask"],
                        inst_id=static_cache.inst_id,
                        use_cache=True,
                    )
                assert h_stat_proj_1 is not None and h_bar_stat_1 is not None
                ex = StatefulV2FeatureExtractor(env.cfg)
                ex.static_cache = static_cache
                ex._last_inst_ref = env.inst
                ex._last_inst_id = id(env.inst)
                ex.reset(env.inst)

                n_vans = int(env.inst["n_vans"])
                n_ccs = static_cache.n_ccs
                c_sru = torch.zeros((n_vans, roll_policy.d_model), dtype=torch.float32, device=roll_dev)

                tr: dict[str, Any] = {
                    "x_dyn_act": [],
                    "x_ctx": [],
                    "stage_I": [],
                    "cur_node_idx": [],
                    "origin_ccs_idx": [],
                    "active_van_idx": [],
                    "valid_mask": [],
                    "c_sru_in": [],
                    "actions": [],
                    "old_log_probs": [],
                    "rewards": [],
                    "macro_steps": [],
                    "ep_return": 0.0,
                    "cum_cost": 0.0,
                    "stockouts": 0.0,
                    "max_sigma_t": 0.0,
                }
                done = False
                step_idx = 0
                while not done:
                    np_out = ex.extract_numpy(obs, env.inst)
                    k = int(np_out["active_van_idx"])
                    c_prev_1d = c_sru[k]
                    c_prev_np = (
                        c_prev_1d.cpu().numpy() if roll_dev.type != "cpu" else c_prev_1d.numpy().copy()
                    )

                    x_dyn_2d = torch.as_tensor(np_out["x_dyn_act"], dtype=torch.float32, device=roll_dev)
                    x_ctx_1d = torch.as_tensor(np_out["x_ctx"], dtype=torch.float32, device=roll_dev)
                    mask_1d = torch.as_tensor(np_out["valid_mask"], dtype=torch.bool, device=roll_dev)

                    logits_1d, c_next_1d = roll_policy.decoder.forward_single(
                        h_stat_proj_2d=h_stat_proj_1[0],
                        h_bar_stat_1d=h_bar_stat_1[0],
                        x_dyn_act_2d=x_dyn_2d,
                        a_feat_2d=x_dyn_2d[:, 20:],
                        x_ctx_1d=x_ctx_1d,
                        stage_i=int(np_out["stage_I"][0] >= 0.5),
                        cur_node_idx=int(np_out["cur_node_idx"]),
                        origin_ccs_idx=int(np_out["origin_ccs_idx"]),
                        valid_mask_1d=mask_1d,
                        c_prev_1d=c_prev_1d,
                    )
                    c_sru[k].copy_(c_next_1d)

                    forced = (
                        diverse
                        and step_idx == 0
                        and int(obs["stage_I"]) == 1
                        and m < n_ccs
                        and bool(np_out["valid_mask"][m])
                    )
                    if forced:
                        act_t = torch.tensor(m, dtype=torch.long, device=roll_dev)
                        _, lp_t, _ = safe_masked_categorical(
                            logits_1d, mask_1d, invalid_value=_INVALID_LOGIT_FILL, actions=act_t
                        )
                    else:
                        act_t, lp_t, _ = safe_masked_categorical(
                            logits_1d, mask_1d, invalid_value=_INVALID_LOGIT_FILL, deterministic=False
                        )

                    act_int = int(act_t.item())
                    ex.observe_action(act_int, obs, env.inst)
                    obs_next, reward, done, info = env.step(act_int)

                    tr["x_dyn_act"].append(np_out["x_dyn_act"])
                    tr["x_ctx"].append(np_out["x_ctx"])
                    tr["stage_I"].append(np_out["stage_I"])
                    tr["cur_node_idx"].append(int(np_out["cur_node_idx"]))
                    tr["origin_ccs_idx"].append(int(np_out["origin_ccs_idx"]))
                    tr["active_van_idx"].append(k)
                    tr["valid_mask"].append(np_out["valid_mask"])
                    tr["c_sru_in"].append(c_prev_np)
                    tr["actions"].append(act_int)
                    tr["old_log_probs"].append(float(lp_t.item()))
                    tr["rewards"].append(float(reward))
                    tr["macro_steps"].append(int(obs["macro_step"]))
                    tr["ep_return"] += float(reward)
                    tr["cum_cost"] = float(info.get("cum_cost", -tr["ep_return"]))
                    tr["stockouts"] = float(info.get("total_stockouts", tr["stockouts"]))
                    tr["max_sigma_t"] = max(tr["max_sigma_t"], float(info.get("sigma_t", 0.0)))
                    obs = obs_next
                    step_idx += 1

                trajectories.append(tr)

        if was_training:
            self.policy.train()

        assert static_cache is not None
        return self._pack_crn_batch(
            trajectories=trajectories,
            static_cache=static_cache,
            horizon_macro_steps=int(env.cfg.horizon_macro_steps),
            seed=seed,
        )

    def _pack_crn_batch(
        self,
        trajectories: list[dict[str, Any]],
        static_cache: StaticEpisodeCache,
        horizon_macro_steps: int,
        seed: int,
    ) -> dict[str, Any]:
        """Flatten `M` CRN trajectories + RLOO advantages into compact NumPy arrays."""
        adv_list, rloo_stats = _compute_crn_rloo_advantages(
            trajectories=trajectories,
            horizon_macro_steps=horizon_macro_steps,
            use_causal_rloo=self.use_causal_rloo,
        )

        x_dyn_act = np.concatenate([np.stack(tr["x_dyn_act"], axis=0) for tr in trajectories], axis=0)
        x_ctx = np.concatenate([np.stack(tr["x_ctx"], axis=0) for tr in trajectories], axis=0)
        stage_i = np.concatenate([np.stack(tr["stage_I"], axis=0) for tr in trajectories], axis=0)
        cur_node_idx = np.concatenate(
            [np.asarray(tr["cur_node_idx"], dtype=np.int64) for tr in trajectories], axis=0
        )
        origin_ccs_idx = np.concatenate(
            [np.asarray(tr["origin_ccs_idx"], dtype=np.int64) for tr in trajectories], axis=0
        )
        active_van_idx = np.concatenate(
            [np.asarray(tr["active_van_idx"], dtype=np.int64) for tr in trajectories], axis=0
        )
        valid_mask = np.concatenate(
            [np.stack(tr["valid_mask"], axis=0) for tr in trajectories], axis=0
        )
        c_sru_in = np.concatenate([np.stack(tr["c_sru_in"], axis=0) for tr in trajectories], axis=0)
        actions = np.concatenate(
            [np.asarray(tr["actions"], dtype=np.int64) for tr in trajectories], axis=0
        )
        old_log_probs = np.concatenate(
            [np.asarray(tr["old_log_probs"], dtype=np.float32) for tr in trajectories], axis=0
        )
        advantages = np.concatenate(adv_list, axis=0).astype(np.float32)

        costs = np.array([float(tr["cum_cost"]) for tr in trajectories], dtype=np.float64)
        stockouts = np.array([float(tr["stockouts"]) for tr in trajectories], dtype=np.float64)
        steps_arr = np.array([len(tr["actions"]) for tr in trajectories], dtype=np.float64)
        max_sigma = max(float(tr["max_sigma_t"]) for tr in trajectories)

        return {
            "seed": int(seed),
            "static_cache": static_cache,
            "x_dyn_act": x_dyn_act.astype(np.float32, copy=False),
            "x_ctx": x_ctx.astype(np.float32, copy=False),
            "stage_I": stage_i.astype(np.float32, copy=False),
            "cur_node_idx": cur_node_idx,
            "origin_ccs_idx": origin_ccs_idx,
            "active_van_idx": active_van_idx,
            "valid_mask": valid_mask.astype(bool, copy=False),
            "c_sru_in": c_sru_in.astype(np.float32, copy=False),
            "actions": actions,
            "old_log_probs": old_log_probs,
            "advantages": advantages,
            "stats": {
                "mean_cost": float(costs.mean()),
                "min_cost": float(costs.min()),
                "max_cost": float(costs.max()),
                "std_cost": float(costs.std()),
                "mean_stockouts": float(stockouts.mean()),
                "mean_steps": float(steps_arr.mean()),
                "total_steps": float(actions.shape[0]),
                "max_sigma_t": max_sigma,
                **rloo_stats,
            },
        }

    def update(
        self,
        batches: dict[str, Any] | Sequence[dict[str, Any]],
        progress: float = 0.0,
    ) -> dict[str, float]:
        """Run `K` PPO-style clipped importance-ratio CRN-REINFORCE inner epochs on GPU."""
        batch_list = [batches] if isinstance(batches, dict) else list(batches)
        if not batch_list:
            raise ValueError("update() received an empty batch list.")

        self.policy.train()
        ent_coef = self.current_ent_coef(progress)
        dev = self.device

        gpu_batches: list[dict[str, Any]] = []
        total_steps_all = 0
        for b in batch_list:
            vmask_np = np.asarray(b["valid_mask"], dtype=bool)
            nontriv = vmask_np.sum(axis=-1) > 1
            if not bool(np.any(nontriv)):
                continue
            n_steps = int(np.count_nonzero(nontriv))
            total_steps_all += n_steps
            adv_arr = np.asarray(b["advantages"][nontriv], dtype=np.float32)
            if self.mini_batch_size is not None and n_steps > 1:
                adv_std = float(adv_arr.std())
                if adv_std > 1e-6:
                    adv_arr = (adv_arr - float(adv_arr.mean())) / (adv_std + 1e-6)
            gpu_batches.append(
                {
                    "static_t": b["static_cache"].to(dev),
                    "x_dyn_act": torch.as_tensor(b["x_dyn_act"][nontriv], dtype=torch.float32, device=dev),
                    "x_ctx": torch.as_tensor(b["x_ctx"][nontriv], dtype=torch.float32, device=dev),
                    "stage_I": torch.as_tensor(b["stage_I"][nontriv], dtype=torch.float32, device=dev),
                    "cur_node_idx": torch.as_tensor(b["cur_node_idx"][nontriv], dtype=torch.long, device=dev),
                    "origin_ccs_idx": torch.as_tensor(
                        b["origin_ccs_idx"][nontriv], dtype=torch.long, device=dev
                    ),
                    "valid_mask": torch.as_tensor(vmask_np[nontriv], dtype=torch.bool, device=dev),
                    "c_sru_in": torch.as_tensor(b["c_sru_in"][nontriv], dtype=torch.float32, device=dev),
                    "actions": torch.as_tensor(b["actions"][nontriv], dtype=torch.long, device=dev),
                    "old_log_probs": torch.as_tensor(
                        b["old_log_probs"][nontriv], dtype=torch.float32, device=dev
                    ),
                    "advantages": torch.as_tensor(adv_arr, dtype=torch.float32, device=dev),
                    "n_steps": n_steps,
                }
            )

        if total_steps_all == 0:
            return {
                "policy_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_frac": 0.0,
                "ent_coef": ent_coef,
                "grad_norm": 0.0,
                "epochs_run": 0.0,
            }

        last_policy_loss = 0.0
        last_entropy = 0.0
        last_kl = 0.0
        last_clip_frac = 0.0
        last_grad_norm = 0.0
        epochs_run = 0

        if self.mini_batch_size is not None:
            mb_size = max(1, int(self.mini_batch_size))
            for epoch in range(self.ppo_epochs):
                acc_policy_loss = 0.0
                acc_entropy = 0.0
                acc_kl = 0.0
                acc_clip = 0.0
                acc_gn = 0.0
                n_mb = 0

                for gb in gpu_batches:
                    st = gb["static_t"]
                    n_steps = gb["n_steps"]
                    perm = torch.randperm(n_steps, device=dev)

                    for start in range(0, n_steps, mb_size):
                        idx = perm[start : start + mb_size]
                        chunk_len = int(idx.shape[0])
                        self.optimizer.zero_grad(set_to_none=True)

                        h_stat_proj_1, h_bar_stat_1 = self.policy.encode_static(
                            x_ccs_static=st["x_ccs_static"],
                            x_bss_static=st["x_bss_static"],
                            e_full=st["e_full"],
                            e_mean_out=st["e_mean_out"],
                            knn_bool_mask=st["knn_bool_mask"],
                            inst_id=None,
                            use_cache=False,
                        )
                        x_dyn_c = gb["x_dyn_act"][idx]
                        raw_logits, _ = self.policy.decode_step(
                            h_stat_proj=h_stat_proj_1.expand(chunk_len, -1, -1),
                            h_bar_stat=h_bar_stat_1.expand(chunk_len, -1),
                            x_dyn_act=x_dyn_c,
                            a_feat=x_dyn_c[:, :, 20:],
                            x_ctx=gb["x_ctx"][idx],
                            stage_I=gb["stage_I"][idx],
                            cur_node_idx=gb["cur_node_idx"][idx],
                            origin_ccs_idx=gb["origin_ccs_idx"][idx],
                            valid_mask=gb["valid_mask"][idx],
                            c_prev=gb["c_sru_in"][idx],
                        )
                        _, new_lp, entropy = safe_masked_categorical(
                            raw_logits,
                            gb["valid_mask"][idx],
                            invalid_value=_INVALID_LOGIT_FILL,
                            actions=gb["actions"][idx],
                        )
                        old_lp = gb["old_log_probs"][idx]
                        adv = gb["advantages"][idx]

                        log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
                        ratio = torch.exp(log_ratio)
                        surr1 = ratio * adv
                        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
                        pg_loss = -torch.min(surr1, surr2).mean()
                        ent_mean = entropy.mean()
                        loss = pg_loss - ent_coef * ent_mean
                        loss.backward()

                        grad_norm_t = torch.nn.utils.clip_grad_norm_(
                            self.policy.parameters(), max_norm=self.max_grad_norm
                        )
                        self.optimizer.step()
                        self.policy.clear_static_cache()

                        with torch.no_grad():
                            kl_val = ((ratio - 1.0) - log_ratio).mean().item()
                            clip_val = (torch.abs(ratio - 1.0) > self.clip_eps).float().mean().item()
                            acc_policy_loss += float(pg_loss.item())
                            acc_entropy += float(ent_mean.item())
                            acc_kl += float(kl_val)
                            acc_clip += float(clip_val)
                            acc_gn += float(grad_norm_t.item())
                            n_mb += 1

                epochs_run += 1
                denom_mb = float(max(n_mb, 1))
                last_policy_loss = acc_policy_loss / denom_mb
                last_entropy = acc_entropy / denom_mb
                last_kl = acc_kl / denom_mb
                last_clip_frac = acc_clip / denom_mb
                last_grad_norm = acc_gn / denom_mb

                if self.target_kl > 0.0 and epoch + 1 < self.ppo_epochs and last_kl > 1.5 * self.target_kl:
                    break

            return {
                "policy_loss": last_policy_loss,
                "entropy": last_entropy,
                "approx_kl": last_kl,
                "clip_frac": last_clip_frac,
                "ent_coef": ent_coef,
                "grad_norm": last_grad_norm,
                "epochs_run": float(epochs_run),
            }

        for epoch in range(self.ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)

            acc_policy_loss = 0.0
            acc_entropy = 0.0
            acc_kl = 0.0
            acc_clip = 0.0

            for gb in gpu_batches:
                st = gb["static_t"]
                n_steps = gb["n_steps"]

                for start in range(0, n_steps, self.max_steps_per_chunk):
                    end = min(start + self.max_steps_per_chunk, n_steps)
                    chunk_len = end - start
                    weight = float(chunk_len) / float(total_steps_all)

                    h_stat_proj_1, h_bar_stat_1 = self.policy.encode_static(
                        x_ccs_static=st["x_ccs_static"],
                        x_bss_static=st["x_bss_static"],
                        e_full=st["e_full"],
                        e_mean_out=st["e_mean_out"],
                        knn_bool_mask=st["knn_bool_mask"],
                        inst_id=None,
                        use_cache=False,
                    )

                    x_dyn_c = gb["x_dyn_act"][start:end]
                    raw_logits, _ = self.policy.decode_step(
                        h_stat_proj=h_stat_proj_1.expand(chunk_len, -1, -1),
                        h_bar_stat=h_bar_stat_1.expand(chunk_len, -1),
                        x_dyn_act=x_dyn_c,
                        a_feat=x_dyn_c[:, :, 20:],
                        x_ctx=gb["x_ctx"][start:end],
                        stage_I=gb["stage_I"][start:end],
                        cur_node_idx=gb["cur_node_idx"][start:end],
                        origin_ccs_idx=gb["origin_ccs_idx"][start:end],
                        valid_mask=gb["valid_mask"][start:end],
                        c_prev=gb["c_sru_in"][start:end],
                    )

                    _, new_lp, entropy = safe_masked_categorical(
                        raw_logits,
                        gb["valid_mask"][start:end],
                        invalid_value=_INVALID_LOGIT_FILL,
                        actions=gb["actions"][start:end],
                    )
                    old_lp = gb["old_log_probs"][start:end]
                    adv = gb["advantages"][start:end]

                    log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
                    pg_loss = -torch.min(surr1, surr2).mean()
                    ent_mean = entropy.mean()
                    chunk_loss = (pg_loss - ent_coef * ent_mean) * weight
                    chunk_loss.backward()

                    with torch.no_grad():
                        kl_val = ((ratio - 1.0) - log_ratio).mean().item()
                        clip_val = (torch.abs(ratio - 1.0) > self.clip_eps).float().mean().item()
                        acc_policy_loss += float(pg_loss.item()) * weight
                        acc_entropy += float(ent_mean.item()) * weight
                        acc_kl += float(kl_val) * weight
                        acc_clip += float(clip_val) * weight

            grad_norm_t = torch.nn.utils.clip_grad_norm_(
                self.policy.parameters(), max_norm=self.max_grad_norm
            )
            self.optimizer.step()
            self.policy.clear_static_cache()

            epochs_run += 1
            last_policy_loss = acc_policy_loss
            last_entropy = acc_entropy
            last_kl = acc_kl
            last_clip_frac = acc_clip
            last_grad_norm = float(grad_norm_t.item())

            if self.target_kl > 0.0 and epoch + 1 < self.ppo_epochs and acc_kl > 1.5 * self.target_kl:
                break

        return {
            "policy_loss": last_policy_loss,
            "entropy": last_entropy,
            "approx_kl": last_kl,
            "clip_frac": last_clip_frac,
            "ent_coef": ent_coef,
            "grad_norm": last_grad_norm,
            "epochs_run": float(epochs_run),
        }

    def train_iteration(
        self,
        env: EVBatterySwapSMDPEnv,
        seeds: Sequence[int] | int,
        progress: float = 0.0,
        num_trajectories: int | None = None,
    ) -> dict[str, float]:
        """Run one CRN-REINFORCE iteration (rollout collection + GPU policy update)."""
        seed_list = [int(seeds)] if isinstance(seeds, (int, np.integer)) else [int(s) for s in seeds]
        batches = [
            self.collect_crn_batch(env, seed=s, num_trajectories=num_trajectories) for s in seed_list
        ]
        upd_stats = self.update(batches, progress=progress)

        mean_cost = float(np.mean([b["stats"]["mean_cost"] for b in batches]))
        min_cost = float(np.min([b["stats"]["min_cost"] for b in batches]))
        max_cost = float(np.max([b["stats"]["max_cost"] for b in batches]))
        std_cost = float(np.mean([b["stats"]["std_cost"] for b in batches]))
        mean_stockouts = float(np.mean([b["stats"]["mean_stockouts"] for b in batches]))
        mean_steps = float(np.mean([b["stats"]["mean_steps"] for b in batches]))
        max_sigma_t = float(np.max([b["stats"]["max_sigma_t"] for b in batches]))
        adv_std = float(np.mean([b["stats"]["adv_std"] for b in batches]))

        return {
            "mean_cost": mean_cost,
            "min_cost": min_cost,
            "max_cost": max_cost,
            "std_cost": std_cost,
            "mean_stockouts": mean_stockouts,
            "mean_steps": mean_steps,
            "max_sigma_t": max_sigma_t,
            "adv_std": adv_std,
            **upd_stats,
        }

    def _refresh_bc_sru_states(self, episodes: list[dict[str, Any]]) -> None:
        """Roll current policy along teacher episodes to produce on-distribution `c_sru_in`."""
        was_training = self.policy.training
        self.policy.eval()
        dev = self.device
        with torch.no_grad():
            for ep in episodes:
                st = ep["static_t"]
                h_stat_1, h_bar_1 = self.policy.encode_static(
                    x_ccs_static=st["x_ccs_static"],
                    x_bss_static=st["x_bss_static"],
                    e_full=st["e_full"],
                    e_mean_out=st["e_mean_out"],
                    knn_bool_mask=st["knn_bool_mask"],
                    inst_id=None,
                    use_cache=False,
                )
                n_vans = int(ep["n_vans"])
                c_all = torch.zeros((n_vans, self.policy.d_model), dtype=torch.float32, device=dev)
                n_nt = int(ep["n_steps"])
                c_in = torch.zeros((n_nt, self.policy.d_model), dtype=torch.float32, device=dev)
                x_dyn_all = ep["x_dyn_act"]
                x_ctx_all = ep["x_ctx"]
                stage_all = ep["stage_I"]
                cur_all = ep["cur_node_idx"]
                orig_all = ep["origin_ccs_idx"]
                van_all = ep["active_van_idx"]
                mask_all = ep["valid_mask"]
                for idx in range(n_nt):
                    k = int(van_all[idx].item())
                    c_prev = c_all[k]
                    c_in[idx] = c_prev
                    _, c_next = self.policy.decoder.forward_single(
                        h_stat_proj_2d=h_stat_1[0],
                        h_bar_stat_1d=h_bar_1[0],
                        x_dyn_act_2d=x_dyn_all[idx],
                        a_feat_2d=x_dyn_all[idx, :, 20:],
                        x_ctx_1d=x_ctx_all[idx],
                        stage_i=int(stage_all[idx, 0].item() >= 0.5),
                        cur_node_idx=int(cur_all[idx].item()),
                        origin_ccs_idx=int(orig_all[idx].item()),
                        valid_mask_1d=mask_all[idx],
                        c_prev_1d=c_prev,
                    )
                    c_all[k] = c_next
                ep["c_sru_in"] = c_in
        if was_training:
            self.policy.train()

    def warm_start_bc(
        self,
        env: EVBatterySwapSMDPEnv,
        n_episodes: int = 1,
        n_steps: int = 300,
        batch_size: int = 64,
        lr: float = 1e-3,
        seed_start: int = 1000,
        teacher: Any | None = None,
    ) -> dict[str, float]:
        """Optional Stage-1 Behavior Cloning warm-start on `SharpUrgencyPolicy` trajectories."""
        if teacher is None:
            from src_v2.toy_oracle import SharpUrgencyPolicy

            teacher = SharpUrgencyPolicy(env.cfg)

        dev = self.device
        episodes: list[dict[str, Any]] = []
        total_samples = 0

        for ep_idx in range(max(1, int(n_episodes))):
            obs = env.reset(seed=int(seed_start) + ep_idx)
            static_cache = build_static_episode_cache(env.inst, env.cfg)
            ex = StatefulV2FeatureExtractor(env.cfg)
            ex.static_cache = static_cache
            ex._last_inst_ref = env.inst
            ex._last_inst_id = id(env.inst)
            ex.reset(env.inst)

            dyn_l, ctx_l, stg_l, cur_l, orig_l, van_l, mask_l, act_l = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            done = False
            while not done:
                act, _, _, _ = teacher.select_action(obs, env.inst, deterministic=True)
                valid_raw = np.asarray(obs["valid_mask"], dtype=bool)
                if int(valid_raw.sum()) > 1:
                    np_out = ex.extract_numpy(obs, env.inst)
                    dyn_l.append(np_out["x_dyn_act"])
                    ctx_l.append(np_out["x_ctx"])
                    stg_l.append(np_out["stage_I"])
                    cur_l.append(int(np_out["cur_node_idx"]))
                    orig_l.append(int(np_out["origin_ccs_idx"]))
                    van_l.append(int(np_out["active_van_idx"]))
                    mask_l.append(np_out["valid_mask"])
                    act_l.append(int(act))
                ex.observe_action(int(act), obs, env.inst)
                obs, _, done, _ = env.step(int(act))

            if not act_l:
                continue
            n_nt = len(act_l)
            total_samples += n_nt
            episodes.append(
                {
                    "static_t": static_cache.to(dev),
                    "n_vans": int(env.inst["n_vans"]),
                    "n_steps": n_nt,
                    "x_dyn_act": torch.as_tensor(np.stack(dyn_l, axis=0), dtype=torch.float32, device=dev),
                    "x_ctx": torch.as_tensor(np.stack(ctx_l, axis=0), dtype=torch.float32, device=dev),
                    "stage_I": torch.as_tensor(np.stack(stg_l, axis=0), dtype=torch.float32, device=dev),
                    "cur_node_idx": torch.as_tensor(cur_l, dtype=torch.long, device=dev),
                    "origin_ccs_idx": torch.as_tensor(orig_l, dtype=torch.long, device=dev),
                    "active_van_idx": torch.as_tensor(van_l, dtype=torch.long, device=dev),
                    "valid_mask": torch.as_tensor(np.stack(mask_l, axis=0), dtype=torch.bool, device=dev),
                    "actions": torch.as_tensor(act_l, dtype=torch.long, device=dev),
                }
            )

        if not episodes:
            return {"bc_loss": 0.0, "bc_acc": 0.0, "bc_steps": 0.0, "bc_samples": 0.0}

        orig_lrs = [float(pg["lr"]) for pg in self.optimizer.param_groups]
        for pg in self.optimizer.param_groups:
            pg["lr"] = float(lr)

        self.policy.train()
        self._refresh_bc_sru_states(episodes)

        last_loss = 0.0
        last_acc = 0.0
        steps_int = max(1, int(n_steps))
        refresh_step = steps_int // 2

        try:
            for step in range(steps_int):
                if step == refresh_step and step > 0:
                    self._refresh_bc_sru_states(episodes)

                ep = episodes[step % len(episodes)]
                n_nt = int(ep["n_steps"])
                mb = min(int(batch_size), n_nt)
                idx = torch.randint(0, n_nt, (mb,), device=dev)

                self.optimizer.zero_grad(set_to_none=True)
                st = ep["static_t"]
                h_stat_1, h_bar_1 = self.policy.encode_static(
                    x_ccs_static=st["x_ccs_static"],
                    x_bss_static=st["x_bss_static"],
                    e_full=st["e_full"],
                    e_mean_out=st["e_mean_out"],
                    knn_bool_mask=st["knn_bool_mask"],
                    inst_id=None,
                    use_cache=False,
                )
                x_dyn_c = ep["x_dyn_act"][idx]
                mb_mask = ep["valid_mask"][idx]
                mb_act = ep["actions"][idx]
                raw_logits, _ = self.policy.decode_step(
                    h_stat_proj=h_stat_1.expand(mb, -1, -1),
                    h_bar_stat=h_bar_1.expand(mb, -1),
                    x_dyn_act=x_dyn_c,
                    a_feat=x_dyn_c[:, :, 20:],
                    x_ctx=ep["x_ctx"][idx],
                    stage_I=ep["stage_I"][idx],
                    cur_node_idx=ep["cur_node_idx"][idx],
                    origin_ccs_idx=ep["origin_ccs_idx"][idx],
                    valid_mask=mb_mask,
                    c_prev=ep["c_sru_in"][idx],
                )
                masked_logits = raw_logits.float().masked_fill(~mb_mask, _INVALID_LOGIT_FILL)
                loss = F.cross_entropy(masked_logits, mb_act)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=self.max_grad_norm)
                self.optimizer.step()
                self.policy.clear_static_cache()

                with torch.no_grad():
                    preds = masked_logits.argmax(dim=-1)
                    last_loss = float(loss.item())
                    last_acc = float((preds == mb_act).float().mean().item())
        finally:
            for pg, old_lr in zip(self.optimizer.param_groups, orig_lrs, strict=True):
                pg["lr"] = old_lr
            self.policy.clear_static_cache()
            self.reset_eval_state()

        return {
            "bc_loss": last_loss,
            "bc_acc": last_acc,
            "bc_steps": float(steps_int),
            "bc_samples": float(total_samples),
        }

    def save(self, path: str | Path) -> None:
        """Save policy and optimizer checkpoint."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "policy_state_dict": self.policy.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "num_trajectories": self.num_trajectories,
                "use_causal_rloo": self.use_causal_rloo,
            },
            out_path,
        )

    def load(self, path: str | Path) -> None:
        """Load policy and optimizer checkpoint safely (`weights_only=True`)."""
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=True)
        self.policy.load_state_dict(ckpt["policy_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.policy.clear_static_cache()
        self.reset_eval_state()
