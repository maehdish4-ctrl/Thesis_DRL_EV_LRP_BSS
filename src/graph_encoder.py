"""
graph_encoder.py
================
Layer 4: Compact Heterogeneous Attention Encoder (Compact HAE) +
Multi-Attention Decoder with Heterogeneous Query (MAD-HQ) in PyTorch.

Architecture (Colab T4/L4 optimized, < 1M trainable parameters):
  - L0 (`extract_obs_tensors`): Converts raw NumPy SMDP observation into batched tensors.
  - L1 (`CompactHAE` projections): Separate linear projections for CCS [B, N_ccs, 8],
    BSS [B, N_bss, 6], van_state [B, K, 6], and tou_feat [B, 2] using LeakyReLU(0.01)
    to prevent dead-ReLU zero gradients at tau = 0.
  - L2 (`CompactHAELayer` x 3): Sparse kNN attention mask (`build_sparse_knn_attn_mask`)
    with guaranteed diagonal self-loops (i, i), L = 3 Multi-Head Attention layers
    (d_h = 128, M = 8 heads, d_ff = 256) with InstanceNorm1d and residual connections.
  - L3 & L5 (`MADHQDecoder`, `EVBSSActorCritic`): Phase-conditioned heterogeneous query
    Q_t = q_t^L * I^t + q_t^R * (1 - I^t) with 10 * tanh clipping and MLP critic V(s).
"""

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import ThesisConfig


def extract_obs_tensors(
    obs: dict[str, Any],
    inst: dict[str, Any],
    cfg: ThesisConfig,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """
    L0: Convert a single environment observation dict + instance dict into batched (B=1)
    PyTorch tensors matching the exact Layer 4 tensor contract.
    """
    n_vans = inst["n_vans"]
    box = max(float(cfg.scale.city_box_km), 1e-6)

    # 1. x_ccs: [1, N_ccs, 8] float32
    coords_ccs_norm = inst["coords_ccs"] / box  # [N_ccs, 2]
    pool = obs["pool_4state"].astype(np.float32)  # [N_ccs, 4, 4]
    pool_state_sum = pool.sum(axis=1)  # [N_ccs, 4] -> (F, W, C, D)
    pool_total = np.maximum(pool_state_sum.sum(axis=-1, keepdims=True), 1.0)
    pool_ratios = pool_state_sum / pool_total  # [N_ccs, 4]

    capex = inst["ccs_amortized_capex"].astype(np.float32)
    capex_norm = (capex / max(float(capex.max()), 1.0))[:, None]  # [N_ccs, 1]
    ready_cov = pool_state_sum[:, 0:1] / max(float(obs["bss_empty"].sum()), 1.0)  # [N_ccs, 1]
    x_ccs_np = np.concatenate(
        [coords_ccs_norm, pool_ratios, capex_norm, np.clip(ready_cov, 0.0, 2.0)],
        axis=-1,
    )

    # 2. x_bss: [1, N_bss, 6] float32
    coords_bss_norm = inst["coords_bss"] / box  # [N_bss, 2]
    bss_cap = np.maximum(
        inst["bss_slot_capacity"].sum(axis=-1, keepdims=True).astype(np.float32), 1.0
    )
    bss_full_sum = obs["bss_full"].sum(axis=-1, keepdims=True).astype(np.float32)
    bss_empty_sum = obs["bss_empty"].sum(axis=-1, keepdims=True).astype(np.float32)
    bss_deficit = np.maximum(bss_cap - bss_full_sum, 0.0) / bss_cap
    bss_full_ratio = bss_full_sum / bss_cap
    bss_empty_ratio = bss_empty_sum / bss_cap
    zone_deg = inst["zone_coverage_mask"].mean(axis=-1, keepdims=True).astype(np.float32)
    x_bss_np = np.concatenate(
        [coords_bss_norm, bss_deficit, bss_full_ratio, bss_empty_ratio, zone_deg],
        axis=-1,
    )

    # 3. van_state: [1, K, 6] float32
    van_nodes = obs["van_node"]  # [K]
    van_coords_norm = inst["coords_all"][van_nodes] / box  # [K, 2]
    van_cap = float(max(cfg.scale.van_pack_capacity, 1))
    van_full_r = (obs["van_full"].sum(axis=-1, keepdims=True).astype(np.float32)) / van_cap
    van_empty_r = (obs["van_empty"].sum(axis=-1, keepdims=True).astype(np.float32)) / van_cap
    van_soc = obs["van_soc"][:, None].astype(np.float32)
    active_ind = np.zeros((n_vans, 1), dtype=np.float32)
    active_ind[int(obs["active_van"]), 0] = 1.0
    van_state_np = np.concatenate(
        [van_coords_norm, van_full_r, van_empty_r, van_soc, active_ind],
        axis=-1,
    )

    k = int(obs["active_van"])
    cur_node = int(obs["van_node"][k])
    origin_ccs = int(obs.get("van_origin_ccs", inst["van_origin_ccs"])[k])

    return {
        "x_ccs": torch.as_tensor(x_ccs_np, dtype=torch.float32, device=device).unsqueeze(0),
        "x_bss": torch.as_tensor(x_bss_np, dtype=torch.float32, device=device).unsqueeze(0),
        "van_state": torch.as_tensor(van_state_np, dtype=torch.float32, device=device).unsqueeze(0),
        "tou_feat": torch.as_tensor(obs["tou_feat"], dtype=torch.float32, device=device).unsqueeze(0),
        "stage_I": torch.tensor([[float(obs["stage_I"])]], dtype=torch.float32, device=device),
        "active_van_idx": torch.tensor([k], dtype=torch.long, device=device),
        "cur_node_idx": torch.tensor([cur_node], dtype=torch.long, device=device),
        "origin_ccs_idx": torch.tensor([origin_ccs], dtype=torch.long, device=device),
        "knn_mask": torch.as_tensor(inst["knn_mask"], dtype=torch.long, device=device).unsqueeze(0),
        "valid_mask": torch.as_tensor(obs["valid_mask"], dtype=torch.bool, device=device).unsqueeze(0),
    }


def build_sparse_knn_attn_mask(
    knn_mask: torch.Tensor,
    n_total: int,
    num_heads: int,
) -> torch.Tensor:
    """
    Convert sparse kNN neighbor indices [B, N_total, k] into a 3D boolean attention mask
    [B * num_heads, N_total, N_total] where True = blocked, False = allowed.
    Self-loops (i, i) are always allowed so no row is ever completely masked (NaN-safe).
    """
    B, N, _ = knn_mask.shape
    device = knn_mask.device
    blocked = torch.ones((B, N, n_total), dtype=torch.bool, device=device)
    blocked.scatter_(2, knn_mask.clamp(0, n_total - 1), False)
    diag = torch.arange(n_total, device=device)
    blocked[:, diag, diag] = False
    return blocked.unsqueeze(1).expand(B, num_heads, N, n_total).reshape(B * num_heads, N, n_total)


class CompactHAELayer(nn.Module):
    """Single Multi-Head Attention + LeakyReLU FFN block with InstanceNorm1d and residuals."""

    def __init__(self, d_h: int = 128, n_heads: int = 8, d_ff: int = 256):
        super().__init__()
        self.n_heads = n_heads
        self.mha = nn.MultiheadAttention(embed_dim=d_h, num_heads=n_heads, batch_first=True)
        self.norm1 = nn.InstanceNorm1d(d_h, affine=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_h, d_ff),
            nn.LeakyReLU(0.01),
            nn.Linear(d_ff, d_h),
        )
        self.norm2 = nn.InstanceNorm1d(d_h, affine=True)

    def _inst_norm(self, x: torch.Tensor, norm_layer: nn.InstanceNorm1d) -> torch.Tensor:
        return norm_layer(x.transpose(1, 2)).transpose(1, 2)

    def forward(self, h: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """Apply sparse kNN MHA + InstanceNorm1d + LeakyReLU FFN + InstanceNorm1d (Eq. 3-23a..b)."""
        attn_out, _ = self.mha(h, h, h, attn_mask=attn_mask, need_weights=False)
        h = self._inst_norm(h + attn_out, self.norm1)
        h = self._inst_norm(h + self.ffn(h), self.norm2)
        return h


class CompactHAE(nn.Module):
    """
    Compact Heterogeneous Attention Encoder (L = 3, d_h = 128, M = 8, d_ff = 256)
    with separate linear projections for CCS, BSS, van_state, and tou_feat (Eq. 3-22a..d).
    """

    def __init__(
        self,
        f_ccs: int = 8,
        f_bss: int = 6,
        f_van: int = 6,
        f_tou: int = 2,
        d_h: int = 128,
        n_heads: int = 8,
        d_ff: int = 256,
        n_layers: int = 3,
    ):
        super().__init__()
        self.d_h = d_h
        self.n_heads = n_heads
        self.proj_ccs = nn.Linear(f_ccs, d_h)
        self.proj_bss = nn.Linear(f_bss, d_h)
        self.proj_van = nn.Linear(f_van, d_h)
        self.proj_tou = nn.Linear(f_tou, d_h)
        self.layers = nn.ModuleList(
            [CompactHAELayer(d_h=d_h, n_heads=n_heads, d_ff=d_ff) for _ in range(n_layers)]
        )

    def forward(
        self,
        x_ccs: torch.Tensor,
        x_bss: torch.Tensor,
        van_state: torch.Tensor,
        tou_feat: torch.Tensor,
        knn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
          h_nodes: [B, N_total, d_h] encoded CCS + BSS embeddings
          h_vans:  [B, K, d_h]       encoded van embeddings
          h_tou:   [B, d_h]          encoded cyclic TOU context embedding
        """
        h_ccs = self.proj_ccs(x_ccs)
        h_bss = self.proj_bss(x_bss)
        h_nodes = torch.cat([h_ccs, h_bss], dim=1)  # [B, N_total, d_h]
        n_total = h_nodes.size(1)

        attn_mask = build_sparse_knn_attn_mask(knn_mask, n_total, self.n_heads)
        for layer in self.layers:
            h_nodes = layer(h_nodes, attn_mask)

        h_vans = F.leaky_relu(self.proj_van(van_state), negative_slope=0.01)  # [B, K, d_h]
        h_tou = F.leaky_relu(self.proj_tou(tou_feat), negative_slope=0.01)    # [B, d_h]
        return h_nodes, h_vans, h_tou


class MADHQDecoder(nn.Module):
    """
    Multi-Attention Decoder with Heterogeneous Query (MAD-HQ, Eq. 3-24a..3-27):
      Q_t = q_t^L * I^t + q_t^R * (1 - I^t)
    Switches cleanly between siting (stage_I == 1) and routing (stage_I == 0),
    returning raw pointer logits [B, N_total] and critic value V(s) [B, 1].
    """

    def __init__(self, d_h: int = 128, clip_c: float = 10.0):
        super().__init__()
        self.d_h = d_h
        self.clip_c = clip_c
        self.q_loc_proj = nn.Linear(d_h * 2, d_h)
        self.q_route_proj = nn.Linear(d_h * 3, d_h)
        self.k_proj = nn.Linear(d_h, d_h)
        self.value_head = nn.Sequential(
            nn.Linear(d_h * 3, 64),
            nn.LeakyReLU(0.01),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        h_nodes: torch.Tensor,
        h_vans: torch.Tensor,
        h_tou: torch.Tensor,
        stage_I: torch.Tensor,
        cur_node_idx: torch.Tensor,
        origin_ccs_idx: torch.Tensor,
        active_van_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute clipped pointer logits [B, N_total] and state value [B, 1]."""
        B = h_nodes.size(0)
        batch_idx = torch.arange(B, device=h_nodes.device)

        graph_emb = h_nodes.mean(dim=1)                  # [B, d_h]
        fleet_emb = h_vans.mean(dim=1)                   # [B, d_h]
        cur_emb = h_nodes[batch_idx, cur_node_idx]       # [B, d_h]
        origin_emb = h_nodes[batch_idx, origin_ccs_idx]  # [B, d_h]
        van_emb = h_vans[batch_idx, active_van_idx]      # [B, d_h]

        q_loc = self.q_loc_proj(torch.cat([graph_emb, h_tou], dim=-1))
        q_route = self.q_route_proj(torch.cat([origin_emb, cur_emb, van_emb], dim=-1))

        # Phase-conditioned heterogeneous query (Miao et al., 2026; Eq. 3-25)
        q_t = stage_I * q_loc + (1.0 - stage_I) * q_route  # [B, d_h]

        keys = self.k_proj(h_nodes)  # [B, N_total, d_h]
        raw_logits = self.clip_c * torch.tanh(
            torch.bmm(keys, q_t.unsqueeze(-1)).squeeze(-1) / math.sqrt(float(self.d_h))
        )  # [B, N_total]

        state_value = self.value_head(torch.cat([graph_emb, fleet_emb, h_tou], dim=-1))  # [B, 1]
        return raw_logits, state_value


class EVBSSActorCritic(nn.Module):
    """Combined Compact HAE + MAD-HQ Actor-Critic policy network (524,161 params < 1M)."""

    def __init__(self, d_h: int = 128, n_heads: int = 8, d_ff: int = 256, n_layers: int = 3):
        super().__init__()
        self.encoder = CompactHAE(d_h=d_h, n_heads=n_heads, d_ff=d_ff, n_layers=n_layers)
        self.decoder = MADHQDecoder(d_h=d_h)
        self._init_weights()

    def _init_weights(self) -> None:
        """Orthogonal initialization recommended by Huang & Ontanon (2022) for PPO stability."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Run CompactHAE + MADHQDecoder on a collated observation batch."""
        h_nodes, h_vans, h_tou = self.encoder(
            batch["x_ccs"],
            batch["x_bss"],
            batch["van_state"],
            batch["tou_feat"],
            batch["knn_mask"],
        )
        return self.decoder(
            h_nodes=h_nodes,
            h_vans=h_vans,
            h_tou=h_tou,
            stage_I=batch["stage_I"],
            cur_node_idx=batch["cur_node_idx"],
            origin_ccs_idx=batch["origin_ccs_idx"],
            active_van_idx=batch["active_van_idx"],
        )

    def count_trainable_parameters(self) -> int:
        """Return exact count of trainable parameters across Actor and Critic."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
