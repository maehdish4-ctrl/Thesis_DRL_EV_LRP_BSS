"""Unit tests for Layer 4 observation extractor, sparse kNN mask & CompactHAE (Task T07)."""

import subprocess
import sys

import pytest
import torch

from src.config import get_config
from src.graph_encoder import (
    CompactHAE,
    CompactHAELayer,
    build_sparse_knn_attn_mask,
    extract_obs_tensors,
)
from src.mdp_env import EVBatterySwapSMDPEnv


@pytest.mark.parametrize("preset", ["toy", "small", "medium", "large"])
def test_extract_obs_tensors_shapes_and_dtypes(preset: str) -> None:
    """Verify L0 extract_obs_tensors produces exact tensor contracts across all 4 presets."""
    cfg = get_config(preset, seed=42)
    env = EVBatterySwapSMDPEnv(cfg)
    obs = env.reset(seed=42)

    tensors = extract_obs_tensors(obs, env.inst, cfg, torch.device("cpu"))
    n_ccs = cfg.scale.n_ccs
    n_bss = cfg.scale.n_bss
    n_total = cfg.n_total_nodes
    k_vans = cfg.scale.n_vans
    knn_k = min(cfg.scale.knn_k, n_total - 1)

    assert tensors["x_ccs"].shape == (1, n_ccs, 8) and tensors["x_ccs"].dtype == torch.float32
    assert tensors["x_bss"].shape == (1, n_bss, 6) and tensors["x_bss"].dtype == torch.float32
    assert (
        tensors["van_state"].shape == (1, k_vans, 6)
        and tensors["van_state"].dtype == torch.float32
    )
    assert tensors["tou_feat"].shape == (1, 2) and tensors["tou_feat"].dtype == torch.float32
    assert tensors["stage_I"].shape == (1, 1) and tensors["stage_I"].dtype == torch.float32
    assert tensors["active_van_idx"].shape == (1,) and tensors["active_van_idx"].dtype == torch.long
    assert tensors["cur_node_idx"].shape == (1,) and tensors["cur_node_idx"].dtype == torch.long
    assert tensors["origin_ccs_idx"].shape == (1,) and tensors["origin_ccs_idx"].dtype == torch.long
    assert tensors["knn_mask"].shape == (1, n_total, knn_k)
    assert tensors["knn_mask"].dtype == torch.long
    assert tensors["valid_mask"].shape == (1, n_total) and tensors["valid_mask"].dtype == torch.bool

    for name, tensor in tensors.items():
        if tensor.is_floating_point():
            assert torch.isfinite(tensor).all(), f"Non-finite values in L0 tensor '{name}'"


def test_build_sparse_knn_attn_mask_self_loops_anti_nan() -> None:
    """Verify 3D kNN attention mask unblocks diagonal self-loops (i, i) across all heads."""
    cfg = get_config("small", seed=42)
    env = EVBatterySwapSMDPEnv(cfg)
    obs = env.reset(seed=42)
    t_obs = extract_obs_tensors(obs, env.inst, cfg, torch.device("cpu"))

    knn_b2 = torch.cat([t_obs["knn_mask"], t_obs["knn_mask"]], dim=0)  # [2, 23, 12]
    n_total = cfg.n_total_nodes
    num_heads = 8
    attn_mask = build_sparse_knn_attn_mask(knn_b2, n_total=n_total, num_heads=num_heads)

    assert attn_mask.shape == (2 * num_heads, n_total, n_total)
    assert attn_mask.dtype == torch.bool

    # Diagonal self-loops (i, i) MUST be False (allowed), preventing Softmax(-inf) = NaN
    diag_idx = torch.arange(n_total)
    assert not attn_mask[:, diag_idx, diag_idx].any()
    # Every row must allow at least self + k neighbors (never all-True)
    allowed_per_row = (~attn_mask).sum(dim=-1)
    assert (allowed_per_row == cfg.scale.knn_k + 1).all()

    # Even with degenerate repeated neighbor indices, diagonal remains False
    degenerate_knn = torch.zeros((1, n_total, 4), dtype=torch.long)
    deg_mask = build_sparse_knn_attn_mask(degenerate_knn, n_total=n_total, num_heads=num_heads)
    assert not deg_mask[:, diag_idx, diag_idx].any()
    assert ((~deg_mask).sum(dim=-1) >= 1).all()


def test_compact_hae_parameter_ledger_and_forward_shapes() -> None:
    """Verify exact L1 (3,328) + L2 (397,440) = 400,768 encoder params and forward shapes."""
    torch.manual_seed(42)
    enc = CompactHAE(f_ccs=8, f_bss=6, f_van=6, f_tou=2, d_h=128, n_heads=8, d_ff=256, n_layers=3)

    def _count(mod: torch.nn.Module) -> int:
        return sum(p.numel() for p in mod.parameters() if p.requires_grad)

    assert _count(enc.proj_ccs) == 1152
    assert _count(enc.proj_bss) == 896
    assert _count(enc.proj_van) == 896
    assert _count(enc.proj_tou) == 384
    l1_total = _count(enc.proj_ccs) + _count(enc.proj_bss) + _count(enc.proj_van) + _count(enc.proj_tou)
    assert l1_total == 3328

    for layer in enc.layers:
        assert isinstance(layer, CompactHAELayer)
        assert _count(layer.mha) == 66048
        assert _count(layer.ffn) == 65920
        assert _count(layer.norm1) + _count(layer.norm2) == 512
        assert _count(layer) == 132480

    assert sum(_count(layer) for layer in enc.layers) == 397440
    assert _count(enc) == 400768

    for preset in ("small", "large"):
        cfg = get_config(preset, seed=42)
        env = EVBatterySwapSMDPEnv(cfg)
        t0 = extract_obs_tensors(env.reset(seed=42), env.inst, cfg, torch.device("cpu"))
        batch = {k: torch.cat([v, v], dim=0) for k, v in t0.items()}

        h_nodes, h_vans, h_tou = enc(
            batch["x_ccs"],
            batch["x_bss"],
            batch["van_state"],
            batch["tou_feat"],
            batch["knn_mask"],
        )
        assert h_nodes.shape == (2, cfg.n_total_nodes, 128)
        assert h_vans.shape == (2, cfg.scale.n_vans, 128)
        assert h_tou.shape == (2, 128)
        assert torch.isfinite(h_nodes).all()
        assert torch.isfinite(h_vans).all()
        assert torch.isfinite(h_tou).all()


def test_compact_hae_leaky_relu_defeats_dead_relu_and_full_grad_flow() -> None:
    """Verify LeakyReLU(0.01) prevents Dead-ReLU at tau=0 and flows gradients to all params."""
    torch.manual_seed(42)
    cfg = get_config("small", seed=42)
    env = EVBatterySwapSMDPEnv(cfg)
    obs0 = env.reset(seed=42)  # tau=0 => tou_feat == [0.0, 0.0]
    t0 = extract_obs_tensors(obs0, env.inst, cfg, torch.device("cpu"))
    assert torch.allclose(t0["tou_feat"], torch.zeros((1, 2), dtype=torch.float32))

    enc = CompactHAE(d_h=128, n_heads=8, d_ff=256, n_layers=3)
    torch.nn.init.zeros_(enc.proj_tou.bias)

    # 1. Pure tau=0 step: LeakyReLU keeps bias gradient alive on proj_tou (ReLU would yield 0.0)
    h_nodes0, h_vans0, h_tou0 = enc(
        t0["x_ccs"], t0["x_bss"], t0["van_state"], t0["tou_feat"], t0["knn_mask"]
    )
    loss0 = h_nodes0.pow(2).mean() + h_vans0.pow(2).mean() + h_tou0.sum()
    loss0.backward()
    assert enc.proj_tou.bias.grad is not None
    assert float(enc.proj_tou.bias.grad.abs().max()) > 0.0
    enc.zero_grad()

    # 2. Realistic rollout batch mixing tau=0 and tau>=1: 100% of encoder params get nonzero finite grads
    valid_ccs = int(torch.where(t0["valid_mask"][0])[0][0].item())
    obs1, _, _, _ = env.step(valid_ccs)
    env.state["macro_step"] = 10
    obs2 = env._build_obs()
    t2 = extract_obs_tensors(obs2, env.inst, cfg, torch.device("cpu"))
    assert obs1 is not None and float(t2["tou_feat"].abs().max()) > 0.0

    batch = {k: torch.cat([t0[k], t2[k]], dim=0) for k in t0}
    h_nodes, h_vans, h_tou = enc(
        batch["x_ccs"], batch["x_bss"], batch["van_state"], batch["tou_feat"], batch["knn_mask"]
    )
    loss = h_nodes.pow(2).mean() + h_vans.pow(2).mean() + h_tou.pow(2).mean()
    loss.backward()

    for name, param in enc.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert float(param.grad.abs().max()) > 0.0, f"Zero gradient on {name}"


def test_layers_1_to_3_remain_torch_free() -> None:
    """Adding Layer 4 graph_encoder.py must not leak torch imports into Layers 1-3."""
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, src.mdp_env; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected torch import in Layer 1-3: {proc.stderr}"
