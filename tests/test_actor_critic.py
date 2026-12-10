"""Unit tests for MADHQDecoder and EVBSSActorCritic (Task T08 / Test 4)."""

import torch
import torch.nn.functional as F
from torch import nn

from src.config import get_config
from src.graph_encoder import EVBSSActorCritic, extract_obs_tensors
from src.mdp_env import EVBatterySwapSMDPEnv


def _count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def test_4_exact_parameter_budget_524161_and_orthogonal_init() -> None:
    """Test 4 (Notebook) / Test 5a (Spec): Exact 524,161 params and orthogonal init (gain=sqrt(2))."""
    torch.manual_seed(42)
    model = EVBSSActorCritic(d_h=128, n_heads=8, d_ff=256, n_layers=3)

    enc = model.encoder
    dec = model.decoder

    l1_params = (
        _count_params(enc.proj_ccs)
        + _count_params(enc.proj_bss)
        + _count_params(enc.proj_van)
        + _count_params(enc.proj_tou)
    )
    l2_params = sum(_count_params(layer) for layer in enc.layers)
    l3_params = (
        _count_params(dec.q_loc_proj)
        + _count_params(dec.q_route_proj)
        + _count_params(dec.k_proj)
    )
    l5_params = _count_params(dec.value_head)

    assert l1_params == 3328
    assert l2_params == 397440
    assert l3_params == 98688
    assert l5_params == 24705
    assert model.count_trainable_parameters() == 524161
    assert model.count_trainable_parameters() < 1_000_000

    # Verify orthogonal initialization (gain = sqrt(2)) on square k_proj & zero biases
    w_k = dec.k_proj.weight.detach()
    gram = w_k @ w_k.T
    assert torch.allclose(gram, 2.0 * torch.eye(128), atol=1e-4)

    for m in model.modules():
        if isinstance(m, nn.Linear) and m.bias is not None:
            assert torch.allclose(m.bias.detach(), torch.zeros_like(m.bias))


def test_4_shapes_stage_i_switching_logit_clip_and_full_nonzero_grads() -> None:
    """Test 4 (Notebook): Shapes, stage_I query switching, [-10, 10] clip & 100% nonzero grads."""
    torch.manual_seed(42)
    device = torch.device("cpu")
    cfg_s = get_config("small", seed=42)
    env_s = EVBatterySwapSMDPEnv(cfg_s)

    obs_loc = env_s.reset(seed=42)  # stage_I == 1, tau == 0
    t_loc = extract_obs_tensors(obs_loc, env_s.inst, cfg_s, device)

    # Step into routing phase (stage_I == 0) and advance macro clock so tau >= 1 is also present
    valid_ccs = int(torch.where(t_loc["valid_mask"][0])[0][0].item())
    obs_route, _, _, _ = env_s.step(valid_ccs)
    while obs_route["macro_step"] == 0 and obs_route["stage_I"] == 0:
        valid_bss = int(torch.where(torch.as_tensor(obs_route["valid_mask"]))[0][0].item())
        obs_route, _, _, _ = env_s.step(valid_bss)
        if obs_route["stage_I"] == 1:
            valid_ccs = int(torch.where(torch.as_tensor(obs_route["valid_mask"]))[0][0].item())
            obs_route, _, _, _ = env_s.step(valid_ccs)

    assert obs_route["stage_I"] == 0
    assert obs_route["macro_step"] >= 1
    t_route = extract_obs_tensors(obs_route, env_s.inst, cfg_s, device)

    # Mixed B=4 batch exercising both q_loc_proj (stage_I=1) and q_route_proj (stage_I=0)
    batch = {k: torch.cat([t_loc[k], t_loc[k], t_route[k], t_route[k]], dim=0) for k in t_loc}

    model = EVBSSActorCritic(d_h=128, n_heads=8, d_ff=256, n_layers=3).to(device)
    raw_logits, state_val = model(batch)
    n_total = cfg_s.n_total_nodes
    assert raw_logits.shape == (4, n_total)
    assert state_val.shape == (4, 1)
    assert torch.isfinite(raw_logits).all() and torch.isfinite(state_val).all()
    assert raw_logits.detach().abs().max().item() <= 10.0 + 1e-6

    # Flipping stage_I must produce distinct logits on identical node inputs
    batch_flip = dict(batch)
    batch_flip["stage_I"] = 1.0 - batch["stage_I"]
    raw_logits_flip, _ = model(batch_flip)
    assert not torch.allclose(raw_logits, raw_logits_flip, atol=1e-4)

    # Verify full finite nonzero gradient flow across 100% of 524,161 parameters
    mask_bool = batch["valid_mask"].bool()
    masked_logits = raw_logits.float().masked_fill(~mask_bool, cfg_s.control.invalid_logit_mask)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = torch.exp(log_probs)
    actions = mask_bool.float().argmax(dim=-1)
    log_p = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    safe_log_p = log_probs.masked_fill(~mask_bool, 0.0)
    ent = -(probs * safe_log_p).sum(dim=-1)

    loss = -log_p.mean() + 0.5 * state_val.pow(2).mean() - 0.01 * ent.mean()
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert float(param.grad.abs().max()) > 0.0, f"Zero gradient on {name}"


def test_actor_critic_large_preset_forward_shapes() -> None:
    """Verify EVBSSActorCritic forward shapes and finiteness on 'large' (N_total=108)."""
    torch.manual_seed(42)
    device = torch.device("cpu")
    cfg_l = get_config("large", seed=42)
    env_l = EVBatterySwapSMDPEnv(cfg_l)
    t_l = extract_obs_tensors(env_l.reset(seed=42), env_l.inst, cfg_l, device)
    batch = {k: torch.cat([v, v], dim=0) for k, v in t_l.items()}

    model = EVBSSActorCritic(d_h=128, n_heads=8, d_ff=256, n_layers=3).to(device)
    logits, val = model(batch)
    assert logits.shape == (2, 108)
    assert val.shape == (2, 1)
    assert torch.isfinite(logits).all() and torch.isfinite(val).all()
    assert logits.detach().abs().max().item() <= 10.0 + 1e-6
