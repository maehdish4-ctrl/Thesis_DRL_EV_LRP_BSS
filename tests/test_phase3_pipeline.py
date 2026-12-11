"""Local `< 60 s` GTX 1650 smoke tests for the Phase 3 multi-instance shootout pipeline.

Covers:
  1. Candidate B 2-iter train -> `latest.pt` -> `--resume` (restores weights, PID, step counter).
  2. Candidate C 2-ep train -> `latest.pt` -> `--resume` + `TelescopingPotentialShaper` `beta -> 0.0`
     linear annealing over the first 70% of training budget.
  3. `eval_phase3.py` 3-seed end-to-end audit (`in_dist` + `ood_shift`) verifying finite
     Wilcoxon/Friedman p-values, CSV/JSON/MD/LaTeX exports, and 0 SoC/mask violations.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from src_v2.eval_phase3 import run_phase3_evaluation
from src_v2.train_phase3 import compute_shaper_beta, run_phase3_training


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def test_cand_b_train_and_resume_smoke(tmp_path: Path) -> None:
    run_dir = tmp_path / "cand_b_bc_s42"
    dev = _device()

    res1 = run_phase3_training(
        candidate="cand_b",
        mode="bc",
        scale="toy",
        seed=42,
        max_minutes=2.0,
        max_steps=2,
        out_dir=run_dir,
        resume=False,
        device=dev,
        save_every_minutes=60.0,
        save_every_steps=1,
        val_every_steps=2,
        n_val=1,
        bc_steps=6,
        bc_episodes=1,
        num_trajectories=4,
    )
    assert res1["step_idx"] == 2
    assert (run_dir / "latest.pt").exists()
    assert (run_dir / "best.pt").exists()
    assert (run_dir / "train_log.jsonl").exists()

    ckpt1 = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=True)
    assert ckpt1["step_idx"] == 2
    assert ckpt1["bc_done"] is True
    assert "pid_state" in ckpt1 and "policy_state_dict" in ckpt1

    res2 = run_phase3_training(
        candidate="cand_b",
        mode="bc",
        scale="toy",
        seed=42,
        max_minutes=2.0,
        max_steps=4,
        out_dir=run_dir,
        resume=True,
        device=dev,
        save_every_minutes=60.0,
        save_every_steps=1,
        val_every_steps=2,
        n_val=1,
        bc_steps=6,
        bc_episodes=1,
        num_trajectories=4,
    )
    assert res2["step_idx"] == 4
    assert res2["steps_this_session"] == 2


def test_cand_c_train_resume_and_shaper_anneal(tmp_path: Path) -> None:
    assert compute_shaper_beta(0.0, anneal_end=0.70) == pytest.approx(1.0)
    assert compute_shaper_beta(0.35, anneal_end=0.70) == pytest.approx(0.5)
    assert compute_shaper_beta(0.70, anneal_end=0.70) == pytest.approx(0.0)
    assert compute_shaper_beta(1.0, anneal_end=0.70) == pytest.approx(0.0)

    run_dir = tmp_path / "cand_c_scratch_s42"
    dev = _device()

    res1 = run_phase3_training(
        candidate="cand_c",
        mode="scratch",
        scale="toy",
        seed=42,
        max_minutes=2.0,
        max_steps=2,
        out_dir=run_dir,
        resume=False,
        device=dev,
        save_every_minutes=60.0,
        save_every_steps=1,
        val_every_steps=2,
        n_val=1,
        updates_per_ep=2,
        critic_warmup_steps=0,
    )
    assert res1["step_idx"] == 2
    assert (run_dir / "latest.pt").exists()
    assert (run_dir / "best.pt").exists()

    ckpt1 = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=True)
    assert ckpt1["step_idx"] == 2
    assert "agent_state_dict" in ckpt1 and "pid" in ckpt1["agent_state_dict"]

    res2 = run_phase3_training(
        candidate="cand_c",
        mode="scratch",
        scale="toy",
        seed=42,
        max_minutes=2.0,
        max_steps=4,
        out_dir=run_dir,
        resume=True,
        device=dev,
        save_every_minutes=60.0,
        save_every_steps=1,
        val_every_steps=2,
        n_val=1,
        updates_per_ep=2,
        critic_warmup_steps=0,
    )
    assert res2["step_idx"] == 4
    assert res2["steps_this_session"] == 2
    assert res2["shaper_beta_final"] == pytest.approx(0.0, abs=1e-6)


def test_eval_phase3_end_to_end_3seeds(tmp_path: Path) -> None:
    ckpt_root = tmp_path / "ckpts"
    dev = _device()

    # Produce minimal Cand B and Cand C best.pt checkpoints
    run_phase3_training(
        candidate="cand_b",
        mode="bc",
        scale="toy",
        seed=42,
        max_minutes=2.0,
        max_steps=1,
        out_dir=ckpt_root / "cand_b_bc_s42",
        resume=False,
        device=dev,
        save_every_minutes=60.0,
        save_every_steps=1,
        val_every_steps=1,
        n_val=1,
        bc_steps=4,
        bc_episodes=1,
        num_trajectories=2,
    )
    run_phase3_training(
        candidate="cand_c",
        mode="bc",
        scale="toy",
        seed=42,
        max_minutes=2.0,
        max_steps=1,
        out_dir=ckpt_root / "cand_c_bc_s42",
        resume=False,
        device=dev,
        save_every_minutes=60.0,
        save_every_steps=1,
        val_every_steps=1,
        n_val=1,
        bc_steps=4,
        bc_episodes=1,
        updates_per_ep=2,
        critic_warmup_steps=2,
    )

    eval_out = tmp_path / "eval_out"
    res = run_phase3_evaluation(
        ckpt_root=ckpt_root,
        scale="toy",
        n_test=3,
        test_seed_start=1000,
        ood_mode="gamma_stress",
        device=dev,
        out_dir=eval_out,
    )

    assert Path(res["csv_path"]).exists()
    assert Path(res["json_path"]).exists()
    assert Path(res["md_path"]).exists()
    assert Path(res["tex_path"]).exists()

    summary = json.loads(Path(res["json_path"]).read_text(encoding="utf-8"))
    for regime in ("in_dist", "ood_shift"):
        rdata = summary["regimes"][regime]
        summaries = rdata["summaries"]
        assert "cand_b_bc" in summaries
        assert "cand_c_bc" in summaries
        assert "decoupled" in summaries
        assert "sharp_urgency" in summaries

        # Zero SoC / feasibility mask violations across all methods
        for mname, mstats in summaries.items():
            assert mstats["total_violations"] == 0.0, f"{regime}:{mname} had violations"

        # Finite Friedman and paired Wilcoxon p-values
        fr = rdata["friedman"]
        assert math.isfinite(fr["statistic"])
        assert math.isfinite(fr["p_value"]) and 0.0 <= fr["p_value"] <= 1.0

        w_dec = rdata["wilcoxon_vs_decoupled"]
        w_shp = rdata["wilcoxon_vs_sharp_urgency"]
        w_bc = rdata["wilcoxon_cand_b_vs_cand_c"]
        assert "cand_b_bc" in w_dec and "cand_c_bc" in w_dec
        assert "cand_b_bc" in w_shp and "cand_c_bc" in w_shp
        assert "cand_b_bc_vs_cand_c_bc" in w_bc
        for group in (w_dec, w_shp, w_bc):
            for wkey, wres in group.items():
                assert math.isfinite(wres["p_value"]), f"Non-finite p-value for {wkey}"
                assert 0.0 <= wres["p_value"] <= 1.0
