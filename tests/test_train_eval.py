"""Deterministic CPU dry-run tests for Chapter 4 training & evaluation runner (T12)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.baselines import build_variant
from src.train_eval import (
    DEFAULT_ALPHA_SIG,
    DEFAULT_N_TEST,
    DEFAULT_TEST_SEED_START,
    SENSITIVITY_GRID,
    TRAINING_SEEDS,
    compute_relative_cost_reduction,
    evaluate_policy,
    main,
    run_sensitivity_sweep,
    run_statistical_tests,
    run_training,
    save_artifacts,
)

REQUIRED_STAT_KEYS = (
    "wilcoxon_stat",
    "p_value",
    "significant_001",
    "friedman_stat",
    "friedman_p_value",
    "friedman_significant_001",
    "relative_cost_reduction_pct",
)


def test_constants_and_relative_cost_reduction_math() -> None:
    """Verify locked constants and Sec. 3-5-2 Relative Cost Reduction (%) formula."""
    assert TRAINING_SEEDS == (42, 100, 2026)
    assert DEFAULT_N_TEST == 30
    assert DEFAULT_TEST_SEED_START == 1000
    assert DEFAULT_ALPHA_SIG == pytest.approx(0.01)
    assert SENSITIVITY_GRID["alpha"] == (1.0, 1.1, 1.2, 1.3)
    assert SENSITIVITY_GRID["epsilon"] == (0.01, 0.03, 0.05)

    assert compute_relative_cost_reduction(1000.0, 850.0) == pytest.approx(15.0)
    assert compute_relative_cost_reduction(500.0, 500.0) == pytest.approx(0.0)

    with pytest.raises(ValueError, match="strictly positive"):
        compute_relative_cost_reduction(0.0, 100.0)
    with pytest.raises(ValueError, match="finite"):
        compute_relative_cost_reduction(float("nan"), 100.0)


def test_statistical_tests_wilcoxon_and_friedman_alpha_001() -> None:
    """Verify Wilcoxon and Friedman significance tests at alpha_sig=0.01 and tie guard."""
    rng = np.random.default_rng(42)
    base_greedy = 1200.0 + rng.normal(0.0, 15.0, size=30)
    base_decoupled = 1100.0 + rng.normal(0.0, 15.0, size=30)
    proposed = 900.0 + rng.normal(0.0, 15.0, size=30)

    res = run_statistical_tests(
        proposed_costs=proposed,
        baseline_costs=base_greedy,
        all_model_costs={
            "proposed": proposed,
            "decoupled": base_decoupled,
            "greedy": base_greedy,
        },
        alpha_sig=DEFAULT_ALPHA_SIG,
    )
    for key in REQUIRED_STAT_KEYS:
        assert key in res
        if not isinstance(res[key], bool):
            assert math.isfinite(float(res[key]))

    assert res["significant_001"] is True
    assert res["p_value"] < 0.01
    assert res["friedman_significant_001"] is True
    assert res["friedman_p_value"] < 0.01
    assert res["relative_cost_reduction_pct"] > 20.0

    identical = np.full(10, 1000.0)
    tie_res = run_statistical_tests(
        proposed_costs=identical,
        baseline_costs=identical,
        all_model_costs={"a": identical, "b": identical, "c": identical},
    )
    assert tie_res["wilcoxon_stat"] == 0.0
    assert tie_res["p_value"] == 1.0
    assert tie_res["significant_001"] is False
    assert tie_res["friedman_stat"] == 0.0
    assert tie_res["friedman_p_value"] == 1.0


def test_cpu_dry_run_training_ood_eval_artifacts_and_stats(tmp_path: Path) -> None:
    """Run 2-epoch training + N_test=3 worst-case OOD eval + JSON/CSV serialization on CPU."""
    ckpt_dir = tmp_path / "ckpts"
    prop_policy, history = run_training(
        variant="proposed",
        preset="toy",
        seed=42,
        n_iterations=2,
        episodes_per_iter=1,
        ppo_epochs=2,
        mini_batch_size=16,
        device="cpu",
        checkpoint_dir=str(ckpt_dir),
    )
    assert len(history) == 2
    for row in history:
        for val in row.values():
            assert math.isfinite(float(val))
    assert (ckpt_dir / "proposed_toy_seed42.pt").is_file()

    _, greedy_policy, _ = build_variant("greedy", preset="toy", seed=42, device="cpu")
    _, decoupled_policy, _ = build_variant("decoupled", preset="toy", seed=42, device="cpu")

    eval_prop_a = evaluate_policy(
        prop_policy,
        variant="proposed",
        preset="toy",
        n_test=3,
        seed_start=1000,
        use_worst_case_gamma=True,
        device="cpu",
    )
    eval_prop_b = evaluate_policy(
        prop_policy,
        variant="proposed",
        preset="toy",
        n_test=3,
        seed_start=1000,
        use_worst_case_gamma=True,
        device="cpu",
    )
    eval_greedy = evaluate_policy(
        greedy_policy,
        variant="greedy",
        preset="toy",
        n_test=3,
        seed_start=1000,
        use_worst_case_gamma=True,
        device="cpu",
    )
    eval_decoupled = evaluate_policy(
        decoupled_policy,
        variant="decoupled",
        preset="toy",
        n_test=3,
        seed_start=1000,
        use_worst_case_gamma=True,
        device="cpu",
    )

    assert len(eval_prop_a["episodes"]) == 3
    for ep_a, ep_b in zip(eval_prop_a["episodes"], eval_prop_b["episodes"], strict=True):
        assert ep_a["cum_cost"] == pytest.approx(ep_b["cum_cost"], rel=1e-6, abs=1e-6)
        assert ep_a["inference_sec"] >= 0.0
        assert ep_a["gpu_mem_mb"] == 0.0

    summary = eval_prop_a["summary"]
    assert summary["inference_sec"] >= 0.0
    assert summary["episode_wall_sec"] >= summary["inference_sec"]
    assert summary["completion_rate"] == pytest.approx(1.0)
    assert summary["gpu_mem_mb"] == 0.0
    assert math.isfinite(summary["mean_cum_cost"])

    with pytest.raises(ValueError, match="overlap training seeds"):
        evaluate_policy(
            prop_policy,
            variant="proposed",
            preset="toy",
            n_test=2,
            seed_start=42,
            disallowed_seeds={42, 43},
            device="cpu",
        )

    stats_out = run_statistical_tests(
        proposed_costs=[float(ep["cum_cost"]) for ep in eval_prop_a["episodes"]],
        baseline_costs=[float(ep["cum_cost"]) for ep in eval_greedy["episodes"]],
        all_model_costs={
            "proposed": [float(ep["cum_cost"]) for ep in eval_prop_a["episodes"]],
            "greedy": [float(ep["cum_cost"]) for ep in eval_greedy["episodes"]],
            "decoupled": [float(ep["cum_cost"]) for ep in eval_decoupled["episodes"]],
        },
    )
    for key in REQUIRED_STAT_KEYS:
        assert key in stats_out
        if not isinstance(stats_out[key], bool):
            assert math.isfinite(float(stats_out[key]))

    combined_rows = (
        eval_prop_a["episodes"] + eval_greedy["episodes"] + eval_decoupled["episodes"]
    )
    json_path, csv_path = save_artifacts(
        tmp_path / "artifacts",
        {"proposed": summary, "statistics": stats_out},
        combined_rows,
        prefix="dry_run",
    )
    assert json_path.is_file()
    assert csv_path.is_file()

    loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded_json["statistics"]["relative_cost_reduction_pct"] == pytest.approx(
        stats_out["relative_cost_reduction_pct"]
    )
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 9


def test_sensitivity_sweep_and_cli_dry_run(tmp_path: Path) -> None:
    """Verify parameter sensitivity sweep and non-blocking CLI dry-run execution."""
    _, policy, _ = build_variant("greedy", preset="toy", seed=42, device="cpu")
    sweep_rows = run_sensitivity_sweep(
        policy=policy,
        variant="greedy",
        preset="toy",
        n_test=2,
        seed_start=1000,
        alphas=(1.0, 1.2),
        epsilons=(0.01, 0.03),
        gamma_demands=(0.0, 3.0),
        use_worst_case_gamma=True,
        device="cpu",
    )
    assert len(sweep_rows) == 6
    for row in sweep_rows:
        assert math.isfinite(float(row["mean_cum_cost"]))
        assert row["inference_sec"] >= 0.0

    out_dir = tmp_path / "cli_out"
    payload = main(
        [
            "--preset",
            "toy",
            "--variants",
            "proposed",
            "greedy",
            "decoupled",
            "--seed",
            "42",
            "--n-iterations",
            "1",
            "--episodes-per-iter",
            "1",
            "--ppo-epochs",
            "2",
            "--mini-batch-size",
            "16",
            "--n-test",
            "2",
            "--seed-start",
            "1000",
            "--worst-case-gamma",
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
        ]
    )
    assert Path(payload["json_path"]).is_file()
    assert Path(payload["csv_path"]).is_file()
    assert "proposed_vs_greedy" in payload["statistics"]
    assert "proposed_vs_decoupled" in payload["statistics"]
