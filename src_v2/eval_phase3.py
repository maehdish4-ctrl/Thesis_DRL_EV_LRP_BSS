"""Phase 3 Zero-Leakage Evaluation, OOD Shift & Statistical Audit CLI (`src_v2/eval_phase3.py`).

Evaluates saved Phase 3 checkpoints (`Cand B +BC`, `Cand B Scratch`, `Cand C +BC`,
`Cand C Scratch` across seeds `{42, 100, 2026}`) alongside `decoupled`, `greedy`,
`SharpUrgencyPolicy`, and locked `v1` (`MaskablePPOAgent`) on `N_test = 30` unseen
seeds (`1000..1029`) under two regimes:
  1. `in_dist`: nominal `scale` preset with `use_worst_case_gamma=True`
  2. `ood_shift`: locked `src/` OOD regime (`gamma_stress`, `medium_transfer`, or `det_vs_ugamma`)

Exports:
  - `eval_raw_30seeds.csv`
  - `stats_summary.json` (paired Wilcoxon signed-rank & overall Friedman test, alpha=0.01)
  - `results_table.md` and `results_table.tex`
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

from src.baselines import (
    DecoupledSitingRoutingPolicy,
    GreedyNearestNeighborPolicy,
    evaluate_episode,
)
from src.config import ThesisConfig, get_config
from src.mdp_env import EVBatterySwapSMDPEnv
from src.ppo_agent import MaskablePPOAgent
from src_v2.cand_b_crn_gt import CRNReinforceAgent
from src_v2.cand_c_dsac_gat import DualTimescaleDSACAgent
from src_v2.toy_oracle import SharpUrgencyPolicy

__all__ = [
    "ALPHA_SIG",
    "compute_paired_wilcoxon",
    "discover_checkpoints",
    "run_phase3_evaluation",
]

ALPHA_SIG: float = 0.01


def _build_regime_env(
    scale: str,
    regime: str,
    ood_mode: str,
    seed: int,
) -> tuple[ThesisConfig, EVBatterySwapSMDPEnv]:
    """Construct locked `EVBatterySwapSMDPEnv` for `in_dist` or `ood_shift` (zero `src/` edits)."""
    if regime == "in_dist":
        cfg = get_config(scale, seed=seed)
        return cfg, EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)

    if ood_mode == "gamma_stress":
        cfg = get_config(scale, seed=seed)
        cfg.uncertainty = replace(
            cfg.uncertainty,
            gamma_budget_demand=4.5,
            gamma_budget_travel=3.75,
        )
        return cfg, EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)

    if ood_mode == "medium_transfer":
        target_scale = "medium" if scale in ("toy", "small") else "large"
        cfg = get_config(target_scale, seed=seed)
        return cfg, EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=True)

    if ood_mode == "det_vs_ugamma":
        cfg = get_config(scale, seed=seed)
        return cfg, EVBatterySwapSMDPEnv(cfg, use_worst_case_gamma=False, deterministic_demand=True)

    raise ValueError(f"Unknown ood_mode={ood_mode!r}.")


def compute_paired_wilcoxon(
    costs_a: list[float] | np.ndarray,
    costs_b: list[float] | np.ndarray,
    alpha_sig: float = ALPHA_SIG,
) -> dict[str, Any]:
    """Run two-sided paired Wilcoxon signed-rank test, safely handling identical arrays."""
    arr_a = np.asarray(costs_a, dtype=np.float64)
    arr_b = np.asarray(costs_b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Paired length mismatch: {arr_a.shape} vs {arr_b.shape}.")
    rel_red_pct = float(100.0 * (arr_b.mean() - arr_a.mean()) / max(float(arr_b.mean()), 1e-9))

    if arr_a.size < 2 or np.allclose(arr_a, arr_b, rtol=1e-12, atol=1e-12):
        stat_val, p_val = 0.0, 1.0
    else:
        res = stats.wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative="two-sided")
        stat_val = float(res.statistic)
        p_val = float(res.pvalue)
        if not (math.isfinite(stat_val) and math.isfinite(p_val)):
            stat_val, p_val = 0.0, 1.0

    return {
        "statistic": stat_val,
        "p_value": p_val,
        "significant_001": bool(p_val < alpha_sig),
        "rel_reduction_pct": round(rel_red_pct, 3),
    }


def compute_friedman_test(
    method_cost_vectors: dict[str, np.ndarray],
    alpha_sig: float = ALPHA_SIG,
) -> dict[str, Any]:
    """Run overall Friedman multi-model test across >= 3 paired method cost vectors."""
    if len(method_cost_vectors) < 3:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "significant_001": False,
            "n_methods": len(method_cost_vectors),
        }
    arrays = [np.asarray(v, dtype=np.float64) for v in method_cost_vectors.values()]
    stacked = np.column_stack(arrays)
    if stacked.shape[0] < 2 or np.allclose(stacked, stacked[:, :1], rtol=1e-12, atol=1e-12):
        stat_val, p_val = 0.0, 1.0
    else:
        res = stats.friedmanchisquare(*arrays)
        stat_val = float(res.statistic)
        p_val = float(res.pvalue)
        if not (math.isfinite(stat_val) and math.isfinite(p_val)):
            stat_val, p_val = 0.0, 1.0
    return {
        "statistic": stat_val,
        "p_value": p_val,
        "significant_001": bool(p_val < alpha_sig),
        "n_methods": len(method_cost_vectors),
    }


def discover_checkpoints(
    ckpt_root: str | Path | None = None,
    explicit_checkpoints: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Discover saved `best.pt` (or `latest.pt`) checkpoints grouped by `(method_key, train_seed)`."""
    found: list[dict[str, Any]] = []

    if ckpt_root is not None:
        root = Path(ckpt_root)
        if root.exists():
            for sub in sorted(root.iterdir()):
                if not sub.is_dir():
                    continue
                ckpt_file = sub / "best.pt"
                if not ckpt_file.exists():
                    ckpt_file = sub / "latest.pt"
                if not ckpt_file.exists():
                    continue
                payload = torch.load(ckpt_file, map_location="cpu", weights_only=True)
                meta = payload.get("meta", {})
                cand = str(meta.get("candidate", ""))
                mode = str(meta.get("mode", ""))
                seed = int(meta.get("seed", 42))
                if cand in ("cand_b", "cand_c") and mode in ("bc", "scratch"):
                    found.append(
                        {
                            "method": f"{cand}_{mode}",
                            "candidate": cand,
                            "mode": mode,
                            "train_seed": seed,
                            "path": str(ckpt_file),
                        }
                    )

    for spec in explicit_checkpoints or []:
        if "=" not in spec:
            raise ValueError(f"Expected --checkpoint in 'method=path' format, got {spec!r}.")
        label, path_str = spec.split("=", 1)
        ckpt_file = Path(path_str)
        payload = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        meta = payload.get("meta", {})
        cand = str(meta.get("candidate", "cand_b" if "cand_b" in label else "cand_c"))
        mode = str(meta.get("mode", "bc" if "bc" in label else "scratch"))
        seed = int(meta.get("seed", 42))
        found.append(
            {
                "method": label,
                "candidate": cand,
                "mode": mode,
                "train_seed": seed,
                "path": str(ckpt_file),
            }
        )

    return found


def _load_v2_policy(
    entry: dict[str, Any],
    cfg: ThesisConfig,
    device: str,
) -> Any:
    """Instantiate Candidate B or Candidate C policy and load checkpoint weights safely."""
    ckpt = torch.load(entry["path"], map_location=device, weights_only=True)
    if entry["candidate"] == "cand_b":
        agent = CRNReinforceAgent(cfg, device=device, eval_on_cpu_numpy=True)
        agent.policy.load_state_dict(ckpt["policy_state_dict"])
        agent.policy.clear_static_cache()
        agent.reset_eval_state()
        return agent
    agent_c = DualTimescaleDSACAgent(cfg, device=device, eval_on_cpu=True)
    agent_c.load_state_dict(ckpt["agent_state_dict"])
    return agent_c


def _load_v1_policy(
    cfg: ThesisConfig,
    device: str,
    v1_ckpt: str | Path | None,
) -> MaskablePPOAgent:
    agent = MaskablePPOAgent(cfg, device=device)
    if v1_ckpt is not None:
        p = Path(v1_ckpt)
        if p.exists():
            payload = torch.load(p, map_location=device, weights_only=True)
            agent.policy.load_state_dict(payload["policy_state_dict"])
    return agent


def _render_tables(
    stats_payload: dict[str, Any],
) -> tuple[str, str]:
    """Render thesis-ready Markdown and LaTeX tables from `stats_summary.json`."""
    md_lines: list[str] = ["# Phase 3 Multi-Instance Evaluation Summary", ""]
    tex_lines: list[str] = [
        "% Auto-generated by src_v2/eval_phase3.py",
        "\\begin{table}[htbp]",
        "\\centering",
        (
            "\\caption{Phase 3 Multi-Instance Out-of-Sample Evaluation ($N_{\\text{test}} = "
            + str(stats_payload["n_test"])
            + "$, $\\alpha = "
            + str(ALPHA_SIG)
            + "$).}"
        ),
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Method & Cost (\\$) & vs Dec (\\%) & Stockouts & Dist (km) & $\\sigma_{\\max}$ & Viol & Lat (s) & $p$ (vs Dec) \\\\",
        "\\midrule",
    ]

    for regime_name, rdata in stats_payload["regimes"].items():
        fried = rdata["friedman"]
        md_lines.append(
            f"## Regime: `{regime_name}` (Friedman $\\chi^2 = {fried['statistic']:.3f}$, "
            f"$p = {fried['p_value']:.4g}$, sig@0.01=`{fried['significant_001']}`)"
        )
        md_lines.append("")
        md_lines.append(
            "| Method | Mean ± Std Cost ($) | vs Dec (%) | Stockouts | Dist (km) | `max_sigma_t` | Viol | Lat (s) | $p$ vs Dec | $p$ vs Sharp |"
        )
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        if regime_name != "in_dist":
            tex_lines.append("\\midrule")
        tex_lines.append(
            f"\\multicolumn{{9}}{{l}}{{\\textit{{Regime: {regime_name.replace('_', ' ')} "
            f"(Friedman $p = {fried['p_value']:.3g}$)}}}} \\\\"
        )

        wilc_dec = rdata["wilcoxon_vs_decoupled"]
        wilc_shp = rdata["wilcoxon_vs_sharp_urgency"]

        for method, s in rdata["summaries"].items():
            p_dec = wilc_dec[method]["p_value"] if method in wilc_dec else 1.0
            p_shp = wilc_shp[method]["p_value"] if method in wilc_shp else 1.0
            p_dec_s = "—" if method == "decoupled" else f"{p_dec:.4g}"
            p_shp_s = "—" if method == "sharp_urgency" else f"{p_shp:.4g}"
            cost_s = f"${s['mean_cum_cost']:,.1f} ± {s['std_cum_cost']:,.1f}"
            md_lines.append(
                f"| `{method}` | {cost_s} | {s['rel_reduction_vs_decoupled_pct']:+.2f}% | "
                f"{s['mean_stockouts']:.1f} | {s['mean_total_km']:.1f} | "
                f"{s['max_sigma_t']:.4f} | {int(s['total_violations'])} | "
                f"{s['mean_inference_sec']:.3f} | {p_dec_s} | {p_shp_s} |"
            )
            m_tex = method.replace("_", "\\_")
            p_tex = "--" if method == "decoupled" else f"{p_dec:.3g}"
            tex_lines.append(
                f"{m_tex} & {s['mean_cum_cost']:,.1f} $\\pm$ {s['std_cum_cost']:,.1f} & "
                f"{s['rel_reduction_vs_decoupled_pct']:+.2f}\\% & {s['mean_stockouts']:.1f} & "
                f"{s['mean_total_km']:.1f} & {s['max_sigma_t']:.4f} & {int(s['total_violations'])} & "
                f"{s['mean_inference_sec']:.3f} & {p_tex} \\\\"
            )

        if rdata["wilcoxon_cand_b_vs_cand_c"]:
            md_lines.append("")
            md_lines.append("**Head-to-Head Wilcoxon (`Cand B` vs `Cand C`):**")
            for pair_key, pw in rdata["wilcoxon_cand_b_vs_cand_c"].items():
                md_lines.append(
                    f"- `{pair_key}`: delta={pw['rel_reduction_pct']:+.2f}%, "
                    f"$p = {pw['p_value']:.4g}$ (`sig@0.01={pw['significant_001']}`)"
                )
        md_lines.append("")

    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(md_lines), "\n".join(tex_lines)


def run_phase3_evaluation(
    *,
    ckpt_root: str | Path | None = None,
    explicit_checkpoints: list[str] | None = None,
    scale: str = "small",
    n_test: int = 30,
    test_seed_start: int = 1000,
    ood_mode: str = "gamma_stress",
    v1_ckpt: str | Path | None = None,
    device: str | None = None,
    out_dir: str | Path = "outputs/phase3_eval",
) -> dict[str, Any]:
    """Run zero-leakage single-pass evaluation across in-distribution and OOD regimes."""
    dev = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else (device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    )
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    test_seeds = [int(test_seed_start) + i for i in range(int(n_test))]
    ckpt_entries = discover_checkpoints(
        ckpt_root=ckpt_root,
        explicit_checkpoints=explicit_checkpoints,
    )

    raw_rows: list[dict[str, Any]] = []
    regimes_out: dict[str, Any] = {}

    for regime in ("in_dist", "ood_shift"):
        cfg_reg, env_reg = _build_regime_env(scale, regime, ood_mode, seed=test_seed_start)

        # Build list of (method_name, train_seed, policy_obj)
        eval_items: list[tuple[str, int, Any]] = [
            ("decoupled", 0, DecoupledSitingRoutingPolicy(cfg_reg)),
            ("greedy", 0, GreedyNearestNeighborPolicy(cfg_reg)),
            ("sharp_urgency", 0, SharpUrgencyPolicy(cfg_reg)),
            ("v1_baseline", 0, _load_v1_policy(cfg_reg, dev, v1_ckpt)),
        ]
        for entry in ckpt_entries:
            eval_items.append((entry["method"], int(entry["train_seed"]), _load_v2_policy(entry, cfg_reg, dev)))

        # Group per-test-seed costs across training seeds for paired statistical tests
        per_method_seed_costs: dict[str, dict[int, list[float]]] = {}
        per_method_records: dict[str, list[dict[str, float]]] = {}

        for method_name, tr_seed, policy in eval_items:
            per_method_seed_costs.setdefault(method_name, {s: [] for s in test_seeds})
            per_method_records.setdefault(method_name, [])

            for ts in test_seeds:
                kpi = evaluate_episode(env_reg, policy, seed=ts, deterministic=True)
                per_method_seed_costs[method_name][ts].append(float(kpi["cum_cost"]))
                per_method_records[method_name].append(kpi)
                raw_rows.append(
                    {
                        "regime": regime,
                        "ood_mode": ood_mode if regime == "ood_shift" else "nominal",
                        "scale": cfg_reg.scale.preset_name,
                        "method": method_name,
                        "train_seed": tr_seed,
                        "test_seed": ts,
                        "cum_cost": round(float(kpi["cum_cost"]), 4),
                        "stockouts": float(kpi["stockouts"]),
                        "total_km": round(float(kpi["total_km"]), 4),
                        "max_sigma_t": round(float(kpi["max_sigma_t"]), 6),
                        "soc_violations": float(kpi["soc_violations"]),
                        "constraint_violations": float(kpi["constraint_violations"]),
                        "policy_inference_sec": round(float(kpi["policy_inference_sec"]), 6),
                        "completed": float(kpi["completed"]),
                        "steps": float(kpi["steps"]),
                    }
                )

        # Build paired N_test cost vectors (averaging across training seeds per test instance)
        paired_vectors: dict[str, np.ndarray] = {
            m: np.array([float(np.mean(seed_map[ts])) for ts in test_seeds], dtype=np.float64)
            for m, seed_map in per_method_seed_costs.items()
        }
        dec_vec = paired_vectors["decoupled"]
        shp_vec = paired_vectors["sharp_urgency"]
        dec_mean = float(dec_vec.mean())

        summaries: dict[str, dict[str, Any]] = {}
        wilc_vs_dec: dict[str, dict[str, Any]] = {}
        wilc_vs_shp: dict[str, dict[str, Any]] = {}

        for method_name, recs in per_method_records.items():
            pvec = paired_vectors[method_name]
            summaries[method_name] = {
                "n_train_seeds": len(per_method_seed_costs[method_name][test_seeds[0]]),
                "mean_cum_cost": float(pvec.mean()),
                "std_cum_cost": float(pvec.std()),
                "rel_reduction_vs_decoupled_pct": round(
                    float(100.0 * (dec_mean - pvec.mean()) / max(dec_mean, 1e-9)), 3
                ),
                "mean_stockouts": float(np.mean([r["stockouts"] for r in recs])),
                "mean_total_km": float(np.mean([r["total_km"] for r in recs])),
                "max_sigma_t": float(np.max([r["max_sigma_t"] for r in recs])),
                "total_violations": float(
                    np.sum([r["soc_violations"] + r["constraint_violations"] for r in recs])
                ),
                "mean_inference_sec": float(np.mean([r["policy_inference_sec"] for r in recs])),
                "completion_rate": float(np.mean([r["completed"] for r in recs])),
            }
            if method_name != "decoupled":
                wilc_vs_dec[method_name] = compute_paired_wilcoxon(pvec, dec_vec)
            if method_name != "sharp_urgency":
                wilc_vs_shp[method_name] = compute_paired_wilcoxon(pvec, shp_vec)

        wilc_b_vs_c: dict[str, dict[str, Any]] = {}
        for suffix in ("bc", "scratch"):
            mb = f"cand_b_{suffix}"
            mc = f"cand_c_{suffix}"
            if mb in paired_vectors and mc in paired_vectors:
                wilc_b_vs_c[f"{mb}_vs_{mc}"] = compute_paired_wilcoxon(
                    paired_vectors[mb], paired_vectors[mc]
                )

        regimes_out[regime] = {
            "scale": cfg_reg.scale.preset_name,
            "summaries": summaries,
            "wilcoxon_vs_decoupled": wilc_vs_dec,
            "wilcoxon_vs_sharp_urgency": wilc_vs_shp,
            "wilcoxon_cand_b_vs_cand_c": wilc_b_vs_c,
            "friedman": compute_friedman_test(paired_vectors),
        }

    stats_payload: dict[str, Any] = {
        "scale": scale,
        "ood_mode": ood_mode,
        "n_test": int(n_test),
        "test_seed_start": int(test_seed_start),
        "alpha_sig": ALPHA_SIG,
        "checkpoints_loaded": ckpt_entries,
        "regimes": regimes_out,
    }

    csv_path = out_path / "eval_raw_30seeds.csv"
    if raw_rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(raw_rows)

    json_path = out_path / "stats_summary.json"
    json_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    md_text, tex_text = _render_tables(stats_payload)
    md_path = out_path / "results_table.md"
    tex_path = out_path / "results_table.tex"
    md_path.write_text(md_text, encoding="utf-8")
    tex_path.write_text(tex_text, encoding="utf-8")

    return {
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "md_path": str(md_path),
        "tex_path": str(tex_path),
        "stats": stats_payload,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3 Zero-Leakage 30-Seed + OOD + Wilcoxon/Friedman Evaluator CLI."
    )
    parser.add_argument("--ckpt-root", type=str, default=None)
    parser.add_argument("--checkpoint", action="append", default=[])
    parser.add_argument("--scale", type=str, default="small", choices=["toy", "small", "medium"])
    parser.add_argument("--n-test", type=int, default=30)
    parser.add_argument("--test-seed-start", type=int, default=1000)
    parser.add_argument(
        "--ood-mode",
        type=str,
        default="gamma_stress",
        choices=["gamma_stress", "medium_transfer", "det_vs_ugamma"],
    )
    parser.add_argument("--v1-ckpt", type=str, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"])
    parser.add_argument("--out-dir", type=str, default="outputs/phase3_eval")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    res = run_phase3_evaluation(
        ckpt_root=args.ckpt_root,
        explicit_checkpoints=args.checkpoint,
        scale=args.scale,
        n_test=args.n_test,
        test_seed_start=args.test_seed_start,
        ood_mode=args.ood_mode,
        v1_ckpt=args.v1_ckpt,
        device=args.device,
        out_dir=args.out_dir,
    )
    print(Path(res["md_path"]).read_text(encoding="utf-8"))
    print(f"\nSaved artifacts: {res['csv_path']}, {res['json_path']}, {res['tex_path']}")


if __name__ == "__main__":
    main()
