# Phase 3 Multi-Instance Shootout & Colab T4 Runbook

**Branch:** `feat/drl-v2-architecture-redesign`  
**Locked Physics:** `src/` is 100% untouched (`git status --porcelain src` empty). All validation and test evaluation calls unmodified `src/baselines.py:evaluate_episode(..., deterministic=True)` (single-pass online masked decoding, zero CRN at test time, `PID-Lagrangian` intact).

---

## 1. Phase 3 Pipeline Deliverables

| File | Role |
| :--- | :--- |
| `src_v2/train_phase3.py` | Resumable multi-instance trainer CLI for `cand_b` and `cand_c` (`--mode {bc,scratch}`, `--scale {toy,small,medium}`, `--seed {42,100,2026}`, `--max-minutes 30`, `--out-dir`, `--resume`). |
| `src_v2/eval_phase3.py` | Zero-leakage evaluator across `N_test = 30` unseen seeds (`1000..1029`) under `in_dist` and `ood_shift` (`gamma_stress`, `medium_transfer`, or `det_vs_ugamma`) with paired Wilcoxon signed-rank and Friedman tests ($\alpha = 0.01$). Exports `eval_raw_30seeds.csv`, `stats_summary.json`, `results_table.md`, and `results_table.tex`. |
| `notebooks/phase3_colab_t4_shootout.ipynb` | Turnkey 6-cell Colab T4 notebook mounting Google Drive, verifying GPU + locked `src/`, running Priority-1 (`+BC`) and Priority-2 (`Scratch`) 3-seed sweeps with `--resume`, and displaying the final thesis tables and p-values. |
| `tests/test_phase3_pipeline.py` | Local `< 60 s` GTX 1650 smoke suite verifying `cand_b` & `cand_c` checkpoint/resume, `cand_c` telescoping shaper `beta -> 0.0` annealing, and 3-seed end-to-end `eval_phase3.py` statistical audit with 0 violations. |

---

## 2. Key Engineering Contracts

1. **Strict Seed Disjointness (Zero Leakage):**
   - **Test Seeds (Reserved):** `1000..1029` (`RESERVED_TEST_SEEDS`). Asserted excluded from every training and validation step.
   - **Validation Seeds (Fixed):** `(900, 901, 902, 903, 904)` (`VAL_SEEDS`) used exclusively for `best.pt` selection.
   - **Training Seeds:** Disjoint stream starting at `10000 + seed * 1000 + step_idx` (and BC warm-start seeds at `50000 + seed * 1000`).
2. **Candidate C Telescoping Shaper Annealing:**
   - `compute_shaper_beta(progress, anneal_end=0.70)` linearly anneals `TelescopingPotentialShaper.beta` from `1.0` to `0.0` over the first 70% of the training budget (`progress >= 0.70 -> beta = 0.0`), ensuring final convergence optimizes pure unshaped cost plus dynamic `PID-Lagrangian`.
3. **Colab-Safe Atomic Checkpointing (`--resume`):**
   - `latest.pt` and `best.pt` are written atomically (`tmp -> os.replace`) in pure `weights_only=True`-compatible format (tensors + Python primitives only).
   - `latest.pt` persists model weights, optimizer state, `RunningPIDLagrangian` state, RNG states (`torch`, `cuda`, `numpy`), `step_idx`, `elapsed_sec`, `best_val_cost`, and `bc_done` so interrupted Colab sessions resume seamlessly without redoing BC warm-start.
   - `train_log.jsonl` appends per-checkpoint training/validation telemetry.
4. **OOD Shift Regimes (Zero `src/` Edits):**
   - `gamma_stress` (default): `dataclasses.replace(cfg.uncertainty, gamma_budget_demand=4.5, gamma_budget_travel=3.75)` under `use_worst_case_gamma=True`.
   - `medium_transfer`: zero-shot transfer evaluation on `get_config("medium", seed=s)`.
   - `det_vs_ugamma`: deterministic nominal demand (`use_worst_case_gamma=False, deterministic_demand=True`).

---

## 3. Exact Colab T4 Launch Steps

1. Push branch `feat/drl-v2-architecture-redesign` to GitHub:
   ```bash
   git push origin feat/drl-v2-architecture-redesign
   ```
2. Open `notebooks/phase3_colab_t4_shootout.ipynb` in Google Colab and set **Runtime -> Change runtime type -> T4 GPU**.
3. Run **Cells 1–2** to mount Google Drive (`/content/drive/MyDrive/Thesis_DRL_EV_LRP_BSS/results/phase3_small`), clone/pull the branch, assert `src/` is clean, and pass `pytest tests/test_phase3_pipeline.py -q`.
4. Run **Cell 3 (Priority 1)** for `cand_c +BC` and `cand_b +BC` across seeds `{42, 100, 2026}` (`--scale small --max-minutes 30 --resume`). If Colab disconnects, simply re-run Cell 3 — completed runs skip immediately and interrupted runs resume from `latest.pt`.
5. Run **Cell 4 (Priority 2)** for `cand_b scratch` and `cand_c scratch` across seeds `{42, 100, 2026}`.
6. Run **Cells 5–6** to execute `src_v2.eval_phase3` on `N_test = 30` unseen seeds (`1000..1029`) and display the final Markdown/LaTeX tables and Wilcoxon/Friedman p-values ($\alpha = 0.01$).

### Equivalent Standalone CLI Commands
```bash
# Priority-1 single run (resumable)
python -m src_v2.train_phase3 \
  --candidate cand_c --mode bc --scale small --seed 42 \
  --max-minutes 30 --out-dir /content/drive/MyDrive/Thesis_DRL_EV_LRP_BSS/results/phase3_small/cand_c_bc_s42 --resume

# 30-seed zero-leakage + OOD + statistical audit
python -m src_v2.eval_phase3 \
  --ckpt-root /content/drive/MyDrive/Thesis_DRL_EV_LRP_BSS/results/phase3_small \
  --scale small --n-test 30 --test-seed-start 1000 --ood-mode gamma_stress \
  --out-dir /content/drive/MyDrive/Thesis_DRL_EV_LRP_BSS/results/phase3_small/eval
```
