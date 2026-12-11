# End-to-End DRL Architecture Redesign (`v2`): Quantitative Diagnosis, Verified Literature Audit & Three Architectural Proposals

**Thesis Project:** Two-Echelon Closed-Loop Battery Swapping and Charging System Location-Inventory-Routing Problem (`2E-CL-BSCS-LIRP`, Mode 4) — Sharif University of Technology Master's Thesis  
**Design Phase:** Phase 1 — Diagnosis & Architectural Redesign (Read-Only Audit; Zero Code Edits)  
**Target Directory for Implementation (Post-Approval):** `src_v2/` (strictly isolated from locked `src/` physics & `v1` baseline @ commit `4792f20`)  
**Citation & Data Integrity Policy:** Every paper, equation, network dimension, and metric in this document is verified directly against the local workspace (`src/`, `docs/problem_spec.md`), Google Docs (`Ch1`–`Ch3`), `lit_master_log.xlsx`, 18 verbatim-extracted Google Drive PDFs, Drive experiment summaries (`small_seed42_summary.json`, `small_seed42_v2_summary.json`), trained checkpoints (`v1_best.pt`, `v2_best.pt`), and read-only local benchmarks. Any unavailable or truncated Drive source is explicitly tagged `[UNVERIFIED / NO ACCESS]`.

---

## Executive Summary & Recommended `#1` Pick

> **Decision Banner — Independent `#1` Recommendation:**  
> We recommend **Candidate B — `StaticEdgeGT + Dynamic SRU-Pointer + CRN Multi-Trajectory REINFORCE`** (`297,569` trainable parameters, **critic-free**, **`0.131 s`** uncompiled CPU eager inference on `small` @ 300 steps, `~480 MB` peak GTX 1650 VRAM) as our **primary `#1` architecture**, paired with **Candidate C — `ResEdgeGCN + Sigmoid-Gated GAT + Dual-Timescale Masked Discrete-SAC`** (`302,838` trainable + `218,448` EMA target parameters, off-policy PER + `n`-step + dual macro/micro timescales) as our **`#2` head-to-head Phase 2 challenger**, while running **all three candidates (A, B, C)** through the `< 3 min` single-city `toy` Overfit Sanity Gate before committing Colab T4 training hours.

### Why `v1` and Commit `4792f20` Failed (5 Quantitatively Proven Smoking Guns)

1. **SG1 — Node-Axis `InstanceNorm1d` Mean Collapse:** `CompactHAELayer` (`src/graph_encoder.py:132–148`) applies `InstanceNorm1d(d_h, affine=True)` across the node axis $N_{\text{total}}$, forcing `graph_emb = h_nodes.mean(dim=1)` to collapse identically to the constant vector `layers[-1].norm2.bias` (`max diff = 8.94e-8`). On trained checkpoints, critic gradient norms into all 3 GNN layers and CCS/BSS projections are machine zero (`8.36e-7` on `v1_best`; `9.08e-8` on `v2_best`), while `q_loc` is city-blind (`max |q_loc(city1) - q_loc(city2)| = 1.07e-7`) and the critic hijacks `proj_van` by **118×** over the routing actor (`0.192` vs `1.62e-3`).
2. **SG2 — AM/PM Temporal Aliasing & Omitted Vehicle Clock:** `phi_tau = |sin(pi * tau / 120)|` maps morning (`tau = 35`, 07:00 AM) and evening (`tau = 85`, 05:00 PM) to the exact same feature vector `[0.7934, 0.4118]`, while `v1` discards `obs["macro_step"]` (already in `obs`) and omits `van_clock_min`.
3. **SG3 — Aliased TD($\lambda$) Bootstrapping Inflation Spiral under $\gamma = 1.0, \lambda = 0.95$:** Because evening `V(tau = 86)` is pulled down to morning values (`-$71,852` vs true `G = -$21,585`), undiscounted GAE bootstraps early morning (`tau = 25`, unaliased `p = 0.0`) off the falsely negative midday/PM critic *plus* real morning stockouts, spiraling `V(tau = 25)` down to **`-$91,329`** on an episode whose entire 24h cost is `$61,884` (`R^2 = -9.625` on `v1_best`, `R^2 = -1.081` on `v2_best`, MAE `$27,196`). Commit `4792f20`'s Huber loss and `target_kl = 0.03` merely hid the symptom (`v_loss = 0.263`, `kl = 0.022`) while **worsening** OOD `small` cost from `$62,679.8` (`-6.16%`) to `$63,667.6` (`-7.83%` vs `decoupled` `$59,043.4`, Wilcoxon $p = 1.86 \times 10^{-9}$).
4. **SG4 — Severe Class/Edge/Urgency/Early-Return Blindness (and `$2,254/day` Headroom Below `decoupled`):** Stockouts drive **79.4%–83.7%** of total cost. `v1`/`v2` sum across all 4 incompatible battery classes, ignore `dist_matrix`, `grade_matrix`, `demand_mean`, and `requires_self_swap`, delivering only `330.0–352.5` packs/day (`9.36–9.46 km/step`) vs `decoupled`'s `778.5` (`4.00 km/step`). Our read-only urgency-aware diagnostic heuristics lift throughput to **`890.6` packs/day** (`3.59 km/step`, `urg_1ccs_ER`) and **`943.2` packs/day** (`SharpUrgency(er=0.90)`), cutting cost to **`$56,131.5`** (**`+3.86%` = `-$2,254/day` below `decoupled` on `small`**, and **`+8.96%` to `+10.46%` below `decoupled` on `toy`**), proving large genuine structural headroom—all recoverable via an external `src_v2/` feature wrapper with **zero edits** to `src/mdp_env.py`.
5. **SG5 — Per-Step 3× MHA + 6× `InstanceNorm1d` + `Categorical` Latency Bottleneck:** Re-encoding all nodes with 3× 8-head MHA every step (`65.3%` of CPU latency; `InstanceNorm1d + FFN` alone is `39.6%`) plus `Categorical(probs)` (`7.7%`, `11.1×` slower than `argmax`) and ~1,900–3,000 tiny `B = 1` PCIe transfers/episode drives Colab T4 latency to **`1.474–1.567 s`**. Moving static topology/edge encoding to `t = 0` (`id(inst)` cache) + lightweight dynamic scoring + `fast_argmax` cuts 300-step CPU inference to **`82.7–130.7 ms`** (**`7.3–11.5×`** faster than projected 1-thread CPU `v2_best` at `948.6 ms` and **`11.3–18.9×`** faster than Colab T4 `v1`/`v2` at `1,474–1,567 ms`; Candidate B's `130.7 ms` is **`12.0×`** faster than `v2` on T4), clearing `< 0.15 s` even on uncompiled CPU.

### Side-by-Side Comparison Matrix: `v1` Baseline vs. Three Distinct End-to-End `v2` Candidates

| Dimension | `v1` (Commit `4792f20`, Locked) | **Candidate A**: `FAG-HeteroMPNN + Decoupled GraphPPO` | **Candidate B (`#1 Pick`)**: `StaticEdgeGT + Dynamic SRU-Pointer + CRN-REINFORCE` | **Candidate C (`#2 Pick`)**: `ResEdgeGCN + Sigmoid-Gated GAT + Dual-Timescale Masked Discrete-SAC` |
|---|---|---|---|---|
| **End-to-End Trainable** | Yes | **Yes** (100% E2E) | **Yes** (100% E2E) | **Yes** (100% E2E) |
| **Neural Backbone Family** | Per-step 3L kNN-MHA + `InstanceNorm1d` (`CompactHAE + MADHQ`) | **2L Multi-Kernel Edge-Conditioned Hetero-MPNN + Feasible Action Graph (`G_t^A`) + Attention Pooling** (Actor & Critic fully decoupled) | **Static-Once 2L Edge-Biased Graph Transformer (`t=0`) + Lightweight Per-Step Dynamic SRU Cross-Attention Pointer** | **Static-Once Energy/Time Residual GCN + Dynamic Sigmoid-Gated 2-Head Edge-GAT (`Li 2025` Eq. 11) + Dual-Timescale Dueling Q/Policy Heads** |
| **RL Paradigm & Credit Assignment** | On-Policy Shared-Backbone Maskable PPO ($\gamma=1.0, \lambda=0.95$) | **On-Policy Decoupled Actor-Critic Masked GraphPPO** (GAE + Running Return Norm + `gamma=0.995` vs `1.0` + Annealed Telescoping Shaping) | **Critic-Free Multi-Trajectory Policy Gradient** (Common-Random-Numbers `M=8` trajectories/inst + Unbiased Leave-One-Out Shared Baseline + Forced-Diverse `t=0` CCS Starts) | **Off-Policy Max-Entropy Action-Value RL** (Masked Discrete-SAC with Twin Dueling Q-Critics + Dual Macro/Micro PER + `n`-Step Returns + Auto-$\alpha$ + MTL-DW + Optional BC Warm-Start) |
| **Fixes SG1 (`InstanceNorm1d`)** | No (`8.94e-8` collapse) | **Yes** (Feature `LayerNorm` + Per-Type Attention Pooling + Separate Critic) | **Yes** (Pre-LN Feature `LayerNorm` + **Critic Eliminated**) | **Yes** (**Sigmoid Residual Gating** replacing all norm layers + Attention Sum Pooling) |
| **Fixes SG2 & SG3 (Time Aliasing & Critic Spiral)** | No (`R^2=-1.08`, `118×` hijack) | **Yes** (7D non-aliased clock + `van_clock_est` + Decoupled Critic + Running Return Norm) | **Yes (Strongest)** (7D non-aliased clock + SRU memory + **Zero Critic = Zero Bootstrapping Spiral**) | **Yes** (7D non-aliased clock + Twin Clipped Target Dueling Q-Critics + Exact Masked Soft-Bellman Backup) |
| **Fixes SG4 (4-Class / Edge / Urgency / Early-Return)** | No (`330` pk/day) | **Yes** (`e_full [N,N,4]` edge kernels + `12D` Action-Lookahead Graph `G_t^A`) | **Yes** (Edge-biased static attention + `32D` dynamic node/action fusion + direct `a_feat` logit bias) | **Yes** (Energy/time adjacency `A_et` + edge-conditioned GAT + `12D` action lookahead in Actor & Twin Q) |
| **Siting (`I^t=1`) vs Routing (`I^t=0`) Credit** | Single GAE (`0.95^l`), city-blind `q_loc` | Dual phase-specific `G_t^A` heads + per-phase advantage norm + explicit `capex_if_new` | **Exact undiluted $\gamma=1.0$ episode credit** on `t=0` & subtour siting via CRN Leave-One-Out baseline | **Dual-Timescale Replay**: Macro subtour-aggregated transitions (`~15–40`/ep) vs Micro `n`-step routing transitions, balanced via `MTL-DW` |
| **Exact Parameter Count** | `524,161` | **`170,159`** (`101,720` Actor + `68,439` Critic) | **`297,569`** (`297,569` Policy; `0` Critic) | **`302,838`** trainable (`84,390` Actor + `2×109,224` Q1/Q2; `+218,448` frozen EMA targets) |
| **Peak GTX 1650 VRAM (`small` / `large`)** | `~350 MB` *(inf only)* | **`~420 MB` / `~580 MB`** (`< 2.5 GB`) | **`~480 MB` / `~780 MB`** (`< 2.5 GB`) | **`~520 MB` / `~820 MB`** (`< 2.5 GB`) |
| **Verified CPU 1-Thread Inference (`small` 300st / `large` 600st)** | `949 ms` / `4,290 ms` (`1,567 ms` T4) | `174.1 ms` / `463.9 ms` *(eager; `< 120 ms` compiled/2D)* | **`130.7 ms` (`0.131 s`) / `303.5 ms`** *(eager CPU already `< 0.15 s`!)* | `171.6 ms` / `489.5 ms` *(eager; `< 115 ms` compiled/2D)* |
| **Rule 3 (`Attention / Graph Transformer`) Fit** | MHA Transformer | MPNN + Attention Pooling + Valid-Action Interaction | **100% Literal Match** (Edge-Biased Graph Transformer + Cross-Attention Pointer) | **Strong Match** (Residual Energy-GCN + Sigmoid-Gated Multi-Head GAT + Attention Pooling) |
| **Primary Verified Corpus Support (`#4`)** | Lu (2026) [norm misapplied], Miao (2026), Xun (2026) | `Orfanoudakis et al. (2026)`, `Lu et al. (2025)`, `Yan et al. (2025)`, `Orfanoudakis et al. (2025)`, `Maity & Sarkar (2025)`, `Hasturk et al. (2025)`, `Hu et al. (2026)` | `Miao et al. (2026)`, `Lu et al. (2026)`, `Guan et al. (2026)`, `Huang et al. (2025)`, `Sun & Pei (2025)`, `Sun et al. (2025)` *(secondary: Kool 2019, Kwon 2020)* | `Maity & Sarkar (2025)`, `Orfanoudakis et al. (2025)`, `Shahbazian et al. (2025)`, `Zhang et al. (2025)`, `Li et al. (2025)`, `Kadyrov et al. (2025)` |

---

## Section 1 — Step 1: Access & Workspace Audit Table

### 1.1 Local Workspace, Codebase, Test Suite & Hardware Audit

| Resource / Component | Verified Path / Identifier | Status | Verified Details & Findings |
|---|---|---|---|
| **Git Branch & Baseline Commit** | `feat/drl-v2-architecture-redesign` @ `4792f20` | **VERIFIED** | Commit `4792f20` (`feat: stabilize PPO training with Huber critic loss, target_kl early stop, and v2 Colab GPU notebook`) modified `src/ppo_agent.py` (18 lines changed) and `notebooks/02_train_and_eval.ipynb` (109 lines changed; `87 insertions, 40 deletions` total). Working tree is clean on all tracked `src/` and `tests/` files. |
| **Locked Physics & `v1` Baseline (`src/`)** | [config.py](file:///c:/Users/Lenovo/Documents/Thesis_DRL_EV_LRP_BSS/src/config.py), [instance_gen.py](file:///c:/Users/Lenovo/Documents/Thesis_DRL_EV_LRP_BSS/src/instance_gen.py), [uncertainty_physics.py](file:///c:/Users/Lenovo/Documents/Thesis_DRL_EV_LRP_BSS/src/uncertainty_physics.py), [mask_engine.py](file:///c:/Users/Lenovo/Documents/Thesis_DRL_EV_LRP_BSS/src/mask_engine.py), [mdp_env.py](file:///c:/Users/Lenovo/Documents/Thesis_DRL_EV_LRP_BSS/src/mdp_env.py), [graph_encoder.py](file:///c:/Users/Lenovo/Documents/Thesis_DRL_EV_LRP_BSS/src/graph_encoder.py), [ppo_agent.py](file:///c:/Users/Lenovo/Documents/Thesis_DRL_EV_LRP_BSS/src/ppo_agent.py), [baselines.py](file:///c:/Users/Lenovo/Documents/Thesis_DRL_EV_LRP_BSS/src/baselines.py), [train_eval.py](file:///c:/Users/Lenovo/Documents/Thesis_DRL_EV_LRP_BSS/src/train_eval.py) | **LOCKED / READ-ONLY** | Exact `Mode 4` SMDP physics, 4 incompatible battery classes `(40, 55, 82, 100) kWh`, 4-state `(F, W, C, D)` CCS pool, `3-min`/`12-min` dual clock, Bertsimas-Sim $\mathcal{U}_\Gamma$, $\varepsilon = 0.03$, 6-rule mask (`M = -1e8`), `5A` binary self-swap, PID-Lagrangian (`sigma_max = 0.15`), and `v1` `EVBSSActorCritic` (`524,161` params). |
| **Isolated Redesign Directory (`src_v2/`)** | [src_v2/__init__.py](file:///c:/Users/Lenovo/Documents/Thesis_DRL_EV_LRP_BSS/src_v2/__init__.py) | **VERIFIED READY** | Currently contains only `__init__.py` (zero `.py` files written during Phase 1). |
| **Unit & Invariant Test Suite (`tests/`)** | `tests/test_*.py` (12 test modules) | **83 / 83 PASSING** | Verified via `pytest -q` covering `Test 1`–`Test 5b` (`docs/problem_spec.md` §5). |
| **Project Docs & Rules** | [problem_spec.md](file:///c:/Users/Lenovo/Documents/Thesis_DRL_EV_LRP_BSS/docs/problem_spec.md), [architecture.md](file:///c:/Users/Lenovo/Documents/Thesis_DRL_EV_LRP_BSS/docs/architecture.md), [v2_redesign_rules.md](file:///c:/Users/Lenovo/Documents/Thesis_DRL_EV_LRP_BSS/.antigravity/rules/v2_redesign_rules.md) | **VERIFIED** | Rules 1–6 enforce physics lock, `src_v2/` isolation, E2E Attention/Graph Transformer mandate, `< 3 min` `toy` sanity gate, `< 2.5 GB` VRAM & `< 0.15 s` inference, and approval before installs/long runs. |
| **Local GPU Hardware (`nvidia-smi`)** | `NVIDIA GeForce GTX 1650 with Max-Q Design` | **AVAILABLE (`4096 MiB`)** | Driver `551.76`, CUDA runtime capability `12.4` (`4,096 MiB` VRAM). |
| **Python `.venv` Environment** | `.venv\Scripts\python.exe` | **CRITICAL SETUP ANOMALY** | Installed packages: **`torch 2.15.0+cpu` (`torch.cuda.is_available() == False`)**, `scipy 1.18.1` (`scipy.optimize.milp` / HiGHS verified working), `numpy 2.5.5`. **ACTION REQUIRED FOR APPROVAL (Section 6):** Replace the CPU-only PyTorch wheel in `.venv` with a CUDA 12.x wheel (matching `torch >= 2.6.0` security requirement in `src/ppo_agent.py:404`) before running local GTX 1650 training or sanity gates! |

### 1.2 Google Docs, Master Log & Drive Experimental Artifacts Audit

| Document / Artifact | Exact Google Drive / Docs ID or Local Cache | Access Status | Verified Scope / Key Numbers |
|---|---|---|---|
| **Ch1** (فصل اول: کلیات پژوهش) | `1_3yDayCWSsfjuXamthr405HIpeORnHc3-ivJ4jbj_34` | **VERIFIED READABLE** | `24,039` chars (180 lines). Locks Mode 4, 6 challenges, 5 innovations, RQs 1–4. |
| **Ch2A** (بخش 2A: شبکه‌های تعویض باتری و مدل‌های کلاسیک) | `1srsiK_R1MAcFmBcTz2PrtOVlBlZe7K_FlbjoWLz_SVw` | **VERIFIED READABLE** | `36,079` chars (198 lines). Contains §2-2-2 Wu et al. (2025) Mode 4 analysis (note: Drive comments fetch gave 403 rate limit only; body text 100% intact). |
| **Ch2B** (بخش 2B: DRL، مکانیزم‌های توجه، SMDP و ماسک‌گذاری) | `1WhCUdgLlVO86sOL9TXFZQUznVnXFxqB2I3f4uAKSTOI` | **VERIFIED READABLE** | `28,403` chars (216 lines). DRL, attention, SMDP, invalid action masking review. |
| **Ch2C** (بخش 2C: ماتریس شکاف‌ها، جایگاه‌یابی و فرضیات) | `1dH45mbzbVdX_78UDsXkhJNY1_ZEkhyVzFSOa4eVxJR8` | **VERIFIED READABLE** | `24,118` chars (143 lines). 20-paper Table 2-6, 5 structural gaps, Table 2-7 spec map, H1–H4 & Table 2-8 ablation matrix. |
| **Ch3** (فصل سوم: مدلسازی ریاضی و معماری DRL) | `1BhyWXOmIunY-l1Q6C5wY8QtMTlT6XQ0xnk69LDHHy1Y` | **VERIFIED READABLE** | `56,663` chars (516 lines). Eqs. 3-1..3-30, 6-rule mask, `v1` `CompactHAE + MADHQDecoder` (`524,161` params), §3-4-0 rationales, Table 3-4 presets. |
| **Master Literature Log** | `1LWdjiRYkEEWN3kc-iT3U_Nog9BQ2im1Omm3V86f_2U4` (`lit_master_log.xlsx`) | **VERIFIED READABLE** | `72,998 B`. 4 sheets: `Dashboard & Summary` (`132` target / **`126` screened** / `2,472` pp.), `Screened Papers` (`126` rows), `Skipped & Deferred Log` (**`10` rows**), `Open Data & Code Repos` (**`29` repos**). |
| **Drive `v1` Result Summary** | `small_seed42_summary.json` | **VERIFIED READABLE** | `small`, seed `42`, 60 iters (`rscale=1e-3`, 2 eps/iter), `N_test=30` OOD `U_Gamma`: `proposed = $62,679.8 ± $3,067.7` (`-6.16%` vs `decoupled $59,043.4`, `-4.08%` vs `greedy $60,223.0`, `p = 1.86e-9`, `inf = 1.474 s`). |
| **Drive `v2` (`4792f20`) Result Summary** | `small_seed42_v2_summary.json` | **VERIFIED READABLE** | `small`, seed `42`, 80 iters (`rscale=1e-4`, 8 eps/iter, Huber `beta=1.0`, `target_kl=0.03`), `N_test=30` OOD `U_Gamma`: `proposed = $63,667.6 ± $3,052.7` (**`-7.83%`** vs `decoupled $59,043.4`, `-5.72%` vs `greedy $60,223.0`, `p = 1.86e-9`, `inf = 1.567 s`). |
| **Trained Colab Checkpoints** | `proposed_small_seed42_v1_best.pt` (`6.36 MB`, iter 39); `proposed_small_seed42_v2_best.pt` (`6.36 MB`, iter 45) | **VERIFIED LOADED** | Loaded safely under `weights_only=True` on CPU; full behavioral, critic, gradient, and latency autopsies executed in Section 2. |

### 1.3 Complete Google Drive Paper PDF Verification Audit Table

| Paper (Author, Year) | Venue / Identifier | Exact Drive File ID | Access & Extraction Status |
|---|---|---|---|
| **Miao et al. (2026)** *(DRLHQ)* | arXiv:2511.02525v2 | `16I9BLEiqvKA3QJ-LIFTAgvO4Tzhvv54H` | **FULL VERBATIM ACCESS** (`849,879 B`; `pdftotext` exit 0; 14 pp.; 80.7 KB text) |
| **Lu et al. (2026)** *(HCMA)* | IEEE T-ITS 27(7):8314–8326 | `1-HuVWo8H8djl-tDH-dkUA9SMaO3G97QY` | **FULL VERBATIM ACCESS** (`2,353,799 B`; `pdftotext` exit 0; 14 pp.; 61.8 KB text) |
| **Orfanoudakis et al. (2026)** *(GraphPPO)* | arXiv:2604.26566v1 | `1gVmLsKaRUlJMsuO27QEZyQzM-OnxD7K7` | **FULL VERBATIM ACCESS** (`3,138,246 B`; `pdftotext` exit 0; 23 pp.; 104.1 KB text) |
| **Orfanoudakis et al. (2025)** *(EV-GNN)* | Commun. Eng. (Nature) 4:118 | `1Mum9725kau7KGSIpNuX-4fqbfK7qcORa` | **FULL VERBATIM ACCESS** (`6,785,906 B`; `pdftotext` exit 0; 13 pp.; 70.1 KB text) |
| **Huang et al. (2025)** *(2E-LRP)* | Comput. Oper. Res. 183:107210 | `1VVtnXBS5-yjN7IsnwRjG5uiBei-dOMtB` | **FULL VERBATIM ACCESS** (`2,044,873 B`; `pdftotext` exit 0; 14 pp.; 82.5 KB text) |
| **Sun & Pei (2025)** *(DRL-2ECVRP)* | IEEE RA-L 10(6):6432–6439 | `1SazN3LDfz5qat6uC8WO6QgolQ9WsA3PE` | **FULL VERBATIM ACCESS** (`2,037,580 B`; `pdftotext` exit 0; 9 pp.; 41.0 KB text) |
| **Guan et al. (2026)** *(DTM-MDVRP/DMDVRP)* | IJGIS 40(4):1107–1130 | `1ms9-t1JkSA8CSiC0XZw12u6B7Hu-CGK4` | **FULL VERBATIM ACCESS** (`3,304,728 B`; `pdftotext` exit 0; 26 pp.; 66.5 KB text) |
| **Li et al. (2025)** *(HDRLITF)* | IJGIS 39(1):118–141 | `1j5xN5GMRUqNzQD3RtMqVDXMP0Jsjz1Vz` | **FULL VERBATIM ACCESS** (`2,779,462 B`; `pdftotext` exit 0; 26 pp.; 66.1 KB text) |
| **Lu et al. (2025)** *(MTPPO IRP-VMI)* | Manag. Syst. Eng. 4:17 | `1QwyIgrO2XsoiujcEni3XPL65jvvgsvWt` | **FULL VERBATIM ACCESS** (`3,797,283 B`; `pdftotext` exit 0; 20 pp.; 69.2 KB text) |
| **Aslan Yıldız et al. (2025)** *(CEVRPTW)* | Appl. Sci. 15(3):1068 | `1NUEkTLZldWUnYRrpIzyYLpe-0JmjiHJD` | **FULL VERBATIM ACCESS** (`1,647,934 B`; `pdftotext` exit 0; 29 pp.; 113.3 KB text) |
| **Yan et al. (2025)** *(GDRL Edge-Gated GCM)* | Appl. Sci. 15(9):4776 | `1aCSSPHL_RC1JoL02Amv2oWc7tzdEQYHB` | **FULL VERBATIM ACCESS** (`454,594 B`; `pdftotext` exit 0; 25 pp.; 53.8 KB text) |
| **Shahbazian et al. (2025)** *(PDDQNVNS)* | Comput. Oper. Res. 184:107217 | `1YFCD2M138bS6ZWWGgZymGEZzqM_mKE5j` | **FULL VERBATIM ACCESS** (`3,596,371 B`; `pdftotext` exit 0; 19 pp.; 122.8 KB text) |
| **Kadyrov et al. (2025)** *(GNN-DRL-CW)* | Oper. Res. Perspect. 15:100351 | `1QGuhWjglkUr-zH_GLvtj-wPLtrsvpuBt` | **FULL VERBATIM ACCESS** (`3,445,561 B`; `pdftotext` exit 0; 13 pp.; 60.9 KB text) |
| **Maity & Sarkar (2025)** *(DQN-GCN)* | J. Intell. Transp. Syst. (2025) | `1m82iZ1InzJJ5vxg-8VGFlww5bSz1QKI5` | **FULL VERBATIM ACCESS** (`1,828,998 B`; `pdftotext` exit 0; 19 pp.; 70.2 KB text) |
| **Zhang et al. (2025)** *(GAT-H-MADDPG-MTL)* | Transp. Res. Part A 195:104450 | `1e4FoXHUq9w38W8On91SpazobFX1tm-kC` | **FULL VERBATIM ACCESS** (`5,528,012 B`; `pdftotext` exit 0; 24 pp.; 103.1 KB text) |
| **Hasturk et al. (2025)** *(CRL/LCRL + App. A)* | arXiv:2503.05276v2 | `1rHPypq16qqaU2etBvYbQ7XesDwvqVx_f` | **FULL VERBATIM ACCESS** (`5,330,368 B`; `pdftotext` exit 0; 47 pp.; 127.4 KB text) |
| **Sun et al. (2025)** *(HAMEDA)* | Sci. Rep. 15:9003 | `1vuCYmyfaIlTjIzAIipOQxrLwfJCf6J3O` | **FULL VERBATIM ACCESS** (`5,758,849 B`; `pdftotext` exit 0; 18 pp.; 73.1 KB text) |
| **Hu et al. (2026)** *(HMA-HGA-FKPPO)* | TechRxiv Preprint (Jan 2026) | `1xk5WJd4MWn95Iy4ZH8JXecifn7lFCB_R` | **FULL VERBATIM ACCESS** (`1,593,781 B`; `pdftotext` exit 0; 13 pp.; 57.7 KB text; un-peer-reviewed preprint) |
| **Wu et al. (2025)** *(Mode 4 Core)* | IEEE T-ITS 26(6):8583–8601 | `1Vh8TWPOWAJ40MRThUf4dOcvmnRi8Zf6T` | **TRUNCATED / CORRUPTED IN DRIVE** (`1,061,996 B`; `%%EOF` & `startxref` absent; `pdftotext` exit 1). Raw FlateDecode stream audit confirms ONLY **pp. 8583–8588** (Mode 4 architecture Table I, siting MILP Eqs. 1–5) exist. **pp. 8589–8601 (ARO-PPO, TD3, Eqs. 21–67, Tables V–X) are `[UNVERIFIED / NO ACCESS IN DRIVE COPY]`** (matches `lit_master_log.xlsx` Skipped Log `Pending Clean Upload`, contradicting Ch2C §2-15 claim of full 19-page read). |
| **Kool, van Hoof, & Welling (2019)** *(AM)* | ICLR 2019 (arXiv:1803.08475v3) | *None in Drive* (`gdrive search = []`) | **`[UNVERIFIED / NO ACCESS TO PDF IN DRIVE]`** — Secondary metadata/equations verified ONLY via `lit_master_log.xlsx` (`#126`) & `Ch2B`/`Ch3`. |
| **Kwon et al. (2020)** *(POMO)* | NeurIPS 33:21188–21198 | *None in Drive* (`gdrive search = []`) | **`[UNVERIFIED / NO ACCESS TO PDF IN DRIVE]`** — Secondary metadata/equations verified ONLY via `lit_master_log.xlsx` (`#125`) & `Ch2B`/`Ch3`. |
| **Huang & Ontañón (2022)** *(IAM)* | arXiv:2006.14171v3 | *None in Drive* (`gdrive search = []`) | **`[UNVERIFIED / NO ACCESS TO PDF IN DRIVE]`** — Secondary metadata & Prop. 1 verified ONLY via `lit_master_log.xlsx` (`#122`) & `Ch2B`/`Ch3`. |
| **Li et al. (2024)** *(MD-MTA)* | IEEE T-ITS 25(11):17831–17840 | *None in Drive* (`gdrive search = []`) | **`[UNVERIFIED / NO ACCESS TO PDF IN DRIVE]`** — Secondary metadata verified ONLY via `lit_master_log.xlsx` (`#123`) & `Ch2B`. |
| **Additional Indexed Supporting PDFs** *(in `papers_folder.json`)* | Zhou (2026) DDQN, Argoubi & Mili (2025), Arishi & Krishnan (2023), Pan & Liu (2023), Liang (2023), Li (2026) PID `sigma(t)`, Xun (2026) `phi_tau` | `1lddkmRtwecwH02SYmHYZLkg0PxiCSTYH`, `1qYWNXdDQlvDi-McMCttCyUPjrTWJyl0z`, `17Ogeo6_ip1k-fYIeKiy_NbGQr99BolhW`, `1dmofsaQ3fVpXqEZLUXJcry1kNaxYbdcI`, `1ng0Th6yb3eWygL93gBpDd1NA_2JHUkQX`, `1Tbxpt_N26gQI5UbnChoSsFUs6AeW_h45`, `18Off9wQsPLoV0GmsL_JUFzJlWOelsVui` | **PRESENT IN DRIVE** (not extracted in this pass; summaries verified via `lit_master_log.xlsx` & `Ch2A`/`Ch2B`). Four other Drive files (`full_text.pdf`, Zhang 2019, Souza 2024, Zhao 2025) are **1-PAGE PREVIEW ONLY** (`[UNVERIFIED BEYOND PAGE 1]`). |

---

## Section 2 — Step 2: Quantitative Root-Cause Diagnosis of `v1` & Commit `4792f20`

### 2.1 Why Siting Fails

A forensic audit of `src/graph_encoder.py`, `src/mask_engine.py`, `v1_best.pt`, and `v2_best.pt` on `small` (`seeds 1000..1009`, `use_worst_case_gamma = True`) exposes **six interacting failure mechanisms** in siting (`stage_I == 1`):

1. **Mathematical Mean-Cancellation by Node-Axis `InstanceNorm1d` (`CompactHAELayer`, `src/graph_encoder.py:132–148`):**  
   `CompactHAELayer` transposes $H \in \mathbb{R}^{B \times N_{\text{total}} \times d_h}$ to $[B, d_h, N_{\text{total}}]$ and applies `nn.InstanceNorm1d(d_h, affine=True)` across the **node dimension** $N_{\text{total}}$. By definition of instance normalization, for every feature channel $f \in \{1, \dots, d_h\}$:
   $$\frac{1}{N_{\text{total}}} \sum_{j=1}^{N_{\text{total}}} H^{(3)}_{b, j, f} = \beta^{(3)}_{2, f} \quad \text{(identical for EVERY city, EVERY timestep, EVERY state!)}$$
   Because `MADHQDecoder` computes `graph_emb = h_nodes.mean(dim=1)` (`src/graph_encoder.py:242`), `graph_emb` collapses identically to the learned constant bias `layers.2.norm2.bias` (verified `max diff = 8.94e-8`). Consequently:
   - `q_loc = W_q^L [graph_emb; h_tou]` is **100% blind to the city graph** (`max |q_loc(city1) - q_loc(city2)| = 1.07e-7`).
   - Across `v1` initialization (`6.05e-7`) and both trained checkpoints (`8.36e-7` on `v1_best small`, **`9.08e-8`** on `v2_best small`), the critic gradient `||dV / d(enc_gnn_core)||` and `||dV / d(proj_ccs_bss)||` (`2.36e-7` / `3.08e-8`) are **machine zero**. Literally 100% of critic encoder gradient dumps into `layers.2.norm2.bias` (`2.17` / `0.151`), `proj_van` (`2.59` / `0.192`), and `proj_tou` (`1.96` / `0.256`).
   - *Literature root cause (`#4`):* `InstanceNorm1d` was copied out of context from `Lu et al. (2026)` Eqs. (26)–(27), which is **critic-free** (multi-start REINFORCE) and never feeds mean-pooled `graph_emb` alone into a siting query or value head. Every Actor-Critic GNN paper in our verified corpus (`Orfanoudakis et al., 2026`; `Lu et al., 2025`; `Orfanoudakis et al., 2025`; `Maity & Sarkar, 2025`) avoids node-axis `InstanceNorm1d`.
2. **Critic Gradient Hijacking of `proj_van` (118×) & Exact Zero Cross-Phase Gradients:**  
   Trained-model gradient decomposition (`small`, 2-episode rollouts) proves severe representation interference:

| Model (`small`) | Loss Term | `enc_gnn_core` | `layers.2.norm2.bias` | `proj_ccs_bss` | `proj_van` | `proj_tou` | `q_loc` | `q_route` | `v_head` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_best` (`T=350`, 23.1% sit) | `siting_pi` | `1.29e-1` | `1.99e-2` | `8.61e-2` | **`0.00e+0`** | `2.34e-2` | `4.76e-2` | `0.00e+0` | `0.00e+0` |
| `v1_best` | `routing_pi` | `2.32e+0` | `4.88e-2` | `1.68e+0` | `3.09e-2` | **`0.00e+0`** | `0.00e+0` | `5.57e-1` | `0.00e+0` |
| `v1_best` | **`critic_v_loss`** | **`8.36e-7`** | **`2.17e+0`** | **`2.36e-7`** | **`2.59e+0`** | **`1.96e+0`** | `0.00e+0` | `0.00e+0` | `9.15e+0` |
| `v2_best` (`T=362`, 23.8% sit) | `siting_pi` | `1.16e-1` | `4.41e-2` | `1.06e-1` | **`0.00e+0`** | `4.63e-2` | `5.44e-2` | `0.00e+0` | `0.00e+0` |
| `v2_best` | `routing_pi` | `1.83e-1` | `5.62e-3` | `3.60e-1` | `1.62e-3` | **`0.00e+0`** | `0.00e+0` | `2.73e-2` | `0.00e+0` |
| `v2_best` | **`critic_v_loss`** | **`9.08e-8`** | **`1.51e-1`** | **`3.08e-8`** | **`1.92e-1`** | **`2.56e-1`** | `0.00e+0` | `0.00e+0` | `2.01e-1` |

   - On `v2_best`, `critic_v_loss` overwhelms `routing_pi` inside `proj_van` by **`118.5×`** (`0.192` vs `1.62e-3`; **`83.8×`** on `v1_best`), starving the routing policy of van-state representations. Meanwhile `siting_pi` sends **exact `0.00`** gradient into `proj_van` (blind to fleet locations/loads) and `routing_pi` sends **exact `0.00`** gradient into `proj_tou` (blind to TOU/rush-hour wave).
3. **`stage_I == 1` Is Subtour Reload-Hub Selection (`37–90×/ep`), Yet `v1` Hides `ccs_opened` & Per-Class `F`:**  
   In `src/mdp_env.py`, `stage_I == 1` triggers not just at `t = 0`, but at the start of **every subtour** (`37.2×/ep` for `v1_best`, `39.3×/ep` for `v2_best`, and `~90×/ep` for high-throughput `decoupled`). Yet `x_ccs` omits `ccs_opened` (so the actor cannot distinguish a `$0` already-open CCS from a `$450` unopened CCS!) and sums `pool_4state` across all 4 classes (`pool.sum(axis=1)`), destroying class-specific reload availability.
4. **Rule 5 (`mask_engine.py:159–164`) Structural Opening Dynamics:**  
   Whenever a high-throughput fleet depletes a CCS's ready stock $\sum_c F_{ic}$ below $\sum_c R_{\text{safe},ic}$, Rule 5 masks that CCS out, automatically requiring all `3.00` CCSs on `small` (and both `2.00` on `toy`). Exhaustive initial-CCS evaluation on `toy` (`#6` Table 4.3) proves that **split fleet dispatch** `(C0, C1)` beats same-CCS `(C0, C0)` by **`+$862–$886/day`**, and **dynamic subtour-level CCS switching** saves an additional **`+$278–$500/day`** (`+$1,164/day` total).
5. **Compass Memorization (`v1_best`) vs. Near-Uniform Drift (`v2_best`):**  
   On `small` (`seeds 1000..1009`), `v1_best` opens `2.00` CCSs **10/10 times as `[1, 0, 1]`**—not from CapEx reasoning, but because its low throughput (`352.5` packs/day) rarely triggers Rule 5 and its city-blind siting head memorized a fixed compass bias (East `C0` + SW `C2`, **0/372 selections for NW `C1`**, `t=0` `P = [0.805, 0.0002, 0.195]`, `H = 0.4637`). Conversely, `v2_best` has near-uniform siting entropy (`H(t=0) = 1.0017` vs `ln(3) = 1.0986`; `P = [0.272, 0.528, 0.200]`), randomly opening `2.70` CCSs (`7/10 [1,1,1]`, `+$313` CapEx) while delivering even fewer packs (`330.0`).
6. **GAE `0.95^l` Horizon Dilution & Cross-Instance Variance (`$3,421` Std vs `$450` CapEx):**  
   Under `gamma = 1.0, lambda = 0.95`, TD errors `100` steps downstream are discounted by $0.95^{100} = 0.0059$, severing `t = 0` siting decisions from afternoon/evening stockouts. Simultaneously, cross-instance 24h cost standard deviation across `small` seeds is **`$3,404–$3,421`** (`7.6×` larger than `$450` CCS CapEx!), burying the `$450` CapEx signal in uncancelled instance noise.

---

### 2.2 Why the Critic & Commit `4792f20` Fail (`Aliased TD(lambda) Bootstrapping Inflation Spiral`)

Commit `4792f20` attempted to stabilize `v1` PPO via `SmoothL1Loss(beta=1.0)`, `reward_scale = 1e-4`, `episodes_per_iter = 8`, `N_ITERATIONS = 80`, `target_kl = 0.03`, `CosineAnnealingLR`, and validation checkpointing. Drive results (`small_seed42_summary.json` vs `small_seed42_v2_summary.json`, `N_test = 30`, OOD `U_Gamma`) prove **this stabilization patch failed to improve policy quality**:

| Metric (`small`, `N_test = 30`, `U_Gamma`) | `v1` (60 iters, `rscale=1e-3`, 2 ep/it) | **`v2` Commit `4792f20`** (80 iters, `rscale=1e-4`, 8 ep/it) | `decoupled` Baseline | `greedy` Baseline |
|---|---:|---:|---:|---:|
| Final Train `value_loss` / `approx_kl` | `15.95` / `0.083` | **`0.263`** / **`0.022`** *(cosmetically stable!)* | — | — |
| Validation Cost Curve (`iter 1 -> 45 -> 80`) | *(none)* | **`$63,163.9 -> $62,726.5 -> $62,894.8`** *(flat!)* | — | — |
| **OOD Test Mean Cost ($ ± std)** | `$62,679.8 ± $3,067.7` | **`$63,667.6 ± $3,052.7`** *(**+$987.8 WORSE!**)* | **`$59,043.4 ± $3,097.1`** | `$60,223.0 ± $2,946.0` |
| **Relative Reduction vs `decoupled` (Wilcoxon $p$)** | `-6.16%` ($p = 1.86 \times 10^{-9}$) | **`-7.83%`** ($p = 1.86 \times 10^{-9}$, Friedman $53.07$) | `0.00%` | `-2.00%` |
| Mean Stockouts (packs) / Total km | `3,491.5` / `1,307.8 km` | **`3,545.4`** / `1,306.0 km` | `3,127.1` / `1,119.6 km` | `3,252.1` / `1,062.9 km` |
| Colab T4 Inference Latency (`inference_sec`) | `1.474 s` | **`1.567 s`** | `0.0175 s` | `0.0105 s` |

**Why did `v2_best` worsen despite `value_loss = 0.263`?** Our checkpoint autopsy (`#6` Task 1.3) discovered a catastrophic mechanism—the **Aliased TD($\lambda$) Bootstrapping Inflation Spiral**:

| Critic Diagnostic (`small`, `seeds 1000..1009`) | `v1_best.pt` (`rscale=1e-3`, `N=1,812`) | `v2_best.pt` (`rscale=1e-4`, `N=1,806`) |
|---|---:|---:|
| Mean Predicted `V_usd` vs Mean True `G_usd` | `-$98,403.6` vs `-$36,265.3` | `-$61,827.9` vs `-$34,658.3` |
| **$R^2$ / Explained Variance / Pearson $r$** | **`-9.6254`** / `-0.1003` / `0.0509` | **`-1.0810`** / `0.6500` / `0.8789` |
| **MAE / RMSE (USD)** | **`$62,138.3`** / `$65,629.2` | **`$27,195.8`** / `$29,789.8` |
| Aliased Window `06:36–07:24` AM (`tau~35`, `phi~0.79, p=0.41`): `V` vs `G` | `-$101,824` vs `-$52,271` (`-$49,553`) | `-$82,794` vs `-$52,398` (`-$30,396`) |
| Aliased Window `16:36–17:24` PM (`tau~85`, `phi~0.79, p=0.41`): `V` vs `G` | `-$102,350` vs `-$22,848` (`-$79,502`) | **`-$70,532` vs `-$22,876` (`-$47,656`!)** |

On `seed=1000` (total 24h episode cost `$61,883.7`):
- At `tau = 86` (17:12 PM, `phi = 0.777, p = 0.41`), aliasing forces `V = -$71,852` when only `G = -$21,585` remains (**`-$50,267` single-state error**—more negative than `tau = 35` AM's `-$67,526`!).
- Under undiscounted GAE (`gamma = 1.0, lambda = 0.95`), early-morning states (`tau = 25`, 05:00 AM, unaliased `p = 0.0`) compute targets by bootstrapping off the falsely negative midday/PM `V` **plus** real accumulated morning costs, inflating `V(tau = 25)` down to **`-$91,329`**—`-$35,540` worse than the true remaining cost (`-$55,789`) and **`47.6%`** larger in magnitude than the entire 24-hour episode!
- Even at `tau = 119` (23:48 PM, `phi = 0.026` aliasing with midnight `tau = 1`), `V = -$16,051` when only `$446` remains! Because `v_head` cannot observe the graph (`SG1`) or monotonic time (`SG2`), **no critic loss tuning (`Huber`, `reward_scale`, `target_kl`) can fix `v1`'s corrupted advantages**.

---

### 2.3 Why Routing & Stockouts Lose to `decoupled`/`greedy` (and Verified Headroom Below `decoupled`)

Exact 5-component cost decomposition (verified to `< 6e-11` numerical identity) across `seeds 1000..1009` (`use_worst_case_gamma = True`) reveals where every dollar is lost—and proves massive headroom **below** `decoupled`:

| Preset & Policy (`seeds 1000..1009`, `U_Gamma`) | Total Cost ($) | CapEx ($) | Travel ($) | Stockout ($) / Share | Grid ($) | Stockouts | Packs Deliv | Packs/Visit | `pk/min` | `km/step` | CCS Open | **vs `decoupled`** |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`small`** `v2_best` | `$63,100.3` | `$1,235.5` | `$1,493.1` | `$52,752.0` (`83.6%`) | `$7,619.7` | `3,516.8` | `330.0` | `3.24` | `0.118` | `9.46` | `2.70` | `-8.08%` |
| **`small`** `v1_best` | `$62,526.3` | `$922.8` | `$1,511.2` | `$52,335.0` (`83.7%`) | `$7,757.3` | `3,489.0` | `352.5` | `3.32` | `0.125` | `9.36` | `2.00` | `-7.09%` |
| **`small`** `greedy` | `$59,821.8` | `$1,231.6` | `$1,237.0` | `$48,388.5` (`80.9%`) | `$8,964.7` | `3,225.9` | `640.7` | `2.87` | `0.235` | `3.84` | `2.70` | `-2.46%` |
| **`small`** `decoupled` | `$58,385.2` | `$1,381.7` | `$1,233.8` | `$46,335.0` (`79.4%`) | `$9,434.8` | `3,089.0` | `778.5` | `3.95` | `0.296` | `4.00` | `3.00` | `0.00%` |
| **`small`** `urg_1ccs_ER` | `$56,903.8` | `$1,381.7` | `$1,147.9` | `$44,419.5` (`78.1%`) | `$9,954.7` | `2,961.3` | `890.6` | `4.61` | `0.361` | `3.59` | `3.00` | **`+2.54%`** |
| **`small`** **`SharpUrgency(er=0.90)`** | **`$56,131.5`** | — | — | — | — | **`2,902.3`** | **`943.2`** | — | — | — | `3.00` | **`+3.86%` (`-$2,254/d`)** |
| **`toy`** `v2_best` / `v1_best` | `$19,960.0` / `$19,261.4` | `$914.3` | `$1,430` / `$1,465` | `$12,734` / `$11,765` | `$4,882` / `$5,118` | `848.9` / `784.3` | `339.3` / `400.5` | `3.06` / `3.80` | `0.126` / `0.145` | `6.87` / `7.48` | `2.00` | `-12.37%` / `-8.44%` |
| **`toy`** `greedy` / `decoupled` | `$18,412.3` / `$17,762.2` | `$914.3` | `$1,247` / `$1,282` | `$10,649` / `$9,638` | `$5,603` / `$5,928` | `709.9` / `642.5` | `485.2` / `556.2` | `2.50` / `3.59` | `0.184` / `0.215` | `4.06` / `4.61` | `2.00` | `-3.66%` / `0.00%` |
| **`toy`** **`SharpUrgency(er=1.05)`** | **`$16,169.9`** | — | — | — | — | **`519.8`** | **`672.4`** | — | — | — | `2.00` | **`+8.96%` (`-$1,592/d`)** |

**Four Root Causes of Routing Failure (and Why `decoupled` Leaves `+$2,254/day` on the Table):**
1. **4-Class Compatibility Blindness:** Both `v1` (`pool.sum(axis=1)`, `bss_full.sum(-1)`, `van_full.sum(-1)`) and `decoupled` (`baselines.py:133`) collapse the 4 incompatible battery classes into a scalar sum, ignoring exact class-matched deliverable volume $\sum_c \min(\text{cap}[j,c] - \text{full}[j,c], \text{van\_full}[k,c], \text{bss\_empty}[j,c])$.
2. **Edge & Elevation/Energy Blindness:** `v1` passes only raw `(x, y)` coordinates, forcing `9.36–9.46 km/step` zig-zag trajectories vs `3.59–4.00 km/step`. In `#4`, `Maity & Sarkar (2025)` (Table 4) prove energy-weighted graph edges cut EV energy by `24.6%` vs Euclidean DRL-Transformers, and `Guan et al. (2026)` prove road-time edge fusion cuts optimality gap from `18.98%` to `6.03%`.
3. **Zero Depletion-Urgency & Demand-Rate Awareness:** `v1` ignores `inst["demand_mean"]`, treating an almost-full low-demand BSS equally to an empty high-demand BSS bleeding `$15/pack` every 12 minutes.
4. **Zero Early-Return Incentive:** `decoupled` (`baselines.py:126`) forbids returning to CCS while any BSS is valid, wasting long arcs to deliver 1 leftover pack instead of reloading `Q_van` packs. Adding early-return + incremental return-detour accounting (`SharpUrgency`) lifts throughput from `778.5` to `943.2` packs/day (`+164.7` packs/day, `-$2,254/day` cost!).

**Zero-Edit Observability Proof (`src/mdp_env.py` Remains 100% Locked):**  
Our audit (`#6` Task 2.2) proved that an external stateful wrapper in `src_v2/` (auto-resetting inside `select_action` via `id(inst) != self._last_inst_id` for seamless compatibility with unmodified `src/baselines.py:evaluate_episode`) recovers **100% of required policy & critic features** without touching `src/`:
- **Directly in `obs` (14 keys) + `inst` (24 keys):** `macro_step` (`0..119`, previously ignored!), `requires_self_swap` (previously ignored!), 4-class `bss_full`/`bss_empty`/`van_full`/`van_empty`/`pool_4state`, `dist_matrix`, `grade_matrix`, `demand_mean`, `tou_buy_price`, `tou_sell_price`, exact nominal arc energy `e_nom`, exact per-class deliverable packs, exact 1h marginal stockout savings, and exact CCS greedy reload vector (`mdp_env.py:305–325`).
- **100.0% EXACTLY Reconstructed from `(obs, action)` history (verified across 5 `small` episodes, zero `env.state` access):** `ccs_opened`, `bss_visited_subtour`, `van_steps_since_ccs`, `van_stage_I`.
- **Tightly Tracked Continuous Clocks:** Nominal physics + `macro_step * 12` clamp anchor tracks `van_clock_min` to **`1.75 min` MAE** (`0.12%` of 24h day, `P95 = 5.22 min`, `Max = 7.10 min`; vs `5.19 min` MAE from `macro_step * 12` alone) and `van_active_time_min` to **`8.00 min` MAE** (`0.56%` of day).

---

### 2.4 Why Inference Takes `1.47–1.57 s` & Verified Path to `< 0.15 s`

Exact uncontended profiling of `v2_best` (`small`, `seed = 1000`, `189 steps/ep`, mean of 5 runs) pinpoints every millisecond:

| Component (`v2_best`, `small`, `189 steps/ep`) | CPU `threads=4` (ms) | CPU `threads=1` (ms) | Share (`1t`) | Root Cause & Fix |
|---|---:|---:|---:|---|
| **Policy Total (`select_action` w/ `Categorical`)** | **`654.76`** | **`597.60`** *(proj. `948.6` @ 300st)* | **100.0%** | On Colab T4 (`1.567 s`), ~1,900–3,000 tiny `B=1` PCIe H2D transfers + ~100 kernel launches/step make GPU **2.6× slower** than 1-thread CPU! |
| `3x CompactHAELayer` — **`InstanceNorm1d + FFN`** | **`255.77`** | **`236.82`** | **`39.6%`** | 6× `.transpose(1,2)` + `InstanceNorm1d` + FFN re-run on ALL nodes every step -> **Eliminate `InstanceNorm1d`, encode static graph ONCE at `t = 0`!** |
| `3x CompactHAELayer` — `mha` | `156.00` | `153.65` | `25.7%` | 3× 8-head MHA re-run every step (`65.3%` total in encoder layers!) -> **Static-once encoder (`t = 0`) or 1L dynamic MPNN/GAT!** |
| `MADHQDecoder` | `88.96` | `76.50` | `12.8%` | Computes both `q_loc` & `q_route` on every step -> **Branch on scalar `stage_I` at `B = 1` inference!** |
| `masked_categorical_stats` (`Categorical(probs)`) | `53.92` | `45.87` | **`7.7%`** | Allocates `Categorical` + runs simplex validation + entropy even when `deterministic=True`! Drop-in **`fast_argmax`** takes **`4.13 ms` (`0.7%`, `11.1×` faster)**! |
| `extract_obs_tensors` + `enc_projs` + `knn_mask` | `95.70` | `81.03` | `13.6%` | Re-copies static `coords`, `capex`, `knn_mask` 189× -> **Cache static tensors once per `id(inst)`!** |
| *`env.step` Total (for reference; locked in `src/`)* | *`216.56`* | *`181.21`* | — | *`compute_action_mask` = `91.12 ms` (`50.3%`, called `379× = 2×/step`); `_advance_macro_clock` = `38.12 ms` (`21.0%`). Note: Thesis `inference_sec` measures policy time only (`select_action`).* |

Our synthetic micro-benchmarks (`CPU threads=1, B=1, torch.inference_mode(), fast_argmax`) prove that caching static graph/edge embeddings at `t = 0` + lightweight dynamic decoding delivers **`82.7–130.7 ms` (`0.083–0.131 s`) for 300 steps on `small`**—**`7.3–11.5×` faster** than projected 1-thread CPU `v2_best` (`948.6 ms` @ 300 steps; synthetic `82.7–92.7 ms` is `8.3–9.3×` faster than synthetic `v1` at `771.2 ms`) and **`11.3–18.9×` faster** than Colab T4 `v1`/`v2` (`1,474–1,567 ms`; Candidate B's `130.7 ms` is **`12.0×`** faster than `v2` on T4), clearing the `< 0.15 s` latency ceiling with margin even on pure uncompiled CPU!

---

## Section 3 — Step 3: Deep Comparative Design of Three Genuinely Distinct End-to-End DRL Architectures (`v2`)

### 3.0 Shared Zero-Edit `src_v2/` Feature, Edge, Lookahead & Shaping Contract

All three candidates share an identical, strictly isolated external observation wrapper (`src_v2/features.py`) that accesses **zero** private `env.state` attributes and makes **zero** edits to `src/`:

1. **Cached Static Episode Tensors (computed ONCE when `id(inst)` changes):**
   - `x_ccs_static` `[N_ccs, 6]`: normalized coords `(x/box, y/box)` `[2]`, `capex_i / 500`, `capex_i / max(capex)`, capacity-to-CapEx ratio `sum_c pool_total[i,c] / capex_i` (`Miao et al., 2026`), mean inverse distance to urban BSSs `1 / (1 + mean_j d_{ij}/box)`.
   - `x_bss_static` `[N_bss, 8]`: normalized coords `[2]`, per-class normalized capacity `cap[j, c] / 24.0` `[4]`, modular `tier_idx` `[1]`, zone coverage degree `zone_coverage_mask[j].mean()` `[1]`.
   - `e_full` `[N_total, N_total, 4]`: normalized road distance `d_ij / box`, base travel time `t_nom_base(i,j) / 60`, nominal arc SoC drop `e_nom_ij`, clipped antisymmetric grade `g_ij / 0.05`.
   - `knn_bool_mask` `[1, N_total, N_total]` (with guaranteed diagonal self-loops) and normalized energy/time adjacency `A_et` (`exp(-t_nom/tau_0) * exp(-e_nom/e_0)` row-normalized over kNN neighbors, per `Maity & Sarkar, 2025` Eq. 9).
2. **Per-Step Dynamic & Action-Lookahead Tensors (`< 0.05 ms/step` vectorized NumPy):**
   - **Typed Dynamic Node Features (`20D` unified layout):** For CCS nodes: `16D` per-class 4-state ratios `[F, W, C, D] / pool_total` (`4 × 4`) + `is_opened_i` (100% exact tracker) + Rule 5 `safety_slack_i` + `reloadable_fill_ratio_i` + `reload_class_match_value_i`. For BSS nodes: `4D` per-class `full/cap` + `4D` per-class `empty/cap` + `4D` per-class next-1h expected demand/cap + `4D` per-class depletion urgency `clip(dem_1h / (full + 0.5), 0, 4) / 4` + `is_visited_subtour[j]` (100% exact tracker) + `has_full_for_self_swap[j]` + `2` zero padding slots.
   - **Per-Candidate Action-Lookahead Features (`a_feat [N_total, 12]`, inspired by `Orfanoudakis et al., 2026` Eq. 17 & `Guan et al., 2026` Eqs. 15–16):** `(1) is_ccs`, `(2) is_origin_ccs`, `(3) capex_if_new = (capex/500) * (1 - is_opened)` (exposes exact `$450` marginal opening cost!), `(4) live rush travel_min(cur->j)/30`, `(5) incremental return_detour_min/30`, `(6) live load-dependent energy_frac(cur->j)`, `(7) post_action_soc_est` (`1.0` if origin or self-swap else `max(0, soc - e_nom)`), `(8) obs["requires_self_swap"][j]`, `(9) exact class-matched deliverable_or_reloadable_packs / Q_van`, `(10) throughput_rate = packs / max(t_nom + 3, 3)`, `(11) exact 1h marginal_stockout_saved / Q_van` (or urgency-weighted CCS reload utility at `I^t=1`), `(12) valid_mask[j]`.
   - Concatenated as `x_dyn_act [N_total, 32] = [x_node_dyn (20) || a_feat (12)]` so per-step ingestion is a **single BLAS GEMM** (`32 -> d`).
   - **Non-Aliased Context Vector (`x_ctx [35]`):** `14D` active van state (`coords [2]`, `van_full[k,0..3]/Q [4]`, `van_empty[k,0..3]/Q [4]`, `van_soc`, `van_clock_est/1440`, `van_active_time_est/1440`, `is_active=1`) + `14D` fleet mean state + **`7D` Non-Aliased Temporal Vector**: `[tau/H, sin(2*pi*tau/H), cos(2*pi*tau/H), p_buy_norm, 1(p_sell>=0.18), f_rush_norm, (1440 - van_clock_est)/1440]` (`Orfanoudakis et al., 2025` Eq. 8; `Orfanoudakis et al., 2026` Eq. 10).
3. **External Reward Normalization & Optional Annealed Telescoping Shaping (`src_v2/wrappers.py`):**
   - **Strict Evaluation Purity:** All validation, test, and reported metrics use **100% raw unshaped `src/mdp_env.py` Eq. 3-15 cumulative cost**.
   - During training of TD/value methods (Candidates A & C), an optional algebraic telescoping shaping term $F(s_t, s_{t+1}) = \beta_{\text{sh}}(\text{iter}) \cdot (\gamma \Phi(s_{t+1}) - \Phi(s_t))$ with $\Phi(s_{\text{term}}) = 0$ and $\Phi(s) = w_1 \sum_{j,c} \min(\text{bss\_full}[j,c], \bar{D}^{(1\text{h})}_{j,c}) + w_2 \sum_{k,c} n_{\text{full}}[k,c]$ telescopes identically to $-\beta_{\text{sh}} \Phi(s_0)$ over any complete episode (invariant to actions!) and anneals $\beta_{\text{sh}}: 1 \to 0$ over the second half of training so convergence optimizes the exact unshaped SMDP objective. (Inspired by auxiliary reward stabilization in `Maity & Sarkar, 2025` Table 8 and `Sun & Pei, 2025` Eq. 30, without distorting optimal siting/routing.)

---

### 3.1 Candidate A: `FAG-HeteroMPNN + Decoupled GraphPPO` *(On-Policy Message-Passing Actor-Critic)*

#### (1) Literature Derivation
Candidate A directly synthesizes our corpus's strongest on-policy stochastic EV-SMDP and integrated inventory-routing papers:
- **`Orfanoudakis et al. (2026)` (`GraphPPO`, Eqs. 10–27, Tables 3–5):** Proved that representing an event-driven continuous-time EV-truck SMDP with a directed-edge **Heterogeneous MPNN** (no `InstanceNorm1d`, per-node-type pooling `Eq. 21`) paired with a **Feasible Action Graph `G_t^A`** (`Eqs. 17, 22–23`) carrying per-action lookahead `[type(a), b_hat(a), t_hat(a)]` beats mathematical optimization in `84.0%` (`50T3S`) and `78.5%` (`100T3S`) of stochastic scenarios and prevents flat MaskPPO collapse (`2.0%` win rate at `100T3S`).
- **`Lu et al. (2025)` (`MTPPO`, Eqs. 19–37, Tables 4–6):** Proved that dual task-specific actor heads (replenishment vs routing) over a 3-layer GNN beat decoupled single-task PPO at every scale (`20–100` retailers, `-6.18%` total cost vs GA).
- **`Yan et al. (2025)` (`GDRL`, Eqs. 12–16) & `Maity & Sarkar (2025)` (Eq. 14, Table 7):** Validated kNN sparse edge-conditioned message passing and attention-weighted global pooling (`-5.4%` energy vs mean pooling).
- **`Orfanoudakis et al. (2025)` (Eq. 8), `Hasturk et al. (2025)` (App. A), `Hu et al. (2026)` (4-class tracking), & `Huang & Ontañón (2022)` `[UNVERIFIED / NO ACCESS TO PDF IN DRIVE]` *(secondary via Master Log `#122` & `Ch2B`/`Ch3`)*:** Validated full `(sin, cos)` time encoding, strict hard masking (`M = -1e8`) over soft penalties, and explicit 4-class non-substitutable battery representations.

*Why it fits Mode 4 LIRP better than `v1`:* Replaces `v1`'s coordinate-only, `InstanceNorm1d`-collapsed shared encoder with edge-conditioned message passing, explicit Feasible Action Graph lookahead (`G_t^A`), and **100% decoupled Actor and Critic networks**—eliminating the `118×` critic gradient hijacking of `proj_van` while preserving Ch. 3's exact Maskable PPO + PID-Lagrangian training pipeline. *(Rule 3 transparency note: Candidate A uses a Graph MPNN + Attention-Pooling + Valid-Action Interaction backbone rather than multi-head Transformer self-attention, providing an unbiased inductive-bias comparison against Candidate B's Graph Transformer.)*

#### (2) Complete Architecture, Tensor Flow & Exact Verified Parameter Math (`d = 64`, `C_e = 4` Edge Kernels)

```mermaid
flowchart LR
    S["Static Episode Inputs (t=0 cache): x_ccs_s(6), x_bss_s(8), e_full(N,N,4), knn_mask"] --> SE["Actor Static Edge-Kernel + L1 Edge-MPNN (cached once)"]
    D["Per-Step Inputs: x_dyn_act(N,32), a_feat(N,12), x_ctx(35)"] --> DM["L2 Dynamic Multi-Kernel Edge-MPNN (d=64, feature LayerNorm)"]
    SE --> DM
    DM --> AP["Per-Type Attention Pooling (CCS, BSS) -> z_actor(64)"]
    DM --> FAG["Feasible Action Graph G_t^A (valid-set relative msg + a_feat)"]
    AP --> SW["Dual-Phase Query Switch: q_loc(I=1) vs q_route(I=0)"]
    FAG --> SC["Bilinear + Action Bias + 10*tanh + 6-Rule Hard Mask (-1e8)"]
    SW --> SC
    D --> CR["FULLY DECOUPLED Critic Network (own L1 Edge-MPNN + AttnPool + MLP -> V(s))"]
    S --> CR
```

- **Static-Once Edge-Kernel & L1 Hetero-MPNN (cached at `t = 0`):** `edge_kernel(e_full)` maps `[d_ij, t_nom, e_nom, grade]` into `C_e = 4` masked-softmax edge-basis matrices $A_{\text{edge}} \in \mathbb{R}^{B \times 4 \times N \times N}$ over kNN neighbors; L1 propagates static CCS/BSS geometry once: $H_{\text{stat}} = \text{LayerNorm}(H_0 + \text{SiLU}(W_{\text{self}} H_0 + W_{\text{ch}} \text{Concat}_{r=1}^4(A^{(r)}_{\text{edge}} H_0)))$.
- **Per-Step L2 Dynamic Edge-MPNN + Attention Pooling:** Fuses $H_{\text{stat}} + \text{proj\_dyn\_act}(x_{\text{dyn\_act}})$ through L2 `FastEdgeMPNNLayer` (`LayerNorm` on feature axis only—zero node-axis collapse!), then computes attention-weighted CCS & BSS summaries $z_c, z_b$ (`Maity & Sarkar, 2025` Eq. 14) and $z = \text{SiLU}(W_z[z_c; z_b; h_{\text{ctx}}])$.
- **Feasible Action Graph (`G_t^A`):** Each node fuses $[h_j; \bar{h}_{\text{valid}}; a_{\text{feat},j}]$ (comparing every candidate explicitly against the mean of currently *valid* actions!) via $h^A_j = h_j + \text{SiLU}(W_{\text{act}}[h_j; \bar{h}_{\text{valid}}; a_{\text{feat},j}])$.
- **Dual-Phase Actor Heads & Hard Mask:** Phase $I^t = 1$ uses $q_{\text{loc}}([z; h_{\text{ctx}}])$ with $(k_{\text{loc}}, b_{\text{loc}})$; Phase $I^t = 0$ uses $q_{\text{route}}([z; h_{\text{orig}}; h_{\text{cur}}; h_{\text{ctx}}])$ with $(k_{\text{route}}, b_{\text{route}})$, clipped via `10 * tanh` and masked with `M = -1e8` (`fast_argmax` at test time).
- **Completely Decoupled Critic Network (`0` Shared Parameters):** Separate L1 `FastEdgeMPNNLayer`, separate per-type attention pooling, and `v_mlp(260 -> 128 -> 64 -> 1)` receiving `[z_c, z_b, h_mean, h_ctx, 4 global summary scalars (bss_fill, ccs_F, frac_ccs_open, stage_I)]` trained with **Running Return Normalization** (standardizing targets online) + Huber loss (`beta = 1.0`).
- **RL Algorithm:** Masked GraphPPO (`clip_eps = 0.2`, `ppo_epochs = 4`, `mini_batch_size = 64`, `target_kl = 0.03`, separate Actor `lr = 3e-4` & Critic `lr = 1e-3`, separate advantage normalization for `stage_I == 1` vs `stage_I == 0` so siting updates are not drowned by 4× more routing steps, `gamma = 0.995` vs `1.0` ablation, annealed telescoping shaping, PID-Lagrangian preserved intact).

**Exact Verified Layer-by-Layer Parameter Count (`170,159` Total — PyTorch-Verified):**

| Submodule | Candidate A — Actor (`d = 64`) | Exact Params | Candidate A — Critic (`d = 64`) | Exact Params |
|---|---:|---:|---:|---:|
| Static projections (`proj_ccs_s 6->64`, `proj_bss_s 8->64`) | `448 + 576` | `1,024` | `448 + 576` | `1,024` |
| Static edge kernel (`4 -> 16 -> 4`) | `80 + 68` | `148` | `80 + 68` | `148` |
| Dynamic & context projections (`32->64`, `35->64`) | `2,112 + 2,304` | `4,416` | `2,112 + 2,304` | `4,416` |
| Edge-MPNN layers (`w_ch 256->64`, `w_self 64->64`, `LN 64` = `20,736`/L) | `2 × 20,736` (`L1 static + L2 dyn`) | `41,472` | `1 × 20,736` (`L1`) | `20,736` |
| Attention pooling (`64->2`) + `proj_z (192->64)` | `130 + 12,352` | `12,482` | `130` *(pool only)* | `130` |
| Action Graph `G_t^A` (`act_msg 140->64`) | `9,024` | `9,024` | — | `0` |
| Dual-phase Actor heads (`q_loc 128->64`, `q_route 256->64`, `k_loc/k_route`, `b_loc/b_route`) | `8,256 + 16,448 + 2×4,160 + 2×65` | `33,154` | — | `0` |
| Decoupled Critic MLP (`260->128 + LN128 + 128->64 + 64->1`) | — | `0` | `33,408 + 256 + 8,256 + 65` | `41,985` |
| **Total Trainable Parameters** | **Actor** | **`101,720`** | **Critic** | **`68,439`** |
| **Combined Candidate A Total** | | | **Actor + Critic (`3.08×` smaller than `v1`)** | **`170,159`** |

#### (3) Feasibility Profile & Risk Mitigation
- **GTX 1650 (4 GB VRAM) Budget:** Weights + grads + Adam states = **`2.72 MB`**. Minibatch `B = 64` activations (`N = 23..108`) = `~15–110 MB`; rollout buffer stored in CPU RAM (`~40 MB`) and streamed per minibatch -> **Peak VRAM `~420 MB` (`small`) / `~580 MB` (`large`)** (`< 2.5 GB` ceiling by `> 4×`).
- **Verified Inference Latency (`fast_argmax`, `inference_mode`):** Empirically measured on this CPU (1-thread, uncompiled eager): **`174.1 ms`** (`small`, 300 steps; `105 ms` at 181 steps), `247.7 ms` (`medium`, 400 steps), `463.9 ms` (`large`, 600 steps). With `B = 1` 2D tensor fast-path or `torch.compile` / GPU fused kernels, expected latency drops to **`~95–120 ms` (`< 0.15 s`)**.
- **Training Wall-Time Estimate:** `toy` sanity gate (120 iters × 4 eps ≈ 480 eps): `~1.5–2.2 min` on GTX 1650 (CUDA). `small` multi-instance training (300 iters × 8 eps = 2,400 eps): `~22–32 min` on Colab T4 (`~40–55 min` on GTX 1650).
- **Key Risks & Mitigations:** (1) *On-policy sample efficiency ceiling* on `small` -> mitigate with `4`-worker parallel rollout collection + annealed telescoping shaping + `gamma = 0.995` ablation. (2) *Residual critic variance across `$3,421` city spread* -> mitigate with Running Return Normalization + decoupled higher critic LR (`1e-3`).

---

### 3.2 Candidate B (`#1 Pick`): `StaticEdgeGT + Dynamic SRU-Pointer + CRN Multi-Trajectory REINFORCE` *(Critic-Free Policy Gradient)*

#### (1) Literature Derivation
Candidate B unites the exact consensus paradigm across **every joint siting-routing and fast multi-depot EV Transformer paper** verified in our `#4` corpus:
- **`Miao et al. (2026)` (`DRLHQ`, Eqs. 15–32):** Static-once Transformer encoder with separate depot/customer projections (including capacity/CapEx ratio features), unified endogenous stage switch $I^t \in \{0, 1\}$, dual-phase heterogeneous query $Q_t = q_t^L I^t + q_t^R (1 - I^t)$ conditioning $q_t^L$ on the **subtour summary** $h_{\text{sub}}$ (not a collapsed global mean!), `10 * tanh` pointer, and **critic-free multi-trajectory REINFORCE** with shared baseline `Eq. 32` (`1.60%` greedy / `0.80%` aug gap on CLRP100 vs `28.17%` AM-W; `0.72%` aug on CLRP20).
- **`Huang et al. (2025)` (`2E-LRP`, Eqs. 30–51, Table 4 & Fig. 6):** Proved on two-echelon LRP that adding a **Simple Recurrent Unit (SRU)** context gate (`Eqs. 42–45`) + **dual stage-specific linear projections** (`Eq. 46`) + **multi-start trajectories forced across candidate facilities** with shared mean baseline (`Eqs. 50–51`, Alg. 1) prevents training instability, trains in `2.5–25 min`, solves `N = 30..100` in `0.15–1.25 s`, and matches/beats BKS on 10/12 Prodhon instances.
- **`Guan et al. (2026)` (`DTM-MDVRP/DMDVRP`, Eqs. 3–16):** Proved that fusing road travel-time edge features into a compact static-once Transformer encoder + lightweight per-step **Dynamic Feature Embedding Module** cuts optimality gap from `18.98%` to `6.03%`, lowers dynamic cost `12.21%–24.98%`, and achieves **`0.03–0.04 s` greedy inference** on `C20-D2-V2`.
- **`Lu et al. (2026)` (`HCMA`, Alg. 1), `Sun & Pei (2025)` (`DRL-2ECVRP`, Eqs. 44–47), & `Sun et al. (2025)` (`HAMEDA`, Eqs. 15–35):** Reinforced static-once encoding + critic-free multi-trajectory shared-baseline REINFORCE + entropy regularization (`Lu 2026` Alg. 1) for sub-second inference (`<= 0.3 s` at `N = 100`).
- *(Secondary-source foundation note: `Kool et al., 2019` and `Kwon et al., 2020` `[UNVERIFIED / NO ACCESS TO PDF IN DRIVE]` — referenced strictly via `lit_master_log.xlsx` #125–#126 and `Ch2B`/`Ch3` for foundational AM/POMO baseline lineage.)*

*Why it fits Mode 4 LIRP better than `v1`:* `Ch3 §3-4-0` originally rejected multi-trajectory shared baselines assuming SMDP stochasticity breaks POMO. **Common Random Numbers (CRN)** completely solves that objection: during training, we clone the exact instance **and** fix the RNG seed of the realized `U_Gamma`/stochastic travel-energy shocks across `M = 8` parallel rollouts on that episode! All `M = 8` trajectories experience the *exact same city and exogenous shocks*, so cross-instance variance (`$3,421` std) cancels **100% identically** in the Leave-One-Out shared baseline—**completely eliminating the critic (`0` critic params, `0` bootstrapping spiral, `0` `proj_van` hijacking!)** while giving **exact undiluted $\gamma = 1.0$ credit** directly to `$450` CCS siting decisions!

#### (2) Complete Architecture, Tensor Flow & Exact Verified Parameter Math (`d = 96`, `L = 2`, `H = 4`, `d_ff = 192`, Critic-Free)

```mermaid
flowchart LR
    S["Static Inputs (t=0 ONLY): x_ccs_s(6), x_bss_s(8), e_full(N,N,4), e_mean_out(N,4)"] --> GT["Static-Once 2L Pre-LN Edge-Biased Graph Transformer (d=96, H=4, d_ff=192, feature LayerNorm)"]
    GT --> HC["Cached H_stat_proj(N,96) & h_bar_stat(96)"]
    D["Per-Step Inputs: x_dyn_act(N,32), a_feat(N,12), x_ctx(35)"] --> FUS["Dynamic Candidate Fusion: h_cand = SiLU(H_stat_proj + W_dyn x_dyn_act)"]
    HC --> FUS
    FUS --> SRU["Per-Van SRU Context Gate (Huang 2025 Eqs. 42-45): c_{k,t}, h_sru"]
    SRU --> QSW["Dual-Phase Query Switch: q_loc(I=1) vs q_route(I=0)"]
    HC --> QSW
    QSW --> GL["Masked Cross-Attention Glimpse over Valid Candidates -> q_final"]
    FUS --> GL
    GL --> PTR["Single-Head Pointer + Act Bias + 10*tanh + 6-Rule Hard Mask (-1e8)"]
```

- **Static-Once 2-Layer Pre-LN Edge-Biased Graph Transformer (`t = 0` only):**
  - Initial node tokens combine type-specific static projections with mean outgoing road-edge embeddings (`Guan et al., 2026` Eqs. 3–4): $H^{(0)} = [\text{proj\_ccs\_s}(x_{\text{ccs},s}); \text{proj\_bss\_s}(x_{\text{bss},s})] + \text{proj\_edge\_node}(\bar{e}_{\text{out}})$.
  - `proj_edge_bias(e_full)` maps pairwise `[d_ij, t_nom, e_nom, grade]` into per-head additive attention biases $B_{\text{edge}} \in \mathbb{R}^{B \times 4 \times N \times N}$, injected into Pre-LN multi-head self-attention (`feature LayerNorm(96)`—zero `InstanceNorm1d`!):
    $$\text{Attn}^{(h)}(X) = \text{softmax}\left(\frac{Q^{(h)} (K^{(h)})^\top}{\sqrt{d_h}} + B_{\text{edge}}^{(h)}\right) V^{(h)}$$
  - Precomputes `H_stat_proj = stat_proj(H^(2))` and `h_bar_stat = H^(2).mean(dim=1)` **ONCE per episode**!
- **Per-Step Lightweight Dynamic SRU + Cross-Attention Pointer Decoder (`< 0.44 ms/step` eager CPU):**
  - `h_cand = SiLU(H_stat_proj + proj_dyn_act(x_dyn_act))` (`1` fused GEMM ingesting 20D dynamic inventory/urgency + 12D lookahead!).
  - **Per-Van SRU Gate (`Huang et al., 2025` Eqs. 42–45):** Maintains per-van cell memory $c_{k,t} \in \mathbb{R}^{96}$ across each subtour (resetting or carrying subtour summary $h_{\text{sru}}$ into $q_{\text{loc}}$, directly fulfilling `Miao et al., 2026` Eq. 22!):
    $$[ \tilde{x}_t, f_g, r_g ] = W_{\text{sru}} u_t, \quad f_t = \sigma(f_g + v_f \odot c_{k,t-1}), \quad r_t = \sigma(r_g + v_r \odot c_{k,t-1})$$
    $$c_{k,t} = f_t \odot c_{k,t-1} + (1 - f_t) \odot \tilde{x}_t, \quad h_{\text{sru}} = r_t \odot \tanh(c_{k,t}) + (1 - r_t) \odot u_t$$
  - **Dual-Phase Query Switch:** $q_{\text{loc}}([h_{\text{bar,stat}}; h_{\text{bar,dyn}}; h_{\text{sru}}; h_{\text{ctx}}])$ when $I^t = 1$; $q_{\text{route}}([h_{\text{bar,dyn}}; h_{\text{orig}}; h_{\text{cur}}; h_{\text{sru}}; h_{\text{ctx}}])$ when $I^t = 0$.
  - **Valid-Masked Cross-Attention Glimpse + `10 * tanh` Pointer:** Attends `q_t` over valid candidates via `glimpse_k(h_cand)` -> `q_final = q_t + sum_j alpha_j h_cand_j`, then scores $l_j = 10 \tanh\big(\langle W_{\text{ptr}} h_{\text{cand},j}, q_{\text{final}}\rangle / \sqrt{96} + w_a^\top a_{\text{feat},j} + b_a\big)$ followed by exact 6-rule hard mask `M = -1e8`.
- **RL Algorithm — Critic-Free CRN Leave-One-Out Multi-Trajectory REINFORCE (with Optional Clipped Ratio Reuse):**
  - For each training city instance $s$, fix the exogenous realization seed (CRN) and roll out **`M = 8` parallel trajectories** $\{\tau^{(1)}, \dots, \tau^{(8)}\}$. On `small` (`N_ccs = 3`), force diverse initial CCS choices at `t = 0` across trajectories (`C0, C1, C2` cycling per `Huang et al., 2025` Alg. 1) so every candidate CCS is directly compared on identical 24h demand!
  - Compute the strictly unbiased **Leave-One-Out CRN Baseline** and standardized group advantage (using exact unshaped episodic cost $R(\tau^{(m)}) = -\text{CumCost}(\tau^{(m)})$, $\gamma = 1.0$ exact!):
    $$b_{-m}(s) = \frac{1}{M - 1} \sum_{j \ne m} R(\tau^{(j)}), \qquad A^{(m)} = \frac{R(\tau^{(m)}) - b_{-m}(s)}{\text{std}_j\big(R(\tau^{(j)})\big) + 10^{-6}}$$
  - Policy gradient update with entropy regularization (`Lu et al., 2026` Alg. 1; `c_ent = 0.01 -> 0.002` cosine decay) and optional `K = 2` PPO-style clipped importance-ratio inner epochs (`clip_eps = 0.2`, `target_kl = 0.03`) to extract 2× gradient efficiency per CRN batch without introducing any critic!
  - **Zero-Edit PID-Lagrangian Compatibility:** Because `src/mdp_env.py` already includes $-C_{\text{PID}}$ inside $R_t$, $R(\tau^{(m)})$ automatically optimizes fleet workload fairness $\sigma(t) \le 0.15$.

**Exact Verified Layer-by-Layer Parameter Count (`297,569` Total — PyTorch-Verified):**

| Submodule (Candidate B, `d = 96`, `H = 4`, `d_ff = 192`) | Tensor Dimensions / Formula | Exact Params |
|---|---|---:|
| Static CCS & BSS projections (`proj_ccs_s 6->96`, `proj_bss_s 8->96`) | `(6×96+96) + (8×96+96)` | `1,536` |
| Static edge projections (`proj_edge_node 4->96`, `proj_edge_bias 4->16->4`) | `480 + (80 + 68)` | `628` |
| `2x EdgeBiasedGTLayer` (each: `2×LN96=384`, `qkv 96->288=27,936`, `out 96->96=9,312`, `FFN 96->192->96=37,152` = `74,784`/L) | `2 × 74,784` | `149,568` |
| Static-to-candidate cache projection (`stat_proj 96->96`) | `96×96 + 96` | `9,312` |
| Per-step dynamic & context projections (`proj_dyn_act 32->96`, `proj_ctx 35->96`) | `3,168 + 3,456` | `6,624` |
| Per-van SRU context gate (`sru_proj 96->288`, peepholes `sru_vf 96`, `sru_vr 96`) | `27,936 + 96 + 96` | `28,128` |
| Dual-phase heterogeneous queries (`q_loc 384->96`, `q_route 480->96`) | `36,960 + 46,176` | `83,136` |
| Cross-attention glimpse & pointer (`glimpse_k 96->96`, `ptr_k 96->96`, `act_bias 12->1`) | `9,312 + 9,312 + 13` | `18,637` |
| Critic Network | **NONE (100% Critic-Free)** | **`0`** |
| **Total Trainable Parameters (`1.76×` smaller than `v1`)** | **Policy Only** | **`297,569`** |

#### (3) Feasibility Profile & Risk Mitigation
- **GTX 1650 (4 GB VRAM) Budget:** Weights + grads + Adam states = **`4.76 MB`**. Static encoding on `B_inst = 4` (`N = 108`) takes `~12 MB`; decoder BPTT over `B_traj = 8` trajectories (`T = 350, N = 23` on `small`) takes `~110 MB` (or gradient accumulation `B_traj = 2` on `large` `N = 108, T = 600` takes `~390 MB`) -> **Peak VRAM `~480 MB` (`small`) / `~780 MB` (`large`)** (`< 2.5 GB` ceiling by `> 3.2×`).
- **Verified Inference Latency (`fast_argmax`, `inference_mode`):** Empirically measured on this CPU (1-thread, uncompiled eager): **`130.7 ms` (`0.131 s`) on `small` (300 steps)** — **clears `< 0.15 s` out of the box without compilation!** `181.9 ms` on `medium` (400 steps), `303.5 ms` on `large` (600 steps) (`12.0×` faster than `v2` on Colab T4!).
- **Training Wall-Time Estimate:** `toy` sanity gate (`100` updates × `M = 8` CRN rollouts = 800 eps, parallelized 4-way env stepping): **`~1.5–2.3 min`** on GTX 1650! `small` multi-instance (`250` updates × `B_inst = 2 × M = 8` = 4,000 eps): `~25–38 min` on Colab T4.
- **Key Risks & Mitigations:** (1) *Coarse intra-episode credit assignment* over 300-step trajectories -> mitigate via **causal return-to-go weighting** (or time-aligned CRN baseline $b_{-m}(\tau)$ computed from the other `M - 1` trajectories' realized cost after macro-step $\tau$, keeping 0 learned critic params!) + `K = 2` clipped-ratio reuse + explicit `12D` action-lookahead features that give every step rich local gradient signal. (2) *Degenerate zero-variance CRN batches* late in training -> mitigate by keeping mild temperature/entropy exploration during training rollouts (`c_ent > 0`, forced diverse `t = 0` CCS starts on `2` of the `M = 8` trajectories).

---

### 3.3 Candidate C (`#2 Pick`): `ResEdgeGCN + Sigmoid-Gated GAT + Dual-Timescale Masked Discrete-SAC` *(Off-Policy Max-Entropy Action-Value RL)*

#### (1) Literature Derivation
Candidate C directly addresses the **on-policy sample-efficiency bottleneck** documented across five independent empirical studies in our `#4` verified corpus:
- **`Maity & Sarkar (2025)` (`DQN-GCN`, Eqs. 9–17, Tables 4, 7, 9):** Proved that an off-policy **Residual GCN on an energy-weighted adjacency matrix** + **Attention-Based Global Sum Pooling** beats on-policy **PPO by `29.9%` lower energy** (`182.7` vs `318.2 kWh` on EMA-50), beats Euclidean DRL-Transformer by **`24.6%`** (Table 4), and attention pooling beats mean pooling by **`5.4%`** (Table 7).
- **`Orfanoudakis et al. (2025)` (`EV-GNN`, Fig. 5, Table 2):** Proved that off-policy **SAC/TD3** over a dynamic EV graph outperforms on-policy PPO/TRPO by **`~3×` reward** in multi-discrete EV control while cutting actor parameters `11×` vs MLP SAC.
- **`Shahbazian et al. (2025)` (`PDDQNVNS`, Table 3 & Fig. 4a):** Proved that **Prioritized Dueling Double DQN (PDDQN)** dramatically outperforms on-policy/standard Actor-Critic on multi-depot EVRPTW (`21.69` vs `68.27`).
- **`Li et al. (2025)` (`HDRLITF`, Eqs. 6–13, Algs. 2–3):** Introduced **Sigmoid Residual Gating** `(1 - sigma(z)) * z + sigma(z) * r` (`Eq. 11`) replacing `Add&Norm` completely (zero normalization collapse!) inside an edge-aware multi-head GAT (`0.281 s` at `N = 1,000`).
- **`Zhang et al. (2025)` (`GAT-H-MADDPG-MTL`, Eqs. 23–45, Sec. 6):** Proved on a 60-BSS Nanjing network that **off-policy dual-timescale macro/micro hierarchical RL** coupled via **Dynamic Multi-Task Loss Weighting (`MTL-DW`)** outperforms hierarchical on-policy **`GAT-H-MAPPO`** (`94.9%` swap success, `0.49 h` vs `2.3 h` queue time).
- **`Kadyrov et al. (2025)` (`GNN-DRL-CW`, Tables 3–6):** Proved that under a tight **Google Colab T4** budget, vanilla RL trails simple heuristics unless warm-started/guided by domain priors—motivating our **optional, strictly ablatable Stage-1 Behavior-Cloning (BC) warm-start** (`< 60 s`) followed by Stage-2 off-policy RL fine-tuning!

#### (2) Complete Architecture, Tensor Flow & Exact Verified Parameter Math (`d = 64`, `H = 2` GAT Heads)

```mermaid
flowchart LR
    S["Static Inputs (t=0): x_ccs_s(6), x_bss_s(8), A_et(N,N), e_full(N,N,4)"] --> L1["L1 Static-Once Energy/Time Residual GCN + Sigmoid Gate (Maity 2025 + Li 2025)"]
    D["Per-Step Inputs: x_dyn_act(N,32), a_feat(N,12), x_ctx(35)"] --> L2["L2 Dynamic Sigmoid-Gated 2-Head Edge-GAT (zero Norm layers!)"]
    L1 --> L2
    L2 --> AP["Per-Type Attention Sum Pooling (CCS, BSS) -> z_t(64)"]
    AP --> ACT["Actor Network (84k): Dual-Timescale Macro(I=1) / Micro(I=0) Masked Policy"]
    L2 --> ACT
    D --> Q12["Twin Decoupled Dueling Q-Critics Q1, Q2 (2x109k + EMA targets): Masked V_phase(s) + A_phase(s,a)"]
    S --> Q12
    Q12 --> PER["Dual-Timescale PER Replay: Macro Subtour Buffer + Micro 5-Step Buffer + MTL-DW"]
    ACT --> PER
```

- **Shared Structural Blueprint (`SigmoidGatedResEdgeGAT`, instantiated independently for Actor, `Q1`, `Q2`, and frozen EMA targets $\bar{Q}_1, \bar{Q}_2$ — ZERO gradient interference!):**
  - **L1 (Static-Once at `t = 0`):** Energy/time-weighted Residual GCN (`Maity & Sarkar, 2025` Eqs. 10–12) on normalized inverse travel/energy adjacency $A_{\text{et}}$ + **Sigmoid Residual Gate** (`Li et al., 2025` Eq. 11):
    $$H^{(1)}_{\text{raw}} = \text{SiLU}(A_{\text{et}} H^{(0)} W_{\text{nbr}} + H^{(0)} W_{\text{self}}), \quad g_1 = \sigma(W_{g1}[H^{(1)}_{\text{raw}}; H^{(0)}]), \quad H^{(1)} = (1 - g_1) \odot H^{(1)}_{\text{raw}} + g_1 \odot H^{(0)}$$
  - **L2 (Per-Step Dynamic):** Edge-conditioned 2-head GAT over kNN neighbors using precomputed `e_att = gat_e(e_full)`, followed by a second Sigmoid Residual Gate $g_2$ and **Per-Type Attention Sum Pooling** (`Maity & Sarkar, 2025` Eq. 14). **Zero `InstanceNorm1d`, zero `BatchNorm`, zero `LayerNorm`**!
- **Masked Dueling Twin Q-Critics (Strictly Zero Invalid Q Leakage!):**  
  For both Macro (`I^t = 1`) and Micro (`I^t = 0`) heads, invalid actions are excluded from the Dueling advantage mean:
  $$Q_i(s, a) = V_{\text{phase}}(s) + A_{\text{phase}}(s, a) - \frac{1}{|\mathcal{A}_{\text{valid}}(s)|} \sum_{a' \in \mathcal{A}_{\text{valid}}(s)} A_{\text{phase}}(s, a'), \qquad \forall a \in \mathcal{A}_{\text{valid}}(s)$$
- **RL Algorithm — Dual-Timescale Masked Discrete-SAC + PER + `n`-Step + MTL-DW:**
  - **Exact Masked Soft-Bellman Backup (Zero Sampling Variance):**
    $$V_{\text{soft}}(s') = \sum_{a' \in \mathcal{A}_{\text{valid}}(s')} \pi_\theta(a' \mid s') \Big( \min_{i \in \{1,2\}} \bar{Q}_{\bar{\phi}_i}(s', a') - \alpha_{\text{phase}} \log \pi_\theta(a' \mid s') \Big)$$
  - **Exact Masked Policy Objective:** $\mathcal{L}_\pi = \mathbb{E}_{s \sim \mathcal{D}} \Big[\sum_{a \in \mathcal{A}_{\text{valid}}(s)} \pi_\theta(a \mid s) \big(\alpha_{\text{phase}} \log \pi_\theta(a \mid s) - \min_{i} Q_{\phi_i}(s, a)\big)\Big]$ with separate automatic entropy temperatures $\alpha_{\text{macro}}, \alpha_{\text{micro}}$ targeting $\kappa \cdot \log |\mathcal{A}_{\text{valid}}(s)|$ (`kappa = 0.35 -> 0.10`), preventing premature collapse when $|\mathcal{A}_{\text{valid}}|$ varies between `1` and `21`!
  - **Dual-Timescale Experience Replay (Solves `$450` CapEx Horizon Dilution!):**
    - *Micro Buffer (`D_micro`, 50k transitions):* Stores routing transitions (`I^t = 0`) with **`n = 5`-step TD returns** ($\gamma_{\text{micro}} = 0.995$) and Prioritized Experience Replay (PER, $\alpha_{\text{PER}} = 0.6$, IS $\beta: 0.4 \to 1.0$).
    - *Macro Buffer (`D_macro`, 15k transitions):* Aggregates total realized subtour rewards from each siting decision `I^t = 1` until the active van's next siting decision `I^{t'} = 1` (~15–40 macro steps/episode, $\gamma_{\text{macro}} = 0.99$ or `1.0`!), giving direct, undiluted credit for `$450` CCS opening and reload-hub selection!
    - Macro & Micro losses are balanced via **Dynamic Multi-Task Loss Weighting (`MTL-DW`, `Zhang et al., 2025` Eqs. 42–45)**; target networks update via EMA ($\tau_{\text{EMA}} = 0.005$); Huber TD loss (`beta = 1.0`) + gradient clipping (`max_norm = 1.0`).
  - **Optional Ablatable Stage-1 BC Warm-Start (`Kadyrov et al., 2025`):** 30-second supervised cross-entropy warm-start on `SharpUrgency` trajectories (with conservative Q-value pre-training so initial Q matches policy) — strictly evaluated as **both** `Candidate C (Scratch)` and `Candidate C (+BC)` in Phase 2 so we prove Stage-2 off-policy RL genuinely surpasses the teacher!

**Exact Verified Layer-by-Layer Parameter Count (`302,838` Trainable + `218,448` EMA Targets — PyTorch-Verified):**

| Submodule (Candidate C, `d = 64`, `H = 2`) | Actor (`pi_theta`) | `Q1` (`Q_phi1`) | `Q2` (`Q_phi2`) |
|---|---:|---:|---:|
| `SigmoidGatedResEdgeGAT` (`proj_ccs/bss 1,024`, `gcn_nbr/self 8,320`, `gate1 8,256`, `proj_dyn/ctx 4,416`, `gat_w/e/a/out 8,458`, `gate2 8,256`, `attn_pool+proj_z 12,482`) | `51,212` | `51,212` | `51,212` |
| Dual-Timescale Value heads (`v_macro 128->64->1 = 8,321`, `v_micro 256->64->1 = 16,513`) | `0` | `24,834` | `24,834` |
| Dual-Timescale Policy / Advantage heads (`q_macro 8,256`, `q_micro 16,448`, `k_macro/micro 8,320`, `b_macro/micro 154`) | `33,178` | `33,178` | `33,178` |
| **Per-Network Trainable Total** | **`84,390`** | **`109,224`** | **`109,224`** |
| **Combined Trainable Total** (`+ 218,448` frozen EMA targets $\bar{Q}_1, \bar{Q}_2$) | | | **`302,838`** |

#### (3) Feasibility Profile & Risk Mitigation
- **GTX 1650 (4 GB VRAM) Budget:** All 5 networks (`521,286` weights fp32) + grads + Adam states = **`5.72 MB`**. Replay buffers (`50k` micro + `15k` macro) store `x_dyn_act` in `float16` indexed by cached `inst_id` in CPU RAM (`~220 MB` CPU RAM, `0 MB` persistent VRAM). Minibatch `B = 64` forward/backward across Actor + Q1/Q2 + Target Q1/Q2 = `~180 MB` (`small`) / `~420 MB` (`large`) -> **Peak VRAM `~520 MB` (`small`) / `~820 MB` (`large`)** (`< 2.5 GB` ceiling by `> 3×`).
- **Verified Inference Latency (`Actor` only, `fast_argmax`, `inference_mode`):** Empirically measured on this CPU (1-thread, uncompiled eager): **`171.6 ms`** (`small`, 300 steps; `103 ms` at 181 steps), `263.0 ms` (`medium`, 400 steps), `489.5 ms` (`large`, 600 steps). With `B = 1` 2D fast-path or `torch.compile`, expected latency drops to **`~95–115 ms` (`< 0.15 s`)**.
- **Training Wall-Time Estimate:** `toy` sanity gate (`400` episodes + `4` gradient steps/env step = `~12,000` updates @ `B = 64`): **`~1.8–2.6 min`** on GTX 1650! `small` multi-instance (`800–1,200` episodes, `50k–80k` gradient updates): `~20–35 min` on Colab T4 (`3–4×` fewer env episodes than on-policy methods!).
- **Key Risks & Mitigations:** (1) *Off-policy Q overestimation or divergence at $\gamma = 1.0$* -> mitigate via Twin Clipped Q (`min(Q1, Q2)`), EMA target smoothing (`tau = 0.005`), Huber loss, Running Reward Scaling, and `gamma_micro = 0.995` (while evaluating exact undiscounted cost). (2) *Stale static-graph indexing in replay buffer* -> store lightweight immutable `inst_id` integer references into a bounded LRU cache (`256` recent instances) so memory stays `< 300 MB` RAM with zero leaks.

---

## Section 4 — Exact / Strong Optimality Reference Plan on `toy`

Because `toy` (`N_ccs = 2, N_bss = 6, K = 2, Q_van = 6, H = 120`) is small enough to analyze rigorously yet retains **100% of Mode 4 SMDP physics** (continuous asynchronous `van_clock_min`, correlated Cholesky travel/energy shocks, nonlinear load-dependent SoC with regenerative braking & `5A` self-swap, and integer $\lfloor 0.25 C \rfloor$ 4-state CCS transitions), a single monolithic arc-level exact MILP requires $O(K N^2 T)$ integer variables with nonconvex energy and floor constraints and is intractable.

Instead, `#6` Task 4 directly verified a **provable Two-Sided Sandwich Bracket** using installed `SciPy 1.18.1` (`scipy.optimize.milp` / HiGHS) + exact oracle rollouts, giving Chapter 4 unambiguous optimality reference bounds on `toy` (`seeds 1000..1004`):

| Reference Tier | Solver / Method (Verified in `#6`) | Runtime / Seed | `U_Gamma` Mean Cost ($) | `U_Gamma` Mean SO | `U_Gamma` vs `decoupled` | `det` Mean Cost ($) | `det` Mean SO | `det` vs `decoupled` | Role in Evaluation |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Lower Bound (Relaxed Exact)** | **HiGHS 3-Subset `H=120` Flow-Relaxation LP** (`11,040` vars, `5,304` cons; exact global opt over `y in {(1,0),(0,1),(1,1)}`) | `4.77 s` (`U_Gamma`) / `6.12 s` (`det`) | `6,384.6` *(ex-grid; `~12.7k` w/ grid)* | **`336.1`** *(strict 0.75×: `287.6`)* | *(provable relaxed LB)* | `5,516.0` *(ex-grid; `~11.8k` w/ grid)* | **`278.3`** *(strict 0.75×: `224.5`)* | *(provable relaxed LB)* | Exact mathematical floor on irreducible stockouts & CapEx+travel |
| **Lower Bound (All-Integer Coarse)** | **HiGHS Coarse 2h (`H=12`) All-Integer Flow MILP** (`962` int vars, `350` cons via `scipy.optimize.milp`) | **`162.8 ms`** (`status = 0`, global OPT) | *(seed 1000: `SO_LB = 425.0`, `y=[1,0]`)* | `425.0` *(s=1000)* | *(tighter integer LB)* | — | — | — | Fast integer-flow lower bound confirming non-zero irreducible stockouts |
| **Strong Feasible Upper-Bound Oracle** | **`Hindsight24` Portfolio Oracle** (best of 24 siting/urgency configs) & **`FullRollout` Exact Lookahead** (`s=1000`: 224 rollouts) | `~0.5 s` (`Hindsight24`) / `47.7 s` (`FullRollout`) | **`$16,122.1`** *(s=1000 `FullRollout`: `$16,884.0` vs Dec `$18,720.9`)* | **`525.2`** *(s=1000: `588` vs `715`)* | **`+10.46%`** *(s=1000 `FullRollout`: **`+9.81%`**)* | **`$15,276.6`** | **`472.2`** | **`+10.96%`** | Tight feasible upper-bound oracle — target benchmark for DRL `v2`! |
| **Single-Pass Heuristic Upper Bound** | **`SharpUrgency(er=1.05)`** (exact class-match + urgency + early return + dynamic CCS) | `~0.02 s` | **`$16,366.7`** | `528.8` | **`+9.10%`** | **`$15,362.8`** | `473.8` | **`+10.46%`** | Non-learned urgency reference (DRL `v2` should match or beat!) |
| **Thesis Baselines** | `DecoupledSitingRouting` / `GreedyNearestNeighbor` | `~0.01 s` | `$18,005.9` / `$18,478.6` | `655.0` / `714.0` | `0.00%` / `-2.63%` | `$17,156.9` / `$17,671.8` | `605.0` / `656.0` | `0.00%` / `-3.00%` | Mandatory Ch. 4 baselines |
| **Failed `v1` / `v2` Zero-Shot** | `v1_best.pt` / `v2_best.pt` | `~0.6–1.5 s` | `$19,540.1` / `$20,146.7` | `800.8` / `863.4` | `-8.52%` / `-11.89%` | `$18,676.7` / `$19,431.8` | `747.0` / `805.4` | `-8.86%` / `-13.26%` | Historical failure floor |

**Implementation Plan for `src_v2/toy_oracle.py` (Post-Approval):** Provide a reproducible `toy` optimality benchmark script that computes (1) the HiGHS `H=120` 3-subset flow-relaxation LP lower bound (`~5 s/seed`), (2) the HiGHS coarse `H=12` integer MILP lower bound (`0.16 s/seed`), and (3) the `Hindsight24` + beam/rollout feasible upper-bound oracle on `toy` (`seeds 1000..1029`), reporting both **Relative Cost Reduction vs `decoupled`** and **Gap to `Hindsight24` Oracle (%)**!

---

## Section 5 — Overfit Sanity Gate (`< 3 min` on GTX 1650) & Phase 2–3 Evaluation Matrix

### 5.1 Mandatory Single-Instance Overfit Sanity Gate (Rule 4 — Prerequisite to Multi-Instance Training)

> **Critical Pre-Gate Setup Prerequisite:** Local `.venv` currently ships **`torch 2.15.0+cpu` (`cuda.is_available() == False`)** despite an available `NVIDIA GeForce GTX 1650 (4096 MiB, Driver 551.76, CUDA 12.4)`. Before executing the `< 3 min` GTX 1650 gate, we request user approval (Section 6) to install the CUDA 12.x PyTorch wheel (`>= 2.6.0`) in `.venv`.

- **Gate Environment:** Fixed single `toy` instance (`seed = 1000`), tested in **both** `deterministic_demand` (`det`) and `use_worst_case_gamma = True` (`U_Gamma`).
- **Exact Verified Reference Targets on `toy` `seed = 1000` (`U_Gamma`):**
  - `decoupled` = **`$18,720.9`** (`715` stockouts); `FullRollout` oracle = **`$16,884.0`** (`588` stockouts, `+9.81%`).
- **Pass / Fail Criteria (ALL 6 Must Pass Simultaneously for a Candidate to Advance):**
  1. **Beats BOTH Baselines with Margin:** Deterministic eval cost strictly `< min(cost_decoupled, cost_greedy)` on `toy seed=1000` (`U_Gamma` target **`<= $17,784`**, i.e., **`>= +5.0%` below `decoupled` `$18,720.9`**, stretch target approaching `FullRollout` **`$16,884`**).
  2. **Zero Physical / Constraint Violations:** `soc_violations == 0`, `constraint_violations == 0`, exact 4-state & global mass conservation (`Eq. 3-13`, `Eq. 3-13b`), `max_sigma_t <= 0.15`, `completion_rate == 1.0`.
  3. **Wall-Clock Budget:** Full training + evaluation completes in **`< 180 s` (`< 3 min`)** on local GTX 1650 (4 GB).
  4. **VRAM Budget:** `torch.cuda.max_memory_allocated()` + CUDA context strictly **`< 2.5 GB` (`2,560 MB`)**.
  5. **Inference Latency Budget:** Deterministic single-episode policy inference on `small` (`seed = 1000`, `~300 steps`) strictly **`< 0.15 s` (`150 ms`)**.
  6. **Gradient & Value Health Check:** `100%` finite, strictly nonzero actor gradients across all graph/edge layers (no `InstanceNorm1d` dead-encoder pathology!); for critic-based candidates (A & C), verified `R^2 > 0.70` on `toy` (no AM/PM aliasing spiral!).

### 5.2 Fair Phase 2–3 Head-to-Head Evaluation Matrix (Chapter 4 Alignment)

| Evaluation Dimension | Phase 2: Multi-Instance Shootout (`small`, Top-2 Gate Survivors) | Phase 3: Full Chapter 4 Thesis Benchmark (`small`, `medium`, `large` + Real Networks) |
|---|---|---|
| **Matched Compute Budget** | Equal wall-clock budget (`30 min` / seed on Colab T4, `~2,500–4,000` env episodes depending on on-policy vs off-policy throughput) so sample efficiency is fairly rewarded! | Final winning `v2` architecture trained to convergence on Colab T4/L4 (`small`, `medium`, `large`). |
| **Training Seeds** | 3 seeds: **`{42, 100, 2026}`** (mean ± std across seeds). | 3 seeds: **`{42, 100, 2026}`**. |
| **Test Split & OOD Stress** | `N_test = 30` unseen instances (`seeds 1000..1029`), evaluated under both nominal stochastic demand AND **OOD worst-case `use_worst_case_gamma = True`**. | `N_test = 30` (`seeds 1000..1029`) across `toy`, `small`, `medium`, `large`, plus priority open datasets (`Sioux Falls`, `Prodhon LRP`, `Beijing 4th Ring`, `California eTruck`). |
| **Mandatory Baselines** | `v1` (commit `4792f20`), `decoupled`, `greedy`, `Pure Lagrangian PPO` (no hard 6-rule mask, per `Hasturk et al., 2025`), plus `SharpUrgency` diagnostic reference (and HiGHS + `Hindsight24` on `toy`). For Candidate C, include BOTH `Candidate C (Scratch)` AND `Candidate C (+BC Warm-Start)`. | All 3 Ch. 4 baselines (`Siting-then-Routing`, `Greedy NN`, `Pure Lagrangian PPO`) + `v1` historical baseline. |
| **Chapter 4 Ablations (`Table 3-5`)** | Verified compatibility of winning `v2` model with all 5 locked ablations: **Abl. 1** (`enable_self_swap=False`), **Abl. 2** (uniform query disabling `I^t`), **Abl. 3** (deterministic demand without `U_Gamma` / $\varepsilon=0.03$), **Abl. 4** (mask $\alpha=1.00$), **Abl. 5** ($K_p=K_i=K_d=0$, no PID). | Full 5-ablation matrix + sensitivity sweeps ($\alpha \in \{1.0, 1.1, 1.2, 1.3\}$, $\varepsilon \in \{0.01, 0.03, 0.05\}$, $\Gamma$). |
| **Statistical Significance** | Paired **Wilcoxon Signed-Rank Test ($\alpha_{\text{sig}} = 0.01$)** and **Friedman multi-model test ($\alpha_{\text{sig}} = 0.01$)** across all 30 paired test seeds (`H1`–`H4`). | Exact Ch. 3 §3-5-2 Relative Cost Reduction (%), Wilcoxon & Friedman tests ($\alpha_{\text{sig}} = 0.01$), peak GPU VRAM (MB), and inference latency (`s`). |

---

## Section 6 — Independent Recommendation (`#1 Pick`) & User Approval Checklist

### 6.1 Weighted Architectural Decision Matrix (1–5 Scale; 5 = Best)

| Evaluation Criterion | Weight | `v1` (`4792f20`) | **Candidate A** (`FAG-HeteroMPNN + GraphPPO`) | **Candidate B (`#1 Pick`)** (`StaticEdgeGT + SRU + CRN-REINFORCE`) | **Candidate C (`#2 Pick`)** (`ResEdgeGCN-GAT + Dual-Timescale Discrete-SAC`) |
|---|---:|---:|---:|---:|---:|
| **1. Eliminates Critic Aliasing / Bootstrapping Spiral & `proj_van` Hijack (SG1–SG3)** | `25%` | `1.0` | `4.0` *(decoupled critic)* | **`5.0`** *(0 critic = 0 spiral; exact CRN cancellation)* | `4.2` *(twin target Q + exact masked backup)* |
| **2. Joint `$450` CapEx Siting & 300-Step Routing Credit Assignment** | `20%` | `1.0` | `3.5` *(GAE still dilutes)* | **`4.8`** *(exact $\gamma=1.0$ + forced `t=0` starts)* | `4.6` *(dual macro/micro replay + MTL-DW)* |
| **3. Sample Efficiency under GTX 1650 & Colab T4 Compute Budget** | `15%` | `1.5` | `3.2` *(on-policy)* | `3.8` *(fast rollouts + `K=2` clipped reuse)* | **`4.9`** *(off-policy PER + `n`-step + optional BC)* |
| **4. Verified `< 0.15 s` Inference Latency (`small` 300st & `large` 600st)** | `15%` | `1.0` | `3.8` *(`174 ms` eager)* | **`5.0`** *(`131 ms` uncompiled CPU eager!)* | `3.9` *(`172 ms` eager)* |
| **5. Rule 3 (`Attention / Graph Transformer`) & Ch. 3 Thesis Narrative Fit** | `15%` | `3.0` | `3.5` *(MPNN + AttnPool)* | **`5.0`** *(100% literal Edge-Biased Graph Transformer)* | `4.2` *(Residual GCN + Sigmoid-Gated GAT)* |
| **6. Engineering Simplicity, Stability & `< 3 min` Gate Reliability** | `10%` | `2.0` | `4.2` | **`4.9`** *(1 net, 1 opt, 0 target nets/buffers)* | `3.3` *(5 nets, 2 PER buffers, auto-$\alpha$, MTL-DW)* |
| **Weighted Score (out of 5.00)** | **100%** | **`1.48`** | **`3.70` (`#3`)** | **`4.77` (`#1 Pick`)** | **`4.25` (`#2 Challenger`)** |

**Why Candidate B Wins `#1` (and Why Candidate C Is the Ideal `#2` Hedge):**
- **Candidate B (`4.77/5.00`)** directly eradicates the exact failure modes proven in Section 2 (`InstanceNorm1d`, AM/PM critic spiral, `$3,421` cross-instance variance, per-step MHA latency) rather than merely band-aiding them, aligns 100% with every joint siting-routing paper in our verified corpus (`Miao 2026`, `Huang 2025`, `Sun & Pei 2025`, `Guan 2026`, `Lu 2026`), is the **only candidate already clearing `< 0.15 s` in pure uncompiled CPU eager mode (`0.131 s`)**, and satisfies `v2_redesign_rules.md` Rule 3 verbatim with the simplest training loop.
- **Candidate C (`4.25/5.00`)** is the sharpest orthogonal hedge: if episodic CRN REINFORCE encounters intra-episode step-credit bottlenecks on long `small`/`medium` routing horizons, Candidate C's off-policy Masked Discrete-SAC + Dual-Timescale Macro/Micro PER directly brings off-policy replay efficiency (`~3–4×` fewer env episodes per Section 3.3(3)), grounded in the empirical off-policy vs. on-policy margins of `Maity & Sarkar (2025)` (`-29.9%` energy vs. PPO, Table 9), `Orfanoudakis et al. (2025)` (`~3×` reward vs. TRPO/PPO, Fig. 5), and `Zhang et al. (2025)` (beating `GAT-H-MAPPO`, Sec. 6).
- **Recommended Execution Sequence (Post-Approval):** Implement the shared zero-edit `src_v2/features.py` wrapper first, then run **all three candidates (B first, then C, then A)** through the `< 3 min` `toy` Overfit Sanity Gate (`seed = 1000`), and advance the top 2 gate winners into the matched-compute Phase 2 `small` multi-instance shootout!

---

### 6.2 Explicit Approval Checklist (Required Before Writing Any Code or Running Installs/Training)

Per `.antigravity/rules/v2_redesign_rules.md` Rule 6, **zero code edits, package installs, or training runs have been executed**. Please review and approve the following items to unlock Phase 2 implementation inside `src_v2/`:

- [ ] **Approval 1 — Install CUDA-Enabled PyTorch (`>= 2.6.0`, CUDA 12.x wheel) in `.venv`:** Replace `torch 2.15.0+cpu` with a CUDA 12.x build so local `NVIDIA GeForce GTX 1650 (4096 MiB, Driver 551.76)` is active (`torch.cuda.is_available() == True`) for `< 3 min` sanity gates while keeping `pytest` 83/83 passing.
- [ ] **Approval 2 — Architectural Plan & Candidate Selection:** Approve proceeding with **Candidate B (`StaticEdgeGT + Dynamic SRU-Pointer + CRN-REINFORCE`)** as `#1 Pick` and **Candidate C (`ResEdgeGCN + Sigmoid-Gated GAT + Dual-Timescale Masked Discrete-SAC`)** as `#2 Challenger` (with optional **Candidate A** as the 3rd on-policy control in the `< 3 min` `toy` sanity gate), all strictly isolated in `src_v2/` with **zero edits to `src/`**.
- [ ] **Approval 3 — Implement Shared Zero-Edit `src_v2/` Infrastructure & `toy` Optimality Oracle:** Authorize creating `src_v2/features.py` (stateful `id(inst)` wrapper + 12D action lookahead + 7D non-aliased clock), `src_v2/toy_oracle.py` (HiGHS `H=120`/`H=12` lower bounds + `Hindsight24` upper bound), and unit tests (`tests/test_v2_features.py`) verifying 100% invariance of locked `src/`.
- [ ] **Approval 4 — Run `< 3 min` Overfit Sanity Gates on Local GTX 1650 (`toy`, `seed = 1000`):** Authorize running up to 3-minute local GPU sanity gates per candidate (exceeding Rule 6's 60-second training threshold) before launching any multi-instance Colab T4 Phase 2 run.
- [ ] **Approval 5 — Note on Missing/Truncated Drive PDFs (Thesis Hygiene):** Optionally upload a clean complete copy of `Wu et al. (2025)` (pp. 8583–8601) and the 4 Batch-49 foundational PDFs (`Kool 2019`, `Kwon 2020`, `Huang & Ontañón 2022`, `Li 2024`) to Google Drive so Chapter 2/3 citations can be 100% directly verified before final thesis defense.
