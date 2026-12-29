# Higher-Epoch LR Scheduling & Boundary-Cut Awareness Studies (`quotient_16e`, 5 Seeds)

**Date:** 2026-12-29
**Status:** Complete — three sequential 5-seed (`seeds = (10, 11, 12, 13, 14)`) studies (`15 + 10 + 15 = 40` new training runs + `5` reused `q16_fixed6k_nocut` controls + `5` reused `ref:base_26e` anchors; `20,868s` / `5h 47m 48s` cumulative run time, `0` failures, `0` cache misses).
**Local raw artifacts (git-ignored, research machine only):**
- Shared harness & models: `experiments/cut_schedule_shared.py`
- Study 1 (Horizon & LR Schedule): `experiments/study1-horizon-schedule/{run_study1.py,STUDY1_REPORT.md,STUDY1_TRACKER.md,study1_manifest.json,study1.log,runs/*/}`
- Study 2 (`4 × (N−4)` Boundary-Cut Awareness): `experiments/study2-boundary-cut/{run_study2.py,STUDY2_REPORT.md,STUDY2_TRACKER.md,study2_manifest.json,study2.log,runs/*/}`
- Study 3 (Combined Schedule + Boundary Cut): `experiments/study3-combined-schedule-cut/{run_study3.py,STUDY3_REPORT.md,STUDY3_TRACKER.md,study3_manifest.json,study3.log,runs/*/}`
**Evaluation Boundary:** Train strictly on `data/datasets/full-v1/train/puzzles.json` (`4,000` synthetic puzzles, zero NYT seen); select checkpoints strictly by lowest synthetic `peel_off_plackett_luce` `val_loss` on `data/datasets/pilot-v1/val/puzzles.json` (`145` zero-leakage puzzles, `580` groups); evaluate zero-shot on NYT `dev-121` (`config/gine-baseline.json` `split_dates["test"]`, `121` puzzles, `484` groups). The **`1,089` non-`test` NYT puzzles remain strictly sealed (`UNTESTED_SEALED`)**. `data/feature_cache/graph/features.sqlite3` remained untouched at `163,825` rows.

---

## 1. Complete Reproducible Parameter & Mathematical Specification

No checkpoints, exploratory runner scripts, or caches are committed for these studies. Every architectural, optimization, scheduling, and evaluation parameter needed to reproduce any arm is specified below.

### Locked Backbone & Feature Pipeline (`quotient_16e`)
- **Model class:** `QuotientGridCandidateGINE` (`713,900` trainable params; `src/nyt_connections_solver/graph_models.py`, `src/nyt_connections_solver/edge_features/visual_quotient.py`).
- **Node encoder:** `Qwen/Qwen3-Embedding-4B` (revision `5cf2132abc99cad020ac570b19d031efec650f2b`, `dim=2560`, cached in `data/feature_cache/graph/features.sqlite3`).
- **Edge features (`prefix_edge_dim=8`, `out_quotient_dim=8` -> `16` post-adapter channels, `candidate_edge_channels=(5,)`, zero deterministic orthographic rules):**
  - `6` `PrunedLexicalSubset` channels: `semantic_cosine`, `sense_jaccard`, `rare_concept_jaccard`, `shared_preceding_word`, `shared_following_word`, `shared_wordnet_concept_specificity` (channel `5` is quartet-only exact candidate witness).
  - `2` `V_train`-centered (`20,488` train words, `weights/arch-eval/pruned-quotient-locked/visual_centering_vtrain.pt`) `openai/clip-vit-base-patch32` single-line CLS cosines: `tight1l_cls_c`, `fixed1l_cls_c`.
  - `49`-dim flattened `7×7` `V_train`-centered ViT ink-column cosine grid mapped through the `360`-param transpose-symmetric adapter: `Conv2d(3→8, k=3, pad=1)` over `[grid, coord_pos, coord_shift]` + `GELU` + `[mean, amax]` + `Linear(16→8)` + `sigmoid(0.5*(phi(G)+phi(G^T)))`, diagonal zeroed.
- **Base GINE config:** `in_dim=2560, projection_width=256, edge_hidden=64, gine_layers=3, readout_width=64, lin_layers=2, lin_width=512, attn_layers=1, attn_width=256, attn_heads=8, dropout=0.0, gine_dropout=0.0, train_text_projection=True, train_input_norm=True, edge_bias_scale=0.0, candidate_edge_channels=(5,)`.
- **Reference anchor (`ref:base_26e`, reused):** `StandaloneCandidateGINE` (`715,460` params, `26` edges including legacy WordNet-gated orthographic rules, `fixed_6k`).

### Shared Optimization, Objective & Search Settings
- **Optimizer:** `AdamW(lr=0.0009802617130802425, weight_decay=0.005032124249909019)`.
- **Batching & precision:** `batch_size=16`, `grad_accum=1`, `grad_clip=1.0`, CUDA `GradScaler` without autocast (`fp32` forward), `eval_every=300`, `seeds=(10, 11, 12, 13, 14)`.
- **Curriculum & loss:** `mixed_state_schedule(seed, updates)` over `state_sizes=(2, 3, 4)` (`N ∈ {8, 12, 16}`), `peel_off_plackett_luce(floor_weight=0.1, floor_beta=0.1, bipart_weight=0.25)`. Checkpoint selection keeps the strictly lowest synthetic `val_loss` across `(2, 3, 4)`-group states on `pilot-v1/val`.
- **Search harness:** `FeedbackSearchHarness(beam_width=20, max_mistakes=4, seed=0)`. All arms are evaluated with `score_mode="full_board"` (static `N=16` quartet scores); all cut-aware arms in Studies 2 & 3 are additionally evaluated with zero-retraining `score_mode="current_board"` (live re-scoring over remaining `N ∈ {16, 12, 8}` tiles after each solved group).

### Study 1 — LR Schedule Formulations (`no_cut`, `713,900` params)
- **`fixed_6k` (baseline, reused):** `updates=6000`, constant `lr`.
- **`fixed_12k`:** `updates=12000`, constant `lr`.
- **`cosine_12k`:** `updates=12000`, linear warmup for `warmup_steps=300` (`lr * step / 300`), then cosine decay to `0.05 * lr`:
  `lr * (0.05 + 0.95 * 0.5 * (1 + cos(pi * (step - 300) / (12000 - 300))))`.
  *(Note: tracked `scripts/eval_synthetic_gine.py --updates 12000 --warmup-steps 300 --cosine-lr --eval-every 300` implements this exact LR formula; the exploratory loop in `cut_schedule_shared.py` re-seeds epoch-wrap DataLoaders with `seed + step + size`, whereas `eval_synthetic_gine.py` advances the single `seed + size` iterator.)*
- **`plateau_18k`:** `updates=18000` cap, `min_delta=1e-3`, `lr_patience_evals=4` (`1,200` steps without `val_loss < best_val - 1e-3` halves `lr` by `lr_factor=0.5` down to `min_lr=3e-5` and reloads `best_state`), `early_stop_evals=12` (`3,600` steps without `1e-3` improvement halts early).

### Study 2 — Quotient-Pure `4 × (N−4)` Boundary-Cut Formulations
Both architectures exclude external `2560-d` node embeddings and operate purely on the `pw_dim=15` pairwise edge channels `[0..4, 6..15]` (excluding quartet-only witness channel `5`) produced after the `360`-param visual quotient adapter. Both are exact `0.00e+00` identity extensions of `QuotientGridCandidateGINE` at initialization.

- **`QuotientCutMarginGINE` (`cut_margin_head`, `717,025` params, `+3,125` params):**
  - For each quartet `Q` (`|Q|=4`) on an `N`-tile board (`N ∈ {8, 12, 16}`), computes 6 per-channel statistics over `pw_dim=15` channels (`cut_in=90`):
    `[int_mean, int_min, ext_mean, ext_max, int_mean - ext_mean, int_mean - ext_max]` (`ext_mean = ext_max = 0` when `N <= 4`).
  - Residual MLP: `LayerNorm(90) -> Linear(90, 32) -> GELU -> Linear(32, 1)` with the final `Linear(32, 1)` weight and bias zero-initialized; output is `base_out + cut_head(cut_feats)`.
- **`QuotientBoundaryCutGINE` (`boundary_msg`, `741,548` params, `+27,648` params):**
  - At each of the `3` GINE layers (`edge_hidden=64`), computes cross-boundary edge messages via the exact algebraic board-level gather identity (`psi_board = ReLU(cut_in_l(pw_edges))` on `(B, N, N, 15) -> (B, N, N, 64)`, then gathered to `(B*C, 4, N-4, 64)`), pools `[psi.mean(dim=-2), psi.amax(dim=-2)]` (`128` dims per quartet node), and adds `cut_out_l(cut_pooled)` (`Linear(128, 64, bias=False)`, zero-initialized) into `agg` before `update_l(agg)` (`0` when `N <= 4`).

*(All Study 1–3 smoke checks verified `zero_init_err = 0.00e+00`, fast gather parity `< 1e-6`, non-zero cut gradients, and peak VRAM `1.23 GB` for `cut_margin_head` / `2.82 GB` for `boundary_msg` at `batch_size=16`.)*

---

## 2. Study 1 Results — Higher Epoch Counts & LR Scheduling (`5` Seeds)

**Total new run time:** `6,285.1s` (`1h 44m 45s`).
**Synthetic-selected winner (`val_loss`):** `S* = plateau_18k` (`2.3819`), runner-up `S_2 = cosine_12k` (`2.4045`).

### 5-Seed Summary (`seeds 10..14`, `score_mode="full_board"`)

| Arm (`n=5`) | Params | Best `u` / Ran | `val_loss` | Gap | Syn `val` (`145`) | Syn Grp | NYT `dev-121` | NYT Grp / 1st | NYT Y / G / B / P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `q16_fixed6k_nocut` | 713,900 | 3,840 / 6,000 | 2.4435 ± 0.0168 | -0.032 | 55.31% ± 0.90% | 2.75 | **32.40% ± 1.97%** | 1.858 / 45.8% | 64.5 / 48.3 / 38.2 / 34.9 |
| `fixed_12k` | 713,900 | 8,880 / 12,000 | 2.4093 ± 0.0171 | +0.031 | 56.55% ± 2.58% | 2.79 | **31.74% ± 2.78%** | 1.853 / 45.8% | 63.6 / 49.3 / 38.5 / 33.9 |
| **`cosine_12k`** | **713,900** | **8,280 / 12,000** | **2.4045 ± 0.0153** | +0.091 | 55.59% ± 1.51% | 2.76 | **33.39% ± 1.25%** | **1.876 / 47.8%** | 62.5 / **50.2 / 38.5 / 36.4** |
| `plateau_18k` | 713,900 | 11,280 / 14,580 | **2.3819 ± 0.0127** | -0.001 | 56.14% ± 1.15% | 2.78 | **31.07% ± 3.99%** | 1.830 / 46.9% | 62.5 / 49.1 / 37.5 / 33.9 |
| `ref:base_26e` | 715,460 | 4,140 / 6,000 | 2.4961 ± 0.0131 | -0.012 | 55.72% ± 0.76% | 2.77 | **30.41% ± 1.69%** | 1.775 / 46.3% | 60.7 / 45.6 / 38.3 / 32.9 |

### Per-Seed Breakdown (`study1_manifest.json`)

| Arm | `s10..s14` NYT Solved (`/121`) | `s10..s14` Syn Solved (`/145`) | `s10..s14` `val_loss` | `s10..s14` `best_u` | LR Drops |
|---|---|---|---|---|---|
| `q16_fixed6k_nocut` | `[43, 37, 38, 38, 40]` | `[81, 81, 80, 81, 78]` | `[2.4144, 2.4485, 2.4520, 2.4455, 2.4570]` | `[4200, 2700, 3000, 3300, 6000]` | `[0, 0, 0, 0, 0]` |
| `fixed_12k` | `[38, 40, 39, 33, 42]` | `[83, 81, 85, 76, 85]` | `[2.3918, 2.4008, 2.4157, 2.4358, 2.4024]` | `[9000, 11100, 9000, 8100, 7200]` | `[0, 0, 0, 0, 0]` |
| **`cosine_12k`** | **`[40, 41, 41, 38, 42]`** | `[77, 80, 82, 82, 82]` | `[2.4283, 2.3940, 2.4077, 2.4038, 2.3886]` | `[10200, 7800, 8100, 7200, 8100]` | `[0, 0, 0, 0, 0]` |
| `plateau_18k` | `[31, 42, 34, 40, 41]` | `[83, 81, 79, 81, 83]` | `[2.3679, 2.3819, 2.3756, 2.3819, 2.4022]` | `[13200, 15900, 10500, 8100, 8700]` | `[6, 6, 6, 4, 5]` |
| `ref:base_26e` | `[35, 37, 37, 35, 40]` | `[81, 82, 81, 79, 81]` | `[2.4917, 2.5131, 2.4873, 2.5063, 2.4822]` | `[4800, 3900, 5400, 3000, 3600]` | `[0, 0, 0, 0, 0]` |

### Paired Deltas

| Contrast (`A − B`) | Δ`val_loss` (wins) | ΔSyn `val` | ΔNYT `dev-121` (`W/T/L`) | Per-Seed ΔNYT (%) | ΔNYT Grp |
|---|---:|---:|---:|---|---:|
| `fixed_12k − q16_fixed6k_nocut` | -0.0342 (`5/5`) | +1.24pt | **-0.66pt** (`3W/0T/2L`) | `[-4.1, +2.5, +0.8, -4.1, +1.7]` | -0.005 |
| **`cosine_12k − q16_fixed6k_nocut`** | -0.0390 (`4/5`) | +0.28pt | **+0.99pt** (`3W/1T/1L`) | `[-2.5, +3.3, +2.5, +0.0, +1.7]` | **+0.018** |
| `plateau_18k − q16_fixed6k_nocut` | -0.0616 (`5/5`) | +0.83pt | **-1.32pt** (`3W/0T/2L`) | `[-9.9, +4.1, -3.3, +1.7, +0.8]` | -0.028 |
| `plateau_18k − cosine_12k` | -0.0226 (`4/5`) | +0.55pt | **-2.31pt** (`2W/0T/3L`) | `[-7.4, +0.8, -5.8, +1.7, -0.8]` | -0.046 |

### Per-Relation, Bridge/Difficulty & NYT-Family Attribution

| Arm | `y_tax` | `y_syn` | `g_cat` | `g_sem` | `b_ent` | `b_rel` | `p_lex` | `p_rhyme` | `p_ortho` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q16_fixed6k_nocut` | 77.7% | 75.2% | 70.1% | 72.6% | 81.2% | 45.0% | 56.8% | 78.7% | 51.6% |
| `fixed_12k` | 78.3% | 76.7% | 71.2% | 75.3% | 82.6% | 45.5% | 56.2% | 81.3% | 53.4% |
| `cosine_12k` | 78.4% | 73.3% | 70.7% | 75.8% | 81.6% | 45.5% | 53.7% | 80.0% | 54.6% |
| `plateau_18k` | 79.0% | 74.8% | 70.8% | 75.3% | 82.6% | 43.6% | 54.6% | 80.0% | 54.3% |
| `ref:base_26e` | 80.0% | 66.2% | 71.4% | 71.1% | 81.0% | 54.1% | 60.0% | 78.7% | 48.7% |

| Arm | `0b` | `1b` | `2b` | `3b+` | `low` | `med` | `hard` | `v_hard` | NYT `phrase` | NYT `wordplay` | NYT `named` | NYT `semantic` | `multiword` | `single` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q16_fixed6k_nocut` | 100.0% | 74.9% | 65.7% | 51.7% | 75.2% | 79.8% | 47.2% | 63.5% | 29.6% | 38.5% | 35.3% | 51.8% | 36.7% | 47.8% |
| `fixed_12k` | 100.0% | 77.1% | 66.7% | 49.0% | 77.0% | 80.0% | 48.1% | 65.8% | 29.2% | 40.0% | 33.3% | 51.8% | 33.7% | 48.1% |
| **`cosine_12k`** | 100.0% | 76.1% | 66.2% | 49.3% | 75.5% | 81.4% | 45.9% | 64.5% | **32.9%** | 39.5% | 34.7% | 51.9% | 36.7% | **48.3%** |
| `plateau_18k` | 100.0% | 76.9% | 65.2% | 53.7% | 77.0% | 80.1% | 46.8% | 65.5% | 30.0% | 37.4% | 35.3% | 50.8% | 35.3% | 47.2% |
| `ref:base_26e` | 100.0% | 79.1% | 62.0% | 58.0% | 81.1% | 77.2% | 53.4% | 52.0% | 23.8% | 36.4% | 36.7% | 49.6% | 39.7% | 45.0% |

---

## 3. Study 2 Results — Quotient-Pure `4 × (N−4)` Boundary-Cut Awareness at `fixed_6k` (`5` Seeds)

**Total new run time:** `4,341.7s` (`1h 12m 22s`).
**Synthetic-selected winner (`val_loss`):** `C* = boundary_msg` (`2.1460`).

### 5-Seed Summary (`seeds 10..14`)

| Arm (`n=5`) | Params | Best `u` / Ran | `val_loss` | Gap | Syn `val` (`145`) | Syn Grp | NYT `dev-121` | NYT Grp / 1st | NYT Y / G / B / P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `q16_fixed6k_nocut` | 713,900 | 3,840 / 6,000 | 2.4435 ± 0.0168 | -0.032 | 55.31% ± 0.90% | 2.75 | **32.40% ± 1.97%** | **1.858 / 45.8%** | **64.5 / 48.3 / 38.2** / 34.9 |
| `cut_margin_head` (`full`) | 717,025 | 5,400 / 6,000 | 2.1985 ± 0.0167 | -0.050 | 53.79% ± 1.89% | 2.69 | **31.40% ± 1.31%** | 1.788 / 42.8% | 60.5 / 47.3 / 35.5 / 35.5 |
| `cut_margin_head` (`cur`) | 717,025 | 5,400 / 6,000 | 2.1985 ± 0.0167 | -0.050 | 53.93% ± 1.13% | 2.68 | **32.07% ± 1.59%** | 1.813 / 42.8% | 60.5 / 46.9 / 37.2 / **36.7** |
| `boundary_msg` (`full`) | 741,548 | 5,280 / 6,000 | **2.1460 ± 0.0081** | -0.066 | 54.07% ± 2.52% | 2.70 | **29.75% ± 2.68%** | 1.689 / 38.3% | 55.2 / 45.6 / 33.7 / 34.4 |
| `boundary_msg` (`cur`) | 741,548 | 5,280 / 6,000 | **2.1460 ± 0.0081** | -0.066 | 54.90% ± 2.27% | 2.74 | **29.75% ± 2.26%** | 1.696 / 38.3% | 55.2 / 45.6 / 34.2 / 34.5 |
| `ref:base_26e` | 715,460 | 4,140 / 6,000 | 2.4961 ± 0.0131 | -0.012 | 55.72% ± 0.76% | 2.77 | **30.41% ± 1.69%** | 1.775 / 46.3% | 60.7 / 45.6 / 38.3 / 32.9 |

### Per-Seed Breakdown (`study2_manifest.json`)

| Arm | `s10..s14` NYT Solved (`/121`) | `s10..s14` Syn Solved (`/145`) | `s10..s14` `val_loss` | `s10..s14` `best_u` |
|---|---|---|---|---|
| `cut_margin_head` (`full`) | `[37, 38, 39, 36, 40]` | `[74, 80, 78, 81, 77]` | `[2.1870, 2.1893, 2.1832, 2.2137, 2.2195]` | `[5700, 5400, 5400, 6000, 4500]` |
| `cut_margin_head` (`cur`) | `[38, 39, 42, 37, 38]` | `[77, 77, 78, 81, 78]` | *(same checkpoints)* | *(same checkpoints)* |
| `boundary_msg` (`full`) | `[40, 37, 31, 36, 36]` | `[83, 76, 74, 81, 78]` | `[2.1377, 2.1547, 2.1409, 2.1421, 2.1546]` | `[5700, 5400, 5400, 5400, 4500]` |
| `boundary_msg` (`cur`) | `[36, 40, 33, 34, 37]` | `[84, 81, 75, 79, 79]` | *(same checkpoints)* | *(same checkpoints)* |

### Paired Deltas

| Contrast (`A − B`) | Δ`val_loss` (wins) | ΔSyn `val` | ΔNYT `dev-121` (`W/T/L`) | Per-Seed ΔNYT (%) | ΔNYT Grp |
|---|---:|---:|---:|---|---:|
| `cut_margin_head (full) − q16 (full)` | -0.2450 (`5/5`) | -1.52pt | **-0.99pt** (`2W/1T/2L`) | `[-5.0, +0.8, +0.8, -1.7, +0.0]` | -0.069 |
| `cut_margin_head (cur) − q16 (full)` | -0.2450 (`5/5`) | -1.38pt | **-0.33pt** (`2W/0T/3L`) | `[-4.1, +1.7, +3.3, -0.8, -1.7]` | -0.045 |
| `boundary_msg (full) − q16 (full)` | -0.2975 (`5/5`) | -1.24pt | **-2.64pt** (`0W/1T/4L`) | `[-2.5, +0.0, -5.8, -1.7, -3.3]` | -0.169 |
| `boundary_msg (cur) − q16 (full)` | -0.2975 (`5/5`) | -0.41pt | **-2.64pt** (`1W/0T/4L`) | `[-5.8, +2.5, -4.1, -3.3, -2.5]` | -0.162 |
| `boundary_msg (full) − cut_margin_head (full)` | -0.0525 (`5/5`) | +0.28pt | **-1.65pt** (`1W/1T/3L`) | `[+2.5, -0.8, -6.6, +0.0, -3.3]` | -0.099 |
| `boundary_msg: cur − full` | +0.0000 (`0/5`) | +0.83pt | **+0.00pt** (`3W/0T/2L`) | `[-3.3, +2.5, +1.7, -1.7, +0.8]` | +0.007 |
| `cut_margin_head: cur − full` | +0.0000 (`0/5`) | +0.14pt | **+0.66pt** (`4W/0T/1L`) | `[+0.8, +0.8, +2.5, +0.8, -1.7]` | +0.025 |

### Per-Relation, Bridge/Difficulty & NYT-Family Attribution

| Arm | `y_tax` | `y_syn` | `g_cat` | `g_sem` | `b_ent` | `b_rel` | `p_lex` | `p_rhyme` | `p_ortho` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q16_fixed6k_nocut` | 77.7% | **75.2%** | 70.1% | 72.6% | 81.2% | 45.0% | 56.8% | **78.7%** | 51.6% |
| `cut_margin_head` (`full`) | 77.9% | 64.8% | 67.9% | **77.9%** | 80.8% | 46.8% | 57.1% | 62.7% | 49.9% |
| `cut_margin_head` (`cur`) | 76.5% | 62.4% | 66.2% | 77.4% | 82.2% | 46.4% | 58.1% | 68.0% | 49.6% |
| `boundary_msg` (`full`) | 77.7% | 68.6% | 67.3% | 74.2% | 79.8% | 48.6% | 56.5% | 65.3% | 53.4% |
| `boundary_msg` (`cur`) | 79.0% | 69.5% | 68.2% | 75.8% | 81.8% | 47.7% | 55.6% | 66.7% | **55.2%** |

| Arm | `0b` | `1b` | `2b` | `3b+` | `low` | `med` | `hard` | `v_hard` | NYT `phrase` | NYT `wordplay` | NYT `named` | NYT `semantic` | `multiword` | `single` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q16_fixed6k_nocut` | 100.0% | 74.9% | 65.7% | 51.7% | 75.2% | 79.8% | 47.2% | **63.5%** | **29.6%** | 38.5% | 35.3% | **51.8%** | 36.7% | **47.8%** |
| `cut_margin_head` (`full`) | 100.0% | 75.5% | 62.4% | 52.0% | 77.6% | 79.4% | 46.8% | 51.0% | 25.4% | 42.6% | 35.7% | 49.3% | **39.7%** | 45.4% |
| `cut_margin_head` (`cur`) | 100.0% | 75.4% | 62.0% | 50.7% | 76.6% | 78.1% | 50.1% | 48.0% | 28.3% | **44.6%** | 34.7% | 49.7% | **39.7%** | 46.1% |
| `boundary_msg` (`full`) | 100.0% | 72.8% | 65.0% | 53.0% | 73.8% | 79.0% | 49.4% | 57.2% | 27.1% | 39.5% | 30.0% | 46.9% | 37.7% | 42.9% |
| `boundary_msg` (`cur`) | 100.0% | 75.8% | 64.9% | 52.0% | 76.1% | 81.0% | 49.4% | 54.8% | 28.3% | 40.0% | 33.7% | 46.2% | 34.3% | 43.5% |

---

## 4. Study 3 Results — Combined Higher-Epoch LR Schedule + Boundary-Cut Awareness (`5` Seeds)

**Total new run time:** `10,241.2s` (`2h 50m 41s`).
**Pre-registered synthetic-selected inputs (`val_loss`):** `S* = plateau_18k`, runner-up `S_2 = cosine_12k`, `C* = boundary_msg` (plus `plateau_18k__cut_margin_head` to complete the `S* × cut` cross).

### 5-Seed Summary (`seeds 10..14`)

| Arm (`n=5`) | Params | Best `u` / Ran | `val_loss` | Gap | Syn `val` (`145`) | Syn Grp | NYT `dev-121` | NYT Grp / 1st | NYT Y / G / B / P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `q16_fixed6k_nocut` | 713,900 | 3,840 / 6,000 | 2.4435 ± 0.0168 | -0.032 | 55.31% ± 0.90% | 2.75 | **32.40% ± 1.97%** | 1.858 / 45.8% | **64.5** / 48.3 / 38.2 / 34.9 |
| `plateau_18k__cut_margin_head` (`full`) | 717,025 | 8,640 / 11,580 | 2.1859 ± 0.0235 | -0.002 | 54.48% ± 1.76% | 2.73 | **30.41% ± 1.08%** | 1.736 / 41.7% | 59.5 / 46.4 / 34.2 / 33.4 |
| `plateau_18k__cut_margin_head` (`cur`) | 717,025 | 8,640 / 11,580 | 2.1859 ± 0.0235 | -0.002 | 53.93% ± 0.76% | 2.69 | **32.07% ± 1.08%** | 1.792 / 41.7% | 60.2 / 47.3 / 36.7 / 35.0 |
| `plateau_18k__boundary_msg` (`full`) | 741,548 | 7,380 / 10,980 | 2.1324 ± 0.0109 | -0.072 | 54.62% ± 1.33% | 2.72 | **30.74% ± 1.79%** | 1.709 / 37.4% | 55.0 / 45.6 / 35.2 / 35.0 |
| `plateau_18k__boundary_msg` (`cur`) | 741,548 | 7,380 / 10,980 | 2.1324 ± 0.0109 | -0.072 | 56.00% ± 1.79% | 2.77 | **30.08% ± 2.23%** | 1.712 / 37.4% | 55.9 / 46.0 / 34.7 / 34.7 |
| `cosine_12k__boundary_msg` (`full`) | 741,548 | 9,900 / 12,000 | **2.1293 ± 0.0093** | +0.019 | 54.76% ± 1.73% | 2.72 | **30.25% ± 1.38%** | 1.668 / 36.7% | 53.7 / 43.1 / 34.7 / 35.2 |
| `cosine_12k__boundary_msg` (`cur`) | 741,548 | 9,900 / 12,000 | **2.1293 ± 0.0093** | +0.019 | 54.76% ± 1.15% | 2.73 | **28.26% ± 1.88%** | 1.635 / 36.7% | 53.6 / 42.6 / 33.9 / 33.4 |
| `ref:base_26e` | 715,460 | 4,140 / 6,000 | 2.4961 ± 0.0131 | -0.012 | 55.72% ± 0.76% | 2.77 | **30.41% ± 1.69%** | 1.775 / 46.3% | 60.7 / 45.6 / 38.3 / 32.9 |

### Per-Seed Breakdown (`study3_manifest.json`)

| Arm | `s10..s14` NYT Solved (`/121`) | `s10..s14` Syn Solved (`/145`) | `s10..s14` `val_loss` | `s10..s14` `best_u` | LR Drops |
|---|---|---|---|---|---|
| `plateau_18k__cut_margin_head` (`full`) | `[35, 37, 38, 38, 36]` | `[77, 81, 79, 82, 76]` | `[2.1911, 2.1552, 2.1841, 2.1787, 2.2203]` | `[8400, 13200, 9000, 9900, 2700]` | `[5, 4, 5, 4, 3]` |
| `plateau_18k__cut_margin_head` (`cur`) | `[40, 39, 40, 37, 38]` | `[80, 78, 78, 78, 77]` | *(same checkpoints)* | *(same checkpoints)* | `[5, 4, 5, 4, 3]` |
| `plateau_18k__boundary_msg` (`full`) | `[38, 40, 34, 37, 37]` | `[79, 78, 82, 80, 77]` | `[2.1228, 2.1344, 2.1342, 2.1219, 2.1487]` | `[9900, 7800, 6900, 9300, 3000]` | `[6, 4, 4, 5, 3]` |
| `plateau_18k__boundary_msg` (`cur`) | `[33, 40, 36, 38, 35]` | `[85, 81, 82, 80, 78]` | *(same checkpoints)* | *(same checkpoints)* | `[6, 4, 4, 5, 3]` |
| `cosine_12k__boundary_msg` (`full`) | `[38, 37, 36, 38, 34]` | `[77, 80, 77, 83, 80]` | `[2.1251, 2.1356, 2.1353, 2.1146, 2.1357]` | `[9900, 12000, 10500, 8700, 8400]` | `[0, 0, 0, 0, 0]` |
| `cosine_12k__boundary_msg` (`cur`) | `[32, 37, 36, 32, 34]` | `[79, 78, 80, 82, 78]` | *(same checkpoints)* | *(same checkpoints)* | `[0, 0, 0, 0, 0]` |

### Paired Interaction Deltas

| Contrast (`A − B`) | Δ`val_loss` (wins) | ΔSyn `val` | ΔNYT `dev-121` (`W/T/L`) | Per-Seed ΔNYT (%) | ΔNYT Grp |
|---|---:|---:|---:|---|---:|
| `plateau_18k__cut_margin_head (full) − q16 (full)` | -0.2576 (`5/5`) | -0.83pt | **-1.98pt** (`0W/3T/2L`) | `[-6.6, +0.0, +0.0, +0.0, -3.3]` | -0.122 |
| `plateau_18k__cut_margin_head (cur) − q16 (full)` | -0.2576 (`5/5`) | -1.38pt | **-0.33pt** (`2W/0T/3L`) | `[-2.5, +1.7, +1.7, -0.8, -1.7]` | -0.066 |
| `plateau_18k__cut_margin_head (full) − plateau_18k (no_cut)` | -0.1960 (`5/5`) | -1.66pt | **-0.66pt** (`2W/0T/3L`) | `[+3.3, -4.1, +3.3, -1.7, -4.1]` | -0.094 |
| `plateau_18k__cut_margin_head (full) − cut_margin_head (fixed_6k)` | -0.0126 (`2/5`) | +0.69pt | **-0.99pt** (`1W/0T/4L`) | `[-1.7, -0.8, -0.8, +1.7, -3.3]` | -0.053 |
| `plateau_18k__boundary_msg (full) − q16 (full)` | -0.3111 (`5/5`) | -0.69pt | **-1.65pt** (`1W/0T/4L`) | `[-4.1, +2.5, -3.3, -0.8, -2.5]` | -0.149 |
| `plateau_18k__boundary_msg (cur) − q16 (full)` | -0.3111 (`5/5`) | +0.69pt | **-2.31pt** (`1W/1T/3L`) | `[-8.3, +2.5, -1.7, +0.0, -4.1]` | -0.145 |
| `plateau_18k__boundary_msg (full) − plateau_18k (no_cut)` | -0.2495 (`5/5`) | -1.52pt | **-0.33pt** (`1W/1T/3L`) | `[+5.8, -1.7, +0.0, -2.5, -3.3]` | -0.121 |
| `plateau_18k__boundary_msg (full) − boundary_msg (fixed_6k)` | -0.0136 (`5/5`) | +0.55pt | **+0.99pt** (`4W/0T/1L`) | `[-1.7, +2.5, +2.5, +0.8, +0.8]` | +0.020 |
| `cosine_12k__boundary_msg (full) − q16 (full)` | -0.3142 (`5/5`) | -0.55pt | **-2.15pt** (`0W/2T/3L`) | `[-4.1, +0.0, -1.7, +0.0, -5.0]` | -0.190 |
| `cosine_12k__boundary_msg (cur) − q16 (full)` | -0.3142 (`5/5`) | -0.55pt | **-4.13pt** (`0W/1T/4L`) | `[-9.1, +0.0, -1.7, -5.0, -5.0]` | -0.223 |
| `cosine_12k__boundary_msg (full) − cosine_12k (no_cut)` | -0.2752 (`5/5`) | -0.83pt | **-3.14pt** (`0W/1T/4L`) | `[-1.7, -3.3, -4.1, +0.0, -6.6]` | -0.208 |
| `cosine_12k__boundary_msg (full) − boundary_msg (fixed_6k)` | -0.0167 (`5/5`) | +0.69pt | **+0.50pt** (`2W/1T/2L`) | `[-1.7, +0.0, +4.1, +1.7, -1.7]` | -0.021 |

### Per-Relation, Bridge/Difficulty & NYT-Family Attribution

| Arm | `y_tax` | `y_syn` | `g_cat` | `g_sem` | `b_ent` | `b_rel` | `p_lex` | `p_rhyme` | `p_ortho` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q16_fixed6k_nocut` | 77.7% | **75.2%** | **70.1%** | 72.6% | 81.2% | 45.0% | 56.8% | **78.7%** | 51.6% |
| `plateau_18k__cut_margin_head` (`full`) | 79.2% | 65.2% | 68.8% | **79.5%** | 81.0% | 46.4% | **59.0%** | 65.3% | 49.9% |
| `plateau_18k__cut_margin_head` (`cur`) | 77.7% | 62.9% | 66.9% | 78.4% | 82.2% | 44.5% | 58.1% | 69.3% | 49.6% |
| `plateau_18k__boundary_msg` (`full`) | 79.2% | 70.5% | 66.4% | 74.2% | 79.8% | **49.1%** | 58.4% | 62.7% | 52.8% |
| `plateau_18k__boundary_msg` (`cur`) | **79.6%** | 69.5% | 68.4% | 76.3% | **82.4%** | 47.7% | 58.4% | 65.3% | **55.2%** |
| `cosine_12k__boundary_msg` (`full`) | 78.6% | 70.5% | 66.7% | 76.8% | 80.2% | 48.6% | 57.8% | 66.7% | 52.2% |
| `cosine_12k__boundary_msg` (`cur`) | 79.2% | 67.6% | 67.3% | 78.9% | 81.6% | 45.0% | 57.8% | 68.0% | 53.1% |

| Arm | `0b` | `1b` | `2b` | `3b+` | `low` | `med` | `hard` | `v_hard` | NYT `phrase` | NYT `wordplay` | NYT `named` | NYT `semantic` | `multiword` | `single` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q16_fixed6k_nocut` | 100.0% | 74.9% | 65.7% | 51.7% | 75.2% | **79.8%** | 47.2% | **63.5%** | **29.6%** | 38.5% | **35.3%** | **51.8%** | 36.7% | **47.8%** |
| `plateau_18k__cut_margin_head` (`full`) | 100.0% | 75.9% | 63.6% | 53.0% | **78.1%** | 79.1% | 49.3% | 52.5% | 24.2% | 43.1% | 31.7% | 48.2% | 38.7% | 44.1% |
| `plateau_18k__cut_margin_head` (`cur`) | 100.0% | 75.0% | 62.4% | **54.0%** | 77.3% | 77.7% | 50.9% | 49.0% | 25.8% | **43.6%** | 31.7% | 50.0% | **39.0%** | 45.6% |
| `plateau_18k__boundary_msg` (`full`) | 100.0% | 73.9% | 65.3% | 51.0% | 75.0% | 78.7% | 50.6% | 56.0% | 27.5% | 39.5% | 31.3% | 47.3% | 34.0% | 44.0% |
| `plateau_18k__boundary_msg` (`cur`) | 100.0% | **76.2%** | **66.1%** | 50.0% | 77.6% | **79.9%** | **51.6%** | 54.8% | 24.2% | 42.1% | 33.0% | 47.3% | 35.0% | 43.9% |
| `cosine_12k__boundary_msg` (`full`) | 100.0% | 73.9% | 65.4% | 52.0% | 75.0% | 79.6% | 49.6% | 56.5% | 27.9% | 40.5% | 31.7% | 45.6% | 37.3% | 42.3% |
| `cosine_12k__boundary_msg` (`cur`) | 100.0% | 75.2% | 65.1% | 50.7% | 77.5% | 79.6% | 49.6% | 53.3% | 24.2% | 42.1% | 32.0% | 44.7% | 34.7% | 41.7% |

---

## 5. Mechanistic Synthesis & Tracked Reproduction Commands

1. **Recommended winner — `QuotientGridCandidateGINE` (`quotient_16e`, `no_cut`) + `cosine_12k`:**
   - Reaches a new 5-seed zero-shot NYT `dev-121` high of **`33.39% ± 1.25%`** (`[40, 41, 41, 38, 42]/121`, `+0.99pt` over `fixed_6k`, `+2.98pt` over `base_26e`), `1.876` mean groups, `47.8%` 1st-guess accuracy, Green `50.2%`, Purple `36.4%`, and NYT `phrase_fill_in_blank` `32.9%` (`+3.3pt`) — with **`0` extra parameters** and **37% lower seed variance** (`±1.25%` vs. `±1.97%`).
   - **Smooth cosine decay matters more than horizon alone:** `fixed_12k` lowered synthetic `val_loss` (`5/5` seeds) yet hurt NYT mean (`31.74% ± 2.78%`), while validation-driven `plateau_18k` hit the lowest synthetic `val_loss` (`2.3819`) yet over-adapted to the 145-puzzle `pilot-v1/val` split across repeated reload-and-decay cycles (`31.07% ± 3.99%`, `s10` dropping `-9.9pt`).
2. **Reject `boundary_msg` and global `cut_margin_head` as defaults — adding the `4 × (N−4)` complement did not improve overall NYT transfer:**
   - Both complement-aware formulations slashed synthetic Plackett–Luce `val_loss` (`2.4435 → 2.1985 / 2.1460` at `6k`, down to `2.1293` with `cosine_12k__boundary_msg`, `5/5` seeds) and helped ambiguous/wordplay groups (`cut_margin_head__current_board`: NYT `wordplay +6.1pt`, `multiword +3.0pt`, `Purple +1.8pt`).
   - However, real NYT Yellow/synonym groups routinely exhibit broad semantic spillover into red-herring words in the `N−4` complement; synthetic cut training taught the model to over-penalize broad semantic cliques on turn 1, dropping NYT Yellow (`64.5% → 60.5%` / `53.7–55.2%`) and 1st-guess (`45.8% → 42.8%` / `36.7–38.3%`), trailing quartet-local `cosine_12k` (`33.39%`) by `-1.32` to `-3.14pt`.
   - Beam search (`FeedbackSearchHarness(beam_width=20)`) already evaluates the complement cleanly via complete disjoint 4-way partition sums `S(G_1) + S(G_2) + S(G_3) + S(G_4)` without injecting miscalibrated synthetic cut penalties into local quartet scores.

### Tracked Reproduction Command (`cosine_12k` Winner)

```bash
# Train & evaluate locked QuotientGridCandidateGINE with cosine_12k (seeds 10..14)
nix develop -c uv run python scripts/eval_synthetic_gine.py \
  --embedding-model Qwen/Qwen3-Embedding-4B \
  --embedding-revision 5cf2132abc99cad020ac570b19d031efec650f2b \
  --cache-only \
  --model-class QuotientGridCandidateGINE \
  --loss peel_off_plackett_luce --bipart-weight 0.25 \
  --train-json data/datasets/full-v1/train/puzzles.json \
  --val-json data/datasets/pilot-v1/val/puzzles.json \
  --eval-val-games --eval-nyt-split test \
  --batch-size 16 --updates 12000 --warmup-steps 300 --cosine-lr \
  --eval-every 300 --seed 10 \
  --output-dir weights/arch-eval/quotient-16e-cosine12k-s10
```

### Local `cosine_12k` Checkpoint Checksums (git-ignored)

Saved under `experiments/study1-horizon-schedule/runs/` (paired with `weights/arch-eval/pruned-quotient-locked/visual_centering_vtrain.pt`, `sha256=f2104476f9425fb6dd8854b2f94a8c3c1076f9417edafc533674e006775a3b39`):

- `cosine_12k_s10/model.pt` (`u=10200`, Syn `53.1%`, NYT `dev-121` `33.1%` / `40/121` / `1.851g`): `sha256=1a607ed59544a68b366885acc997d887c9635f2a2b29131097081f7ffb02393a`
- `cosine_12k_s11/model.pt` (`u=7800`, Syn `55.2%`, NYT `dev-121` `33.9%` / `41/121` / `1.860g`): `sha256=61a4b7897cbabadd2c5265cf371edbd9888282d4a9199e681db79bf48d9baa15`
- `cosine_12k_s12/model.pt` (`u=8100`, Syn `56.6%`, NYT `dev-121` `33.9%` / `41/121` / `1.926g`): `sha256=f3b3da5fe8830b5cf55e7e1e3c0816b874bcccd91c8ef0653d554aebc989c100`
- `cosine_12k_s13/model.pt` (`u=7200`, Syn `56.6%`, NYT `dev-121` `31.4%` / `38/121` / `1.835g`): `sha256=b3a2c119f1231d09cc3208f507277de18dab60785b90a5c6afa56de4c1f3041e`
- `cosine_12k_s14/model.pt` (`u=8100`, Syn `56.6%`, NYT `dev-121` `34.7%` / `42/121` / `1.909g`): `sha256=439f0afd851b49e825b96ab34d8ce5ae72cacea80233d2789067b3593dc36f65`

---

## 6. Synthetic Data Distribution vs. NYT `dev-121` Gap Audit (Handoff to `synthetic-v2`)

Strictly using `data/datasets/full-v1/train/puzzles.json` (`16,000` groups), `data/datasets/pilot-v1/val/puzzles.json` (`580` groups), and `NYT dev-121` (`split_dates["test"]`, `484` groups; **`1,089` non-`test` NYT puzzles remain strictly sealed and uninspected**).

### Color-Tier Generalization Drop (5-Seed `cosine_12k`)

| Tier | Syn `val` (`580g`) | NYT `dev-121` (`484g`) | Gap (`NYT − Syn`) |
|---|---:|---:|---:|
| **Yellow** | 77.0% | **62.5%** | `-14.5pt` |
| **Green** | 72.0% | **50.2%** | `-21.8pt` |
| **Blue** | 70.6% | **38.5%** | **`-32.1pt`** |
| **Purple** | 56.8% | **36.4%** | `-20.5pt` |

### 16-Family Aligned Distribution & NYT Solve Rates (`cosine_12k`, 5 Seeds)

| # | Group Family | `full-v1/train` (`16,000g`) | Syn `Y/G/B/P` | `pilot-v1/val` (`580g`) | `NYT dev-121` (`484g`) | NYT `Y/G/B/P` | NYT Solve |
|---:|---|---:|---|---:|---:|---|---:|
| **1a** | Synonyms, verb/adj sense & frames | `2,106` (`13.16%`) | `1531/575/0/0` | `80` (`13.79%`) | `124` (`25.62%`) | `59/47/16/2` | **69.5%** |
| **1b** | Slang, colloquial idioms & metaphors | **`0` (`0.00%`)** | — | `0` (`0.00%`) | `19` (`3.93%`) | `8/5/6/0` | 40.0% |
| **2a** | Taxonomic & everyday domain categories | `5,702` (`35.64%`) | `2464/3238/0/0` | `192` (`33.10%`) | `113` (`23.35%`) | `41/32/32/8` | 44.1% |
| **2b** | Meronyms (parts/components/features) | `186` (`1.16%`) | `0/186/0/0` | `13` (`2.24%`) | `17` (`3.51%`) | `2/7/6/2` | 40.0% |
| **3** | Polysemy, homonymy & `"what X refers to"` | `2,716` (`16.98%`) | `0/0/2148/568` | `20` (`3.45%`) | `23` (`4.75%`) | `0/3/4/16` | **28.7%** |
| **4** | Open fill-in-the-blank (`X ___` / `___ X`) | `1,672` (`10.45%`) | `0/0/0/1672` | `40` (`6.90%`) | `34` (`7.02%`) | `0/1/3/30` | 34.1% |
| **5** | Closed compounds & affixes (`X___` / `___X`) | `1,420` (`8.88%`) | `0/0/1199/221` | `8` (`1.38%`) | `11` (`2.27%`) | `0/1/1/9` | 38.2% |
| **6a** | Brands, companies, sports teams & products | **`3` (`0.02%`)** | `0/0/3/0` | `0` (`0.00%`) | `15` (`3.10%`) | `2/5/8/0` | 40.0% |
| **6b** | Encyclopedic people, works, media & places | `651` (`4.07%`) | `0/1/650/0` | `150` (`25.86%`) | `29` (`5.99%`) | `1/5/16/7` | 38.6% |
| **7** | Pop-culture title words, stripped-`"The"` & story motifs | **`0` (`0.00%`)** | — | `0` (`0.00%`) | `18` (`3.72%`) | `1/1/9/7` | **15.6%** |
| **8** | Physical, visual & functional object attributes | **`5` (`0.03%`)** | `5/0/0/0` | `0` (`0.00%`) | `26` (`5.37%`) | `6/8/9/3` | 43.8% |
| **9** | Letter-edit (`+1` / `-1` / swap) of a category | `676` (`4.23%`) | `0/0/0/676` | `32` (`5.52%`) | `14` (`2.89%`) | `0/1/1/12` | 37.1% |
| **10** | Starting / ending / hidden subword or truncation | `358` (`2.24%`) | `0/0/0/358` | `20` (`3.45%`) | `15` (`3.10%`) | `0/1/1/13` | 46.7% |
| **11** | Homophones & letter/phonetic sound-alikes | **`39` (`0.24%`)** | `0/0/0/39` | `0` (`0.00%`) | `10` (`2.07%`) | `1/0/1/8` | **26.0%** |
| **12** | Rhyme | `286` (`1.79%`) | `0/0/0/286` | `15` (`2.59%`) | `2` (`0.41%`) | `0/1/0/1` | 10.0% |
| **13** | Anagrams, letter rules, grammar & abbreviations | `180` (`1.12%`) | `0/0/0/180` | `10` (`1.72%`) | `14` (`2.89%`) | `0/3/8/3` | 55.7% |

### Five Prioritized `synthetic-v2` Data Targets

1. **Rebalance Blue from `83.7%` lexical to encyclopedic/entity-rich pools:** In `full-v1/train`, `3,347 / 4,000` Blue groups are `polysemy`, `homonym`, or `compound_*`, leaving only `653` (`16.3%`) YAGO/encyclopedic groups (`entity_class = 44`, `instance_hyponym = 83`, `manufactured_by = 3`) — inverted relative to `pilot-v1/val` (`100%` encyclopedic Blue) and real NYT Blue (`brands/teams`, `pop culture`, `title/story motifs`).
2. **Add missing high-frequency NYT families (`9.1%` combined, `~0%` in Synthetic):**
   - **Title-fragments, stripped-`"The"` works & story/character motifs** (`0.00%` train vs. `3.72%` NYT, **`15.6%` solve — worst family**).
   - **Physical, visual & functional object attributes** (`0.03%` train vs. `5.37%` NYT, `43.8%` solve).
3. **Upsample severely under-represented families:** `homophone_of_set` (`0.24%` vs. `2.07%` NYT, **`13.3%` Purple solve** — consider pairing with a CMUdict phonetic channel), `brands/companies/teams` (`0.02%` vs. `3.10%`), `slang/idioms` (`0.00%` vs. `3.93%`), and `meronyms` (`1.16%` vs. `3.51%`).
4. **Downsample over-represented synthetic biases:** dictionary `polysemy + homonym` (`16.98%` vs. `4.75%`), closed compounds (`8.88%` vs. `2.27%`), plain rhyme (`1.79%` vs. `0.41%`), and anagrams (`1.06%` vs. `0.00%` in `dev-121`).
5. **Compose Purple wordplay over named entities & fixed idioms:** `43%` (`6/14`) of NYT letter-edit groups transform named entities/brands (vs. `0%` in synthetic `*_to_set`), and NYT uses category truncations (`"starts of U.S. states / monsters"`) alongside full-word embeddings.

See [synthetic-arch-and-embeddings/report.md](../synthetic-arch-and-embeddings/report.md) for the full project progression and [token-quotient-factorial/report.md](../token-quotient-factorial/report.md) for the preceding token-quotient factorial study.
