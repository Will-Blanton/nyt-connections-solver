# Token Quotient × Visual Quotient × Architecture Factorial Study

**Date:** 2026-12-29
**Status:** Complete (`48` factorial cells: `42` new runs + `6` reused `gine` controls, plus `3` reused `ref:gine__base_26e` anchors; `4h 37m 35s`, `0` failures, `0` cache misses).
**Local raw artifacts (git-ignored, research machine only):** `experiments/overnight-20261229/{TOKEN_QUOTIENT_REPORT.md,TOKEN_QUOTIENT_TRACKER.md,run_token_quotient_overnight.py,relation_attribution.py,token_quotient_manifest.json,token_quotient_diagnostics.json,cache/qwen4b_token_embeddings.pt,runs/*/}`.
**Evaluation Boundary:** Strictly `data/datasets/pilot-v1/val/puzzles.json` (`145` zero-leakage synthetic puzzles, `580` groups) and zero-shot NYT `dev-121` (`config/gine-baseline.json` `split_dates["test"]`, `484` groups). The **`1,089` non-`test` NYT puzzles remain strictly sealed (`UNTESTED_SEALED`)**. All `V_train` centering statistics were fitted strictly on `20,488` `full-v1/train` words. `data/feature_cache/graph/features.sqlite3` remained untouched at `163,825` rows.

---

## 1. Complete Reproducible Parameter & Mathematical Specification

No checkpoints, embeddings, or exploratory runner scripts are committed for this study. Every number below is fully specified so any arm can be reconstructed from scratch.

### Pinned Encoders & Token Extraction
- **Text encoder:** `Qwen/Qwen3-Embedding-4B` (commit `5cf2132abc99cad020ac570b19d031efec650f2b`, `dim=2560`, hybrid `36/36` CUDA layers in `bfloat16`, `batch_size=128`, `pooling_mode_lasttoken=true`).
  - Content-token mask: `(attention_mask == 1) & (~isin(tokenizer.all_special_ids))` — strips special token `151643` (`<|endoftext|>`), verified exact match to `tok(w, add_special_tokens=False)["input_ids"]` on all `21,453` words (`V_train ∪ V_val ∪ V_nyt121`), with `min cos(last_non_pad, sentence_embedding) = 0.999999`.
  - BPE content-token length distribution (`V_train = 20,488` / all `21,453`): `L=1: 3,659 (17.9%) / 3,759 (17.5%)`, `L=2: 12,407 / 12,972`, `L=3: 3,944 / 4,179`, `L=4: 439 / 490`, `L=5: 38 / 50`, `L=6: 1 / 2`, `L=7: 0 / 1` (**`82.1%` / `82.5%` have `L >= 2`**).
- **Visual encoder (`vis` arms):** `openai/clip-vit-base-patch32` (`dim=512`), borderless single-line uppercase renderers (`render_tile_tight_crop_1line`, `render_tile_fixed_font_1line`) in `src/nyt_connections_solver/edge_features/visual_quotient.py`.

### Zero-Leakage `V_train`-Only Centering (`20,488` words)
- **Visual centering** (`‖μ_tight‖ = 0.809`, `‖μ_fixed‖ = 0.811`, `mean ‖μ_cols7‖ = 0.957`): subtract mean L2-normalized train vector per view (`tight`, `fixed`, and each of the `7` ViT ink-row columns `1..5`) before L2-renormalizing and computing `[0, 1]` cosine similarities `(cos + 1) / 2` (diagonal `0`).
- **Position-debiased token centering** (`‖μ_pos‖ = [0.968, 0.703, 0.703]` over counts `[20488, 16829, 4940]`; `‖μ_tok2‖ = 0.050` over `21,769` train 2-grams; `‖μ_sent‖ = 0.762`):
  - 1-grams: `U[w][a] = norm(t[w][a] - μ_pos[min(a, 2)])`.
  - 2-grams: for `L_w >= 2`, `g2[a] = norm(U[w][a] + U[w][a+1])`, `B[w][a] = norm(g2[a] - μ_tok2)`; for `L_w == 1`, fallback `B[w] = U[w]`.
  - Global EOS: `S_glob[w] = norm(s[w] - μ_sent)`, pairwise `c_glob[i, j] = clamp(S_glob[i] · S_glob[j], -1, 1)`.

### Feature Designs (`prefix` starts with `6` `PrunedLexicalSubset` channels)
Base `6` channels (`candidate_edge_channels = (5,)`): `semantic_cosine`, `sense_jaccard`, `rare_concept_jaccard`, `shared_preceding_word`, `shared_following_word`, `shared_wordnet_concept_specificity`.

- **Visual Quotient (`vis`, `+10` post-adapter channels):** `tight1l_cls_c`, `fixed1l_cls_c`, plus flattened `7×7` centered ViT cosine grid (`49` raw dims) passed through `360`-param transpose-symmetric `Conv2d(3→8, k=3, pad=1)` (`[grid, coord_pos, coord_shift]`) + `GELU` + `[mean, amax]` + `Linear(16→8)` + `sigmoid(0.5*(phi(G)+phi(G^T)))`, diagonal zeroed (`src/nyt_connections_solver/graph_models.py`, `QuotientGridCandidateGINE`).
- **Design A (`tokA`, `8` static `[0, 1]` channels, `0` adapter params):** For each off-diagonal pair `(i, j)` with `T1 = clamp(U_i U_j^T, -1, 1)` and `T2 = clamp(B_i B_j^T, -1, 1)` (mapped `(x + 1) / 2`, diagonal `0`, `excess = 0` when `L_i == L_j == 1`):
  1. `tok1_chamfer`: `0.5 * (mean_a max_b T1[a,b] + mean_b max_a T1[a,b])`
  2. `tok1_peak`: `max_{a,b} T1[a,b]`
  3. `tok1_excess`: `clamp(tok1_peak - c_glob[i,j], -1, 1)`
  4. `tok1_first`: `T1[0, 0]`
  5. `tok1_last`: `T1[-1, -1]`
  6. `tok1_cross_end`: `0.5 * (T1[0, -1] + T1[-1, 0])`
  7. `tok2_chamfer`: symmetric MaxSim mean on `T2`
  8. `tok2_excess`: `clamp(max_{a,b} T2[a,b] - c_glob[i,j], -1, 1)`
- **Design B (`tokB`, `8` learned `(0, 1)` channels, `432` adapter params):** Resample `U[w]` and `B[w]` via `F.interpolate(..., size=4, mode="linear", align_corners=True)` (expanding length-1 sequences to 4 copies) and L2-normalize to `(4, 2560)` (`0` zero-padding borders). Build `G1 = (clamp(U4_i U4_j^T, -1, 1) + 1) / 2` and residual `R2 = (clamp(B4_i B4_j^T - c_glob[i,j], -1, 1) + 1) / 2` (residual masked to `0.0` before mapping when `L_i == L_j == 1`). Stack `[G1, R2]` (`(2, 4, 4)`) + fixed `(coord_pos=(r+c)/6, coord_shift=(c-r)/3)` -> `Conv2d(4→8, k=3, pad=1)` (`296p`) + `GELU` + `[mean, amax]` + `Linear(16→8)` (`136p`, total `432p`) -> `sigmoid(0.5*(phi(X)+phi(X^T)))`, diagonal zeroed.
- **`tokAB`:** Concatenate Design A (`8`) + Design B (`8`) = `16` token channels.

### Backbones & Training Recipe (Identical Across All 42 New Runs)
- **`gine` (`StandaloneCandidateGINE`):** `in_dim=2560, projection_width=256, edge_hidden=64, gine_layers=3, readout_width=64, lin_layers=2, lin_width=512, attn_layers=1, attn_width=256, attn_heads=8, dropout=0.0, gine_dropout=0.0, train_text_projection=True, train_input_norm=True, edge_bias_scale=0.0, candidate_edge_channels=(5,)`.
- **`rgt` (`WitnessRelationalGraphTransformer`):** Identical to `RelationalGraphTransformer(in_dim=2560, attn_width=96, attn_layers=2, subset_layers=2, attn_heads=4, edge_summary_width=64, lin_width=128, dropout=0.1, input_dropout=0.1, use_external_edges=True)` plus off-diagonal injection of `candidate_edge_features` onto quartet `q_edges[..., [5]]` before `subset_encoder` and internal-vs-external edge summary (`[int_mean, int_min, int_weakest, ext_max, ext_mean, int_mean - ext_max]`).
- **Optimization & Search:** `AdamW(lr=0.0009802617130802425, weight_decay=0.005032124249909019)`, `batch_size=16`, `grad_accum=1`, `updates=6000`, `eval_every=300`, `mixed_state_schedule` over `(2, 3, 4)` groups, `peel_off_plackett_luce(floor_weight=0.1, floor_beta=0.1, bipart_weight=0.25)`, lowest synthetic `val_loss` checkpoint selection, `seeds=(10, 11, 12)`. Eval via `FeedbackSearchHarness(beam_width=20, max_mistakes=4, score_mode="full_board", seed=0)`.

---

## 2. Full 16-Arm Factorial Results (+ `ref:gine__base_26e`, `n=3` matched seeds)

| Arm (`n=3`) | Edge Dim | Params | `val_loss` | Best `u` | Final Gap (`vl−tr`) | Syn `val` (`145`) | Syn Grp | NYT `dev-121` | NYT Grp / 1st | NYT Y / G / B / P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gine__novis_none` *(reused)* | 6 | 711,620 | 2.5483 ± 0.0157 | 4,900 | -0.0924 | 48.28% ± 1.82% | 2.54 | 27.82% ± 1.26% | 1.69 / **47.7%** | 60.3 / 43.3 / 34.2 / 31.1 |
| `gine__novis_tokA` | 14 | 713,156 | 2.3523 ± 0.0090 | 5,300 | -0.0899 | 51.49% ± 1.05% | 2.62 | 27.82% ± 0.95% | 1.69 / 46.3% | 60.1 / 41.6 / 36.6 / 30.6 |
| `gine__novis_tokB` | 14 | 713,588 | 2.3811 ± 0.0084 | 5,900 | -0.0891 | 51.03% ± 2.07% | 2.59 | 24.79% ± 1.43% | 1.64 / 45.5% | 60.3 / 41.0 / 34.4 / 28.4 |
| `gine__novis_tokAB` | 22 | 715,124 | 2.3704 ± 0.0033 | 4,600 | -0.1022 | 51.95% ± 1.44% | 2.64 | 24.24% ± 1.72% | 1.58 / 42.7% | 58.7 / 40.8 / 32.2 / 26.2 |
| **`gine__vis_none` *(LOCKED)*** | **16** | **713,900** | 2.4383 ± 0.0208 | 3,300 | -0.0533 | 55.63% ± 0.40% | 2.76 | **32.51% ± 2.66%** | **1.85** / 46.3% | **63.6 / 47.7 / 38.8 / 35.3** |
| `gine__vis_tokA` | 24 | 715,436 | **2.3343 ± 0.0095** | 4,400 | -0.1022 | 55.17% ± 1.82% | 2.71 | 28.93% ± 2.19% | 1.68 / 41.9% | 59.0 / 43.5 / 35.0 / 30.6 |
| `gine__vis_tokB` | 24 | 715,868 | 2.3681 ± 0.0144 | 4,000 | -0.0919 | **57.70% ± 2.22%** | **2.77** | 29.75% ± 1.65% | 1.74 / 41.3% | 60.9 / 44.9 / 36.4 / 31.4 |
| `gine__vis_tokAB` | 32 | 717,404 | 2.3397 ± 0.0032 | 5,000 | -0.1094 | 56.32% ± 0.80% | 2.75 | 28.10% ± 1.43% | 1.70 / 42.4% | 60.3 / 44.9 / 34.7 / 30.3 |
| `rgt__novis_none` | 6 | 592,841 | 2.2183 ± 0.0196 | 2,300 | +0.8433 | 49.20% ± 1.74% | 2.52 | 20.11% ± 2.08% | 1.43 / 38.3% | 54.0 / 38.6 / 27.0 / 23.7 |
| `rgt__novis_tokA` | 14 | 599,209 | 2.1054 ± 0.0174 | 3,000 | +0.6283 | 49.89% ± 4.59% | 2.57 | 22.87% ± 0.48% | 1.50 / 38.8% | 56.5 / 38.8 / 28.4 / 26.7 |
| `rgt__novis_tokB` | 14 | 599,641 | 2.1522 ± 0.0090 | 3,400 | +0.7093 | 51.03% ± 4.14% | 2.56 | 22.87% ± 1.72% | 1.48 / 35.3% | 52.6 / 38.3 / 29.5 / 28.1 |
| `rgt__novis_tokAB` | 22 | 606,009 | 2.1204 ± 0.0490 | 2,800 | +0.6844 | 47.59% ± 3.65% | 2.54 | 20.94% ± 2.39% | 1.44 / 37.7% | 51.0 / 38.3 / 28.1 / 27.0 |
| `rgt__vis_none` | 16 | 601,161 | 2.1720 ± 0.0368 | 3,200 | +0.8422 | 47.59% ± 0.69% | 2.54 | 19.28% ± 1.26% | 1.39 / 35.0% | 52.1 / 36.4 / 27.0 / 23.7 |
| **`rgt__vis_tokA`** | **24** | **607,529** | 2.0608 ± 0.0563 | 3,600 | **+0.5349** | 52.18% ± 2.79% | 2.64 | **26.72% ± 0.48%** | **1.63 / 41.3%** | **58.1 / 41.3 / 30.6 / 33.1** |
| `rgt__vis_tokB` | 24 | 607,961 | 2.0878 ± 0.0158 | 4,100 | +0.5624 | 55.17% ± 2.49% | 2.71 | 23.42% ± 2.39% | 1.47 / 36.4% | 52.1 / 38.6 / 28.9 / 27.5 |
| `rgt__vis_tokAB` | 32 | 614,329 | **2.0600 ± 0.0436** | 3,200 | +0.5546 | 55.63% ± 3.80% | 2.71 | 22.04% ± 1.26% | 1.48 / 38.3% | 53.4 / 38.3 / 28.7 / 27.5 |
| `ref:gine__base_26e` *(reused)* | 26 | 715,460 | 2.4974 ± 0.0138 | 4,700 | -0.0276 | 56.09% ± 0.40% | **2.77** | 30.03% ± 0.95% | 1.76 / 46.6% | 60.1 / 46.0 / 37.7 / 32.5 |

---

## 3. Paired 3-Seed Main-Effect & Interaction Contrasts

| Contrast (`A − B`) | Δ`val_loss` | ΔSyn `val` | ΔNYT `dev-121` | Per-Seed ΔNYT (%) | ΔNYT Grp | ΔNYT 1st |
|---|---:|---:|---:|---|---:|---:|
| `gine__tokA_minus_none__novis` | -0.1960 | +3.22pt | -0.00pt | `[-0.8, +2.5, -1.7]` | +0.000 | -1.38pt |
| `gine__tokB_minus_none__novis` | -0.1672 | +2.76pt | -3.03pt | `[-2.5, -3.3, -3.3]` | -0.047 | -2.20pt |
| `gine__tokAB_minus_none__novis` | -0.1780 | +3.68pt | -3.58pt | `[-2.5, -1.7, -6.6]` | -0.110 | -4.96pt |
| `gine__tokA_minus_none__vis` | -0.1040 | -0.46pt | -3.58pt | `[-5.8, -4.1, -0.8]` | -0.174 | -4.41pt |
| `gine__tokB_minus_none__vis` | -0.0703 | +2.07pt | -2.75pt | `[-7.4, +0.8, -1.7]` | -0.118 | -4.96pt |
| `gine__tokAB_minus_none__vis` | -0.0986 | +0.69pt | -4.41pt | `[-8.3, -0.8, -4.1]` | -0.152 | -3.86pt |
| `gine__vis_minus_novis__none` | -0.1100 | **+7.36pt** | **+4.68pt** | `[+7.4, +4.1, +2.5]` | **+0.165** | -1.38pt |
| `gine__vis_minus_novis__tokA` | -0.0180 | +3.68pt | +1.10pt | `[+2.5, -2.5, +3.3]` | -0.008 | -4.41pt |
| `gine__vis_minus_novis__tokB` | -0.0131 | +6.67pt | **+4.96pt** | `[+2.5, +8.3, +4.1]` | +0.094 | -4.13pt |
| `gine__vis_minus_novis__tokAB` | -0.0307 | +4.37pt | **+3.86pt** | `[+1.7, +5.0, +5.0]` | +0.124 | -0.28pt |
| `rgt__tokA_minus_none__novis` | -0.1130 | +0.69pt | **+2.75pt** | `[+3.3, +4.1, +0.8]` | +0.072 | +0.55pt |
| `rgt__tokB_minus_none__novis` | -0.0661 | +1.84pt | **+2.75pt** | `[+5.0, +4.1, -0.8]` | +0.052 | -3.03pt |
| `rgt__tokAB_minus_none__novis` | -0.0980 | -1.61pt | +0.83pt | `[-1.7, +4.1, +0.0]` | +0.011 | -0.55pt |
| **`rgt__tokA_minus_none__vis`** | -0.1112 | +4.60pt | **+7.44pt** | `[+7.4, +8.3, +6.6]` | **+0.240** | **+6.34pt** |
| `rgt__tokB_minus_none__vis` | -0.0842 | +7.59pt | **+4.13pt** | `[+1.7, +6.6, +4.1]` | +0.080 | +1.38pt |
| `rgt__tokAB_minus_none__vis` | -0.1120 | +8.05pt | +2.75pt | `[+3.3, +5.0, +0.0]` | +0.088 | +3.31pt |
| `rgt__tokAB_minus_tokA__vis` | -0.0008 | +3.45pt | -4.68pt | `[-4.1, -3.3, -6.6]` | -0.152 | -3.03pt |
| `rgt__vis_minus_novis__none` | -0.0463 | -1.61pt | -0.83pt | `[-0.8, +0.0, -1.7]` | -0.041 | -3.31pt |
| `rgt__vis_minus_novis__tokA` | -0.0446 | +2.30pt | **+3.86pt** | `[+3.3, +4.1, +4.1]` | **+0.127** | +2.48pt |
| `gine_minus_rgt__vis_none` | +0.2663 | +8.05pt | **+13.22pt** | `[+16.5, +12.4, +10.7]` | +0.463 | +11.29pt |
| `gine_minus_rgt__vis_tokA` | +0.2736 | +2.99pt | +2.20pt | `[+3.3, +0.0, +3.3]` | +0.050 | +0.55pt |

---

## 4. Per-Relation Help vs. Hurt Breakdown (Both Architectures)

### Synthetic `pilot-v1/val` — `9` Macro-Families (`580` groups)

| Arm | `yellow_tax` (`103`) | `yellow_syn` (`42`) | `green_cat` (`107`) | `green_frame` (`38`) | `blue_ent` (`101`) | `blue_role` (`44`) | `purple_lex` (`63`) | `purple_rhyme` (`15`) | `purple_ortho` (`67`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gine__novis_none` | 75.7% | 68.3% | 65.1% | 56.1% | 77.2% | 48.5% | 57.1% | 51.1% | 40.3% |
| `gine__novis_tokA` | 76.4% | 63.5% | 67.3% | 61.4% | 82.2% | 47.0% | 58.2% | 62.2% | 43.8% |
| `gine__novis_tokB` | 73.5% | 69.8% | 63.9% | 64.0% | 82.5% | 46.2% | 57.7% | 62.2% | 43.3% |
| `gine__novis_tokAB` | 75.7% | 69.8% | 65.7% | 66.7% | 82.5% | 46.2% | 59.3% | 66.7% | 42.3% |
| `gine__vis_none` | 79.0% | **74.6%** | **69.8%** | 73.7% | 81.5% | 46.2% | 55.6% | **80.0%** | 53.2% |
| `gine__vis_tokA` | **79.6%** | 73.0% | 66.4% | 69.3% | **82.8%** | 40.9% | 56.1% | 75.6% | 50.7% |
| `gine__vis_tokB` | 79.3% | 70.6% | 68.5% | **76.3%** | 82.5% | 45.5% | 59.3% | 75.6% | 54.2% |
| `gine__vis_tokAB` | **79.6%** | **74.6%** | 68.8% | 73.7% | 79.9% | 45.5% | 59.3% | 77.8% | 50.7% |
| `rgt__novis_none` | 74.8% | 57.9% | 62.0% | 61.4% | 78.2% | 51.5% | 57.1% | 48.9% | 44.8% |
| `rgt__novis_tokA` | 78.3% | 67.5% | 64.5% | 57.0% | 75.2% | 53.0% | 58.2% | 48.9% | 45.3% |
| `rgt__novis_tokB` | 75.1% | 61.1% | 62.9% | 56.1% | 75.6% | **60.6%** | 60.3% | 53.3% | 45.3% |
| `rgt__novis_tokAB` | 77.3% | 66.7% | 62.0% | 60.5% | 76.6% | 50.0% | 57.1% | 46.7% | 42.3% |
| `rgt__vis_none` | 77.7% | 57.1% | 62.3% | 64.0% | 78.9% | 52.3% | 54.5% | 57.8% | 41.3% |
| `rgt__vis_tokA` | **79.9%** | 64.3% | 64.2% | 64.9% | 80.2% | 50.0% | 57.7% | 62.2% | 47.3% |
| `rgt__vis_tokB` | 76.7% | 71.4% | 68.2% | 67.5% | 79.2% | 52.3% | **61.9%** | 66.7% | 49.8% |
| `rgt__vis_tokAB` | 78.0% | 70.6% | 67.3% | 68.4% | 77.6% | 52.3% | 58.2% | 68.9% | **55.7%** |
| `ref:gine__base_26e` | 79.3% | 66.7% | 71.3% | 69.3% | 81.8% | 56.1% | 59.3% | 77.8% | 49.8% |

### Synthetic `pilot-v1/val` — `23` Individual `(tier, relation_type)` Pairs (`n >= 4`, `%`, `n=3` mean)

| `tier:relation_type` (`n`) | `g_n` | `g_nA` | `g_nB` | `g_v` | `g_vA` | `g_vB` | `g_vAB` | `r_n` | `r_nA` | `r_nB` | `r_v` | `r_vA` | `r_vB` | `r_vAB` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blue:entity_class` (`85`) | 73 | 79 | 79 | 78 | **80** | **80** | 76 | 75 | 71 | 72 | 75 | 76 | 76 | 73 |
| `blue:performed_by` (`33`) | 35 | 33 | 32 | 32 | 29 | 34 | 31 | 40 | 40 | **51** | 40 | 36 | 40 | 43 |
| `blue:instance_hyponym` (`15`) | 100 | 98 | 100 | 100 | 100 | 98 | 100 | 98 | 98 | 96 | 98 | 100 | 98 | 100 |
| `green:category` (`89`) | 66 | 67 | 64 | 68 | 68 | 69 | **71** | 63 | 66 | 66 | 64 | 64 | 69 | 69 |
| `green:semantic_frame` (`34`) | 58 | 61 | 66 | 75 | 71 | **77** | 75 | 65 | 59 | 60 | 66 | 66 | 70 | 71 |
| `green:part_meronym` (`7`) | 81 | 71 | 67 | 81 | 67 | 71 | 67 | 52 | 71 | 48 | 67 | **86** | **86** | 76 |
| `green:region_domain` (`5`) | 40 | 60 | 60 | **80** | 60 | 60 | 60 | 60 | 40 | 53 | 53 | 40 | 60 | 60 |
| `purple:phrase_left_context` (`21`) | 44 | 49 | 48 | 43 | 46 | 46 | 49 | 35 | 49 | **52** | 37 | 51 | 51 | 48 |
| `purple:phrase_right_context` (`19`) | 72 | 67 | 70 | 65 | 65 | **74** | 72 | 70 | 65 | 67 | 63 | 65 | **74** | 63 |
| `purple:initial_swap_to_set` (`15`) | 40 | 42 | 47 | **62** | 53 | 53 | 56 | 53 | 49 | 53 | 49 | 49 | 47 | 58 |
| `purple:rhyme` (`15`) | 51 | 62 | 62 | **80** | 76 | 76 | 78 | 49 | 49 | 53 | 58 | 62 | 67 | 69 |
| `purple:polysemy` (`12`) | 72 | 72 | 69 | 78 | 75 | 72 | 72 | **83** | 69 | 72 | 75 | 64 | 67 | 67 |
| `purple:suffix_of_set` (`10`) | 40 | 43 | 40 | 40 | 37 | 37 | 40 | 40 | 33 | 30 | 20 | 37 | 33 | **50** |
| `purple:letter_add_to_set` (`9`) | 44 | 22 | 22 | 52 | 52 | 48 | 41 | **56** | 41 | 33 | 41 | 41 | 44 | 52 |
| `purple:anagram_of_set` (`8`) | 29 | 62 | 50 | 50 | 54 | 67 | 58 | 46 | 46 | 46 | 58 | 54 | 62 | **71** |
| `purple:homonym` (`8`) | 42 | 50 | 46 | 42 | 42 | 50 | 46 | 54 | 58 | 58 | 58 | 58 | 67 | **71** |
| `purple:letter_drop_to_set` (`8`) | 38 | 38 | 42 | 46 | 50 | 42 | 46 | 33 | **58** | 54 | 42 | 50 | **58** | 50 |
| `purple:prefix_of_set` (`8`) | 50 | 62 | 58 | 62 | **71** | **71** | 67 | 50 | 46 | 67 | 42 | 54 | 67 | 54 |
| `purple:suffix_derivation` (`4`) | 42 | 42 | 50 | 75 | 25 | **83** | 58 | 42 | 58 | 50 | 58 | 67 | 67 | **83** |
| `yellow:hyponym` (`56`) | 89 | 90 | 87 | 89 | 91 | 91 | 92 | 87 | **93** | 88 | 89 | 90 | 88 | 91 |
| `yellow:category` (`47`) | 60 | 60 | 57 | **67** | 66 | 65 | 65 | 60 | 61 | 60 | 64 | **67** | 63 | 62 |
| `yellow:adjective_similarity` (`36`) | 71 | 65 | 71 | **79** | 78 | 74 | **79** | 60 | 67 | 61 | 57 | 64 | 71 | 70 |
| `yellow:synonym` (`6`) | 50 | 56 | 61 | 50 | 44 | 50 | 50 | 44 | **72** | 61 | 56 | 67 | **72** | **72** |

### Zero-Shot NYT `dev-121` (`484` groups) — Clue Families & Multiword Stratum

| Arm | `phrase_fill_in_blank` (`48`) | `wordplay_ortho_phonetic` (`39`) | `named_entities_pop_culture` (`60`) | `semantic_taxonomic_synonym` (`337`) | `has_multiword_tile` (`60`) | `single_word_only` (`424`) |
|---|---:|---:|---:|---:|---:|---:|
| `gine__novis_none` | 27.8% | 31.6% | 31.1% | 47.5% | 37.2% | 42.9% |
| `gine__novis_tokA` | 26.4% | 29.9% | 32.8% | 47.6% | 34.4% | 43.3% |
| `gine__novis_tokB` | 25.0% | 29.1% | 31.1% | 46.5% | 33.9% | 42.1% |
| `gine__novis_tokAB` | 19.4% | 26.5% | 31.1% | 45.3% | 36.1% | 39.9% |
| **`gine__vis_none` *(LOCKED)*** | **30.6%** | **38.5%** | **37.8%** | **51.0%** | 35.6% | **47.9%** |
| `gine__vis_tokA` | 25.0% | 31.6% | 31.1% | 47.6% | **38.3%** | 42.5% |
| `gine__vis_tokB` | 24.3% | 31.6% | 33.9% | 49.2% | **38.3%** | 44.1% |
| `gine__vis_tokAB` | 27.8% | 32.5% | 31.1% | 47.9% | 36.7% | 43.4% |
| `rgt__novis_none` | 15.3% | 29.1% | 23.3% | 41.7% | 31.1% | 36.5% |
| `rgt__novis_tokA` | 22.2% | 32.5% | 20.6% | 43.4% | 27.2% | 39.1% |
| `rgt__novis_tokB` | 20.8% | 37.6% | 20.6% | 42.3% | 28.9% | 38.3% |
| `rgt__novis_tokAB` | 18.8% | 34.2% | 22.2% | 41.2% | **38.3%** | 35.8% |
| `rgt__vis_none` | 16.7% | 23.9% | 21.7% | 40.9% | 27.2% | 35.8% |
| **`rgt__vis_tokA`** | **26.4%** | **38.5%** | 23.9% | **46.1%** | 32.8% | **41.9%** |
| `rgt__vis_tokB` | 19.4% | 36.8% | **26.1%** | 41.1% | 29.4% | 37.8% |
| `rgt__vis_tokAB` | 16.0% | 35.0% | 25.6% | 42.2% | 32.2% | 37.7% |
| `ref:gine__base_26e` | 23.6% | 36.8% | 35.6% | 49.4% | **38.3%** | 44.9% |

**Flipped NYT `dev-121` puzzle examples (`Δgroups` mean across 3 seeds):**
- **Token quotient helped:** `2025-01-06` (`"synonyms for rear end minus last letter"`, `+2.67 to +3.00g` across all 4 contrasts), `2023-09-28` (`"light ___"`), `2023-12-14` (`"silver ___"`), `2024-06-13` (`"words after 'copy'"`), `2023-10-10` (`"power ___"`), `2026-05-14` (`"phrases whose second words include their first word"`).
- **Visual quotient rescued (`gine__vis − novis`):** `2025-09-23` (`"title characters in '80s movies"`, `+3.33g`), `2023-09-18` (`"tv show title surnames"`, `+3.00g`), `2024-07-27` (`"words represented by the letter 'r'"`, `+2.67g`), `2025-04-09` (`"fox___"`, `+2.00g`).

---

## 5. Design B Learned-Channel Correlations (`17,400` `pilot-v1/val` pairs, max `|Pearson r|`)

| Arm | `tok1_last` | `tok1_chamfer` | `tok2_chamfer` | `tok2_excess` | `tok1_cross_end` | `tok1_first` | `tok1_peak` | `tok1_excess` | `semantic_cosine` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gine__novis_tokB` | **0.925** | 0.796 | 0.795 | 0.611 | 0.711 | 0.705 | 0.685 | — | 0.580 |
| `gine__vis_tokB` | **0.897** | 0.709 | 0.665 | 0.614 | 0.662 | 0.557 | 0.584 | — | 0.576 |
| `gine__novis_tokAB` | 0.883 | 0.897 | **0.902** | 0.855 | 0.833 | 0.780 | 0.783 | 0.733 | — |
| `gine__vis_tokAB` | 0.858 | 0.836 | **0.889** | 0.871 | 0.807 | 0.823 | 0.721 | 0.743 | — |
| `rgt__novis_tokB` | 0.873 | 0.904 | **0.918** | 0.728 | 0.833 | 0.779 | 0.777 | 0.644 | — |
| `rgt__vis_tokB` | 0.853 | **0.924** | 0.914 | 0.840 | 0.866 | 0.784 | 0.798 | 0.712 | — |
| `rgt__novis_tokAB` | 0.890 | 0.825 | 0.877 | **0.932** | 0.772 | 0.847 | 0.717 | 0.779 | — |
| `rgt__vis_tokAB` | 0.863 | 0.907 | **0.924** | 0.893 | 0.814 | 0.856 | 0.808 | 0.723 | — |

Design B autonomously rediscovered Design A's exact invariants, explaining why `tokAB` added redundancy and hurt real NYT transfer.

## 6. Takeaways

1. **Keep `quotient_16e` (`gine__vis_none`) as the locked default model** (directly reproducible via `scripts/eval_synthetic_gine.py --model-class QuotientGridCandidateGINE`; see [synthetic-arch-and-embeddings/report.md](../synthetic-arch-and-embeddings/report.md)).
2. **If revisiting token quotients on `CandidateGINE`, gate them strictly to multiword pairs** (`" " in w_i or " " in w_j`) to keep the `+2.8 pt` NYT `has_multiword_tile` gain without the `-3.8 to -5.4 pt` `single_word_only` BPE-boundary penalty.
3. **If revisiting `RelationalGraphTransformer`, use `vis + tokA` (`0` token adapter params)** as the baseline (`+7.44 pts` NYT `dev-121`, `-0.31` overfitting gap, `±0.48%` 3-seed std).
