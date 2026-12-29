# Synthetic Architecture Exploration & Embedding Scaling Report

**Date:** 2026-12-26  
**Branch:** `arch-exploration` (off `synthetic-gine-eval`)  
**Protocol:** Strict zero-shot boundary — all training runs use **only** `data/datasets/full-v1/train/puzzles.json` (`4,000` raw synthetic puzzles, zero NYT seen), checkpoint selection uses **only** `data/datasets/pilot-v1/val/puzzles.json` (`145` zero-leakage synthetic puzzles, `0` shared `relation_id`s / `0` shared `(relation_type, relation_key)` pairs), and real NYT (`121` puzzles in `config/gine-baseline.json`'s `test` split) is evaluated strictly zero-shot with `beam_width=20`, `score_mode=full_board`, `max_mistakes=4`, `shuffle_seed=0`.
**Sealed Holdout & Contamination Rule (2026-12-28):** Because the `121`-puzzle `split_dates["test"]` slice has been inspected across development iterations, it is treated strictly as a zero-shot **dev probe** and will be **excluded** from the final benchmark score. The untouched **`1,089` non-`test` NYT puzzles** (`split_dates["train"] + split_dates["val"]`, `0` training or evaluation exposure across all synthetic runs) are **sealed** for one-shot final evaluation only. Do **not** run `--eval-nyt-split all` or `both` during development.

## Executive Summary

1. **Upgrading frozen text embeddings from `Qwen/Qwen3-Embedding-0.6B` (`1024-d`) to `Qwen/Qwen3-Embedding-4B` (`2560-d`) produced the single largest real-world jump so far:**
   - **`StandaloneCandidateGINE` + `Qwen3-Embedding-4B` (`gine-qwen4b-15e`):**
     - Zero-shot NYT `test` (`121` puzzles): **`30.6%` solve rate (`37/121`)**, **`1.736` mean groups**, **`38.0%` 1st-guess accuracy** — **`+8.3 pts`** over both zero-shot `0.6B` GINE (`22.3%`) and the in-domain NYT-trained `0.6B` baseline (`22.3%`), with **Purple jumping `+10.0 pts` (`23.1% → 33.1%`)**.
     - Synthetic `val` (`145` puzzles): **`47.6%` (`69/145`)**, **`2.400` mean groups** (`+10.4 pts` over `0.6B`).
2. **Architecture & inductive bias determine whether gains transfer to real NYT:**
   - Every architecture improved strongly on **synthetic `val`** with `4B` embeddings (`+2.1` to `+11.7 pts`).
   - On **zero-shot NYT `test`**, only candidate-local **`StandaloneCandidateGINE`** converted the richer `2560-d` vectors into a huge transfer jump (`22.3% → 30.6%`).
   - Bilinear `Q K^T` attention / FFN Transformers (`RelationalGraphTransformer`, `ModernSetTransformer`) fit the synthetic topic subspaces much more tightly (`train 1.14`, `val_loss 1.52`), limiting zero-shot NYT transfer (`16.5%` / `8.3%`).
3. **Synthetic data scaling with `Qwen3-Embedding-4B` saturates by `2,000–4,000` puzzles:**
   - Moving from `500 → 1,000 → 2,000` stratified nested synthetic puzzles drove `val_loss` from `2.3905 → 2.2237 → 2.1462` and zero-shot NYT `test` from `21.5% (1.471g) → 28.9% (1.736g) → 30.6% (1.752g)`.
   - From `2,000 → 3,000 → 4,000`, `val_loss` flattened (`2.1462 → 2.0911 → 2.1005`), the train–val gap closed to `0.08`, and NYT `test` plateaued (`1.752g → 1.719g → 1.736g`; `27.3–30.6%`, within `±4.2 pt` binomial SE on `n=121`). Generating >4k more puzzles from the *current* graph/15-edge setup has sharply diminishing returns.
4. **Adding domain-invariant exact 4-word candidate witnesses delivered a second major zero-shot jump (`30.6% → 33.9%`):**
   - **`StandaloneCandidateGINE` + `Qwen3-Embedding-4B` + `witnesses-26e` (`SharedWordNetConcept` + `SharedLetterEditTargets`):** `val_loss` fell **`2.1005 → 1.8794`**, Synthetic `val` jumped **`47.6% → 53.1%` (`77/145`, `hard` `20.6% → 35.3%`)**, and zero-shot NYT `test` rose to **`33.9%` (`41/121`)**, **`1.909` mean groups (`+0.173g`)**, **`47.9%` 1st-guess (`+9.9 pts`)**, beating the in-domain NYT-trained `0.6B` baseline by **`+11.6 pts`** without training on a single NYT puzzle.
   - **`all-52e-sum16`** (`+phonetics`, `+letter_edits`, `+witnesses`, `+edge_summary_width=16`) tied `33.9%` (`41/121`) with `1.884g`, `47.1%` 1st-guess, lowest `one_away=191`, and **`W/L = +12 / -8`** vs. `15e-control`.
5. **Disjoint-Complement (`4 + Remaining N−4`) Architecture (`DisjointComplementGINE`) crushed `val_loss` and boosted 1st-guess, revealing an over-sharpening / scoring-mode mismatch:**
   - Adding a zero-init combinatorial orphan/cover/swap3/poach residual head (`DisjointComplementGINE`, `witnesses-26e`, `Qwen3-4B`) slashed synthetic `val_loss` from **`1.8794 → 1.2189` (`comb`) / `1.1738` (`full`)**, lifted synthetic `val` 1st-guess **`56.6% → 65.5%`** (`very_hard` **`30.0% → 40.0%`**), and set an **all-time-high `48.8%` (`59/121`) zero-shot NYT `test` 1st-guess**.
   - However, under `full_board` (summing four `16`-word scores), coupled sharp scores hurt multi-turn solves (`24.0%` / `26.4%`). Switching to live residual re-scoring (`--score-mode current_board`, zero retraining) recovered **`+4.1 pts` (`+5` puzzles)** on **both** models (`24.0% → 28.1%`, `26.4% → 30.6%`), highlighting the need for a softer sequential loss (e.g., peel-off Plackett–Luce) or `path`-mode evaluation.
6. **Peel-Off Plackett–Luce (`peel_off_plackett_luce`) calibrated secondary groups and pushed NYT 1st-guess past `50%` (`52.9%`):**
   - Replacing `probability_mass_with_floor` with confidence-ordered sequential peel-off (`1820 → 495 → 70`) + exact final 8-word bipartition sum loss (`bipart_weight=0.25`) lowered `DisjointComplementGINE`'s dominant-group share (`83.0% → 80.7%` `comb`, `82.6% → 78.9%` `full`), pushed **Synthetic `val` to a new high of `57.2%` (`83/145`, `2.772g`, `66.2%` 1st-guess)**, and pushed **zero-shot NYT `test` 1st-guess to `52.9%` (`64/121` — over half of real NYT boards solved on turn 1, `+17.4 pts` over the NYT-trained `0.6B` baseline)**.
   - On `disjoint-comb`, Plackett–Luce lifted NYT `test` **`+5.8 pts` (`24.0% → 29.8%`, `full_board`)** and **`+2.5 pts` (`28.1% → 30.6%`, `current_board`, `55.0%` `1st_ok → solve`)**; on `StandaloneCandidateGINE`, `wit26-local-pl` tied **`33.9%` (`41/121`)** while setting the highest `1st_ok → solve` conversion (**`55.9%`**) and lifting Synthetic `val` (`53.1% → 53.8%`, `2.600g → 2.703g`).
   - Full-board-only (`16w`, no `8`/`12w` sub-states) peel-off on `StandaloneCandidateGINE` pushed Synthetic `val` even higher (**`57.2%`, `83/145`, `hard 38.2%`, `very_hard 40.0%`, `Purple 58.6%`** without bipartition), **but** dropped zero-shot NYT `test` (`33.9% → 30.6%` with `bp=0.25`, `28.1%` with `bp=0.0`), showing that both **mixed `2g/3g/4g` sub-states** and the **`bipart=0.25` 8-word split term** aid NYT transfer.
7. **Deterministic vs. edge-only ML vs. full node+edge GINE decomposition (`DummyNodeFeatures(dim=1)`, zero `2560-d` node vectors):**
   - **0-parameter deterministic rules plateau at `18.2%` (`22/121`) on NYT `test`** (`det_board_zmax_26e_add`, `1.223g`, `31.4%` 1st-guess), while exact global optimization over all `2,627,625` 4-partitions (`exact_maximin_26e`, `exact_marginal_consensus_26e`) tops out at `9.1%` (`11/121`) due to uncalibrated cross-channel scales.
   - **Synthetic-calibrated edge-only scorers (zero `2560-d` node embeddings) account for `+9.9 pts` (`18.2% → 28.1%`, `34/121`):** a `79`-parameter linear layer (`edge_linear_26e`) already reaches `21.5%` (`26/121`), adding `4 vs (N−4)` pairwise edge-cut margins (`edge_linear_cut_26e`, `131` params) lifts NYT to `24.8%` (`30/121`), and a `10.5k`-parameter edge-only MLP with cut margins (`edge_mlp_cut_26e`) reaches **`28.1%` (`34/121`, `1.694g`, `47.9%` 1st-guess)** on NYT `test` and **`52.4%` (`76/145`, `2.703g`, `62.1%` 1st-guess)** on Synthetic `val`.
   - **The `2560-d` `Qwen3-Embedding-4B` node-subspace projection + 3-layer GINE earns a clean `+5.8 pts` (`+7` puzzles, `28.1% → 33.9%`, `+0.182` mean groups)** over the best edge-only MLP, confirming that **both** synthetic edge calibration/cut geometry and learned `2560-d` node representations are load-bearing.
8. **Overnight 12-run exploration across cuts, difficulty, curriculum, horizon, CLIP vision, and co-clustering (`1h 06m`, `0` failures):**
   - **`09_vis_rendered_tiles` (`openai/clip-vit-base-patch32` rendered `224×224` NYT tile images)** set a new all-time-high Synthetic `val` (**`59.3%`, `86/145`, `2.862g`**) and `51.2%` (`62/121`) NYT 1st-guess (`30.6%`, `37/121` solves).
   - **Metric-free cut GINEs (`01_cut_boundary_gine`, `02_cut_twin_gine`)** lowered synthetic `val_loss` (`2.5034 → 2.2180 / 2.2540`) with `full_board` beating `current_board` (`+2.5 pts` NYT on both; `31.4%` / `30.6%` NYT).
   - **Matched `N=1,600` sample difficulty & curricula:** `05_diff_mixed_1600` (**`33.1%`, `40/121`**) beat both `easy_1600` (`29.8%`) and `hard_1600` (`28.9%`), as well as both curricula (`06_curr_puzzle_ramp` `28.1%`, `07_curr_hard_splits` `28.9%`).
   - **Horizon & clustering:** `08_horizon_18k_plateau` continued improving synthetic `val_loss` to **`2.4523 @ u=12,600`** (Syn `val` `56.6%`, NYT `31.4%`), while standalone seed-free `11a_cluster_affinity_gine` collapsed on NYT (**`14.0%`**, `17/121`) vs. `30.6%` for auxiliary `11b_gine_aux_cocluster`.
9. **Debiased rendered tiles & `no-ortho-6e` node-level visual ablation (`12` runs, `48m`, `seeds 10..12`):**
   - Single-line borderless renderers (`fixed_font_1line`, `tight_crop_1line`) reduced `r(same_n_lines)` (`+0.246 → +0.203`) while keeping CLIP OCR intact (`92.5% / 91.9%` Top-1) and decisively beating `Qwen-4B` on `last_letter@1` (`93.4% vs. 72.9%`), `r(suffix)` (`+0.218 vs. +0.147`), and `r(LCS)` (`+0.232 vs. +0.138`); `4-way` tier accuracy stayed flat (`39.8%` vs. `clip_text` `42.6%`, `qwen_4b` `43.9%`), indicating tier skew is primarily lexical rather than wrapping-driven.
   - Dropping all `20` deterministic orthographic edges (`witnesses-26e → no-ortho-6e`) hurt Syn `val` (`56.09% → 48.28%`), Purple `ortho_strict` (`49.75% → 40.30%`), Purple `rhyme` (`77.78% → 51.11%`), and NYT `dev-121` (`30.03% → 27.82%`), and node-level `SplitStreamVisualNodeGINE` (`598.5k` params, zero visual edges, `vis_norm_share = 11.5–12.6%`) did **not** recover orthographic Purple (`35.32–37.31%`), though all visual arms improved NYT Yellow (`62.5–63.6%` vs. `60.1–60.3%`).
   - **Pairwise ViT spatial patch channels (`no-ortho-6e` ladder, `12` runs, `51m`, `seeds 10..12`):** Adding `7` frozen parameter-free image-patch pairwise channels (`tight1l_cls`, `fixed1l_cls`, `left`/`mid`/`right`/`bag`/`crossmax`, `712,964p`, **zero deterministic orthographic edges**) jumped **`+3.31 pts` over `qwen_only` on NYT `dev-121` (`31.13% ± 1.26%`, `39/36/38`, `1.79g`, Purple `34.4%`) — beating `base_26e` (`30.03% ± 0.95%`, `1.76g`, Purple `32.5%`)** — and recovered **`+17.8 pts` of Purple `rhyme` (`51.1% → 68.9%`)**. In contrast, learned `512-d → 16-ch` pairwise MLPs (`pair_learned16_tight1l`, `pair_hybrid23_tiles`) recovered synthetic `purple_ortho_strict` (`44.8–46.3%`) yet overfit early (`u=900–1500`) and collapsed on NYT (`22.6–22.9%`).
10. **Quotient-first `360`-param `7×7` adapter & generator–feature circularity audit (`18` runs, `seeds 10..12`):**
    - **`stage2_noortho_quotient8` (`16e`, `713,900p`, `360`-param transpose-symmetric conv adapter on `V_train`-centered `7×7` ViT cosine grid, ZERO orthographic edges)** achieved the **new highest 3-seed NYT `dev-121` mean (`32.51% ± 2.66%`, `43/37/38`, `1.85g`, Y/G/B/P = `63.6/47.7/38.8/35.3`)**, beating `base_26e` (`30.03%`) on all four colors, lowering `val_loss` to `2.4383`, raising Purple `ortho_strict` (`53.23%`) and `rhyme` (`80.00% ± 0.00%`), and eliminating overfitting (`final_gap = -0.053` vs. `+2.509` for `88k`-param `pair_learned16`).
    - **`stage3a_corpfree14_only` (zero WordNet-gated ortho, zero visual)** matched `base_26e` on NYT `dev-121` (`30.30%`, `1.79g` vs. `30.03%`, `1.76g`) while dropping `-4.60 pts` on Syn `val` (`56.09% → 51.49%`), confirming WordNet generator–feature circularity; **`stage3d_base26_spatial10` (`36e`, `0` adapter params)** hit `59.31% ± 0.00%` Syn `val` (`86/145` on all 3 seeds) and **`32.23% ± 1.43%` (`1.83g`)** on NYT `dev-121`.
11. **5-seed (`10..14`) confirmation & lock-in — `quotient_16e` (`QuotientGridCandidateGINE`, `713,900p`, `360`-param adapter, ZERO orthographic edges):**
    - **Gate PASS & locked:** `quotient_16e` beat `base_26e` on **`val_loss` (`2.4435 vs. 2.4961`, `-0.0526`, 5/5 seeds)**, **Purple `ortho_strict` (`51.64% vs. 48.66%`)**, **NYT `dev-121` solve (`32.40% ± 1.97% vs. 30.41% ± 1.69%`, `+1.98%`, `3 W / 2 T / 0 L`)**, and **NYT mean groups (`1.858 vs. 1.775`, `+0.083g`)**. `pruned_17e` (`+exact_anagram`) also passed (`vl = 2.4310`, `NYT = 31.24%`, `1.838g`) and stays opt-in; `pruned_19e` (`+palindromes/double_pairs`) failed NYT (`29.59% ± 4.87%`). Locked in `src/nyt_connections_solver/{edge_features/visual_quotient.py,graph_models.py,graph_features.py}`, `scripts/eval_synthetic_gine.py`, `tests/test_visual_quotient_gine.py`, and `weights/arch-eval/pruned-quotient-locked/` (`5/5` `strict=True` verified; `1,089` NYT holdout still sealed).
12. **48-cell Token Quotient (Design A vs. B vs. A+B) × Visual Quotient Ablation × Architecture (`gine` vs. `rgt`) factorial study (`42` new runs, `4h 37m`):**
    - **Visual-only `gine__vis_none` (`quotient_16e`) stays #1 (`32.51% ± 2.66%`, `1.85g`).** Adding any token quotient (`tokA`, `tokB`, `tokAB`) to `gine` slashed synthetic `val_loss` (`-0.070 to -0.196`) and helped NYT **`has_multiword_tile` (`35.6% → 38.3%`, `+2.8 pts`)**, **yet hurt `single_word_only` (`87.6%` of NYT, `47.9% → 42.5% / 44.1%`)** and overall NYT `dev-121` (`-2.75 to -4.41 pts` with `vis`).
    - **Opposite effect on `RelationalGraphTransformer` (`rgt`):** adding token quotients slashed overfitting (`final_gap: +0.842 → +0.535`) and improved NYT `dev-121` across every contrast — **`rgt__vis_tokA` (`0p` Design A + `360p` vis) jumped `+7.44 pts` (`19.28% → 26.72% ± 0.48%`, 3/3 wins, Purple `23.7% → 33.1%`, NYT `wordplay +14.5 pts`, `phrase +9.7 pts`)**, narrowing `gine − rgt` from `+13.22` to `+2.20 pts`.
    - **Design B (`432p` `4×4` conv) rediscovered Design A's invariants (`r = 0.85–0.93`), making `tokAB` redundant/worse.** Full details and parameter specs in [token-quotient-factorial/report.md](../token-quotient-factorial/report.md) (`1,089` NYT holdout still sealed).
13. **5-seed (`10..14`) Horizon/LR Schedule & `4 × (N−4)` Boundary-Cut Studies on `quotient_16e` (`40` new runs, `5h 48m`):**
    - **Study 1 (`cosine_12k` wins):** Deterministic `300`-step warmup + `12,000`-step cosine LR decay (`0` extra params) sets a new 5-seed zero-shot NYT `dev-121` high of **`33.39% ± 1.25%`** (`[40, 41, 41, 38, 42]/121`, `+0.99pt` over `fixed_6k` `32.40%`, `+2.98pt` over `base_26e` `30.41%`, `1.876g`, `47.8%` 1st-guess, `37%` lower seed std). Constant `fixed_12k` (`31.74% ± 2.78%`) and validation-driven `plateau_18k` (`31.07% ± 3.99%`, lowest synthetic `val_loss = 2.3819`) hurt NYT transfer.
    - **Studies 2 & 3 (complement boundary cuts rejected):** `QuotientCutMarginGINE` (`+3,125p`) and `QuotientBoundaryCutGINE` (`+27,648p`), alone and combined with `plateau_18k` / `cosine_12k`, slashed synthetic `val_loss` (`2.4435 → 2.1293`, `5/5` seeds) and lifted NYT `wordplay` (`38.5% → 44.6%`) + `Purple` (`34.9% → 36.7%` under `cut_margin_head + current_board`), but over-penalized broad semantic spillover on NYT Yellow (`64.5% → 60.5%` / `53.7–55.2%`) and trailed quartet-local `cosine_12k` (`33.39%`) by `-1.32` to `-3.14pt`. Full parameter specs and tables in [horizon-and-boundary-cut-studies/report.md](../horizon-and-boundary-cut-studies/report.md) (`1,089` NYT holdout still sealed).

---

## 1. Architecture Exploration (`Qwen/Qwen3-Embedding-0.6B`, `1024-d`)

All models below were trained strictly on `4,000` `full-v1` synthetic puzzles and evaluated on the `145` zero-leakage `pilot-v1` synthetic `val` puzzles and (where run) the `121` NYT `test` puzzles.

| Model | Params | Edges | Board-Global? | Best `val_loss` | Train Loss @ Best | Syn `val` (`145`) | Syn Mean Groups | NYT `test` (`121`) | NYT Mean Groups | NYT 1st-Guess |
|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| **`StandaloneCandidateGINE`** | 0.35M | 15 | No | 2.2966 (u=3300) | 2.19 | 37.2% (`54`) | 2.124 | **22.3% (`27`)** | **1.521** | 31.4% |
| **`BoardGINE`** | 0.37M | 15 | Yes | 1.8782 (u=6000) | 1.63 | 36.6% (`53`) | 2.097 | 20.7% (`25`) | 1.322 | **34.7%** |
| **`RelationalGraphTransformer` (board)** | 0.45M | 15 | Yes | **1.7000** (u=3600) | 1.39 | **44.8% (`65`)** | **2.352** | 17.4% (`21`) | 1.331 | 28.9% |
| **`RelationalGraphTransformer` (local)** | 0.29M | 15 | No | 2.1055 (u=3600) | 1.66 | 42.1% (`61`) | 2.255 | 14.0% (`17`) | 1.264 | 28.9% |
| **`ModernSetTransformer` (`Trial 5`, `split_lenses`)** | 1.08M | 0 | Yes | 2.0579 (u=2400) | ~1.0 | 38.6% (`56`) | 2.103 | 3.3% (`4`) | 0.736 | 19.0% |
| **`ModernSetTransformer` (`none`, Qwen only)** | 2.25M | 0 | Yes | 2.1490 (u=5100) | 0.55 | 28.3% (`41`) | 1.779 | 6.6% (`8`) | 0.826 | 21.5% |
| **Legacy `SetTransformer` (`dropout=0.0`)** | 1.72M | 0 | Yes | 2.4180 (u=2400) | ~1.99 | 24.1% (`35`) | 1.614 | — | — | — |

### Multimodal `ModernSetTransformer` Ablation (`0.6B` + Char-CNN + CMUdict Phonetic Nodes, Synthetic `val`)

| Run | Params | Best `val_loss` | Syn `val` Solve | Syn Mean Groups | 1st-Guess | Yellow | Green | Blue | Purple |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MST` `none` (Qwen only)** | 2.25M | **2.1490** | 28.3% (`41`) | 1.779 | **48.3%** | 46.9% | 47.6% | 54.5% | 29.0% |
| **`MST` Option A (`concat`)** | 2.23M | 2.2318 | **35.9% (`52`)** | **1.931** | 45.5% | 50.3% | 48.3% | **56.6%** | **37.9%** |
| **`MST` Option B (`gated`, bias=-2)** | 2.49M | 2.1710 | 32.4% (`47`) | 1.862 | **48.3%** | 51.7% | **49.7%** | 51.0% | 33.8% |
| **`MST` Option C (`split_lenses`, bias=-2)** | 2.51M | 2.1545 | 32.4% (`47`) | 1.862 | 44.1% | **54.5%** | 48.3% | 50.3% | 33.1% |
| **Optuna `Trial 5` (`split_lenses`, `wd=0.173`, `w=128`)** | 1.08M | **2.0579** | **38.6% (`56`)** | **2.103** | **51.7%** | **57.9%** | **53.8%** | **58.6%** | **40.0%** |
| **Optuna `Trial 16` (`concat`, `wd=0.058`, `w=192`)** | 1.35M | 2.0448 | 37.2% (`54`) | 1.972 | 50.3% | 52.4% | 48.3% | 57.2% | 39.3% |
| **Optuna `Trial 3` (`concat`, `wd=0.117`, `w=192`)** | 1.05M | **2.0323** | 35.9% (`52`) | 1.966 | **51.7%** | 53.1% | 49.0% | 57.2% | 37.2% |

### Diagnostic Findings from Architecture Exploration
- **Legacy `SetTransformer` `dropout=0.1` stall:** Passing `--dropout 0.1` into `MultiheadAttention` over only 4-token quartets dropped attention signal enough to trap the model at uniform random chance (`val_loss = 5.1897`, `0/145` solved). Setting `attn_dropout = 0.0` immediately fixed optimization (`6.505 → 0.558` in 30 steps on 4 real boards).
- **Board-global context helped `RelationalGraphTransformer` transfer (`14.0% → 17.4%`, `+3.4 pts`):** Removing `full_encoder` and external edge contrast (`attn_layers=0`, `--no-external-edges`) actually *hurt* both synthetic `val` (`44.8% → 42.1%`) and NYT `test` (`17.4% → 14.0%`).
- **Additive message passing vs. bilinear `Q K^T` attention:** Even at similar/smaller parameter counts (`0.29M–0.45M`), `EdgeBiasedAttentionBlock`'s bilinear `(W_Q h_i)^T (W_K h_j)` attention + residual FFN memorized synthetic Qwen subspaces (`train 1.39–1.66` vs. GINE's `2.19`). `CandidateGINE`'s additive `ReLU(h_j + W_e e_ij)` message passing forces pairwise comparison through the 15 domain-invariant edge channels, producing dramatically better zero-shot transfer.
- **Surface-form audit:** Checking `full-v1/train/puzzles.json` showed mild tier skew (`yellow`: `9.9%` multiword / `86.1%` CMUdict, `green`: `15.4%` / `81.7%`, `blue`: `6.2%` / `91.2%`, `purple`: `3.6%` / `93.2%`), confirming that even Qwen-only `ModernSetTransformer` (`6.6%` NYT) collapsed mainly from absolute-coordinate overfitting rather than surface-form shortcuts alone.

---

## 2. Embedding Scaling: `Qwen/Qwen3-Embedding-0.6B` (`1024-d`) vs. `4B` (`2560-d`)

### Hybrid GPU/CPU Loading on RTX 3070 (8 GB VRAM)
- `Qwen/Qwen3-Embedding-4B` (commit `5cf2132abc99cad020ac570b19d031efec650f2b`, `36` layers, `2560-d`, `7.49 GiB` in `bfloat16`) slightly exceeds 8 GB VRAM if placed wholesale on CUDA.
- Keeping **only `embed_tokens` + `norm` on CPU** and placing **all `36/36` Transformer layers on CUDA** via `HybridSentenceTransformer` (`scripts/eval_synthetic_gine.py`) fits in `7,177 / 8,192 MiB` VRAM, matches full-CUDA output (verified cosine `0.99995+` on `Qwen3Model`), and embedded **`23,977` unique words/fragments in `0.8 min` (`483.2 words/s`)** using batched SQLite writes (`TensorCache.put_many`).
- *(Note: placing only `24/36` layers on CUDA with `--threads 2` ran at `< 8 words/s` because of CPU-bound Transformer layers; moving all `36/36` layers to CUDA gave a >60× speedup.)*

### Head-to-Head Results (`4,000` synthetic train, `0` NYT seen)

| Model | Embedding | Params | Best `val_loss` | Syn `val` (`145`) | Syn Groups | Syn 1st | NYT `test` (`121`) | NYT Groups | NYT 1st | NYT Y / G / B / P |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`StandaloneCandidateGINE`** | `0.6B` (`1024-d`) | 0.35M | 2.2966 (u=3300) | 37.2% (`54`) | 2.124 | 51.7% | 22.3% (`27`) | 1.521 | 31.4% | 53.7 / 41.3 / 33.9 / 23.1 |
| **`StandaloneCandidateGINE`** | **`4B` (`2560-d`)** | **0.71M** | **2.1005 (u=2700)** | **47.6% (`69`)** | **2.400** | 49.7% | **30.6% (`37`)** | **1.736** | **38.0%** | **57.9 / 43.8 / 38.8 / 33.1** |
| **`RelationalGraphTransformer` (board)** | `0.6B` (`1024-d`) | 0.45M | 1.7000 (u=3600) | 44.8% (`65`) | 2.352 | 56.6% | 17.4% (`21`) | 1.331 | 28.9% | 50.4 / 34.7 / 28.1 / 19.8 |
| **`RelationalGraphTransformer` (board)** | **`4B` (`2560-d`)** | **0.60M** | **1.5197 (u=3000)** | **46.9% (`68`)** | **2.441** | **58.6%** | 16.5% (`20`) | 1.240 | 29.8% | 47.9 / 34.7 / 23.1 / 18.2 |
| **`ModernSetTransformer` (edge-free)** | `0.6B` (`1024-d`) | 2.25M | 2.1490 (u=5100) | 28.3% (`41`) | 1.779 | 48.3% | 6.6% (`8`) | 0.826 | 21.5% | 33.1 / 29.8 / 12.4 / 7.4 |
| **`ModernSetTransformer` (edge-free)** | **`4B` (`2560-d`)** | **2.65M** | **1.8355 (u=3600)** | **40.0% (`58`)** | **2.221** | **55.9%** | 8.3% (`10`) | 0.876 | 28.1% | 34.7 / 24.0 / 19.0 / 9.9 |

*Reference in-domain baseline (`0.6B`, trained on `1,089` real NYT puzzles): `22.3%` (`27/121`), `1.504` mean groups, `35.5%` 1st-guess (Yellow `56.2%`, Green `43.8%`, Blue `28.1%`, Purple `22.3%`).*

### Synthetic `val` (`145`) Difficulty Band & Bridge Breakdown (`4B` Runs)

| Model | `low` (`n=40`) | `medium` (`n=51`) | `hard` (`n=34`) | `very_hard` (`n=20`) | `0b` (`n=3`) | `1b` (`n=58`) | `2b` (`n=69`) | `3b` (`n=14`) | `4b` (`n=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gine-qwen4b-15e`** | **72.5%** (`29`) | **56.9%** (`29`) | 20.6% (`7`) | 20.0% (`4`) | **100%** | **62.1%** | 39.1% | 21.4% | 0% |
| **`rgt-board-qwen4b-15e`** | 62.5% (`25`) | 54.9% (`28`) | **23.5%** (`8`) | **35.0%** (`7`) | 66.7% | 53.4% | **43.5%** | **28.6%** | **100%** |
| **`mst-qwen4b-only`** | 52.5% (`21`) | 47.1% (`24`) | 20.6% (`7`) | 30.0% (`6`) | 33.3% | 50.0% | 36.2% | 21.4% | 0% |

### Per-Relation Synthetic `val` Solve Rates (`n >= 8`, `0.6B → 4B`)

| Tier | Relation Type | N | `GINE-0.6B` | `GINE-4B` | `RGT-4B` | `MST-4B` |
|---|---|---:|---:|---:|---:|---:|
| blue | `entity_class` | 85 | 52.9% | 65.9% | 72.9% | **76.5%** |
| blue | `performed_by` | 33 | 21.2% | 30.3% | **39.4%** | 27.3% |
| blue | `instance_hyponym` | 15 | **100.0%** | 93.3% | 86.7% | 80.0% |
| green | `category` | 89 | 53.9% | **62.9%** | 61.8% | 56.2% |
| green | `semantic_frame` | 34 | **73.5%** | 70.6% | 52.9% | 55.9% |
| purple | `phrase_left_context` | 21 | 23.8% | **33.3%** | **33.3%** | 19.0% |
| purple | `phrase_right_context` | 19 | 57.9% | **68.4%** | 47.4% | 42.1% |
| purple | `rhyme` | 15 | 46.7% | 46.7% | **66.7%** | 53.3% |
| purple | `initial_swap_to_set` | 15 | 33.3% | 40.0% | **46.7%** | **46.7%** |
| purple | `polysemy` | 12 | 58.3% | **66.7%** | **66.7%** | **66.7%** |
| purple | `suffix_of_set` | 10 | 20.0% | **40.0%** | **40.0%** | **40.0%** |
| purple | `letter_add_to_set` | 9 | 33.3% | 44.4% | **55.6%** | **55.6%** |
| purple | `homonym` | 8 | 50.0% | **75.0%** | **75.0%** | 37.5% |
| purple | `letter_drop_to_set` | 8 | 25.0% | 37.5% | 25.0% | **50.0%** |
| purple | `prefix_of_set` | 8 | **50.0%** | 37.5% | 37.5% | 37.5% |
| purple | `anagram_of_set` | 8 | 25.0% | 37.5% | **62.5%** | **62.5%** |
| yellow | `hyponym` | 56 | 73.2% | 71.4% | **78.6%** | 51.8% |
| yellow | `category` | 47 | 57.4% | **61.7%** | 55.3% | 55.3% |
| yellow | `adjective_similarity` | 36 | 55.6% | 58.3% | **66.7%** | **66.7%** |

---

## 3. Synthetic Data Scaling Curve (`StandaloneCandidateGINE` + `Qwen3-Embedding-4B`: `500 → 4,000`)

### Design: Stratified Nested Subsampling (`--max-train-puzzles`, `--cache-only`)
- `data/datasets/full-v1/train/puzzles.json` interleaved difficulty buckets round-robin until `very_hard` exhausted at `400`, so naive prefix slicing (`[:500]`, `[:1000]`) contains `25%` `very_hard` instead of the full dataset's `25% low / 35% medium / 30% hard / 10% very_hard` distribution.
- `subsample_synthetic_puzzles` (`src/nyt_connections_solver/data_loader.py`) stratifies by `difficulty_band` with sequential Sainte-Laguë apportionment (`subsample_seed=42`), producing **strictly nested** subsets `S_500 ⊂ S_1000 ⊂ S_2000 ⊂ S_3000 ⊂ S_4000` with exact `25% / 35% / 30% / 10%` ratios at every point.
- All 4 new runs (`500`–`3,000`) reused the already-cached `Qwen/Qwen3-Embedding-4B` vectors (`revision=5cf2132abc99cad020ac570b19d031efec650f2b`, `dim=2560`) via `--cache-only`, matching `gine-qwen4b-15e` (`seed=10`, `batch_size=16`, `lr=0.000980`, `wd=0.005032`, `0` NYT seen).

### 5-Point Scaling Results (`StandaloneCandidateGINE`, `0.71M` params, 15 edges)

| Train `N` | Unique `relation_id`s | Bands (`L / M / H / VH`) | Best Update / Budget | Best `val_loss` | Train @ Best | Gap (`val - train`) | Syn `val` (`145`) | Syn Groups | Syn 1st | NYT `test` (`121`) | NYT Groups | NYT 1st | NYT Y / G / B / P |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **500** | 1,892 | `125 / 175 / 150 / 50` | `900 / 3600` | 2.3905 | 1.8155 | +0.575 | 47.6% (`69`) | 2.386 | 48.3% | 21.5% (`26`) | 1.471 | **38.8%** | 51.2 / 42.1 / 29.8 / 24.0 |
| **1,000** | 3,601 | `250 / 350 / 300 / 100` | `2250 / 4500` | 2.2237 | 1.7756 | +0.448 | 46.2% (`67`) | 2.338 | **53.1%** | 28.9% (`35`) | 1.736 | 37.2% | **60.3** / 43.8 / 38.0 / 31.4 |
| **2,000** | 6,471 | `500 / 700 / 600 / 200` | `4500 / 6000` | 2.1462 | 1.9109 | +0.235 | 44.8% (`65`) | 2.310 | 46.9% | **30.6% (`37`)** | **1.752** | 38.0% | 58.7 / **45.5** / **38.8** / 32.2 |
| **3,000** | 8,859 | `750 / 1050 / 900 / 300` | `3600 / 6000` | **2.0911** | 1.9913 | +0.100 | **48.3% (`70`)** | **2.448** | 51.0% | 27.3% (`33`) | 1.719 | 36.4% | 57.9 / **45.5** / 38.0 / 30.6 |
| **4,000** | 10,825 | `1000 / 1400 / 1200 / 400` | `2700 / 6000` | 2.1005 | 2.0221 | **+0.078** | 47.6% (`69`) | 2.400 | 49.7% | **30.6% (`37`)** | 1.736 | 38.0% | 57.9 / 43.8 / **38.8** / **33.1** |

*Note: on `N=121` NYT `test` puzzles, binomial standard error around `30%` is `±4.2 pts` (`~±5` puzzles); `mean_correct_groups` across `1k–4k` sits in a tight `1.719–1.752` band. For `N=500`, `final_val` climbed to `2.9594` (strong overfitting past `u=900`); by `N=4,000`, `final_val` stayed at `2.1570`.*

### Synthetic `val` (`145`) by Difficulty Band Across Dataset Size

| Train `N` | `low` (`n=40`) | `medium` (`n=51`) | `hard` (`n=34`) | `very_hard` (`n=20`) |
|---:|---:|---:|---:|---:|
| **500** | 67.5% (`27`, `3.02g`) | 56.9% (`29`, `2.67g`) | 23.5% (`8`, `1.53g`) | 25.0% (`5`, `1.85g`) |
| **1,000** | 65.0% (`26`, `2.95g`) | 52.9% (`27`, `2.53g`) | 20.6% (`7`, `1.50g`) | **35.0% (`7`, `2.05g`)** |
| **2,000** | 62.5% (`25`, `2.88g`) | **60.8% (`31`, `2.82g`)** | 17.6% (`6`, `1.38g`) | 15.0% (`3`, `1.45g`) |
| **3,000** | 70.0% (`28`, `3.15g`) | 52.9% (`27`, `2.61g`) | **29.4% (`10`, `1.71g`)** | 25.0% (`5`, `1.90g`) |
| **4,000** | **72.5% (`29`, `3.20g`)** | 56.9% (`29`, `2.69g`) | 20.6% (`7`, `1.47g`) | 20.0% (`4`, `1.65g`) |

### Marginal Returns & Recommendation on Generating >4,000 Puzzles
- **Unique relation novelty drops rapidly:** `500 → 1,000` added `+1,709` unique `relation_id`s (`90.3%` new per slot); `1,000 → 2,000` added `+2,870` (`71.8%`); `2,000 → 3,000` added `+2,388` (`59.7%`); `3,000 → 4,000` added only `+1,966` (`49.2%`, i.e., over half of new group slots reuse an existing relation).
- **The model is no longer data-starved — it is representation/feature-bound:** The train–val gap collapsed from **`+0.575` (`500`)** to **`+0.448` (`1,000`) → `+0.235` (`2,000`) → `+0.100` (`3,000`) → `+0.078` (`4,000`)**, while `best_val_loss` flattened (`2.0911` at `3k` vs `2.1005` at `4k`) and zero-shot NYT `test` plateaued from `1k–4k` (`1.719–1.752` mean groups).
- **Recommendation:** Do **not** spend compute generating `6k–10k+` more puzzles from the current graph and 15 edge channels yet. Prioritize higher-leverage axes first: (1) full `1,210`-puzzle NYT zero-shot eval (drops SE from `±4.2 pts` to `±1.3 pts`) + multi-seed stability, (2) domain-invariant edge channels (`include_phonetics`, `include_letter_edits`, `include_concept_witnesses`), and (3) `Qwen/Qwen3-Embedding-8B` (`4096-d`) or `BoardGINE` + `Qwen3-Embedding-4B`.

---

## 4. Domain-Invariant Edge & Quartet-Witness Ablation (`StandaloneCandidateGINE` + `Qwen3-Embedding-4B`: `15e → 52e`)

All 5 arms match `gine-qwen4b-15e` identically (`4,000` `full-v1` synthetic train, `145` zero-leakage `pilot-v1` synthetic `val`, `121` zero-shot NYT `test`, `seed=10`, `batch_size=16`, `updates=6000`, `eval_every=300`, `0` NYT seen). Optional providers added:
- **`+phonetics` (`+6`):** CMUdict homophones, phoneme edit similarity, shared rhyme, homophone-alternative semantic cosine, prefix/suffix phonetic similarity (`3,956` new homophone alternatives embedded on `4B`).
- **`+letter_edits` (`+20`):** One-letter substitution & deletion semantic similarity + reading specificity across 5 alignments (`5,796` new 1-edit vocabulary words embedded on `4B`).
- **`+witnesses` (`+11`, exact 4-word candidate overrides):** `SharedWordNetConcept` (`+1`, WordNet ancestor specificity shared by all 4 words) + `SharedLetterEditTargets` (`+10`, exact common `(position, target)` witness across all 4 words; exact frequent-witness prefilter added to `edit_targets.py`).
- **`+sum16` (`--edge-summary-width 16`):** Direct quartet `(mean, min, weakest_word)` edge-summary MLP concatenated into the readout.

### 6-Arm Comparison

| Arm | Edges (`cand`, `sum`) | Best Update | Best `val_loss` | Gap (`val - tr`) | Syn `val` (`145`) | Syn Groups | Syn 1st | NYT `test` (`121`) | NYT Groups | NYT 1st | NYT Y / G / B / P | `W / L` vs `15e` | `1-away` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| **`15e-control`** | `15` (`0`, `0`) | 2700 | 2.1005 | +0.078 | 47.6% (`69`) | 2.400 | 49.7% | 30.6% (`37`) | 1.736 | 38.0% | 57.9 / 43.8 / 38.8 / 33.1 | — | 211 |
| **`phonetics-21e`** | `21` (`0`, `0`) | 3300 | 2.0162 | +0.077 | 49.0% (`71`) | 2.476 | 55.2% | 28.1% (`34`) | 1.661 | 35.5% | 59.5 / 43.0 / 33.1 / 30.6 | `+7 / -10` | 216 |
| **`letter-edits-35e`** | `35` (`0`, `0`) | 5100 | 2.0669 | +0.129 | 44.1% (`64`) | 2.324 | 53.1% | 31.4% (`38`) | 1.785 | 36.4% | 59.5 / 45.5 / 39.7 / 33.9 | `+6 / -5` | 200 |
| **`witnesses-26e`** | **`26` (`11`, `0`)** | 4500 | 1.8794 | +0.118 | **53.1% (`77`)** | 2.600 | 56.6% | **33.9% (`41`)** | **1.909** | **47.9%** | 62.0 / **49.6** / **42.1** / **37.2** | `+10 / -6` | 202 |
| **`all-52e`** | `52` (`11`, `0`) | 2100 | **1.8153** | **+0.071** | 51.7% (`75`) | **2.614** | **61.4%** | 31.4% (`38`) | 1.769 | 43.8% | **63.6** / 44.6 / 34.7 / 33.9 | `+7 / -6` | 210 |
| **`all-52e-sum16`** | `52` (`11`, `16`) | 4800 | 1.8155 | +0.095 | 49.0% (`71`) | 2.517 | 60.7% | **33.9% (`41`)** | 1.884 | 47.1% | **63.6** / 47.9 / 39.7 / **37.2** | **`+12 / -8`** | **191** |

### Synthetic `val` (`145`) Difficulty Band Breakdown

| Arm | `low` (`n=40`) | `medium` (`n=51`) | `hard` (`n=34`) | `very_hard` (`n=20`) |
|---|---:|---:|---:|---:|
| **`15e-control`** | **72.5%** (`29`, `3.20g`) | 56.9% (`29`, `2.69g`) | 20.6% (`7`, `1.47g`) | 20.0% (`4`, `1.65g`) |
| **`phonetics-21e`** | 67.5% (`27`, `3.02g`) | 56.9% (`29`, `2.71g`) | 26.5% (`9`, `1.71g`) | 30.0% (`6`, `2.10g`) |
| **`letter-edits-35e`** | 65.0% (`26`, `3.02g`) | 52.9% (`27`, `2.57g`) | 11.8% (`4`, `1.26g`) | **35.0%** (`7`, `2.10g`) |
| **`witnesses-26e`** | 67.5% (`27`, `3.05g`) | 62.7% (`32`, `2.90g`) | **35.3%** (`12`, `1.97g`) | 30.0% (`6`, `2.00g`) |
| **`all-52e`** | 70.0% (`28`, `3.02g`) | 62.7% (`32`, `2.96g`) | 29.4% (`10`, **`2.03g`**) | 25.0% (`5`, `1.90g`) |
| **`all-52e-sum16`** | 60.0% (`24`, `2.80g`) | **66.7%** (`34`, **`3.06g`**) | 23.5% (`8`, `1.71g`) | 25.0% (`5`, `1.95g`) |

### Per-Relation Synthetic `val` Solve Rates (`n >= 8`)

| Tier | Relation Type | N | `15e` | `phon-21e` | `ledit-35e` | `wit-26e` | `all-52e` | `all-52e-s16` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| blue | `entity_class` | 85 | 65.9% | 64.7% | 63.5% | 71.8% | **74.1%** | 68.2% |
| blue | `performed_by` | 33 | 30.3% | 33.3% | 36.4% | 39.4% | **42.4%** | 39.4% |
| blue | `instance_hyponym` | 15 | 93.3% | 93.3% | 86.7% | **100.0%** | **100.0%** | **100.0%** |
| green | `category` | 89 | 62.9% | 62.9% | 60.7% | 65.2% | **66.3%** | 64.0% |
| green | `semantic_frame` | 34 | 70.6% | 70.6% | 64.7% | **73.5%** | 61.8% | 58.8% |
| purple | `phrase_left_context` | 21 | 33.3% | 28.6% | 28.6% | **47.6%** | 28.6% | 23.8% |
| purple | `phrase_right_context` | 19 | 68.4% | **73.7%** | 57.9% | 63.2% | 63.2% | 68.4% |
| purple | `rhyme` | 15 | 46.7% | **100.0%** | 53.3% | 66.7% | **100.0%** | **100.0%** |
| purple | `initial_swap_to_set` | 15 | 40.0% | 40.0% | **53.3%** | 40.0% | 40.0% | **53.3%** |
| purple | `polysemy` | 12 | 66.7% | 58.3% | 66.7% | **75.0%** | 66.7% | 66.7% |
| purple | `suffix_of_set` | 10 | 40.0% | 40.0% | 40.0% | **50.0%** | **50.0%** | 40.0% |
| purple | `letter_add_to_set` | 9 | **44.4%** | **44.4%** | 33.3% | **44.4%** | **44.4%** | 33.3% |
| purple | `homonym` | 8 | **75.0%** | 62.5% | 62.5% | 62.5% | 50.0% | 37.5% |
| purple | `letter_drop_to_set` | 8 | **37.5%** | **37.5%** | 25.0% | **37.5%** | **37.5%** | **37.5%** |
| purple | `prefix_of_set` | 8 | 37.5% | **50.0%** | **50.0%** | 37.5% | **50.0%** | 25.0% |
| purple | `anagram_of_set` | 8 | 37.5% | 25.0% | 37.5% | 37.5% | 37.5% | **50.0%** |
| yellow | `hyponym` | 56 | 71.4% | 69.6% | 66.1% | 87.5% | **89.3%** | **89.3%** |
| yellow | `category` | 47 | 61.7% | **63.8%** | 57.4% | 57.4% | 55.3% | 57.4% |
| yellow | `adjective_similarity` | 36 | 58.3% | **72.2%** | 69.4% | 66.7% | **72.2%** | 69.4% |

### Diagnostic Findings
- **Exact 4-word candidate witnesses (`witnesses-26e`) is the standout winner:** Adding *only* `+11` exact-witness channels (`SharedWordNetConcept` + `SharedLetterEditTargets`, zero extra embedding lookups beyond board words) lifted **all four NYT colors** (`Y +4.1`, `G +5.8`, `B +3.3`, `P +4.1`), spiked `yellow hyponym` **`71.4% → 87.5%`**, `blue instance_hyponym` **`100%`**, `hard` synthetic `val` **`20.6% → 35.3%`**, and NYT 1st-guess **`38.0% → 47.9%` (`+9.9 pts`)**.
- **Single-family effects match their mechanisms:** `phonetics-21e` drove `rhyme` from **`46.7% → 100.0%`** (`15/15`), though its NYT `test` solve rate dipped (`28.1%`) — real NYT sound groups are largely homophones-of-categories rather than plain rhymes. `letter-edits-35e` lifted `initial_swap_to_set` (`40.0% → 53.3%`), `prefix_of_set` (`37.5% → 50.0%`), and nudged NYT `test` up (`31.4%`, `1.785g`).
- **Direct edge-summary MLP recovers full transfer at 52 channels:** Combining all 52 channels without `--edge-summary-width 16` (`all-52e`) hit the lowest synthetic `val_loss` (`1.8153`) and `61.4%` synthetic 1st-guess, while dipping on NYT (`31.4%`, `1.769g`). Adding `--edge-summary-width 16` (`all-52e-sum16`) restored **`33.9%` (`41/121`)**, **`1.884g`**, **`47.1%` 1st-guess**, lowest `one_away` (`191`), and **`W/L = +12 / -8`**.

---

## 5. Disjoint-Complement (`4 + Remaining N−4`) Architecture (`DisjointComplementGINE` + `Qwen3-Embedding-4B` + `witnesses-26e`)

### Design
- **`DisjointComplementGINE`** (`src/nyt_connections_solver/graph_models.py`) keeps `StandaloneCandidateGINE` strictly quartet-local on node embeddings and adds a zero-initialized residual MLP over **18 scale-invariant combinatorial features** computed purely from scalar base quartet scores $s_0(Q)$ on every `16 / 12 / 8`-word state:
  - **Disjoint-complement viability & orphan detection** across all words $w \in V \setminus Q$ (`orphan_min`, `orphan_4th`, `comp_mean`, `comp_max`, soft logsumexp variants, marginal probability covers).
  - **One-word-swap (`3-of-4`) rival margins** on local, complement, orphan, and joint partition scores, plus per-word rival poaching deficits.
  - **Optional `4 vs (N−4)` invariant edge-cut summary** (`--edge-cut-width 32`): internal `(mean, min, weakest_word)` vs. external `(max, mean, margin)` on the 26 domain-invariant edge channels.
- **Live Residual Re-scoring (`--score-mode current_board`):** Added to `FeedbackSearchHarness` (`src/nyt_connections_solver/feedback_search.py`) so the model re-scores the *current* `16 / 12 / 8`-word remaining board after each solved group rather than freezing depth-1 `16`-word scores.

### Controlled Comparison (`4,000` synthetic train, `145` zero-leakage `val`, `121` zero-shot NYT `test`, `witnesses-26e`)

| Model & Search Mode | Params | Best Update | Best `val_loss` (`2g / 3g / 4g`) | Gap (`val - tr`) | Syn `val` (`145`) | Syn Groups | Syn 1st | NYT `test` (`121`) | NYT Groups | NYT 1st | `1st_ok → Solve` | NYT Y / G / B / P | `W / L` vs `wit26` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`wit26-local` (`full_board`)** | 0.71M | `4500/6000` | 1.8794 (`1.493 / 1.937 / 2.208`) | +0.118 | **53.1% (`77`)** | 2.600 | 56.6% | **33.9% (`41`)** | **1.909** | 47.9% | **53.4%** (`31/58`) | **62.0 / 49.6 / 42.1 / 37.2** | — |
| **`disjoint-comb` (`full_board`)** | 0.72M | `4500/6000` | 1.2189 (`1.027 / 1.199 / 1.430`) | -0.008 | **53.1% (`77`)** | **2.703** | **65.5%** | 24.0% (`29`) | 1.636 | 47.9% | 41.4% (`24/58`) | 57.0 / 47.9 / 29.8 / 28.9 | `+4 / -16` |
| **`disjoint-comb` (`current_board`)** | 0.72M | `4500/6000` | — | — | 51.0% (`74`) | 2.641 | **65.5%** | 28.1% (`34`) | 1.744 | 47.9% | 48.3% (`28/58`) | 57.0 / **49.6** / 33.9 / 33.9 | `+6 / -13` |
| **`disjoint-full` (`full_board`)** | 0.73M | `6000/6000`* | **1.1738 (`0.990 / 1.146 / 1.385`)** | +0.049 | **53.1% (`77`)** | 2.697 | 64.1% | 26.4% (`32`) | 1.694 | **48.8%** | 42.4% (`25/59`) | 59.5 / 46.3 / 35.5 / 28.1 | `+2 / -11` |
| **`disjoint-full` (`current_board`)** | 0.73M | `6000/6000`* | — | — | 51.0% (`74`) | 2.586 | 64.1% | 30.6% (`37`) | 1.777 | **48.8%** | 47.5% (`28/59`) | 60.3 / 47.9 / 35.5 / 33.9 | `+6 / -10` |

*\*`disjoint-full` reached its lowest `val_loss` at the final checkpoint (`u=6000`), though progress had largely plateaued (`1.1955` at `u=3000` → `1.1738` at `u=6000`).*

### Synthetic `val` (`145`) Difficulty Band & Bridge-Count Breakdown

| Model & Search Mode | `low` (`n=40`) | `medium` (`n=51`) | `hard` (`n=34`) | `very_hard` (`n=20`) | `0b` (`n=3`) | `1b` (`n=58`) | `2b` (`n=69`) | `3b+` (`n=15`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`wit26-local` (`full_board`)** | 67.5% (`3.05g`) | 62.7% (`2.90g`) | **35.3%** (`1.97g`) | 30.0% (`2.00g`) | **100%** | 63.8% (`2.98g`) | 44.9% (`2.30g`) | **40.0%** (`2.20g`) |
| **`disjoint-comb` (`full_board`)** | 67.5% (`3.08g`) | **66.7%** (`3.06g`) | 29.4% (`2.00g`) | 30.0% (`2.25g`) | **100%** | **67.2%** (`3.07g`) | 43.5% (`2.43g`) | 33.3% (`2.27g`) |
| **`disjoint-comb` (`current_board`)** | 65.0% (`3.00g`) | 62.7% (`2.94g`) | 32.4% (`2.09g`) | 25.0% (`2.10g`) | **100%** | 58.6% (`2.90g`) | **46.4%** (`2.45g`) | 33.3% (`2.27g`) |
| **`disjoint-full` (`full_board`)** | **72.5%** (`3.20g`) | 64.7% (`3.08g`) | 23.5% (`1.82g`) | 35.0% (`2.20g`) | **100%** | **67.2%** (`3.12g`) | 42.0% (`2.36g`) | **40.0%** (`2.33g`) |
| **`disjoint-full` (`current_board`)** | 65.0% (`3.00g`) | 62.7% (`2.96g`) | 23.5% (`1.74g`) | **40.0%** (`2.25g`) | **100%** | 60.3% (`2.95g`) | 43.5% (`2.32g`) | **40.0%** (`2.13g`) |

### Diagnostic Takeaway: Why `val_loss` Dropped `-0.71` While NYT Solves Trailed `wit26-local`
1. **The disjoint complement head genuinely improved first-choice accuracy and `very_hard` boards:** `val_loss` dropped **`1.8794 → 1.1738`** with near-zero train–val gap (`+0.049`), synthetic `val` 1st-guess jumped **`56.6% → 65.5%`**, `very_hard` rose **`30.0% → 40.0%`**, and NYT `test` 1st-guess hit an all-time high of **`48.8%` (`59/121`)**.
2. **Over-sharpening under `probability_mass_with_floor` broke `full_board` summation:** Because `complement_head` sees global rival margins (`orphan_min`, `loc_vs_sw_max`, `poach_max`), it minimizes single-state softmax loss by heavily suppressing secondary groups (`21` NYT games stuck at 2 solved groups vs `16` for `wit26-local`).
3. **`current_board` live re-scoring recovered `+4.1 pts` (`+5` NYT puzzles) on both models with zero retraining:** Re-running the complement head on cleaned `12`- and `8`-word boards lifted `comb` **`24.0% → 28.1%`** and `full` **`26.4% → 30.6%`**, jumping NYT Purple **`+5.0 / +5.8 pts` (`28.1% → 33.9%`)** and `1st_ok → solved` from **`41.4% → 48.3%`**.

---

## 6. Peel-Off Plackett–Luce Objective (`peel_off_plackett_luce` + Final 8-Word Bipartition Term)

### Design
- **`peel_off_plackett_luce`** (`src/nyt_connections_solver/training.py`, `--loss peel_off_plackett_luce --bipart-weight 0.25`):
  - Orders true groups by the model's current scores $g_{(1)} \ge \dots \ge g_{(m)}$ (detached permutation), then at each peel step $t = 0 \dots m-2$ masks out all quartets overlapping already-peeled groups and minimizes conditional softmax loss + `0.1/0.1` floor over surviving disjoint quartets (`1,820 → 495 → 70`).
  - Adds `0.25 ×` exact 35-bipartition sum cross-entropy on the final 8 words (`g_(m-1) + g_(m)` vs. all 34 wrong splits) to keep the last two groups aligned with board-level partitioning.
  - All runs match `witnesses-26e` identically (`4,000` `full-v1` synthetic train, `145` zero-leakage `pilot-v1` synthetic `val`, `121` zero-shot NYT `test`, `Qwen/Qwen3-Embedding-4B`, `seed=10`, `batch_size=16`, `updates=6000`, `eval_every=300`, `0` NYT seen).

### Calibration Audit on Synthetic `val` (`145`, `16`-word board, sorted true groups `g_(1)..g_(4)`)

| Checkpoint | Loss | Best Update | Best `val_loss` (`2g / 3g / 4g`) | Mean Prob `g_(1)..g_(4)` | Dom Share | Median Rank `g_(1)..g_(4)` |
|---|---|---:|---:|---|---:|---|
| **`wit26-local-pm`** | `prob_mass` | `4500/6000` | 1.8794 (`1.493 / 1.937 / 2.208`) | `[32.7, 2.33, 0.16, 0.01]%` | 87.1% | `[1, 17, 148, 844]` |
| **`wit26-local-pl`** | `peel_off_pl` | `5700/6000` | 2.5034 (`1.801 / 2.546 / 3.163`) | `[36.8, 2.07, 0.19, 0.01]%` | 88.2% | `[1, 20, 157, 916]` |
| **`disj-comb-pm`** | `prob_mass` | `4500/6000` | 1.2189 (`1.027 / 1.199 / 1.430`) | `[45.0, 6.13, 1.17, 0.23]%` | 83.0% | `[1, 5, 23, 161]` |
| **`disj-comb-pl`** | `peel_off_pl` | `5700/6000` | 2.1533 (`1.251 / 2.207 / 3.002`) | `[40.2, 4.79, 0.98, 0.13]%` | 80.7% | `[1, 6, 23, 139]` |
| **`disj-full-pm`** | `prob_mass` | `6000/6000` | 1.1738 (`0.990 / 1.146 / 1.385`) | `[46.1, 6.24, 1.15, 0.11]%` | 82.6% | `[1, 4, 23, 121]` |
| **`disj-full-pl`** | `peel_off_pl` | `4200/6000` | 2.1265 (`1.243 / 2.170 / 2.967`) | `[39.8, 6.00, 1.11, 0.15]%` | **78.9%** | `[1, 4, 23, 143]` |

*(Note: `prob_mass` and `peel_off_pl` losses are on different scales and not directly comparable across objectives.)*

### Full Game-Evaluation Comparison (`witnesses-26e`, `Qwen3-Embedding-4B`)

| Model & Search Mode | Syn `val` (`145`) | Syn Groups | Syn 1st | NYT `test` (`121`) | NYT Groups | NYT 1st | `1st_ok → Solve` | NYT `hist [0,1,2,4]` | NYT Y / G / B / P | `W / L` vs `wit26-pm` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **`wit26-local-pm` (`full_board`)** | 53.1% (`77`) | 2.600 | 56.6% | **33.9% (`41`)** | **1.909** | 47.9% (`58`) | 53.4% | `[29, 35, 16, 41]` | 62.0 / 49.6 / **42.1** / **37.2** | — |
| **`wit26-local-pl` (`full_board`)** | 53.8% (`78`) | 2.703 | 59.3% | **33.9% (`41`)** | 1.876 | 48.8% (`59`) | **55.9%** | `[31, 35, 14, 41]` | **62.8** / 47.1 / 41.3 / 36.4 | `+5 / -5` |
| **`disj-comb-pm` (`full_board`)** | 53.1% (`77`) | 2.703 | 65.5% | 24.0% (`29`) | 1.636 | 47.9% (`58`) | 41.4% | `[31, 40, 21, 29]` | 57.0 / 47.9 / 29.8 / 28.9 | `+4 / -16` |
| **`disj-comb-pm` (`current_board`)** | 51.0% (`74`) | 2.641 | 65.5% | 28.1% (`34`) | 1.744 | 47.9% (`58`) | 48.3% | `[31, 37, 19, 34]` | 57.0 / 49.6 / 33.9 / 33.9 | `+6 / -13` |
| **`disj-comb-pl` (`full_board`)** | 50.3% (`73`) | 2.586 | 64.1% | 29.8% (`36`) | 1.843 | 49.6% (`60`) | 51.7% | `[27, 37, 21, 36]` | 61.2 / **50.4** / 38.0 / 34.7 | `+4 / -9` |
| **`disj-comb-pl` (`current_board`)** | 51.7% (`75`) | 2.628 | 64.1% | 30.6% (`37`) | 1.860 | 49.6% (`60`) | 55.0% | **`[27, 37, 20, 37]`** | 60.3 / 49.6 / 38.8 / **37.2** | `+3 / -7` |
| **`disj-full-pm` (`full_board`)** | 53.1% (`77`) | 2.697 | 64.1% | 26.4% (`32`) | 1.694 | 48.8% (`59`) | 42.4% | `[33, 35, 21, 32]` | 59.5 / 46.3 / 35.5 / 28.1 | `+2 / -11` |
| **`disj-full-pm` (`current_board`)** | 51.0% (`74`) | 2.586 | 64.1% | 30.6% (`37`) | 1.777 | 48.8% (`59`) | 47.5% | `[33, 35, 16, 37]` | 60.3 / 47.9 / 35.5 / 33.9 | `+6 / -10` |
| **`disj-full-pl` (`full_board`)** | **57.2% (`83`)** | **2.772** | **66.2%** | 25.6% (`31`) | 1.636 | **52.9% (`64`)** | 35.9% | `[33, 40, 17, 31]` | 58.7 / 43.8 / 33.1 / 28.1 | `+5 / -15` |
| **`disj-full-pl` (`current_board`)** | 55.2% (`80`) | 2.697 | **66.2%** | 28.9% (`35`) | 1.736 | **52.9% (`64`)** | 43.8% | `[33, 36, 17, 35]` | 59.5 / 47.1 / 34.7 / 32.2 | `+6 / -12` |
| **`disj-full-pl` (`path`)** | 52.4% (`76`) | 2.614 | 62.8% | 24.8% (`30`) | 1.669 | 44.6% (`54`) | 44.4% | `[32, 36, 23, 30]` | 60.3 / 45.5 / 33.9 / 27.3 | `+4 / -15` |

### Synthetic `val` Difficulty Band & Bridge-Count Breakdown (`peel_off_plackett_luce` Arms)

| Model & Search Mode | `low` (`n=40`) | `medium` (`n=51`) | `hard` (`n=34`) | `very_hard` (`n=20`) | `0b` (`n=3`) | `1b` (`n=58`) | `2b` (`n=69`) | `3b+` (`n=15`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`wit26-local-pl` (`full_board`)** | 75.0% | 62.7% | 32.4% | 25.0% | **100%** | 67.2% | 43.5% | **40.0%** |
| **`disj-comb-pl` (`full_board`)** | 62.5% | 66.7% | 29.4% | 20.0% | **100%** | 58.6% | 44.9% | 33.3% |
| **`disj-comb-pl` (`current_board`)** | 65.0% | 56.9% | **35.3%** | **40.0%** | **100%** | 56.9% | 49.3% | 33.3% |
| **`disj-full-pl` (`full_board`)** | **77.5%** | **72.5%** | 23.5% | 35.0% | **100%** | **70.7%** | 47.8% | **40.0%** |
| **`disj-full-pl` (`current_board`)** | 67.5% | 68.6% | 32.4% | 35.0% | **100%** | 62.1% | **50.7%** | **40.0%** |
| **`disj-full-pl` (`path`)** | 65.0% | 66.7% | 29.4% | 30.0% | **100%** | 63.8% | 44.9% | 33.3% |

### Full-Board-Only (`16w`, No `8`/`12w` Sub-States) Peel-Off Ablation (`StandaloneCandidateGINE`, `witnesses-26e`)

Added `--full-board-only` (`sizes=(4,)` in `make_state_loaders`) to test whether peel-off masking over full `16`-word boards replaces `2g/3g/4g` sub-state sampling for strictly quartet-local `StandaloneCandidateGINE` (`bipart_weight=0.25` vs `0.0`).

| Arm | States | `bipart_w` | Best Update | `4g` `val_loss` | `dom_share` | `med_rank g_(1)..g_(4)` | Syn `val` (`145`) | Syn `hard / very_hard` | NYT `test` (`121`) | NYT Groups | NYT 1st | `conv` | NYT `[0,1,2,4]` | `W / L` vs `pl-mix` |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|---|
| **`wit26-pm` (mixed)** | `2/3/4g` | — | `4500/6000` | 2.208 | 87.1% | `[1, 17, 148, 844]` | 53.1% (`2.600g`) | 35.3% / 30.0% | **33.9% (`41`)** | **1.909** | 47.9% | 53.4% | `[29, 35, 16, 41]` | `+5 / -5` |
| **`wit26-pl` (mixed)** | `2/3/4g` | `0.25` | `5700/6000` | 3.163 | 88.2% | `[1, 20, 157, 916]` | 53.8% (`2.703g`) | 32.4% / 25.0% | **33.9% (`41`)** | 1.876 | **48.8%** | **55.9%** | `[31, 35, 14, 41]` | — |
| **`wit26-pl` (`4g`-only)** | `4g` | `0.25` | `5700/6000` | 3.115 | 86.7% | `[1, 19, 177, 928]` | 55.2% (`2.759g`) | 32.4% / 35.0% | 30.6% (`37`) | 1.835 | 46.3% | 48.2% | `[33, 28, 23, 37]` | `+4 / -8` |
| **`wit26-pl` (`4g`, no bp)** | `4g` | `0.00` | `5700/6000` | 2.544 | 87.7% | `[1, 19, 195, 996]` | **57.2% (`2.772g`)** | **38.2% / 40.0%** | 28.1% (`34`) | 1.752 | 47.1% | 49.1% | `[32, 34, 21, 34]` | `+1 / -8` |

*Takeaway: `4g`-only peel-off tied our all-time-high Synthetic `val` (`57.2%`, `83/145`, `hard 38.2%`, `very_hard 40.0%`, `Purple 58.6%`), **but** both dropping `2g/3g` sub-states (`-3.3 pts` NYT, `h[2]: 14 → 23`) and dropping `bipart_weight=0.25` (`-2.5 pts` NYT) hurt zero-shot NYT transfer. Random `8`- and `12`-word sub-boards force `StandaloneCandidateGINE` to score hard remaining `{Blue, Purple}` pairs directly rather than leaning on peeled-off easy groups.*

### Diagnostic Takeaway
1. **Peel-Off Plackett–Luce directly fixes the `comb` secondary-group drop and creates a clean turn-1 vs. follow-up complementarity:**
   - **`disj-full-pl`** delivers **`57.2%` Syn `val` (`83/145`, `2.772g`, `66.2%` 1st-guess)** and **`52.9%` (`64/121`) zero-shot NYT `test` 1st-guess** (`+17.4 pts` above the NYT-trained `0.6B` baseline!).
   - **`disj-comb-pl` (`current_board`)** beats `disj-comb-pm` across both `full_board` (**`+5.8 pts`**, `24.0% → 29.8%`) and `current_board` (**`+2.5 pts`**, `28.1% → 30.6%`), lowering `0`-group NYT failures to `27/121` and raising `1st_ok → solve` conversion to **`55.0%`**.
   - **`wit26-local-pl`** ties the top NYT solve rate (**`33.9%`, `41/121`**) with the highest **`1st_ok → solve` conversion (`55.9%`)**.
2. **`current_board` decisively beats both `full_board` and `path` on `DisjointComplementGINE`:** on `disj-full-pl`, `current_board` (`28.9%`, `1.736g`) outperformed `full_board` (`25.6%`, `1.636g`) and `path` (`24.8%`, `1.669g`).
3. **High-leverage follow-up revealed:** **`disj-full-pl`** solves **`52.9%`** of NYT boards on turn 1 but converts only **`43.8%`** after turn 1, whereas **`wit26-local-pl`** converts **`55.9%`** after turn 1. Testing a **full `1,210`-puzzle NYT zero-shot eval** (SE `±1.3 pts`) plus a **depth-1/residual hybrid** (or `disj-full-pl`'s base head vs. complement head interpolation `base + α * delta` at test time!) can capture both!

---

## 7. Deterministic vs. Edge-Only ML vs. Node+Edge GINE Decomposition

To separate how much performance comes from **(a)** the engineered `26e`/`52e` edges + exact feedback search, **(b)** synthetic calibration of heterogeneous channel weights and `4 vs (N−4)` cut geometry, and **(c)** the learned `2560-d` `Qwen3-Embedding-4B` node-subspace projection + 3-layer GINE, we evaluated 16 edge-only baselines across three tiers in parallel.

### Protocol & Invariants
- **Zero `2560-d` node vectors by construction:** Every baseline uses `DummyNodeFeatures(dim=1)` returning all zeros (`(len(words), 1)`) and `CacheOnlyEncoder(2560)` over `Qwen/Qwen3-Embedding-4B` (`revision=5cf2132abc99cad020ac570b19d031efec650f2b`, cache `data/feature_cache/graph/features.sqlite3`). Across all three suites there were **`0` cache misses**.
- **Strict zero-NYT-leakage evaluation:** `145` zero-leakage `pilot-v1/val` synthetic puzzles and `121` zero-shot NYT `test` puzzles (`max_mistakes=4`, `shuffle_seed=0`, `beam_width=20`, `score_mode=full_board` for Tiers 1 & 3). No weights, thresholds, or formulas were tuned on NYT.
- **Exact global partition verification (Tier 1b):** The vectorized `(2,627,625, 4)` `int16` unordered 4-partition table (`20.0 MiB`) passed a `65`-state self-test matching `FeedbackConstraints.condition_candidates` **100% identically** (edge cases from `0` solved + `ONE_AWAY` through `3` solved + `1` remaining partition, plus `10` multi-turn simulated games).
- **Edge-only ML training (Tier 2):** Trained strictly on `4,000` `full-v1/train` puzzles (`seed=10`, `updates=6000`, `batch_size=32`, `eval_every=300`, mixed `2g/3g/4g` schedule, `peel_off_plackett_luce` with `floor_weight=0.1, floor_beta=0.1, bipart_weight=0.25`), checkpoint selected strictly by lowest synthetic `pilot-v1/val` loss (`best_update=6000` for all 5 models; still improving, no overfitting). External cut features (`ext_mean`, `cut_diff = int_mean - ext_mean`) are zeroed on the `11` four-word override channels (`15..25`) so 2-word external edges are never mixed with 4-word candidate witnesses.

### Complete 17-Row Unified Comparison (`pilot-v1/val` `145` & Zero-Shot NYT `test` `121`)

| Family | Method | Params | `val_loss` (`pl`) | Syn `val` (`145`) | Syn Groups | Syn 1st | NYT `test` (`121`) | NYT Groups | NYT 1st | NYT Y / G / B / P | `W / L` vs `wit26-pl` | `1-away` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| **0-param Exact Partition** | `exact_maximin_52e` | 0 | — | 2.1% (`3`) | 0.297 | 4.8% | 3.3% (`4`) | 0.314 | 4.1% | 7.4 / 6.6 / 5.8 / 11.6 | `+1 / -38` | 100 |
| **0-param Exact Partition** | `exact_modularity_26e` | 0 | — | 9.0% (`13`) | 0.890 | 35.9% | 7.4% (`9`) | 0.752 | 28.1% | 33.1 / 23.1 / 11.6 / 7.4 | `+3 / -35` | 159 |
| **0-param Exact Partition** | `exact_maximin_26e` | 0 | — | 10.3% (`15`) | 0.703 | 20.0% | 9.1% (`11`) | 0.702 | 22.3% | 24.8 / 16.5 / 13.2 / 15.7 | `+2 / -32` | 149 |
| **0-param Exact Partition** | `exact_marginal_consensus_26e` | 0 | — | 10.3% (`15`) | 0.786 | 21.4% | 9.1% (`11`) | 0.752 | 26.4% | 24.8 / 21.5 / 14.0 / 14.9 | `+2 / -32` | 157 |
| **0-param Heuristic** | `det_board_zmax_52e_maxfam` | 0 | — | 17.9% (`26`) | 1.269 | 26.9% | 9.9% (`12`) | 0.777 | 19.0% | 25.6 / 19.8 / 15.7 / 16.5 | `+0 / -29` | 154 |
| **0-param Heuristic** | `det_sem_clique` | 0 | — | 28.3% (`41`) | 1.648 | 33.8% | 11.6% (`14`) | 0.959 | 27.3% | 38.0 / 28.1 / 18.2 / 11.6 | `+2 / -29` | 177 |
| **0-param Heuristic** | `det_board_zmax_26e_maxfam` | 0 | — | 17.9% (`26`) | 1.262 | 28.3% | 11.6% (`14`) | 0.934 | 21.5% | 31.4 / 24.0 / 19.0 / 19.0 | `+3 / -30` | 149 |
| **0-param Heuristic** | `det_board_zmax_52e_add` | 0 | — | 31.0% (`45`) | 1.683 | 26.9% | 12.4% (`15`) | 0.975 | 27.3% | 33.9 / 26.4 / 20.7 / 16.5 | `+1 / -27` | 183 |
| **0-param Heuristic** | `det_sem_margin` | 0 | — | 28.3% (`41`) | 1.690 | 37.9% | 13.2% (`16`) | 1.041 | 26.4% | 39.7 / 30.6 / 20.7 / 13.2 | `+2 / -27` | 192 |
| **0-param Heuristic** | `det_max_witness_26e` | 0 | — | 29.0% (`42`) | 1.669 | 33.1% | 14.9% (`18`) | 1.107 | 29.8% | 40.5 / 29.8 / 20.7 / 19.8 | `+1 / -24` | 181 |
| **0-param Heuristic** | `det_board_zmax_26e_add` | 0 | — | 35.9% (`52`) | 1.924 | 38.6% | 18.2% (`22`) | 1.223 | 31.4% | 43.0 / 33.9 / 24.0 / 21.5 | `+3 / -22` | 180 |
| **Edge-only ML (no `x`)** | `edge_linear_26e` | 79 | 3.3226 | 36.6% (`53`) | 2.034 | 46.9% | 21.5% (`26`) | 1.471 | 41.3% | 55.4 / 39.7 / 27.3 / 24.8 | `+3 / -18` | 197 |
| **Edge-only ML (no `x`)** | `edge_linear_cut_26e` | 131 | 2.9866 | 44.8% (`65`) | 2.379 | 51.7% | 24.8% (`30`) | 1.554 | 40.5% | 55.4 / 41.3 / 32.2 / 26.4 | `+5 / -16` | 205 |
| **Edge-only ML (no `x`)** | `edge_mlp_52e` | 12,161 | 2.7107 | 47.6% (`69`) | 2.421 | 58.6% | 25.6% (`31`) | 1.603 | 41.3% | 55.4 / 43.8 / 33.1 / 28.1 | `+4 / -14` | 196 |
| **Edge-only ML (no `x`)** | `edge_mlp_26e` | 7,169 | 2.8131 | 50.3% (`73`) | 2.483 | 48.3% | 28.1% (`34`) | 1.669 | 46.3% | 57.9 / 43.8 / 35.5 / 29.8 | `+5 / -12` | 216 |
| **Edge-only ML (no `x`)** | `edge_mlp_cut_26e` | 10,497 | **2.2727** | 52.4% (`76`) | **2.703** | **62.1%** | 28.1% (`34`) | 1.694 | 47.9% | 56.2 / **47.1** / 33.9 / 32.2 | `+4 / -11` | 217 |
| **Full GINE (`2560-d` `x`)** | **`gine-qwen4b-wit26-pl`** | 715,460 | 2.5034 | **53.8% (`78`)** | **2.703** | 59.3% | **33.9% (`41`)** | **1.876** | **48.8%** | **62.8 / 47.1 / 41.3 / 36.4** | — | 212 |

*(Note: `edge_mlp_cut_26e` reached `val_loss=2.2727` (`2g=1.479 / 3g=2.288 / 4g=3.051`, `train=2.3716`), beating `gine-qwen4b-wit26-pl`'s `2.5034` on the `peel_off_plackett_luce` synthetic objective despite having `68×` fewer parameters and zero `2560-d` node vectors.)*

### Interpretable Learned Linear Weights (`edge_linear_26e` vs. `edge_linear_cut_26e`)

| Rank | `edge_linear_26e` (`bias=+2.7366`, `train=3.3373`) | Weight | `edge_linear_cut_26e` (`bias=+3.0565`, `train=3.0122`) | Weight |
|---:|---|---:|---|---:|
| 1 | `mean:semantic_cosine` | `+14.322` | `ext_mean:semantic_cosine` | `-14.015` |
| 2 | `weakest:semantic_cosine` | `+14.107` | `cut_diff:semantic_cosine` | `+13.773` |
| 3 | `min:semantic_cosine` | `+14.019` | `mean:semantic_cosine` | `+13.313` |
| 4 | `mean:sense_jaccard` | `+10.825` | `weakest:semantic_cosine` | `+13.165` |
| 5 | `mean:rare_concept_jaccard` | `+10.663` | `min:semantic_cosine` | `+13.046` |
| 6 | `weakest:sense_jaccard` | `+8.633` | `ext_mean:rare_concept_jaccard` | `-10.999` |
| 7 | `weakest:rare_concept_jaccard` | `+7.376` | `ext_mean:sense_jaccard` | `-9.899` |
| 8 | `mean:common_suffix` | `+6.406` | `cut_diff:rare_concept_jaccard` | `+8.356` |
| 9 | `min:rare_concept_jaccard` | `+5.008` | `ext_mean:shared_following_word` | `-7.766` |
| 10 | `mean:shared_preceding_word` | `+4.515` | `ext_mean:common_suffix` | `-7.399` |

### Writeup-Ready Attribution Takeaways
1. **Why 0-parameter deterministic rules and exact 2.63M-partitioning stall at `9.1%–18.2%`:** Uncalibrated relation families are not commensurable (`semantic_cosine` vs. IC-weighted witnesses vs. `character_multiset_overlap` in the `Anagrams` provider). Board-level `z`-standardization (`maxfam`) explodes on sparse single-hit families (`1` nonzero quartet out of `1,820` yields `z ≈ sqrt(1819) ≈ 42.65`), and adding raw `52e` phonetic/edit mins degraded every baseline (`18.2% → 12.4%`, `9.1% → 3.3%`, `28.1% → 25.6%`) without learned gating.
2. **What synthetic edge calibration + `4 vs (N−4)` cut geometry buys (`18.2% → 28.1%`, `+9.9 pts` NYT; `35.9% → 52.4%`, `+16.5 pts` Syn `val`):** Learning how to place heterogeneous semantic, taxonomic, phrase/affix, and edit-witness cliques onto one log-probability scale immediately lifts NYT (`79`-param linear `21.5%`). Penalizing external leakage across the `4 vs (N−4)` boundary (`ext_mean` negative, `cut_diff` positive) delivers massive calibration gains at both linear (`val_loss 3.3226 → 2.9866`, NYT `21.5% → 24.8%`) and MLP (`val_loss 2.8131 → 2.2727`, Syn `val` 1st-guess `48.3% → 62.1%`) scales.
3. **What the `2560-d` `Qwen3-Embedding-4B` node projection + 3-layer GINE buys (`28.1% → 33.9%`, `+5.8 pts` NYT):** Even after optimal synthetic edge calibration + cut margins, adding the learned `2560 → 256` node projection and additive GINE message passing gains `+7` NYT puzzles (`+0.182` mean groups), lifted broadly across **`Yellow (+6.6)`**, **`Blue (+7.4)`**, and **`Purple (+4.2)`** — separating parallel category/slot membership from topical association and scoring open-world NYT groups where symbolic edges are `0.0`.
4. **The missing quadrant in our $2 \times 2$ design table (`¬A, +B`):**

| `s0` Combinatorial Orphan/Swap3 Head (`A`) | No Edge-Cut (`¬B`) | With `4 vs (N−4)` Edge-Cut (`+B`) |
|---|---|---|
| **No `s0` complement head (`¬A`)** | `wit26-local-pl`: **`33.9%`** NYT, `48.8%` 1st, `55.9%` conv | **Untested (`StandaloneCandidateGINE` + clean pairwise cut)** |
| **With `s0` complement head (`+A`)** | `disj-comb-pl`: `29.8%` / `30.6%` NYT, `49.6%` 1st | `disj-full-pl`: `25.6%` / `28.9%` NYT, **`52.9%` 1st**, **`57.2%` Syn `val`** |

Adding clean pairwise `4 vs (N−4)` edge-cut margins (`0..14` only, excluding 4-word override channels `15..25` from `ext_mean`/`ext_max`) directly to `StandaloneCandidateGINE` tests the missing `(¬A, +B)` cell without `DisjointComplementGINE`'s multi-turn orphan-panic distortion.

---

## 8. Overnight 12-Run Exploration (Candidate Cuts, Difficulty/Curriculum, Horizon, CLIP Visual Modalities & Co-Clustering)

**Date:** 2026-12-27 (`1h 05m 59s` sequential on RTX 3070; `0` failures, `0` cache misses).
All 12 runs trained strictly on `data/datasets/full-v1/train/puzzles.json` (`4,000` raw synthetic puzzles, or matched `N=1,600` subsets in `03`–`05`), selected checkpoints strictly on `pilot-v1/val` (`145`), and evaluated once zero-shot on NYT `test` (`121`, `beam_width=20, max_mistakes=4, seed=0`). Visual features (`09`, `10`) used `openai/clip-vit-base-patch32` (`dim=512`, `21,453` cached words; `52s` prep).

| Run ID | Mode | Params | Best Upd | `val_loss` | Syn `val` (`145`) | Syn Grp / 1st | NYT `test` (`121`) | NYT Grp / 1st | `conv` | NYT Y / G / B / P | `W / L` vs ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`ref:wit26-local-pl`** | `full_board` | 715,460 | 5700 | 2.5034 | 53.8% (`78`) | 2.703 / 59.3% | **33.9% (`41`)** | **1.876** / 48.8% | 55.9% | 62.8 / **47.1** / **41.3** / 36.4 | — |
| `01_cut_boundary_gine` | `full_board` | 743,108 | 5700 | **2.2180** | 51.0% (`74`) | 2.669 / **63.4%** | 31.4% (`38`) | 1.744 / 40.5% | 51.0% | 57.0 / 44.6 / 37.2 / 35.5 | `+6 / -9` |
| `01_cut_boundary_gine` | `current_board` | 743,108 | 5700 | **2.2180** | 50.3% (`73`) | 2.690 / **63.4%** | 28.9% (`35`) | 1.702 / 40.5% | 46.9% | 56.2 / 44.6 / 36.4 / 33.1 | `+3 / -9` |
| `02_cut_twin_gine` | `full_board` | 823,751 | 4500 | 2.2540 | 54.5% (`79`) | 2.759 / 58.6% | 30.6% (`37`) | 1.843 / 46.3% | 46.4% | 62.0 / 46.3 / **41.3** / 34.7 | `+5 / -9` |
| `02_cut_twin_gine` | `current_board` | 823,751 | 4500 | 2.2540 | 53.1% (`77`) | 2.710 / 58.6% | 28.1% (`34`) | 1.785 / 46.3% | 41.1% | 61.2 / **47.1** / 38.0 / 32.2 | `+6 / -13` |
| `03_diff_easy_1600` | `full_board` | 715,460 | 5100 | 2.5087 | 49.0% (`71`) | 2.531 / 51.0% | 29.8% (`36`) | 1.711 / 48.8% | 50.8% | 61.2 / 42.1 / 36.4 / 31.4 | `+4 / -9` |
| `04_diff_hard_1600` | `full_board` | 715,460 | 1800 | 2.6211 | 53.8% (`78`) | 2.634 / 61.4% | 28.9% (`35`) | 1.736 / 42.1% | 47.1% | 61.2 / 43.0 / 37.2 / 32.2 | `+4 / -10` |
| `05_diff_mixed_1600` | `full_board` | 715,460 | 1800 | 2.6094 | 53.8% (`78`) | 2.703 / 56.6% | **33.1% (`40`)** | **1.876** / 47.9% | **56.9%** | **63.6** / 46.3 / 40.5 / **37.2** | `+4 / -5` |
| `06_curr_puzzle_ramp` | `full_board` | 715,460 | 5700 | 2.5375 | 49.7% (`72`) | 2.572 / 60.0% | 28.1% (`34`) | 1.736 / 44.6% | 51.9% | 62.8 / 45.5 / 34.7 / 30.6 | `+3 / -10` |
| `07_curr_hard_splits` | `full_board` | 715,460 | 5700 | 2.4883 | 55.2% (`80`) | 2.766 / 55.2% | 28.9% (`35`) | 1.727 / 41.3% | 50.0% | 62.0 / 44.6 / 35.5 / 30.6 | `+2 / -8` |
| `08_horizon_18k_plateau` | `full_board` | 715,460 | 12600 | 2.4523 | 56.6% (`82`) | 2.745 / 58.6% | 31.4% (`38`) | 1.802 / 47.1% | 52.6% | 60.3 / 46.3 / 39.7 / 33.9 | `+2 / -5` |
| `09_vis_rendered_tiles` | `full_board` | 848,324 | 4500 | 2.5072 | **59.3% (`86`)** | **2.862** / 57.9% | 30.6% (`37`) | 1.736 / **51.2%** | 50.0% | 59.5 / 44.6 / 38.0 / 31.4 | `+3 / -7` |
| `10_vis_aligned_text` | `full_board` | 848,324 | 3600 | 2.4984 | 55.9% (`81`) | 2.766 / 60.0% | 30.6% (`37`) | 1.785 / 44.6% | 51.9% | 61.2 / 46.3 / 38.8 / 32.2 | `+5 / -9` |
| `11a_cluster_affinity_gine` | `full_board` | 781,718 | 1200 | 2.3467 | 44.8% (`65`) | 2.428 / 61.4% | 14.0% (`17`) | 1.182 / 41.3% | 30.0% | 50.4 / 31.4 / 21.5 / 14.9 | `+3 / -27` |
| `11a_cluster_affinity_gine` | `current_board` | 781,718 | 1200 | 2.3467 | 44.8% (`65`) | 2.414 / 61.4% | 14.9% (`18`) | 1.215 / 41.3% | 32.0% | 52.1 / 31.4 / 22.3 / 15.7 | `+3 / -26` |
| `11b_gine_aux_cocluster` | `full_board` | 749,317 | 4200 | 2.4793 | 55.2% (`80`) | 2.717 / 57.9% | 30.6% (`37`) | 1.793 / 42.1% | 51.0% | 59.5 / 45.5 / 39.7 / 34.7 | `+1 / -5` |

### Key Takeaways from Overnight Suite
1. **Metric-free cut GINEs (`01`, `02`) strongly improve synthetic calibration (`val_loss 2.503 → 2.218 / 2.254`), with `full_board` beating `current_board` (`+2.5 pts` NYT on both)** — opposite to `DisjointComplementGINE`, confirming learned cut messages stay softer than `s0` `orphan_min` scores.
2. **Balanced `mixed_1600` (`33.1%`, `40/121`) clearly outperforms both pure `easy_1600` (`29.8%`) and pure `hard_1600` (`28.9%`)** at matched sample count; `hard_1600` peaks early (`u=1800`) and overfits sharply (`final_tr=2.06`, `val=3.32`), and both curricula (`06`, `07`) trailed uniform sampling on NYT (`28.1%`, `28.9%`).
3. **Training past `6,000` with `ReduceLROnPlateau` (`08`) keeps lowering synthetic `val_loss` (`2.534 → 2.452 @ u=12,600`, Syn `val` `56.6%`)**, but NYT `test` stayed at `31.4%` (`38/121`).
4. **CLIP rendered word-tile images (`09`) hit an all-time-high Syn `val` (`59.3%`, `86/145`, `2.862g`) and `51.2%` NYT 1st-guess (`62/121`)**, while `10_vis_aligned_text` hit `55.9%` Syn `val` and `30.6%` (`37/121`) NYT — strong enough to warrant a full `1,210`-puzzle NYT eval and multi-seed check on `09`.
5. **Seed-free standalone `11a_cluster_affinity_gine` collapsed on NYT (`14.0%`, `17/121`)**, confirming global `N×N` relational message passing still overfits synthetic board distributions; auxiliary co-clustering (`11b`) stayed competitive (`30.6%`, `37/121`, `W/L=+1/-5`).
6. **`n=121` NYT `dev` probe (`SE = ±4.2 pts`) is noisy:** Do **not** touch the sealed `1,089`-puzzle NYT holdout during development; use multi-seed matched runs on `pilot-v1/val` + `dev-121` to verify single-seed spikes before final one-shot evaluation.

### Rendered-Tile (`09_vis_rendered_tiles`) Leakage Audit & 5-Seed Verification (2026-12-28)
- **Leakage & holdout integrity — ALL PASSED:** `0` shared boards/groups/`relation_id`s/`(relation_type, relation_key)` pairs between `full-v1/train` and `pilot-v1/val` (`18` raw `relation_key` strings overlap only under disjoint `relation_type`s); `0` shared boards/groups vs. NYT `dev-121`; `visual_embeddings.pt` (`21,453` words) matches `V_train ∪ V_val ∪ V_nyt121` exactly (**`0` sealed `1,089`-holdout-only words encoded**); CLIP ViT batch independence passed (`min_cos_b1 = 0.99983`, `min_cos_rev = 0.999994`).
- **Mechanism audit (`09_vis_rendered_tiles/model.pt`, `seed=10`):** CLIP's ViT genuinely reads rendered tiles (**`92.0%` Top-1 / `98.4%` Top-5** `img[w] → txt[w]` retrieval among 1,000 random words); `clip_tile_image_cosine` correlates strongest with `Qwen-4B` `semantic_cosine` (`r = +0.418`), `same_n_lines` (`+0.246`), `longest_common_substring` (`+0.223`), `same_multiword` (`+0.216`), and `abs_len_diff` (`-0.215`), ranking **`#3 / 27`** edge channels in layer 2 (`norm = 1.728`). Zeroing the `512-d` visual node residual at inference dropped Syn `val` (`59.3% → 52.4%`) while **raising NYT `dev-121` (`30.6% → 33.1%`, `40/121`)**, consistent with synthetic tier-layout skew (`syn_train` yellow/green `36.1 pt` vs. blue/purple `39.3–39.5 pt`; NYT `dev-121` flat at `40.3–40.9 pt`).
- **Matched 5-seed + shuffled-null results (`train_custom`, seeds `10..14`):**

| Arm | `n` | `val_loss` | Syn `val` (`145`) | Syn Groups | Syn 1st | NYT `dev-121` | NYT Groups | NYT 1st |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`base_26e`** | 5 | **2.496 ± 0.013** | **55.72% ± 0.76%** | **2.77 ± 0.02** | **58.07% ± 1.97%** | **30.41% ± 1.69%** | **1.78 ± 0.05** | 46.28% ± 1.43% |
| **`vis_tiles`** | 5 | 2.512 ± 0.010 | 54.48% ± 2.80% | 2.73 ± 0.09 | 56.97% ± 1.34% | 29.75% ± 0.58% | 1.76 ± 0.02 | **48.10% ± 2.57%** |
| **`vis_null` (shuffled)** | 3 | 2.530 ± 0.019 | 53.56% ± 0.40% | 2.67 ± 0.02 | 54.71% ± 2.42% | 29.48% ± 1.72% | 1.75 ± 0.05 | 46.28% ± 2.48% |

  Paired `vis_tiles - base_26e` across seeds `10..14`: `val_loss +0.016 ± 0.008` (worse 5/5), Syn `val` `-1.24% ± 2.82%` (lower 4/5 — **`59.3%` was a seed-10 outlier**), NYT `dev-121` `-0.66% ± 1.79%`, NYT 1st-guess `+1.82% ± 2.37%` (non-negative 5/5 vs. `vis_null` matching `base_26e` at `46.28%`). Also note single-seed `ref:wit26-local-pl` (`33.9%`) sat above `base_26e`'s 5-seed range (`28.9%–33.1%`), reinforcing that future decisions should use multi-seed means.

### Debiased Rendered Tiles & No-Orthographic-Edge (`no-ortho-6e`) Study (2026-12-28)
- **Shortcut vs. OCR probes (`21,453` exact words, `0` sealed holdout words, `openai/clip-vit-base-patch32`):** Borderless single-line renderers kept CLIP OCR intact (`fixed_font_1line`: **`92.5% / 98.4%`**; `tight_crop_1line`: **`91.9% / 98.3%`** vs. `raw_tile` `91.9% / 98.2%`) and cut `r(same_n_lines)` from `+0.246 → +0.211 / +0.203` (matching `qwen_4b` `+0.203`). Critically, `4-way` tier probe accuracy stayed flat (`39.8%` vs. `raw_tile` `39.9%`) and **below** `clip_text` (`42.6%`) and `qwen_4b` (`43.9%`), showing tier skew is mostly lexical (longer/multiword yellow & green phrases) rather than wrapping alone. On disjoint-vocab orthographic probes, `tight_crop_1line` decisively outperformed `qwen_4b` on `last_letter@1` (**`93.4%` vs. `72.9%`**), `r(suffix)` (`+0.218` vs. `+0.147`), and `r(LCS)` (`+0.232` vs. `+0.138`).
- **Matched 3-seed `no-ortho-6e` results (`seeds 10, 11, 12`, dropping all `20` orthographic/affix/anagram/edit edges; zero visual edges):**

| Arm (`n=3`) | Params | `val_loss` | Syn `val` (`145`) | Purple Ortho (`67`) | Purple Rhyme (`15`) | Purple Lex (`63`) | NYT `dev-121` | NYT Grp / 1st | NYT Y / G / B / P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`base_26e`** | 715,460 | **2.4974 ± 0.0138** | **56.09% ± 0.40%** | **49.75% ± 2.28%** | **77.78% ± 3.85%** | 59.26% ± 0.92% | **30.03% ± 0.95%** | **1.76** / 46.6% | 60.1 / **46.0** / **37.7** / **32.5** |
| `qwen_only` (`6e`) | 711,620 | 2.5483 ± 0.0157 | 48.28% ± 1.82% | 40.30% ± 1.49% | 51.11% ± 10.18% | 57.14% ± 4.20% | 27.82% ± 1.26% | 1.69 / **47.7%** | 60.3 / 43.3 / 34.2 / 31.1 |
| `tile_fixed_1line` (`6e`) | 598,532 | 2.6135 ± 0.0244 | 45.29% ± 1.74% | 35.32% ± 2.28% | 53.33% ± 11.55% | 55.56% ± 3.17% | 28.93% ± 0.00% | 1.74 / 44.9% | 62.8 / 44.1 / 35.8 / 31.4 |
| `tile_tight_1line` (`6e`) | 598,532 | 2.6034 ± 0.0061 | 48.74% ± 1.05% | 36.32% ± 1.72% | 55.56% ± 13.88% | **61.90% ± 1.59%** | 26.45% ± 1.43% | 1.71 / 45.2% | 62.5 / 44.1 / 35.3 / 29.2 |
| `clip_text` (`6e`) | 598,532 | 2.6440 ± 0.0062 | 45.75% ± 1.44% | 37.31% ± 2.99% | 53.33% ± 11.55% | 54.50% ± 1.83% | 27.82% ± 1.72% | **1.76** / 46.0% | **63.6** / 45.7 / 35.5 / 31.1 |

  All 9 visual checkpoints actively opened their `64-d` gate (`gate_mean = 0.20–0.23`, `gate_std = 0.36–0.38`, `vis_norm_share = 11.5–12.6%`), yet could not replace explicit pairwise orthographic edges under additive GINE (`infix_of_set 50% → 0%`, `anagram_of_set 41.7% → 25–29%`, `suffix_derivation 66.7% → 41.7%`, `rhyme 77.8% → 51–56%`). Also note `SplitStreamVisualNodeGINE` compressed `h_sem` (`256 → 192`), which likely compounded the gap (`clip_text` `vl = 2.6440`). All three visual arms modestly improved NYT Yellow (`62.5–63.6%` vs. `60.1–60.3%`).

### Pairwise Image Comparison Channels Without Orthographic Edges (`no-ortho-6e`, 2026-12-28)
- Kept full `256-d` `Qwen3-4B` semantic capacity (`StandaloneCandidateGINE`) with zero deterministic orthographic edges (`6` kept channels, `cand_ch=(5,)`), adding purely image-derived pairwise comparisons from `render_tile_tight_crop_1line` (+ `fixed_font_1line`) encoded by frozen `openai/clip-vit-base-patch32` (`7`-column spatial patch tokens, `21,453` exact words, `0` sealed words):

| Arm (`n=3`, seeds `10..12`) | Edge Dim | Params | `val_loss` | Syn `val` (`145`) | Purple Ortho (`67`) | Purple Rhyme (`15`) | Purple Lex (`63`) | NYT `dev-121` | NYT Grp / 1st | NYT Y / G / B / P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`base_26e`** *(with 20 ortho)* | 26 | 715,460 | **2.4974 ± 0.0138** | **56.09% ± 0.40%** | **49.75% ± 2.28%** | **77.78% ± 3.85%** | 59.26% ± 0.92% | 30.03% ± 0.95% | 1.76 / 46.6% | 60.1 / 46.0 / **37.7** / 32.5 |
| `qwen_only` (`6e`) | 6 | 711,620 | 2.5483 ± 0.0157 | 48.28% ± 1.82% | 40.30% ± 1.49% | 51.11% ± 10.18% | 57.14% ± 4.20% | 27.82% ± 1.26% | 1.69 / 47.7% | 60.3 / 43.3 / 34.2 / 31.1 |
| `node_tile_tight1l` (`6e`) | 6 | 598,532 | 2.6034 ± 0.0061 | 48.74% ± 1.05% | 36.32% ± 1.72% | 55.56% ± 13.88% | **61.90% ± 1.59%** | 26.45% ± 1.43% | 1.71 / 45.2% | **62.5** / 44.1 / 35.3 / 29.2 |
| `pair_cos1_tight1l` (`7e`) | 7 | 711,812 | 2.5490 ± 0.0297 | 49.66% ± 1.82% | 41.79% ± 1.49% | 60.00% ± 6.67% | 58.73% ± 2.75% | 27.55% ± 1.26% | 1.72 / **48.2%** | 61.7 / 43.5 / 36.1 / 31.1 |
| **`pair_spatial7_tiles` (`13e`)** | 13 | 712,964 | 2.5294 ± 0.0021 | 50.34% ± 0.69% | 40.80% ± 3.11% | **68.89% ± 3.85%** | 58.20% ± 2.42% | **31.13% ± 1.26%** | **1.79** / 47.1% | 62.3 / **47.1** / 35.3 / **34.4** |
| `pair_learned16_tight1l` (`22e`) | 22 | 799,636 | 2.5209 ± 0.0398 | 50.11% ± 1.44% | **46.27% ± 2.99%** | 62.22% ± 3.85% | 55.03% ± 1.83% | 22.59% ± 2.08% | 1.54 / 41.0% | 57.3 / 41.3 / 29.2 / 25.9 |
| `pair_hybrid23_tiles` (`29e`) | 29 | 804,052 | 2.5465 ± 0.0458 | **51.03% ± 3.84%** | 44.78% ± 8.31% | 53.33% ± 6.67% | 58.20% ± 0.92% | 22.87% ± 1.72% | 1.58 / 41.9% | 60.6 / 43.3 / 30.0 / 24.5 |

  - **Parameter-free spatial patches generalize cleanly zero-shot:** All 7 visual channels took ranks `#3–#9` in GINE Layer 2 (`mid 1.947`, `right 1.935`, `bag 1.624`, `cls 1.534`, `fixed1l_cls 1.496`, `crossmax 1.485`, `left 1.316`), lifting `pair_spatial7_tiles` above `base_26e` on NYT `dev-121` (`31.13%` vs. `30.03%`, Purple `34.4%` vs. `32.5%`) and recovering `+17.8 pts` of Purple `rhyme` (`51.1% → 68.9%`).
  - **Learned pairwise MLPs (`pair_learned16`, `pair_hybrid23`) memorize synthetic patterns:** Both peaked at `u = 900–1500` (`tr ≈ 1.59 / val ≈ 3.23` by `u=3600`), recovering synthetic `purple_ortho_strict` (`46.3% / 44.8%`, `max |r(abs_len_diff)| = 0.248–0.339`, `multiset = 0.228–0.260`, `suffix = 0.226–0.230`) while collapsing on NYT `dev-121` (`22.6% / 22.9%`).

### Quotient-First `360`-Param `7×7` Adapter & Generator–Feature Circularity Audit (`18` runs, 2026-12-28)
- Subtracted `V_train`-only mean tile-background vectors (`20,488` train words; `‖μ_tight‖=0.809`, `‖μ_fixed‖=0.811`, `mean ‖μ_col‖=0.957`), then evaluated 6 new matched 3-seed arms (`seeds 10..12`, `0` cache misses, `163,825` SQLite rows intact, `1,089` NYT holdout sealed):

| Arm (`n=3`, seeds `10..12`) | Edge Dim | Params | `val_loss` | Syn `val` (`145`) | Purple Ortho (`67`) | Purple Rhyme (`15`) | NYT `dev-121` | NYT Grp / 1st | NYT Y / G / B / P | `final_gap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `base_26e` | 26 | 715,460 | 2.4974 ± 0.0138 | 56.09% ± 0.40% | 49.75% ± 2.28% | 77.78% ± 3.85% | 30.03% ± 0.95% | 1.76 / 46.6% | 60.1 / 46.0 / 37.7 / 32.5 | — |
| `pair_learned16_tight1l` *(88k MLP)* | 22 | 799,636 | 2.5209 ± 0.0398 | 50.11% ± 1.44% | 46.27% ± 2.99% | 62.22% ± 3.85% | 22.59% ± 2.08% | 1.54 / 41.0% | 57.3 / 41.3 / 29.2 / 25.9 | `+2.509` |
| `stage1_noortho_spatial10` | 16 | 713,540 | 2.4837 ± 0.0164 | 54.02% ± 3.11% | 52.24% ± 3.95% | 71.11% ± 13.88% | 28.65% ± 3.13% | 1.72 / 46.6% | 62.3 / 45.7 / 33.6 / 30.6 | `-0.055` |
| **`stage2_noortho_quotient8`** *(360p)* | 16 | 713,900 | 2.4383 ± 0.0208 | 55.63% ± 0.40% | 53.23% ± 2.28% | **80.00% ± 0.00%** | **32.51% ± 2.66%** | **1.85** / 46.3% | **63.6** / 47.7 / **38.8** / **35.3** | `-0.053` |
| `stage3a_corpfree14_only` | 14 | 713,156 | 2.5218 ± 0.0362 | 51.49% ± 1.74% | 43.78% ± 2.28% | 73.33% ± 6.67% | 30.30% ± 1.26% | 1.79 / 46.8% | 61.7 / 45.7 / 37.5 / 33.6 | `-0.053` |
| `stage3b_corpfree14_spatial10` | 24 | 715,076 | 2.4403 ± 0.0309 | 57.47% ± 1.44% | **57.21% ± 2.28%** | **80.00% ± 6.67%** | 30.03% ± 0.48% | 1.75 / 47.1% | 60.1 / 47.1 / 36.1 / 31.7 | `-0.070` |
| `stage3c_corpfree14_quotient8` *(360p)* | 24 | 715,436 | **2.4203 ± 0.0219** | 57.24% ± 2.49% | 52.74% ± 2.28% | 75.56% ± 3.85% | 30.30% ± 1.91% | 1.78 / **47.4%** | 61.7 / 47.7 / 35.5 / 33.1 | `-0.059` |
| **`stage3d_base26_spatial10`** | 36 | 717,380 | 2.4718 ± 0.0203 | **59.31% ± 0.00%** | **57.21% ± 0.86%** | 77.78% ± 7.70% | **32.23% ± 1.43%** | 1.83 / 45.7% | 62.5 / **47.9** / 37.7 / **35.3** | `-0.041` |

- **Quotient-first eliminates overfitting and discovers clean orthographic geometry:** The `360`-param transpose-symmetric `Conv2d(3→8, k=3)` adapter learned `abs_len_diff` (`|r|=0.529`), `common_suffix` (`0.446–0.496`), `LCS` (`0.310–0.329`), and `multiset` (`0.251–0.256`) strictly from the `7×7` centered cosine grid with `final_gap = -0.053` (vs. `+2.509` for `88k`-param `pair_learned16`), pushing `stage2_noortho_quotient8` to **`32.51% ± 2.66%` (`43/37/38`, `1.85g`)** on NYT `dev-121`.
- **WordNet generator–feature circularity confirmed:** Removing the `12` WordNet-gated orthographic/edit channels (`stage3a_corpfree14_only`) dropped Syn `val` by `-4.60 pts` (`56.09% → 51.49%`) while slightly *improving* NYT `dev-121` (`30.03% → 30.30%`). Adding `Spatial10` back onto `base_26e` (`stage3d`) locked Syn `val` at **`59.31% ± 0.00%`** (`86/145` on all 3 seeds) and lifted NYT `dev-121` to **`32.23% ± 1.43%` (`1.83g`)**.

### 5-Seed Pruned Quotient-First Confirmation & Lock-In (`2026-12-28`)

| Arm (`n=5`, seeds `10..14`) | Edge Dim | Params | `val_loss` | Δ`val_loss` (wins) | Syn `val` (`145`) | Purple Ortho / Rhyme / Anag | NYT `dev-121` | ΔNYT (wins) | NYT Grp / 1st | NYT Y / G / B / P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `base_26e` | 26 | 715,460 | 2.4961 ± 0.0131 | — | **55.72% ± 0.76%** | 48.7% / **78.7%** / 35.0% | 30.41% ± 1.69% | — | 1.775 / **46.3%** | 60.7 / 45.6 / 38.3 / 32.9 |
| **`quotient_16e` *(LOCKED)*** | **16** | **713,900** | 2.4435 ± 0.0168 | **-0.0526 (5/5)** | 55.31% ± 0.90% | **51.6%** / **78.7%** / 50.0% | **32.40% ± 1.97%** | **+1.98% (3W/2T/0L)** | **1.858** / 45.8% | **64.5** / 48.3 / 38.2 / **34.9** |
| `pruned_17e` *(opt-in)* | 17 | 714,092 | **2.4310 ± 0.0177** | **-0.0652 (5/5)** | 54.76% ± 1.15% | 50.7% / 74.7% / **52.5%** | 31.24% ± 1.79% | +0.83% (3W/1T/1L) | 1.838 / 46.0% | 62.6 / **48.4** / **38.7** / 34.0 |
| `pruned_19e` *(rejected)* | 19 | 714,476 | 2.4428 ± 0.0116 | -0.0533 (5/5) | 55.03% ± 2.09% | 51.3% / **78.7%** / 50.0% | 29.59% ± 4.87% | -0.83% (2/5) | 1.777 / 44.6% | 60.3 / 46.4 / 37.7 / 33.2 |

Locked as first-class `QuotientGridCandidateGINE` (`src/nyt_connections_solver/graph_models.py`) + `VisualQuotientGridComposer` / `PrunedLexicalSubset` (`src/nyt_connections_solver/edge_features/visual_quotient.py`) + `build_pruned_quotient_features` (`src/nyt_connections_solver/graph_features.py`), directly runnable via `scripts/eval_synthetic_gine.py --model-class QuotientGridCandidateGINE`. Canonical git-ignored 5-seed bundle in `weights/arch-eval/pruned-quotient-locked/` (`5/5` `strict=True`, `sealed_nyt_1089_status: "UNTESTED_SEALED"`):

- `visual_centering_vtrain.pt` (`20,488` `full-v1/train` words): `sha256=f2104476f9425fb6dd8854b2f94a8c3c1076f9417edafc533674e006775a3b39`
- `seed_10.pt` (`u=4200`, Syn `55.9%`, NYT `dev-121` `35.5%` / `1.926g`): `sha256=136e6a2aaca43a6ec31c6a3399915c808d329d6493642c93bfd467bd1e1c940f`
- `seed_11.pt` (`u=2700`, Syn `55.9%`, NYT `dev-121` `30.6%` / `1.876g`): `sha256=89fd8e74c98428c279df3eff6cb613a07ac65a83c8b3317a3ed41c07d0137a46`
- `seed_12.pt` (`u=3000`, Syn `55.2%`, NYT `dev-121` `31.4%` / `1.760g`): `sha256=1d1bf6e0404f41500e8f4009a2d140ec34cbf947f13623863c366a1f0c136454`
- `seed_13.pt` (`u=3300`, Syn `55.9%`, NYT `dev-121` `31.4%` / `1.843g`): `sha256=11b5426f091b75ac8ab7098c2ec5a02f2590946aab512c17dd0ec36090721a7e`
- `seed_14.pt` (`u=6000`, Syn `53.8%`, NYT `dev-121` `33.1%` / `1.884g`): `sha256=c0e759ddeb739487defa1be9e9a24b13a9ab417922de2fbfd47042d0d8c3dfe8`

Full local artifacts: `experiments/overnight-20261227/{TRACKER.md,REPORT.md,TILE_AUDIT_TRACKER.md,TILE_AUDIT_REPORT.md,tile_forensics.json,tile_multiseed_manifest.json,ORTHO_VISUAL_TRACKER.md,ORTHO_VISUAL_REPORT.md,debiased_tile_probes.json,ortho_visual_manifest.json,PAIRWISE_VISUAL_TRACKER.md,PAIRWISE_VISUAL_REPORT.md,pairwise_visual_manifest.json,pairwise_visual_diagnostics.json,QUOTIENT_INVARIANTS_TRACKER.md,QUOTIENT_INVARIANTS_REPORT.md,quotient_invariants_manifest.json,quotient_invariants_diagnostics.json,PRUNED_LOCKIN_TRACKER.md,PRUNED_LOCKIN_REPORT.md,pruned_lockin_manifest.json,runs/*/,tile_audit_runs/*/,ortho_visual_runs/*/,pairwise_visual_runs/*/,quotient_invariants_runs/*/,pruned_lockin_runs/*/}`.

---

## 12. Token Quotient × Visual Quotient Ablation × Architecture Factorial (`48` Cells, `seeds 10..12`, 2026-12-29)

Evaluated unpooled `Qwen/Qwen3-Embedding-4B` content-token quotient representations (`21,453` exact words = `V_train ∪ V_val ∪ V_nyt121`; `1,089` non-`test` NYT puzzles remain strictly sealed; `82.5%` with `L >= 2` BPE tokens; `V_train` position-debiased centering `‖μ_pos‖ = [0.968, 0.703, 0.703]`, `‖μ_tok2‖ = 0.050`, `‖μ_sent‖ = 0.762`) across a full `2 × 2 × 4` factorial (`gine` vs. `WitnessRelationalGraphTransformer` `rgt`; `novis` vs. `vis` `360p` `7×7` quotient; `none`, **Design A** `tokA` [`0p` mask-aware `[1-gram, 2-gram]` invariants], **Design B** `tokB` [`432p` transpose-symmetric `Conv2d(4→8, k=3)` over resampled `2×4×4` cosine/residual grid], and `tokAB`).

| Arm (`n=3`) | Edge Dim | `val_loss` | Gap (`vl−tr`) | Syn `val` (`145`) | NYT `dev-121` | NYT Grp / 1st | NYT `phrase` / `wordplay` / `entity` / `sem` | NYT `mw` / `sw` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `gine__novis_none` *(reused)* | 6 | 2.5483 ± 0.0157 | -0.092 | 48.28% | 27.82% ± 1.26% | 1.69 / **47.7%** | 27.8 / 31.6 / 31.1 / 47.5 | 37.2 / 42.9 |
| `gine__novis_tokA` | 14 | 2.3523 ± 0.0090 | -0.090 | 51.49% | 27.82% ± 0.95% | 1.69 / 46.3% | 26.4 / 29.9 / 32.8 / 47.6 | 34.4 / 43.3 |
| `gine__novis_tokB` | 14 | 2.3811 ± 0.0084 | -0.089 | 51.03% | 24.79% ± 1.43% | 1.64 / 45.5% | 25.0 / 29.1 / 31.1 / 46.5 | 33.9 / 42.1 |
| `gine__novis_tokAB` | 22 | 2.3704 ± 0.0033 | -0.102 | 51.95% | 24.24% ± 1.72% | 1.58 / 42.7% | 19.4 / 26.5 / 31.1 / 45.3 | 36.1 / 39.9 |
| **`gine__vis_none` *(LOCKED)*** | **16** | 2.4383 ± 0.0208 | -0.053 | 55.63% | **32.51% ± 2.66%** | **1.85** / 46.3% | **30.6 / 38.5 / 37.8 / 51.0** | 35.6 / **47.9** |
| `gine__vis_tokA` | 24 | **2.3343 ± 0.0095** | -0.102 | 55.17% | 28.93% ± 2.19% | 1.68 / 41.9% | 25.0 / 31.6 / 31.1 / 47.6 | **38.3** / 42.5 |
| `gine__vis_tokB` | 24 | 2.3681 ± 0.0144 | -0.092 | **57.70%** | 29.75% ± 1.65% | 1.74 / 41.3% | 24.3 / 31.6 / 33.9 / 49.2 | **38.3** / 44.1 |
| `gine__vis_tokAB` | 32 | 2.3397 ± 0.0032 | -0.109 | 56.32% | 28.10% ± 1.43% | 1.70 / 42.4% | 27.8 / 32.5 / 31.1 / 47.9 | 36.7 / 43.4 |
| `rgt__novis_none` | 6 | 2.2183 ± 0.0196 | +0.843 | 49.20% | 20.11% ± 2.08% | 1.43 / 38.3% | 15.3 / 29.1 / 23.3 / 41.7 | 31.1 / 36.5 |
| `rgt__novis_tokA` | 14 | 2.1054 ± 0.0174 | +0.628 | 49.89% | 22.87% ± 0.48% | 1.50 / 38.8% | 22.2 / 32.5 / 20.6 / 43.4 | 27.2 / 39.1 |
| `rgt__novis_tokB` | 14 | 2.1522 ± 0.0090 | +0.709 | 51.03% | 22.87% ± 1.72% | 1.48 / 35.3% | 20.8 / 37.6 / 20.6 / 42.3 | 28.9 / 38.3 |
| `rgt__novis_tokAB` | 22 | 2.1204 ± 0.0490 | +0.684 | 47.59% | 20.94% ± 2.39% | 1.44 / 37.7% | 18.8 / 34.2 / 22.2 / 41.2 | **38.3** / 35.8 |
| `rgt__vis_none` | 16 | 2.1720 ± 0.0368 | +0.842 | 47.59% | 19.28% ± 1.26% | 1.39 / 35.0% | 16.7 / 23.9 / 21.7 / 40.9 | 27.2 / 35.8 |
| **`rgt__vis_tokA`** | **24** | 2.0608 ± 0.0563 | **+0.535** | 52.18% | **26.72% ± 0.48%** | **1.63 / 41.3%** | **26.4 / 38.5** / 23.9 / **46.1** | 32.8 / **41.9** |
| `rgt__vis_tokB` | 24 | 2.0878 ± 0.0158 | +0.562 | 55.17% | 23.42% ± 2.39% | 1.47 / 36.4% | 19.4 / 36.8 / **26.1** / 41.1 | 29.4 / 37.8 |
| `rgt__vis_tokAB` | 32 | **2.0600 ± 0.0436** | +0.555 | 55.63% | 22.04% ± 1.26% | 1.48 / 38.3% | 16.0 / 35.0 / 25.6 / 42.2 | 32.2 / 37.7 |

- **Key conclusions:** Visual-only `gine__vis_none` (`quotient_16e`) stays #1 (`+4.68 pts` vs. `novis_none`, 3/3 wins; `+5.79 pts` above best `rgt`). Token quotients **consistently helped** `purple:phrase_left_context`, `purple:prefix_of_set`, `purple:anagram_of_set`, `purple:phrase_right_context` (`tokB` + `vis`), `purple:rhyme` (without `vis` or on `rgt`), and NYT `has_multiword_tile`, while **consistently hurting** `purple:letter_add_to_set`, `purple:polysemy`, `purple:initial_swap_to_set` (on `gine__vis`), and NYT `single_word_only` on `gine__vis` (`47.9% → 42.5% / 44.1%`). On `rgt`, `vis + tokA` slashed overfitting (`+0.842 → +0.535`) and gained **`+7.44 pts` (3/3 wins)** on NYT `dev-121`. Design B rediscovered Design A (`|r| = 0.85–0.93`), making `tokAB` redundant.
- **Full portable parameter spec & per-relation tables:** [token-quotient-factorial/report.md](../token-quotient-factorial/report.md). Raw local artifacts (ignored): `experiments/overnight-20261229/{TOKEN_QUOTIENT_TRACKER.md,TOKEN_QUOTIENT_REPORT.md,run_token_quotient_overnight.py,relation_attribution.py,token_quotient_manifest.json,token_quotient_diagnostics.json,cache/qwen4b_token_embeddings.pt,runs/*/}`.

---

## Key Takeaways & Next Steps (Final `arch-exploration` Lock-In)

1. **Locked `arch-exploration` baseline (`QuotientGridCandidateGINE`, `quotient_16e`, `cosine_12k`):**
   - `713,900` trainable params, `6` `PrunedLexicalSubset` edges + `2` centered single-line CLIP CLS cosines + `360`-param transpose-symmetric `7×7` ViT cosine-grid adapter (**zero deterministic orthographic rules**), `peel_off_plackett_luce(floor_weight=0.1, floor_beta=0.1, bipart_weight=0.25)`, and deterministic `300`-step warmup + `12,000`-step cosine LR decay (`--updates 12000 --warmup-steps 300 --cosine-lr`).
   - **5-seed (`10..14`) zero-shot NYT `dev-121`:** **`33.39% ± 1.25%`** (`[40, 41, 41, 38, 42]/121`, `+0.99pt` over `fixed_6k` `32.40% ± 1.97%`, `+2.98pt` over `base_26e` `30.41% ± 1.69%`), **`1.876` mean groups**, **`47.8%` 1st-guess**, Y/G/B/P = **`62.5% / 50.2% / 38.5% / 36.4%`**.
   - Tracked reproduction command and local checksums live below and in [horizon-and-boundary-cut-studies/report.md](../horizon-and-boundary-cut-studies/report.md).
2. **Rejected default additions on `arch-exploration`:**
   - **Unconditional BPE token quotients (`tokA`/`tokB`/`tokAB`) on `CandidateGINE`:** helped multiword NYT tiles (`+2.8pt`) but hurt `single_word_only` (`87.6%` of NYT, `-3.8 to -5.4pt`). Keep optional/multiword-gated only ([token-quotient-factorial/report.md](../token-quotient-factorial/report.md)).
   - **Complement / `4 × (N−4)` boundary-cut heads (`DisjointComplementGINE`, `QuotientCutMarginGINE`, `QuotientBoundaryCutGINE`):** slashed synthetic `val_loss` (`2.4435 → 2.1293`) and helped NYT `wordplay`/`Purple`, but over-penalized broad semantic spillover on NYT Yellow (`64.5% → 53.7–60.5%`), trailing quartet-local `cosine_12k` (`33.39%`) by `-1.32` to `-3.14pt`. Beam search (`beam_width=20`) handles global disjointness cleanly.
   - **Validation-driven `ReduceLROnPlateau` (`plateau_18k`):** hit the lowest synthetic `val_loss` (`2.3819`) but over-adapted to the 145-puzzle `pilot-v1/val` split (`31.07% ± 3.99%` NYT).
3. **Next branch (`synthetic-v2`) — fix Blue/Purple synthetic generator coverage & skew:**
   - Highest-leverage gap is **data distribution**, not architecture: Blue drops `-32.1pt` from Syn `val` (`70.6%`) to NYT `dev-121` (`38.5%`), and Purple sits lowest on both (`56.8%` / `36.4%`). Priority targets (full 16-family table in [horizon-and-boundary-cut-studies/report.md](../horizon-and-boundary-cut-studies/report.md)): rebalance Blue away from `83.7%` lexical `polysemy`/`homonym`/`compound_*` toward YAGO entities/brands/teams, add title-word/stripped-`"The"`/story motifs (`0%` train vs. `3.72%` NYT, `15.6%` solve) and physical object attributes (`0.03%` vs. `5.37%`), upsample `homophone_of_set` (`0.24%` vs. `2.07%`, `13.3%` Purple solve; consider pairing with a CMUdict phonetic channel), slang (`0%` vs. `3.93%`), and meronyms (`1.16%` vs. `3.51%`), and compose Purple wordplay over named entities.
   - **Always compare changes across ≥3–5 matched seeds on `pilot-v1/val` + `dev-121`**, and keep the untouched **`1,089` non-`test` NYT puzzles strictly sealed (`UNTESTED_SEALED`)** for one-shot final evaluation only.

## Reproduction Commands & Artifacts

- Local checkpoints (ignored by git):
  - `weights/arch-eval/gine-qwen4b-15e/model.pt` (`sha256=14f8f28947df...`)
  - `weights/arch-eval/gine-qwen4b-scale-0500/model.pt` (`sha256=ea2f7c1ec7b6...`)
  - `weights/arch-eval/gine-qwen4b-scale-1000/model.pt` (`sha256=d73b1c74fbbd...`)
  - `weights/arch-eval/gine-qwen4b-scale-2000/model.pt` (`sha256=a97f0d630cbc...`)
  - `weights/arch-eval/gine-qwen4b-scale-3000/model.pt` (`sha256=00803609bbca...`)
  - `weights/arch-eval/gine-qwen4b-phonetics/model.pt` (`sha256=f9f2825002af...`)
  - `weights/arch-eval/gine-qwen4b-letter-edits/model.pt` (`sha256=0bf50331b108...`)
  - `weights/arch-eval/gine-qwen4b-witnesses/model.pt` (`sha256=79d1c23c9238...`)
  - `weights/arch-eval/gine-qwen4b-all-52e/model.pt` (`sha256=2fe94d58ff3f...`)
  - `weights/arch-eval/gine-qwen4b-all-52e-sum16/model.pt` (`sha256=838d22e12f7c...`)
  - `weights/arch-eval/disjoint-gine-qwen4b-wit26-comb/model.pt` (`sha256=c8cd98654cf4...`)
  - `weights/arch-eval/disjoint-gine-qwen4b-wit26-full/model.pt` (`sha256=4d490c72487a...`)
  - `weights/arch-eval/gine-qwen4b-wit26-pl/model.pt` (`sha256=e30d4a776570...`)
  - `weights/arch-eval/gine-qwen4b-wit26-pl-4gonly/model.pt` (`sha256=508114361972...`)
  - `weights/arch-eval/gine-qwen4b-wit26-pl-nobp-4gonly/model.pt` (`sha256=8035796e5a42...`)
  - `weights/arch-eval/disjoint-gine-qwen4b-wit26-comb-pl/model.pt` (`sha256=0389c93bfff8...`)
  - `weights/arch-eval/disjoint-gine-qwen4b-wit26-full-pl/model.pt` (`sha256=e08a01abd68f...`)
  - `weights/arch-eval/rgt-board-qwen4b-15e/model.pt` (`sha256=65fb92ed7bf5...`)
  - `weights/arch-eval/mst-qwen4b-only/model.pt` (`sha256=b2744e464b0a...`)
- Local edge-baseline decomposition artifacts (ignored by git under `experiments/edge-baselines/`):
  - `experiments/edge-baselines/report.md` (standalone Section 7 snapshot)
  - `experiments/edge-baselines/subagent1_heuristics/{run_heuristics.py,results.json}`
  - `experiments/edge-baselines/subagent2_exact_partition/{run_exact_partition.py,results.json}`
  - `experiments/edge-baselines/subagent3_edge_only_ml/{run_edge_only_ml.py,results.json,*.pt}`
- Local overnight 12-run suite artifacts (ignored by git under `experiments/overnight-20261227/`):
  - `experiments/overnight-20261227/{TRACKER.md,REPORT.md,results_manifest.json,run_overnight.py,runs/*/}`
- Commands:
  ```bash
  # StandaloneCandidateGINE + Qwen3-Embedding-4B (hybrid 36/36 CUDA layers)
  nix develop -c uv run python scripts/eval_synthetic_gine.py \
    --embedding-model Qwen/Qwen3-Embedding-4B \
    --embedding-revision 5cf2132abc99cad020ac570b19d031efec650f2b \
    --model-class StandaloneCandidateGINE \
    --train-json data/datasets/full-v1/train/puzzles.json \
    --val-json data/datasets/pilot-v1/val/puzzles.json \
    --eval-val-games --eval-nyt-split test \
    --batch-size 16 --updates 6000 --eval-every 300 \
    --output-dir weights/arch-eval/gine-qwen4b-15e

  # RelationalGraphTransformer (board-global) + Qwen3-Embedding-4B
  nix develop -c uv run python scripts/eval_synthetic_gine.py \
    --embedding-model Qwen/Qwen3-Embedding-4B \
    --embedding-revision 5cf2132abc99cad020ac570b19d031efec650f2b \
    --model-class RelationalGraphTransformer \
    --train-json data/datasets/full-v1/train/puzzles.json \
    --val-json data/datasets/pilot-v1/val/puzzles.json \
    --eval-val-games --eval-nyt-split test \
    --attn-width 96 --attn-layers 2 --subset-layers 2 --attn-heads 4 --lin-width 128 \
    --dropout 0.15 --input-dropout 0.15 --batch-size 4 --grad-accum 4 --amp \
    --lr 0.0005 --weight-decay 0.05 --warmup-steps 200 --cosine-lr \
    --updates 4800 --eval-every 300 \
    --output-dir weights/arch-eval/rgt-board-qwen4b-15e

  # ModernSetTransformer (edge-free) + Qwen3-Embedding-4B
  nix develop -c uv run python scripts/eval_synthetic_gine.py \
    --embedding-model Qwen/Qwen3-Embedding-4B \
    --embedding-revision 5cf2132abc99cad020ac570b19d031efec650f2b \
    --model-class ModernSetTransformer \
    --train-json data/datasets/full-v1/train/puzzles.json \
    --val-json data/datasets/pilot-v1/val/puzzles.json \
    --eval-val-games --eval-nyt-split test \
    --attn-width 256 --attn-layers 2 --subset-layers 1 --attn-heads 8 --pair-heads 8 --lin-width 256 \
    --dropout 0.15 --input-dropout 0.15 --batch-size 4 --grad-accum 4 --amp \
    --lr 0.0005 --weight-decay 0.05 --warmup-steps 200 --cosine-lr \
    --updates 4800 --eval-every 300 \
    --output-dir weights/arch-eval/mst-qwen4b-only

  # Synthetic data scaling curve (stratified nested, --cache-only skips 7.5 GiB encoder load)
  # Use (N=500: --updates 3600 --eval-every 150), (N=1000: --updates 4500 --eval-every 150),
  # (N=2000,3000: --updates 6000 --eval-every 300)
  nix develop -c uv run python scripts/eval_synthetic_gine.py \
    --embedding-model Qwen/Qwen3-Embedding-4B \
    --embedding-revision 5cf2132abc99cad020ac570b19d031efec650f2b \
    --cache-only \
    --model-class StandaloneCandidateGINE \
    --train-json data/datasets/full-v1/train/puzzles.json \
    --max-train-puzzles 2000 --subsample-seed 42 \
    --val-json data/datasets/pilot-v1/val/puzzles.json \
    --eval-val-games --eval-nyt-split test \
    --batch-size 16 --updates 6000 --eval-every 300 \
    --output-dir weights/arch-eval/gine-qwen4b-scale-2000

  # Domain-invariant witnesses (26e, exact 4-word candidate overrides, --cache-only)
  nix develop -c uv run python scripts/eval_synthetic_gine.py \
    --embedding-model Qwen/Qwen3-Embedding-4B \
    --embedding-revision 5cf2132abc99cad020ac570b19d031efec650f2b \
    --cache-only \
    --model-class StandaloneCandidateGINE \
    --include-concept-witnesses --include-edit-targets \
    --train-json data/datasets/full-v1/train/puzzles.json \
    --val-json data/datasets/pilot-v1/val/puzzles.json \
    --eval-val-games --eval-nyt-split test \
    --batch-size 16 --updates 6000 --eval-every 300 \
    --output-dir weights/arch-eval/gine-qwen4b-witnesses

  # All 52 domain-invariant channels + direct quartet edge-summary MLP
  nix develop -c uv run python scripts/eval_synthetic_gine.py \
    --embedding-model Qwen/Qwen3-Embedding-4B \
    --embedding-revision 5cf2132abc99cad020ac570b19d031efec650f2b \
    --cache-only \
    --model-class StandaloneCandidateGINE \
    --include-phonetics --include-letter-edits --include-concept-witnesses --include-edit-targets \
    --edge-summary-width 16 \
    --train-json data/datasets/full-v1/train/puzzles.json \
    --val-json data/datasets/pilot-v1/val/puzzles.json \
    --eval-val-games --eval-nyt-split test \
    --batch-size 16 --updates 6000 --eval-every 300 \
    --output-dir weights/arch-eval/gine-qwen4b-all-52e-sum16

  # DisjointComplementGINE (4 + remaining N-4) + invariant edge-cut margin on witnesses-26e
  nix develop -c uv run python scripts/eval_synthetic_gine.py \
    --embedding-model Qwen/Qwen3-Embedding-4B \
    --embedding-revision 5cf2132abc99cad020ac570b19d031efec650f2b \
    --cache-only \
    --model-class DisjointComplementGINE \
    --comp-hidden 64 --edge-cut-width 32 --dropout 0.05 \
    --include-concept-witnesses --include-edit-targets \
    --train-json data/datasets/full-v1/train/puzzles.json \
    --val-json data/datasets/pilot-v1/val/puzzles.json \
    --eval-val-games --eval-nyt-split test \
    --batch-size 16 --updates 6000 --eval-every 300 \
    --output-dir weights/arch-eval/disjoint-gine-qwen4b-wit26-full

  # Zero-retraining live residual re-scoring (current_board mode)
  nix develop -c uv run python scripts/eval_synthetic_gine.py \
    --eval-checkpoint weights/arch-eval/disjoint-gine-qwen4b-wit26-full/model.pt \
    --cache-only \
    --val-json data/datasets/pilot-v1/val/puzzles.json \
    --eval-val-games --eval-nyt-split test \
    --score-mode current_board \
    --output-dir weights/arch-eval/disjoint-gine-qwen4b-wit26-full-curboard

  # Peel-off Plackett-Luce + final 8-word bipartition sum loss on DisjointComplementGINE
  nix develop -c uv run python scripts/eval_synthetic_gine.py \
    --embedding-model Qwen/Qwen3-Embedding-4B \
    --embedding-revision 5cf2132abc99cad020ac570b19d031efec650f2b \
    --cache-only \
    --model-class DisjointComplementGINE \
    --comp-hidden 64 --edge-cut-width 32 --dropout 0.05 \
    --loss peel_off_plackett_luce --bipart-weight 0.25 \
    --include-concept-witnesses --include-edit-targets \
    --train-json data/datasets/full-v1/train/puzzles.json \
    --val-json data/datasets/pilot-v1/val/puzzles.json \
    --eval-val-games --eval-nyt-split test \
    --batch-size 16 --updates 6000 --eval-every 300 \
    --output-dir weights/arch-eval/disjoint-gine-qwen4b-wit26-full-pl

  # Full-board-only (16w, no 8/12w sub-states) peel-off on StandaloneCandidateGINE
  nix develop -c uv run python scripts/eval_synthetic_gine.py \
    --embedding-model Qwen/Qwen3-Embedding-4B \
    --embedding-revision 5cf2132abc99cad020ac570b19d031efec650f2b \
    --cache-only \
    --model-class StandaloneCandidateGINE \
    --full-board-only \
    --loss peel_off_plackett_luce --bipart-weight 0.25 \
    --include-concept-witnesses --include-edit-targets \
    --train-json data/datasets/full-v1/train/puzzles.json \
    --val-json data/datasets/pilot-v1/val/puzzles.json \
    --eval-val-games --eval-nyt-split test \
    --batch-size 16 --updates 6000 --eval-every 300 \
    --output-dir weights/arch-eval/gine-qwen4b-wit26-pl-4gonly

  # Locked winning model: QuotientGridCandidateGINE (`quotient_16e`, fits visual centering strictly on train words)
  nix develop -c uv run python scripts/eval_synthetic_gine.py \
    --embedding-model Qwen/Qwen3-Embedding-4B \
    --embedding-revision 5cf2132abc99cad020ac570b19d031efec650f2b \
    --cache-only \
    --model-class QuotientGridCandidateGINE \
    --loss peel_off_plackett_luce --bipart-weight 0.25 \
    --train-json data/datasets/full-v1/train/puzzles.json \
    --val-json data/datasets/pilot-v1/val/puzzles.json \
    --eval-val-games --eval-nyt-split test \
    --batch-size 16 --updates 6000 --eval-every 300 --seed 10 \
    --output-dir weights/arch-eval/quotient-16e-repro-s10

  # Study 1 winning schedule: QuotientGridCandidateGINE (`quotient_16e`) + `cosine_12k` (33.39% ± 1.25% 5-seed NYT dev-121)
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

  # Evaluate a locked QuotientGridCandidateGINE checkpoint (auto-loads sibling visual_centering_vtrain.pt)
  nix develop -c uv run python scripts/eval_synthetic_gine.py \
    --eval-checkpoint weights/arch-eval/pruned-quotient-locked/seed_10.pt \
    --cache-only \
    --val-json data/datasets/pilot-v1/val/puzzles.json \
    --eval-val-games --eval-nyt-split test \
    --output-dir weights/arch-eval/quotient-16e-eval-s10

  # Optional pruned_17e variant: add `--pruned-extra-discrete exact_anagram` to the train command above.
  # Exploratory multi-arm overnight suites remain local/ignored under experiments/ on the research machine.
  ```
