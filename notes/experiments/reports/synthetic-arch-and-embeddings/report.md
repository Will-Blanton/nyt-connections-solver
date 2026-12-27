# Synthetic Architecture Exploration & Embedding Scaling Report

**Date:** 2026-12-26  
**Branch:** `arch-exploration` (off `synthetic-gine-eval`)  
**Protocol:** Strict zero-shot boundary — all training runs use **only** `data/datasets/full-v1/train/puzzles.json` (`4,000` raw synthetic puzzles, zero NYT seen), checkpoint selection uses **only** `data/datasets/pilot-v1/val/puzzles.json` (`145` zero-leakage synthetic puzzles, `0` shared `relation_id`s / `base_pool_key`s), and real NYT (`121` puzzles in `config/gine-baseline.json`'s `test` split) is evaluated strictly zero-shot with `beam_width=20`, `score_mode=full_board`, `max_mistakes=4`, `shuffle_seed=0`.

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

## Key Takeaways & Next Steps

1. **Best full-solve zero-shot models on NYT `test` (`121`):** `StandaloneCandidateGINE` + `Qwen/Qwen3-Embedding-4B` + `witnesses-26e` (**`33.9%`, `41/121`**, **`1.909g`** with `prob_mass`, **`1.876g` / `55.9%` conversion** with `peel_off_plackett_luce`) and `all-52e-sum16` (**`33.9%`, `41/121`**, `1.884g`).
2. **Best 1st-guess & Syn `val` model:** `DisjointComplementGINE` (`disj-full-pl`): **`57.2%` (`83/145`, `2.772g`)** on Syn `val` and **`52.9%` (`64/121`)** zero-shot NYT `test` 1st-guess (`30.6%` / `1.860g` full solves for `disj-comb-pl` under `current_board`).
3. **Where to push next (still keeping NYT strictly held-out):**
   - **Evaluate our top 4–5 checkpoints on the full `1,210`-puzzle NYT archive** (drops SE from `±4.2 pts` to `±1.3 pts`) and run a quick residual-scale `base + α * delta` sweep on `disj-full-pl` / `disj-comb-pl` (zero retraining).
   - **Test `witnesses-26e` + `--edge-summary-width 16`**, **Wiktionary `SpecificPhraseCompletions`** (exact 4-word phrase witness overrides), and **`Qwen/Qwen3-Embedding-8B` (`4096-d`)**.
   - **Later:** targeted high-difficulty / curriculum training (`hard` + `very_hard` + underrepresented `relation_type`s) once architecture and loss settle.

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
  ```
