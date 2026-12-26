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

## Key Takeaways & Next Steps

1. **Best current zero-shot recipe:** `StandaloneCandidateGINE` + `Qwen/Qwen3-Embedding-4B` (`30.6%` / `1.736` on NYT `test`, **`+8.3 pts`** over the old in-domain NYT-trained `0.6B` baseline without training on a single NYT puzzle).
2. **Where to push next (still keeping NYT strictly held-out):**
   - **Evaluate `gine-qwen4b-15e` on the full `1,210`-puzzle NYT archive** (and verify multi-seed stability across 3 seeds).
   - **Test `Qwen/Qwen3-Embedding-8B` (`4096-d`)** or **`BoardGINE` + `Qwen3-Embedding-4B`**.
   - **Add domain-invariant edge channels** (`include_phonetics`, `include_letter_edits`, `include_concept_witnesses`) on `StandaloneCandidateGINE` + `4B` to further boost Purple/wordplay.
   - **Scale synthetic training data** beyond `4,000` puzzles — now that `4B` embeddings push `GINE` to `30.6%`, data scaling and extra invariant edges are the highest-leverage levers.

## Reproduction Commands & Artifacts

- Local checkpoints (ignored by git):
  - `weights/arch-eval/gine-qwen4b-15e/model.pt` (`sha256=14f8f28947df...`)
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
  ```
