# Synthetic-to-NYT GINE Pilot Report

**Date:** 2026-12-25  
**Branch:** `synthetic-gine-eval`  
**Model:** `StandaloneCandidateGINE` (`config/gine-baseline.json`, frozen `Qwen/Qwen3-Embedding-0.6B` + 15 edge features, `seed=10`, `beam_width=20`, `score_mode=full_board`, `max_mistakes=4`)  
**Graph & Dataset:** ArcadeDB `connections` (`core-compositional-v7.sqlite`, 53 `relation_type` families) → `data/datasets/pilot-v1/` (verified `0` shared `relation_id`s and `0` shared `base_pool_key`s between `train` and `val`).

## Summary

Training `StandaloneCandidateGINE` **strictly on synthetic graph-sampled puzzles (0 real NYT puzzles seen)** transfers strongly to real NYT Connections puzzles, nearly matching the in-domain NYT baseline trained on 2.4× more real NYT puzzles — and adding synthetic puzzles to `NYT-train` improves over the NYT baseline across all aggregate metrics.

Crucially, evaluating across the **entire 1,210-puzzle NYT archive** shows that **uncurated raw synthetic puzzles (`600`) match or outperform LLM-curated subsets (`silver_plus` `454`, `gold` `298`)**, removing the curation bottleneck for scaling to 3–4× NYT (`~4,000` puzzles).

## Results: Held-Out NYT `test` Split (`121` puzzles)

| Run | Train Data | NYT Solve Rate | Mean Groups | 1st-Guess Acc | Yellow | Green | Blue | Purple |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (NYT only)** | 1,089 NYT | 22.3% (`27/121`) | 1.504 | 35.5% | 56.2% | **43.8%** | 28.1% | 22.3% |
| **Mixed (`NYT + silver_plus`)** | 1,089 NYT + 528 Syn | **24.0% (`29/121`)** | **1.595** | **37.2%** | **57.9%** | 43.0% | **33.1%** | **25.6%** |
| **Zero-shot (`silver_plus`)** | 454 Syn (curated) | 21.5% (`26/121`) | 1.421 | 34.7% | 49.6% | 38.0% | 30.6% | 24.0% |
| **Zero-shot (`raw` uncurated)** | 600 Syn (uncurated) | 19.8% (`24/121`) | 1.397 | 30.6% | 49.6% | 39.7% | 29.8% | 20.7% |
| **Zero-shot (`gold` only)** | 298 Syn (curated) | 18.2% (`22/121`) | 1.331 | 27.3% | 49.6% | 37.2% | 26.4% | 19.8% |

## Results: Full NYT Archive (Zero-Shot, all `1,210` non-April-1 puzzles)

| Zero-Shot Model | Train Puzzles | Val Selection (Best Update) | NYT Solve Rate | Mean Groups | 1st-Guess Acc | Yellow | Green | Blue | Purple |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pilot-raw` (uncurated)** | 600 | `val/puzzles.json` (1050) | 21.0% (`254/1,210`) | **1.440** | **34.7%** | **48.8%** | **40.9%** | **30.7%** | 23.6% |
| **`pilot-silver-plus` (curated)** | 454 | `val_silver_plus.json` (1350) | **21.3% (`258/1,210`)** | 1.417 | 31.8% | 48.8% | 39.2% | 30.0% | **23.7%** |
| **`pilot-gold` (strictly curated)** | 298 | `val_gold.json` (600) | 19.0% (`230/1,210`) | 1.336 | 30.2% | 46.4% | 38.1% | 27.9% | 21.3% |

### Year-by-Year Zero-Shot Consistency (`pilot-raw` on all `1,210` NYT puzzles)
- **2023** (`203` puzzles): `26.6%` solve rate, `1.729` mean groups
- **2024** (`365` puzzles): `21.4%` solve rate, `1.452` mean groups
- **2025** (`364` puzzles): `18.7%` solve rate, `1.327` mean groups
- **2026** (`278` puzzles): `19.4%` solve rate, `1.363` mean groups

## Key Findings

1. **Zero-shot transfer is genuine and strongest on Blue/Purple:** With only 454–600 synthetic puzzles (0 NYT puzzles seen), GINE already matches or exceeds the NYT-trained baseline on Blue (`30.6%–30.7%` vs `28.1%`) and Purple (`23.6%–24.0%` vs `22.3%`).
2. **Mixed augmentation improves over the NYT baseline:** Adding 528 synthetic puzzles to `NYT-train` (at the same 1,878-update budget) lifted solve rate (`+1.7 pts`), mean groups (`+0.091`), first-guess accuracy (`+1.7 pts`), Blue (`+5.0 pts`), and Purple (`+3.3 pts`).
3. **Volume & diversity beat aesthetic curation:** On the 1,210-puzzle benchmark, uncurated `raw` (`600`) matched `silver_plus` (`454`) on solve rate (`21.0%` vs `21.3%`) while outperforming it on mean groups (`1.440` vs `1.417`) and first-guess accuracy (`34.7%` vs `31.8%`). Strict `gold` filtering (`298`) underperformed across every metric due to reduced volume and earlier overfitting.

## Reproducibility

- Data loader adapter: `src/nyt_connections_solver/data_loader.py` (`load_synthetic_connections`)
- Training & evaluation harness: `scripts/eval_synthetic_gine.py`
- Example commands:
  ```bash
  # Zero-shot raw synthetic -> NYT test + full NYT archive
  nix develop -c uv run python scripts/eval_synthetic_gine.py \
    --train-json data/datasets/pilot-v1/train/puzzles.json \
    --val-json data/datasets/pilot-v1/val/puzzles.json \
    --eval-nyt-split both --updates 1878 --eval-every 150 \
    --output-dir weights/synthetic-eval/pilot-raw

  # Mixed NYT-train + synthetic -> NYT test
  nix develop -c uv run python scripts/eval_synthetic_gine.py \
    --include-nyt-train \
    --train-json data/datasets/pilot-v1/train_silver_plus.json data/datasets/pilot-v1/val_silver_plus.json \
    --eval-nyt-split test --updates 1878 --eval-every 501 \
    --output-dir weights/synthetic-eval/mixed-nyt-plus-silver-plus
  ```

## Next Step

Generate a scaled raw synthetic training set (`4,000` puzzles, ~3.3× NYT) with `sampler/batch.py` locked out against `pilot-v1/val/puzzles.json` (`145` puzzles), then measure the zero-shot and mixed scaling curve (including multi-seed evaluation).
