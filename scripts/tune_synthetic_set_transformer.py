#!/usr/bin/env python3
"""Optuna hyperparameter tuning for multimodal ModernSetTransformer strictly on synthetic train/val.

Real NYT Connections puzzles are NEVER loaded or evaluated by this script.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import optuna
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from nyt_connections_solver.data_loader import (
    collate_keep_wordlists,
    load_synthetic_connections,
    make_state_loaders,
)
from nyt_connections_solver.evaluation.feedback import evaluate_feedback_games
from nyt_connections_solver.evaluation.search import Puzzle
from nyt_connections_solver.feedback_search import FeedbackSearchHarness
from nyt_connections_solver.graph_features import build_graph_features
from nyt_connections_solver.harness import SearchHarness
from nyt_connections_solver.models import ModernSetTransformer
from nyt_connections_solver.node_features import MultiModalNodeFeatures
from nyt_connections_solver.training import (
    candidate_artifacts,
    mixed_state_schedule,
    probability_mass_with_floor,
    seed_everything,
)

COLORS = ('purple', 'blue', 'green', 'yellow')


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


@torch.inference_mode()
def eval_val_loss(model, val_loaders, artifacts, device, *, floor_weight=0.1, floor_beta=0.1, use_amp=True):
    model.eval()
    amp_enabled = use_amp and device.type == 'cuda'
    per_size = {}
    for size in (2, 3, 4):
        idx = artifacts[size]['idx'].to(device)
        y = artifacts[size]['y'].to(device)
        total_loss = 0.0
        total_items = 0
        for batch in val_loaders[size]:
            x = batch['x'].to(device)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                scores = model(x, group_idx=idx)
                loss = probability_mass_with_floor(scores, y, weight=floor_weight, beta=floor_beta)
            bsz = x.shape[0]
            total_loss += loss.item() * bsz
            total_items += bsz
        per_size[size] = total_loss / max(1, total_items)
    return sum(per_size.values()) / 3.0, per_size


def evaluate_val_games(model, nodes, val_puzzles, raw_val_json, device, *, beam_width=20, max_mistakes=4):
    harness = SearchHarness.from_model(
        model,
        None,
        input_dim=nodes.dim,
        device=device,
        node_feature_builder=nodes,
        edge_feature_builder=None,
        beam_width=beam_width,
    )
    search = FeedbackSearchHarness.from_harness(
        harness,
        beam_width=beam_width,
        capture_trace=False,
        full_board_weight=0.0,
        score_mode='full_board',
        weakest_group_weight=0.0,
    )
    result = evaluate_feedback_games(search, val_puzzles, max_mistakes=max_mistakes, seed=0)
    games = result.pop('games')
    color_solved = Counter()
    by_band = defaultdict(lambda: [0, 0, 0.0])  # [won, n, sum_groups]
    for game, puzzle in zip(games, val_puzzles):
        group_to_color = {frozenset(g): c for g, c in zip(puzzle.ordered_groups, COLORS)}
        for guess in game['history']:
            if guess.outcome.value == 'correct':
                color_solved[group_to_color[frozenset(guess.guess)]] += 1
        idx = int(puzzle.date.split(':')[1])
        band = raw_val_json[idx].get('difficulty_band', 'unknown')
        by_band[band][0] += int(game['won'])
        by_band[band][1] += 1
        by_band[band][2] += game['correct_groups']
    n = max(1, len(val_puzzles))
    result['color_solve_rate'] = {c: color_solved[c] / n for c in COLORS}
    result['by_difficulty_band'] = {
        band: {
            'n': cnt,
            'solve_rate': won / max(1, cnt),
            'mean_groups': sg / max(1, cnt),
        }
        for band, (won, cnt, sg) in by_band.items()
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config/gine-baseline.json')
    parser.add_argument('--train-json', type=Path, default=ROOT / 'data/datasets/full-v1/train/puzzles.json')
    parser.add_argument('--val-json', type=Path, default=ROOT / 'data/datasets/pilot-v1/val/puzzles.json')
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'data/feature_cache/graph')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'weights/arch-eval/optuna-mst-v1')
    parser.add_argument('--study-name', default='mst-multimodal-v1')
    parser.add_argument('--storage', default=None, help='Optuna storage URL (default: sqlite in output-dir)')
    parser.add_argument('--n-trials', type=int, default=12)
    parser.add_argument('--updates', type=int, default=3600)
    parser.add_argument('--eval-every', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--grad-accum', type=int, default=4)
    parser.add_argument('--eval-top-k', type=int, default=3)
    parser.add_argument('--seed', type=int, default=10)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()

    if args.updates < 3 or args.updates % 3 or args.eval_every < 3 or args.eval_every % 3:
        parser.error('--updates and --eval-every must be positive multiples of 3')

    config = json.loads(args.config.read_text(encoding='utf-8'))
    resolved = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    device = torch.device(resolved)
    torch.set_num_threads(args.threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    local_nltk = ROOT / 'data' / 'nltk_data'
    if local_nltk.is_dir():
        import nltk
        if str(local_nltk) not in nltk.data.path:
            nltk.data.path.insert(0, str(local_nltk))

    print(f'Loading synthetic train={args.train_json} and val={args.val_json} (NYT untouched)...', flush=True)
    t0 = perf_counter()
    train_frame = load_synthetic_connections(args.train_json, prefix='syn_train')
    val_frame = load_synthetic_connections(args.val_json, prefix='syn_val')
    raw_val_json = json.loads(args.val_json.read_text(encoding='utf-8'))

    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(
        config['embedding_model_name'],
        revision=config['feature_options']['revision'],
        device=str(device),
    )
    base_nodes, _, metadata = build_graph_features(
        encoder,
        config['embedding_model_name'],
        cache_dir=args.cache_dir,
        **config['feature_options'],
    )
    nodes = MultiModalNodeFeatures(base_nodes.embeddings)
    metadata = {**metadata, 'nodes': nodes.cache_identity}

    train_datasets, _ = make_state_loaders(
        train_frame, encoder, None, args.batch_size,
        shuffle=False, feature_builder=nodes, edge_providers=None,
    )
    _, val_loaders = make_state_loaders(
        val_frame, encoder, None, args.batch_size,
        shuffle=False, feature_builder=nodes, edge_providers=None,
    )
    encoder.to('cpu')
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print(
        f'Prepared {train_frame["date"].nunique()} train + {val_frame["date"].nunique()} val puzzles '
        f'(dim={nodes.dim}) in {perf_counter() - t0:.1f}s',
        flush=True,
    )

    val_puzzles = []
    for date, rows in val_frame.groupby('date', sort=False)['connections'].agg(list).items():
        groups = tuple(tuple(r) for r in rows)
        val_puzzles.append(Puzzle(date, tuple(w for g in groups for w in g), frozenset(map(frozenset, groups)), groups))

    artifacts = candidate_artifacts()
    labels_dev = {s: {k: v.to(device) for k, v in a.items()} for s, a in artifacts.items()}
    floor_weight = config['training']['floor_weight']
    floor_beta = config['training']['floor_beta']
    amp_enabled = device.type == 'cuda'

    storage_url = args.storage or f'sqlite:///{(args.output_dir / "study.db").resolve()}'
    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=4,
        n_warmup_steps=max(args.eval_every * 3, 900),
    )
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage_url,
        direction='minimize',
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        fusion_mode = trial.suggest_categorical('fusion_mode', ['concat', 'gated', 'split_lenses'])
        attn_width = trial.suggest_categorical('attn_width', [128, 192, 256])
        attn_layers = trial.suggest_int('attn_layers', 1, 3)
        subset_layers = trial.suggest_int('subset_layers', 1, 2)
        char_phon_dim = trial.suggest_categorical('char_phon_dim', [48, 64, 96])
        lin_width = trial.suggest_categorical('lin_width', [128, 256, 384])
        dropout = trial.suggest_float('dropout', 0.10, 0.35)
        input_dropout = trial.suggest_float('input_dropout', 0.0, 0.25)
        weight_decay = trial.suggest_float('weight_decay', 0.01, 0.25, log=True)
        lr = trial.suggest_float('lr', 1.5e-4, 1.0e-3, log=True)
        warmup_steps = trial.suggest_categorical('warmup_steps', [150, 300])
        gate_init_bias = (
            trial.suggest_float('gate_init_bias', -1.0, 0.5)
            if fusion_mode in ('gated', 'split_lenses')
            else 0.0
        )

        model_config = {
            'in_dim': nodes.dim,
            'attn_width': attn_width,
            'attn_layers': attn_layers,
            'subset_layers': subset_layers,
            'attn_heads': 8,
            'lin_width': lin_width,
            'dropout': dropout,
            'input_dropout': input_dropout,
            'pair_heads': 8,
            'fusion_mode': fusion_mode,
            'gate_init_bias': gate_init_bias,
            'sem_dim': nodes.sem_dim,
            'phon_dim': nodes.phon_dim,
            'max_chars': nodes.max_chars,
            'char_out_dim': char_phon_dim,
            'phon_out_dim': char_phon_dim,
            'modality_pair_heads': 4,
        }

        trial_seed = args.seed + trial.number
        seed_everything(trial_seed)
        model = ModernSetTransformer(group_idx=artifacts[4]['idx'], **model_config).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        trial.set_user_attr('n_params', n_params)
        trial.set_user_attr('model_config', model_config)

        train_loaders = {
            size: DataLoader(
                data,
                batch_size=args.batch_size,
                shuffle=True,
                collate_fn=collate_keep_wordlists,
                generator=torch.Generator().manual_seed(trial_seed + size),
            )
            for size, data in train_datasets.items()
        }
        iterators = {s: iter(loader) for s, loader in train_loaders.items()}
        schedule = mixed_state_schedule(trial_seed, args.updates)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        def _lr_for_step(step_num: int) -> float:
            if warmup_steps > 0 and step_num <= warmup_steps:
                return lr * (step_num / warmup_steps)
            progress = (step_num - warmup_steps) / max(1, args.updates - warmup_steps)
            return lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

        best_val = float('inf')
        best_update = 0
        best_state = None
        running = 0.0
        count = 0
        t_trial = perf_counter()

        print(
            f'\n[Trial {trial.number}] mode={fusion_mode} width={attn_width} L={attn_layers}/{subset_layers} '
            f'cp={char_phon_dim} lin={lin_width} do={dropout:.2f} in_do={input_dropout:.2f} '
            f'wd={weight_decay:.3f} lr={lr:.1e} params={n_params:,}',
            flush=True,
        )

        for step, size in enumerate(schedule, 1):
            cur_lr = _lr_for_step(step)
            for pg in optimizer.param_groups:
                pg['lr'] = cur_lr
            model.train()
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(args.grad_accum):
                try:
                    batch = next(iterators[size])
                except StopIteration:
                    iterators[size] = iter(train_loaders[size])
                    batch = next(iterators[size])
                x = batch['x'].to(device)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    scores = model(x, group_idx=labels_dev[size]['idx'])
                    loss = probability_mass_with_floor(
                        scores, labels_dev[size]['y'], weight=floor_weight, beta=floor_beta
                    )
                if not torch.isfinite(loss):
                    raise optuna.TrialPruned()
                (loss / args.grad_accum).backward()
                step_loss += loss.item() / args.grad_accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += step_loss
            count += 1

            if step % args.eval_every == 0 or step == args.updates:
                val_loss, _ = eval_val_loss(
                    model, val_loaders, artifacts, device,
                    floor_weight=floor_weight, floor_beta=floor_beta, use_amp=amp_enabled,
                )
                improved = val_loss < best_val
                if improved:
                    best_val = val_loss
                    best_update = step
                    best_state = deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                print(
                    f'  [T{trial.number}] u={step}/{args.updates} train={running/count:.4f} '
                    f'val={val_loss:.4f} (best={best_val:.4f}@{best_update}){" *" if improved else ""}',
                    flush=True,
                )
                running = 0.0
                count = 0
                trial.report(val_loss, step)
                if trial.should_prune():
                    print(f'  [T{trial.number}] PRUNED at u={step} ({perf_counter() - t_trial:.1f}s)', flush=True)
                    raise optuna.TrialPruned()

        ckpt_path = args.output_dir / f'trial_{trial.number:03d}.pt'
        torch.save(
            {
                'model_class': 'ModernSetTransformer',
                'model_config': model_config,
                'model_state_dict': best_state,
                'embedding_model_name': config['embedding_model_name'],
                'feature_metadata': metadata,
                'edge_feature_names': [],
                'trial_number': trial.number,
                'trial_params': dict(trial.params),
                'best_val_loss': best_val,
                'best_update': best_update,
            },
            ckpt_path,
        )
        trial.set_user_attr('best_update', best_update)
        trial.set_user_attr('checkpoint', str(ckpt_path))
        trial.set_user_attr('seconds', perf_counter() - t_trial)
        print(
            f'  [T{trial.number}] DONE best_val={best_val:.4f}@{best_update} ({perf_counter() - t_trial:.1f}s)',
            flush=True,
        )
        return best_val

    study.optimize(objective, n_trials=args.n_trials)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    completed.sort(key=lambda t: t.value)
    top_k = completed[:args.eval_top_k]

    top_results = []
    for t in top_k:
        ckpt_path = Path(t.user_attrs['checkpoint'])
        if not ckpt_path.is_file():
            continue
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        model = ModernSetTransformer(group_idx=artifacts[4]['idx'], **ckpt['model_config'])
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        print(f'\nEvaluating Top Trial {t.number} (val_loss={t.value:.4f}) on synthetic val ({len(val_puzzles)} puzzles)...', flush=True)
        game_summary = evaluate_val_games(model, nodes, val_puzzles, raw_val_json, device)
        row = {
            'trial': t.number,
            'val_loss': t.value,
            'best_update': t.user_attrs.get('best_update'),
            'n_params': t.user_attrs.get('n_params'),
            'params': t.params,
            'checkpoint': str(ckpt_path),
            'val_game_summary': game_summary,
        }
        top_results.append(row)
        print(
            f"  Trial {t.number} ({t.params['fusion_mode']}): solve={game_summary['solve_rate']*100:.1f}% "
            f"({game_summary['solved']}/{game_summary['puzzles']}), "
            f"groups={game_summary['mean_correct_groups']:.3f}, "
            f"1st={game_summary['first_guess_accuracy']*100:.1f}%, "
            f"colors={ {k: round(v*100, 1) for k, v in game_summary['color_solve_rate'].items()} }",
            flush=True,
        )

    summary = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'study_name': args.study_name,
        'storage': storage_url,
        'total_trials': len(study.trials),
        'completed_trials': len(completed),
        'pruned_trials': sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
        'top_results': top_results,
    }
    write_json(args.output_dir / 'summary.json', summary)
    print(f'\nSaved Optuna summary to {args.output_dir / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()
