#!/usr/bin/env python3
"""Train StandaloneCandidateGINE on synthetic (or mixed) puzzles and evaluate on NYT."""
import argparse
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from nyt_connections_solver.data_loader import (
    collate_keep_wordlists,
    load_connections,
    load_synthetic_connections,
    make_state_loaders,
)
from nyt_connections_solver.evaluation.feedback import evaluate_feedback_games
from nyt_connections_solver.evaluation.search import Puzzle
from nyt_connections_solver.feedback_search import FeedbackSearchHarness
from nyt_connections_solver.edge_features.resources import letters
from nyt_connections_solver.edge_features.visual_quotient import (
    ALLOWED_EXTRA_DISCRETE,
    DEFAULT_CLIP_MODEL,
    VisualQuotientGridComposer,
    fit_visual_centering,
)
from nyt_connections_solver.feature_cache import TensorCache
from nyt_connections_solver.graph_features import build_graph_features, build_pruned_quotient_features
from nyt_connections_solver.graph_models import (
    BoardGINE,
    DisjointComplementGINE,
    QuotientGridCandidateGINE,
    RelationalGraphTransformer,
)
from nyt_connections_solver.harness import SearchHarness
from nyt_connections_solver.models import ModernSetTransformer, SetTransformer
from nyt_connections_solver.node_features import MultiModalNodeFeatures
from nyt_connections_solver.training import (
    build_model,
    candidate_artifacts,
    mixed_state_schedule,
    peel_off_artifacts,
    peel_off_plackett_luce,
    probability_mass_with_floor,
    seed_everything,
    train_fixed,
    validate_splits,
)

COLORS = ('purple', 'blue', 'green', 'yellow')
EDGE_MODEL_CLASSES = {
    'StandaloneCandidateGINE',
    'DisjointComplementGINE',
    'BoardGINE',
    'RelationalGraphTransformer',
    'QuotientGridCandidateGINE',
}


def _prepare_visual_centering_and_maps(
    train_words: list[str],
    *,
    centering_path: Path | None,
    clip_model_id: str,
    device: torch.device,
):
    """Load pre-fitted visual centering or fit it strictly on training-split words."""
    if centering_path is not None:
        centering = torch.load(centering_path, map_location='cpu', weights_only=True)
        return centering, None, None, None

    class _BootstrapBase:
        dim = 0
        providers = ()
        feature_names = ()
        cache = None
        configuration = []
        candidate_feature_channels = ()

    zero_center = {
        'mu_tight': torch.zeros(512),
        'mu_fixed': torch.zeros(512),
        'mu_cols7': torch.zeros(7, 512),
    }
    bootstrap = VisualQuotientGridComposer(
        _BootstrapBase(),
        zero_center,
        clip_model_id=clip_model_id,
        device=device,
        allow_lazy_encode=True,
    )
    ordered = sorted(set(train_words))
    bootstrap._ensure_words(ordered)
    centering = fit_visual_centering(
        ordered, bootstrap.tight_cls_map, bootstrap.fixed_cls_map, bootstrap.cols7_map
    )
    return centering, bootstrap.tight_cls_map, bootstrap.fixed_cls_map, bootstrap.cols7_map


def build_experiment_model(model_class: str, model_config: dict, group_idx: torch.Tensor, seed: int):
    """Instantiate StandaloneCandidateGINE, DisjointComplementGINE, BoardGINE, RelationalGraphTransformer, or SetTransformers."""
    if model_class == 'StandaloneCandidateGINE':
        return build_model(model_config, group_idx, seed)
    if model_class == 'DisjointComplementGINE':
        seed_everything(seed)
        model = DisjointComplementGINE(group_idx=group_idx, **model_config)
        for module in (
            model.base.input_norm,
            model.base.proj,
            model.base.edge_encoder,
            model.base.group_readout,
            model.complement_head,
        ):
            if not all(p.requires_grad for p in module.parameters()):
                raise ValueError('DisjointComplementGINE requires all active learned layers to be trainable')
        return model
    if model_class == 'BoardGINE':
        seed_everything(seed)
        return BoardGINE(group_idx=group_idx, **model_config)
    if model_class == 'QuotientGridCandidateGINE':
        seed_everything(seed)
        return QuotientGridCandidateGINE(group_idx=group_idx, **model_config)
    if model_class == 'RelationalGraphTransformer':
        seed_everything(seed)
        return RelationalGraphTransformer(group_idx=group_idx, **model_config)
    if model_class == 'SetTransformer':
        seed_everything(seed)
        return SetTransformer(group_idx=group_idx, **model_config)
    if model_class == 'ModernSetTransformer':
        seed_everything(seed)
        return ModernSetTransformer(group_idx=group_idx, **model_config)
    raise ValueError(f'Unsupported model_class: {model_class}')


def forward_model(model, x, group_idx, edge_features=None, *, uses_edges: bool, candidate_edge_features=None):
    if uses_edges:
        if candidate_edge_features is not None:
            return model(
                x,
                group_idx=group_idx,
                edge_features=edge_features,
                candidate_edge_features=candidate_edge_features,
            )
        return model(x, group_idx=group_idx, edge_features=edge_features)
    return model(x, group_idx=group_idx)


def _move_to_device(obj, dev):
    if torch.is_tensor(obj):
        return obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_move_to_device(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_move_to_device(x, dev) for x in obj]
    if isinstance(obj, Mapping):
        return {k: _move_to_device(v, dev) for k, v in obj.items()}
    return obj


class HybridSentenceTransformer(torch.nn.Module):
    """Run early Qwen3 layers on CUDA and remaining layers on CPU to fit 8 GB VRAM."""

    def __init__(self, st_model, gpu_embed_layers: int):
        super().__init__()
        self.st_model = st_model
        self._handles = []
        am = st_model[0].auto_model
        split = min(max(0, int(gpu_embed_layers)), len(am.layers))
        self.split = split
        for i, layer in enumerate(am.layers):
            dev = 'cuda' if i < split else 'cpu'
            layer.to(dev)
            handle = layer.register_forward_pre_hook(
                lambda mod, a, kw, d=dev: (_move_to_device(a, d), _move_to_device(kw, d)),
                with_kwargs=True,
            )
            self._handles.append(handle)
        norm_handle = am.norm.register_forward_pre_hook(
            lambda mod, a, kw: (_move_to_device(a, 'cpu'), _move_to_device(kw, 'cpu')),
            with_kwargs=True,
        )
        self._handles.append(norm_handle)
        print(
            f'Hybrid encoder active: {split}/{len(am.layers)} Transformer layers on CUDA, '
            f'{len(am.layers) - split} + embed/norm on CPU (bfloat16)',
            flush=True,
        )

    def __getitem__(self, idx):
        return self.st_model[idx]

    def get_embedding_dimension(self):
        dim_fn = getattr(self.st_model, 'get_embedding_dimension', None)
        return dim_fn() if dim_fn is not None else self.st_model.get_sentence_embedding_dimension()

    def get_sentence_embedding_dimension(self):
        return self.get_embedding_dimension()

    def to(self, *args, **kwargs):
        target = args[0] if args else kwargs.get('device')
        if target is not None and str(target) == 'cpu':
            for handle in self._handles:
                handle.remove()
            self._handles.clear()
            self.st_model.to('cpu')
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return self
        return super().to(*args, **kwargs)

    def encode(self, sentences, batch_size: int = 128, convert_to_tensor: bool = True, **kwargs):
        sentences = list(sentences)
        if not sentences:
            dim = self.get_embedding_dimension()
            empty = torch.empty(0, dim, dtype=torch.float32)
            return empty if convert_to_tensor else empty.numpy()
        batches = []
        with torch.inference_mode():
            for start in range(0, len(sentences), batch_size):
                chunk = sentences[start:start + batch_size]
                feats = self.st_model.preprocess(chunk)
                out = self.st_model(feats)['sentence_embedding'].detach().float().cpu()
                batches.append(out)
        result = torch.cat(batches, dim=0)
        return result if convert_to_tensor else result.numpy()


class CacheOnlyEncoder(torch.nn.Module):
    """Stand-in encoder when all required word/fragment vectors are already in TensorCache."""

    def __init__(self, dimension: int):
        super().__init__()
        self.dimension = int(dimension)

    def get_embedding_dimension(self) -> int:
        return self.dimension

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(self, *args, **kwargs):
        raise RuntimeError('Cache miss under --cache-only; rerun without --cache-only')


def infer_cache_embed_dim(emb_name: str, config: dict, explicit_dim: int | None = None) -> int:
    if explicit_dim is not None:
        return int(explicit_dim)
    lower = emb_name.lower()
    if '0.6b' in lower:
        return 1024
    if '4b' in lower:
        return 2560
    if '8b' in lower:
        return 4096
    if emb_name == config.get('embedding_model_name'):
        return int(config['feature_metadata']['nodes']['embedding']['dim'])
    raise ValueError(f'Cannot infer embedding dimension for {emb_name!r}; pass --cache-embed-dim')


def load_sentence_encoder(model_name: str, revision: str | None, device: torch.device, gpu_embed_layers: int = 36):
    """Load SentenceTransformer normally if it fits in VRAM, else split layers across GPU/CPU."""
    from sentence_transformers import SentenceTransformer

    st_model = SentenceTransformer(
        model_name,
        revision=revision,
        device='cpu',
        model_kwargs={'torch_dtype': torch.bfloat16},
    )
    param_bytes = sum(p.numel() * p.element_size() for p in st_model.parameters())
    limit_bytes = 6 * (1024 ** 3)
    if device.type == 'cuda' and param_bytes > limit_bytes:
        print(
            f'Encoder {model_name} is {param_bytes / (1024 ** 3):.2f} GiB in bfloat16 '
            f'(> 6.0 GiB); using hybrid GPU/CPU split',
            flush=True,
        )
        return HybridSentenceTransformer(st_model, gpu_embed_layers=gpu_embed_layers)
    st_model.to(str(device))
    return st_model


def prewarm_embeddings(
    emb_store,
    words: set[str],
    edges,
    *,
    uses_edges: bool,
    min_fragment_length: int = 3,
    chunk_size: int = 256,
):
    """Batch-embed and cache all unique board words and (if used) WordNet fragments."""
    strings = set(words)
    if uses_edges and edges is not None:
        lexicon = None
        for provider in edges.providers:
            lex = getattr(provider, 'lexicon', None)
            if lex is not None and hasattr(lex, 'words'):
                lexicon = lex
                break
        if lexicon is not None:
            for w in words:
                nw = letters(w)
                for k in range(min_fragment_length, len(nw)):
                    p = nw[:k]
                    s = nw[-k:]
                    if p in lexicon.words:
                        strings.add(p)
                    if s in lexicon.words:
                        strings.add(s)
        for provider in edges.providers:
            if hasattr(provider, 'pronunciations'):
                for w in words:
                    strings.update(provider.pronunciations.alternatives(w))
            if callable(getattr(provider, 'vocabulary', None)):
                strings.update(provider.vocabulary(words))

    ordered = sorted(strings)
    missing = [w for w in ordered if emb_store.cache.get(emb_store.identity, [w]) is None]
    cached = len(ordered) - len(missing)
    print(
        f'Pre-warming embeddings ({emb_store.identity["model"]}, dim={emb_store.dim}): '
        f'{len(ordered)} unique strings ({cached} cached, {len(missing)} to embed)',
        flush=True,
    )
    if not missing:
        return
    t0 = perf_counter()
    done = 0
    next_log = 2560
    for start in range(0, len(missing), chunk_size):
        chunk = missing[start:start + chunk_size]
        emb_store.encode(chunk, chunk_size=chunk_size)
        done += len(chunk)
        if done >= next_log or done == len(missing):
            elapsed = max(1e-6, perf_counter() - t0)
            rate = done / elapsed
            eta_min = (len(missing) - done) / max(1e-6, rate) / 60.0
            print(
                f'  [prewarm] {done}/{len(missing)} ({rate:.1f} words/s, '
                f'elapsed {elapsed/60.0:.1f}m, ETA {eta_min:.1f}m)',
                flush=True,
            )
            next_log += 2560


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def frame_to_puzzles(frame: pd.DataFrame, ordered_dates: list[str] | None = None) -> list[Puzzle]:
    """Convert a (date, category, connections) DataFrame into Puzzle objects."""
    grouped = {
        date: rows
        for date, rows in frame.groupby('date', sort=False)['connections'].agg(list).items()
    }
    dates = ordered_dates if ordered_dates is not None else list(grouped.keys())
    puzzles = []
    for date in dates:
        rows = grouped.get(date)
        if rows is None or len(rows) != 4:
            raise ValueError(f'Expected four groups for {date}, got {0 if rows is None else len(rows)}')
        groups = tuple(tuple(row) for row in rows)
        puzzles.append(
            Puzzle(
                date,
                tuple(word for group in groups for word in group),
                frozenset(map(frozenset, groups)),
                groups,
            )
        )
    return puzzles


def compute_state_loss(
    scores,
    state_art,
    *,
    loss_name='probability_mass_with_floor',
    floor_weight=0.1,
    floor_beta=0.1,
    bipart_weight=0.25,
):
    if loss_name == 'probability_mass_with_floor':
        return probability_mass_with_floor(scores, state_art['y'], weight=floor_weight, beta=floor_beta)
    if loss_name == 'peel_off_plackett_luce':
        return peel_off_plackett_luce(
            scores,
            state_art,
            floor_weight=floor_weight,
            floor_beta=floor_beta,
            bipart_weight=bipart_weight,
        )
    raise ValueError(f'Unsupported loss: {loss_name}')


@torch.inference_mode()
def evaluate_state_loss(
    model,
    loaders,
    artifacts,
    device,
    *,
    state_sizes=(2, 3, 4),
    loss_name='probability_mass_with_floor',
    floor_weight=0.1,
    floor_beta=0.1,
    bipart_weight=0.25,
    uses_edges=True,
    use_amp=False,
):
    """Mean state loss averaged equally across requested state sizes."""
    model.eval()
    per_size = {}
    amp_enabled = use_amp and device.type == 'cuda'
    for size in state_sizes:
        state_art = {k: v.to(device) for k, v in artifacts[size].items()}
        idx = state_art['idx']
        total_loss = 0.0
        total_items = 0
        for batch in loaders[size]:
            x = batch['x'].to(device)
            edges = batch['edge_features'].to(device) if uses_edges else None
            cand_edges = (
                batch['candidate_edge_features'].to(device)
                if (uses_edges and 'candidate_edge_features' in batch)
                else None
            )
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                scores = forward_model(
                    model, x, idx, edges, uses_edges=uses_edges, candidate_edge_features=cand_edges
                )
                loss = compute_state_loss(
                    scores,
                    state_art,
                    loss_name=loss_name,
                    floor_weight=floor_weight,
                    floor_beta=floor_beta,
                    bipart_weight=bipart_weight,
                )
            bsz = x.shape[0]
            total_loss += loss.item() * bsz
            total_items += bsz
        per_size[size] = total_loss / max(1, total_items)
    mean_loss = sum(per_size.values()) / max(1, len(per_size))
    return mean_loss, per_size


def train_with_val_selection(
    model,
    train_loaders,
    val_loaders,
    artifacts,
    device,
    *,
    seed,
    updates,
    eval_every,
    lr,
    weight_decay,
    state_sizes=(2, 3, 4),
    loss_name='probability_mass_with_floor',
    floor_weight=0.1,
    floor_beta=0.1,
    bipart_weight=0.25,
    uses_edges=True,
    grad_accum=1,
    use_amp=False,
    grad_clip=1.0,
    warmup_steps=0,
    cosine_lr=False,
):
    """Train on requested state sizes and keep the lowest validation-loss checkpoint."""
    state_sizes = tuple(state_sizes)
    if state_sizes == (2, 3, 4):
        schedule = mixed_state_schedule(seed, updates)
    elif len(state_sizes) == 1:
        schedule = [state_sizes[0]] * updates
    else:
        rng = random.Random(seed)
        schedule = []
        while len(schedule) < updates:
            block = list(state_sizes)
            rng.shuffle(block)
            schedule.extend(block)
        schedule = schedule[:updates]
    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
        weight_decay=weight_decay,
    )
    def _lr_for_step(step_num: int) -> float:
        if warmup_steps > 0 and step_num <= warmup_steps:
            return lr * (step_num / warmup_steps)
        if not cosine_lr:
            return lr
        progress = (step_num - warmup_steps) / max(1, updates - warmup_steps)
        return lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))
    amp_enabled = use_amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == 'cuda' and not amp_enabled))
    labels = {s: {k: v.to(device) for k, v in artifacts[s].items()} for s in state_sizes}
    iterators = {s: iter(loader) for s, loader in train_loaders.items()}

    history = []
    best_val = float('inf')
    best_update = 0
    best_state = deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    running = 0.0
    count = 0
    started = perf_counter()

    for step, size in enumerate(schedule, 1):
        cur_lr = _lr_for_step(step)
        for group in optimizer.param_groups:
            group['lr'] = cur_lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            try:
                batch = next(iterators[size])
            except StopIteration:
                iterators[size] = iter(train_loaders[size])
                batch = next(iterators[size])
            x = batch['x'].to(device)
            edges = batch['edge_features'].to(device) if uses_edges else None
            cand_edges = (
                batch['candidate_edge_features'].to(device)
                if (uses_edges and 'candidate_edge_features' in batch)
                else None
            )
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                scores = forward_model(
                    model, x, labels[size]['idx'], edges,
                    uses_edges=uses_edges, candidate_edge_features=cand_edges,
                )
                loss = compute_state_loss(
                    scores,
                    labels[size],
                    loss_name=loss_name,
                    floor_weight=floor_weight,
                    floor_beta=floor_beta,
                    bipart_weight=bipart_weight,
                )
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite training loss at update {step}')
            scaled_loss = loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            step_loss += loss.item() / grad_accum
        if grad_clip and grad_clip > 0:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        running += step_loss
        count += 1

        if step % eval_every == 0 or step == updates:
            val_loss, val_by_size = evaluate_state_loss(
                model, val_loaders, artifacts, device,
                state_sizes=state_sizes,
                loss_name=loss_name,
                floor_weight=floor_weight, floor_beta=floor_beta, bipart_weight=bipart_weight,
                uses_edges=uses_edges, use_amp=use_amp,
            )
            improved = val_loss < best_val
            if improved:
                best_val = val_loss
                best_update = step
                best_state = deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            row = {
                'update': step,
                'train_loss': running / count,
                'val_loss': val_loss,
                'val_loss_by_size': {str(k): v for k, v in val_by_size.items()},
                'improved': improved,
                'seconds': perf_counter() - started,
            }
            history.append(row)
            marker = ' *' if improved else ''
            by_size_str = ', '.join(f'{s}g={val_by_size[s]:.3f}' for s in state_sizes)
            print(
                f"Update {step}/{updates} | train {row['train_loss']:.4f} | "
                f"val {val_loss:.4f} ({by_size_str}){marker}",
                flush=True,
            )
            running = 0.0
            count = 0
            started = perf_counter()

    model.load_state_dict(best_state)
    return model.cpu().eval(), {
        'updates_ran': updates,
        'eval_every': eval_every,
        'best_update': best_update,
        'best_val_loss': best_val,
        'history': history,
        'state_updates': dict(Counter(schedule)),
        'state_sizes': list(state_sizes),
        'checkpoint_rule': f'lowest synthetic val {loss_name}',
        'loss': loss_name,
        'floor_weight': floor_weight,
        'floor_beta': floor_beta,
        'bipart_weight': bipart_weight if loss_name == 'peel_off_plackett_luce' else 0.0,
        'grad_accum': grad_accum,
        'use_amp': amp_enabled,
    }


def evaluate_puzzles(
    model,
    nodes,
    edges,
    puzzles: list[Puzzle],
    device,
    *,
    beam_width=20,
    max_mistakes=4,
    seed=0,
    score_mode='full_board',
):
    """Run FeedbackSearchHarness on a list of Puzzle objects and compute per-color metrics."""
    harness = SearchHarness.from_model(
        model,
        None,
        input_dim=nodes.dim,
        device=device,
        node_feature_builder=nodes,
        edge_feature_builder=(edges.encode if edges is not None else None),
        beam_width=beam_width,
    )
    search = FeedbackSearchHarness.from_harness(
        harness,
        beam_width=beam_width,
        capture_trace=False,
        full_board_weight=0.0,
        score_mode=score_mode,
        weakest_group_weight=0.0,
    )
    result = evaluate_feedback_games(search, puzzles, max_mistakes=max_mistakes, seed=seed)
    games = result.pop('games')
    color_solved = Counter()
    details = []
    for game, puzzle in zip(games, puzzles):
        group_to_color = {frozenset(group): color for group, color in zip(puzzle.ordered_groups, COLORS)}
        solved_colors = [
            group_to_color[frozenset(guess.guess)]
            for guess in game['history']
            if guess.outcome.value == 'correct'
        ]
        for color in solved_colors:
            color_solved[color] += 1
        details.append({
            'date': game['date'],
            'won': game['won'],
            'correct_groups': game['correct_groups'],
            'guesses': game['guesses'],
            'mistakes': game['mistakes'],
            'one_away': game['one_away'],
            'first_guess_correct': game['first_guess_correct'],
            'seconds': game['seconds'],
            'solved_colors': solved_colors,
        })
    n = max(1, len(puzzles))
    result['color_solve_rate'] = {color: color_solved[color] / n for color in COLORS}
    result['color_solved_counts'] = {color: color_solved[color] for color in COLORS}
    return {'summary': result, 'games': details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config/gine-baseline.json')
    parser.add_argument('--train-json', type=Path, nargs='*', default=[],
                        help='One or more synthetic JSON files for training')
    parser.add_argument('--max-train-puzzles', type=int, default=None,
                        help='Optional stratified nested subsample size for a single --train-json file')
    parser.add_argument('--subsample-seed', type=int, default=42,
                        help='Deterministic seed for stratified nested subsampling')
    parser.add_argument('--val-json', type=Path,
                        help='Optional synthetic JSON file for validation checkpoint selection')
    parser.add_argument('--include-nyt-train', action='store_true',
                        help='Include NYT train split (1,089 puzzles) alongside --train-json')
    parser.add_argument('--eval-checkpoint', type=Path,
                        help='Skip training and evaluate an existing checkpoint on --eval-nyt-split')
    parser.add_argument('--eval-nyt-split', choices=('test', 'all', 'both', 'none'), default='test')
    parser.add_argument('--eval-val-games', action='store_true',
                        help='Also run full feedback-search game eval on --val-json')
    parser.add_argument('--model-class',
                        choices=('StandaloneCandidateGINE', 'DisjointComplementGINE', 'BoardGINE',
                                 'RelationalGraphTransformer', 'SetTransformer', 'ModernSetTransformer',
                                 'QuotientGridCandidateGINE'),
                        default='StandaloneCandidateGINE')
    parser.add_argument('--pruned-extra-discrete', nargs='*', choices=ALLOWED_EXTRA_DISCRETE, default=(),
                        help='Optional extra vocabulary-free discrete channels for QuotientGridCandidateGINE (e.g. exact_anagram)')
    parser.add_argument('--visual-centering-path', type=Path, default=None,
                        help='Optional pre-fitted visual_centering_vtrain.pt for QuotientGridCandidateGINE; fitted strictly on training-split words when omitted')
    parser.add_argument('--clip-model', type=str, default=DEFAULT_CLIP_MODEL,
                        help='CLIP vision backbone for QuotientGridCandidateGINE rendered single-line tiles')
    parser.add_argument('--attn-width', type=int, default=256)
    parser.add_argument('--attn-layers', type=int, default=2)
    parser.add_argument('--subset-layers', type=int, default=1)
    parser.add_argument('--attn-heads', type=int, default=8)
    parser.add_argument('--pair-heads', type=int, default=8)
    parser.add_argument('--fusion-mode', choices=('none', 'concat', 'gated', 'split_lenses'),
                        default='none', help='Multimodal node fusion for ModernSetTransformer')
    parser.add_argument('--lin-layers', type=int, default=2)
    parser.add_argument('--lin-width', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--input-dropout', type=float, default=0.0)
    parser.add_argument('--gate-init-bias', type=float, default=0.0)
    parser.add_argument('--no-external-edges', action='store_true',
                        help='Candidate-local mode for RelationalGraphTransformer (no external edge summary)')
    parser.add_argument('--include-phonetics', action='store_true',
                        help='Add 6 CMUdict pronunciation/rhyme/homophone-semantic edge channels')
    parser.add_argument('--include-letter-edits', action='store_true',
                        help='Add 20 one-letter substitution/deletion semantic & specificity channels')
    parser.add_argument('--include-concept-witnesses', action='store_true',
                        help='Add SharedWordNetConcept pairwise + exact 4-word candidate witness channel')
    parser.add_argument('--include-edit-targets', action='store_true',
                        help='Add 10 SharedLetterEditTargets pairwise + exact 4-word candidate witness channels')
    parser.add_argument('--edge-summary-width', type=int, default=0,
                        help='Optional direct candidate edge-summary MLP width for StandaloneCandidateGINE')
    parser.add_argument('--comp-hidden', type=int, default=64,
                        help='Hidden width of DisjointComplementGINE residual complement head')
    parser.add_argument('--edge-cut-width', type=int, default=32,
                        help='MLP width for 4-vs-(N-4) invariant edge-cut summary in DisjointComplementGINE')
    parser.add_argument('--no-complement-edge-cut', action='store_true',
                        help='Disable the 4-vs-(N-4) edge-cut MLP in DisjointComplementGINE')
    parser.add_argument('--score-mode', choices=('full_board', 'current_board', 'path'), default='full_board',
                        help='FeedbackSearchHarness scoring mode during evaluation')
    parser.add_argument('--lr', type=float)
    parser.add_argument('--weight-decay', type=float)
    parser.add_argument('--loss', choices=('probability_mass_with_floor', 'peel_off_plackett_luce'),
                        default='probability_mass_with_floor')
    parser.add_argument('--bipart-weight', type=float, default=0.25)
    parser.add_argument('--floor-weight', type=float, default=None)
    parser.add_argument('--floor-beta', type=float, default=None)
    parser.add_argument('--full-board-only', action='store_true',
                        help='Train and validate strictly on full 16-word (4-group) boards without 8/12-word sub-states')
    parser.add_argument('--warmup-steps', type=int, default=0)
    parser.add_argument('--cosine-lr', action='store_true', help='Use warmup + cosine LR decay')
    parser.add_argument('--grad-accum', type=int, default=1)
    parser.add_argument('--amp', action='store_true', help='Use bfloat16 autocast on CUDA')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'data/feature_cache/graph')
    parser.add_argument('--cache-only', action='store_true',
                        help='Fail on cache misses; skip loading the embedding model weights')
    parser.add_argument('--cache-embed-dim', type=int, default=None,
                        help='Explicit embedding dimension for --cache-only when not inferrable from model name')
    parser.add_argument('--embedding-model', type=str, default=None,
                        help='Override embedding model name from config')
    parser.add_argument('--embedding-revision', type=str, default=None,
                        help='Override embedding model revision (auto-detected when omitted with --embedding-model)')
    parser.add_argument('--gpu-embed-layers', type=int, default=36,
                        help='Number of early Transformer layers placed on CUDA in hybrid GPU/CPU mode')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--eval-every', type=int, default=150)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--beam-width', type=int, default=20)
    parser.add_argument('--max-mistakes', type=int, default=4)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()

    if not args.eval_checkpoint and not args.train_json and not args.include_nyt_train:
        parser.error('Provide at least one --train-json, --include-nyt-train, or --eval-checkpoint')

    config = json.loads(args.config.read_text(encoding='utf-8'))
    splits = config['split_dates']
    validate_splits(splits)
    training = dict(config['training'])
    for key in ('seed', 'updates', 'batch_size', 'lr', 'weight_decay', 'floor_weight', 'floor_beta'):
        value = getattr(args, key)
        if value is not None:
            training[key] = value
    if not args.eval_checkpoint:
        if args.full_board_only:
            if training['updates'] < 1:
                parser.error('--updates must be >= 1')
            if args.eval_every < 1:
                parser.error('--eval-every must be >= 1')
        else:
            if training['updates'] < 3 or training['updates'] % 3:
                parser.error('--updates must be a positive multiple of 3')
            if args.eval_every < 3 or args.eval_every % 3:
                parser.error('--eval-every must be a positive multiple of 3')
        if args.grad_accum < 1:
            parser.error('--grad-accum must be >= 1')
        if args.max_train_puzzles is not None:
            if args.max_train_puzzles < 1:
                parser.error('--max-train-puzzles must be >= 1')
            if len(args.train_json) != 1:
                parser.error('--max-train-puzzles requires exactly one --train-json file')

    nyt_frame = load_connections(ROOT / config['dataset_path'])

    eval_nyt_sets = {}
    if args.eval_nyt_split in ('test', 'both'):
        eval_nyt_sets['test'] = frame_to_puzzles(
            nyt_frame[nyt_frame['date'].isin(splits['test'])],
            ordered_dates=list(splits['test']),
        )
    if args.eval_nyt_split in ('all', 'both'):
        eval_nyt_sets['all'] = frame_to_puzzles(nyt_frame)

    resolved = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    device = torch.device(resolved)
    torch.set_num_threads(args.threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    local_nltk = ROOT / 'data' / 'nltk_data'
    if local_nltk.is_dir():
        import nltk
        if str(local_nltk) not in nltk.data.path:
            nltk.data.path.insert(0, str(local_nltk))

    if args.eval_checkpoint:
        checkpoint = torch.load(args.eval_checkpoint, map_location='cpu', weights_only=True)
        ckpt_class = checkpoint.get('model_class') or args.model_class
        ckpt_uses_edges = ckpt_class in EDGE_MODEL_CLASSES
        f_meta = checkpoint.get('feature_metadata') or {}
        f_opts = f_meta.get('options') or {}
        ckpt_emb_name = (
            checkpoint.get('embedding_model_name')
            or args.embedding_model
            or ('Qwen/Qwen3-Embedding-4B' if ckpt_class == 'QuotientGridCandidateGINE' else config['embedding_model_name'])
        )
        ckpt_emb_rev = (
            f_opts.get('revision')
            or args.embedding_revision
            or ('5cf2132abc99cad020ac570b19d031efec650f2b' if ckpt_class == 'QuotientGridCandidateGINE' else config['feature_options']['revision'])
        )
        if args.cache_only:
            ckpt_emb_dim = (
                f_meta.get('nodes', {}).get('embedding', {}).get('dim')
                or infer_cache_embed_dim(ckpt_emb_name, config, args.cache_embed_dim)
            )
            encoder = CacheOnlyEncoder(ckpt_emb_dim)
        else:
            encoder = load_sentence_encoder(
                ckpt_emb_name,
                ckpt_emb_rev,
                device,
                gpu_embed_layers=args.gpu_embed_layers,
            )
        if ckpt_class == 'QuotientGridCandidateGINE':
            if args.visual_centering_path is not None:
                centering = torch.load(args.visual_centering_path, map_location='cpu', weights_only=True)
            elif checkpoint.get('visual_centering') is not None:
                centering = checkpoint['visual_centering']
            elif (args.eval_checkpoint.parent / 'visual_centering_vtrain.pt').is_file():
                centering = torch.load(args.eval_checkpoint.parent / 'visual_centering_vtrain.pt', map_location='cpu', weights_only=True)
            else:
                raise ValueError('QuotientGridCandidateGINE checkpoint requires --visual-centering-path, embedded visual_centering, or sibling visual_centering_vtrain.pt')
            extra_discrete = tuple(f_meta.get('extra_discrete_names', args.pruned_extra_discrete))
            clip_model = f_meta.get('clip_model_id', args.clip_model)
            nodes, edges, _ = build_pruned_quotient_features(
                encoder,
                ckpt_emb_name,
                centering,
                extra_discrete_names=extra_discrete,
                clip_model_id=clip_model,
                device=device,
                cache_dir=args.cache_dir,
                revision=ckpt_emb_rev,
                char_dim=f_opts.get('char_dim', config['feature_options']['char_dim']),
                min_fragment_length=f_opts.get('min_fragment_length', config['feature_options'].get('min_fragment_length', 3)),
            )
        else:
            nodes, edges, _ = build_graph_features(
                encoder,
                ckpt_emb_name,
                cache_dir=args.cache_dir,
                **f_opts,
            )
        if f_meta.get('nodes', {}).get('type') == 'multimodal_nodes':
            nodes = MultiModalNodeFeatures(
                nodes.embeddings,
                phon_dim=f_meta['nodes']['phon_dim'],
                max_chars=f_meta['nodes']['max_chars'],
            )
        active_edges = edges if ckpt_uses_edges else None
        eval_val_puzzles = None
        if args.eval_val_games and args.val_json:
            val_frame = load_synthetic_connections(args.val_json, prefix=f'val_{args.val_json.stem}')
            eval_val_puzzles = frame_to_puzzles(val_frame)
        if not args.cache_only:
            eval_words = {w for puzzles in eval_nyt_sets.values() for p in puzzles for w in p.words}
            if eval_val_puzzles is not None:
                eval_words.update(w for p in eval_val_puzzles for w in p.words)
            prewarm_embeddings(
                nodes.embeddings, eval_words, active_edges,
                uses_edges=ckpt_uses_edges,
                min_fragment_length=f_opts.get('min_fragment_length', 3),
            )
        seen_eval = set()
        eval_lists = list(eval_nyt_sets.values())
        if eval_val_puzzles is not None:
            eval_lists.append(eval_val_puzzles)
        for puzzles in eval_lists:
            for puzzle in puzzles:
                if puzzle.date not in seen_eval:
                    seen_eval.add(puzzle.date)
                    nodes.encode(puzzle.words, convert_to_tensor=True)
                    if active_edges is not None:
                        active_edges.encode(puzzle.words)
                        if active_edges.candidate_feature_channels:
                            active_edges.encode_candidates(puzzle.words)
        if ckpt_class == 'QuotientGridCandidateGINE' and active_edges is not None:
            active_edges._clip_model = None
            active_edges._clip_processor = None
        encoder.to('cpu')
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        artifacts = candidate_artifacts()
        ckpt_model_cfg = checkpoint.get('model_config') or {
            **config['model_config'],
            'in_dim': nodes.dim,
            **(active_edges.model_options if active_edges is not None else {}),
        }
        model = build_experiment_model(ckpt_class, ckpt_model_cfg, artifacts[4]['idx'], 0)
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        model.eval()
        if eval_val_puzzles is not None:
            print(
                f'Evaluating {args.eval_checkpoint} on synthetic val ({len(eval_val_puzzles)} puzzles, score_mode={args.score_mode})...',
                flush=True,
            )
            val_eval = evaluate_puzzles(
                model, nodes, active_edges, eval_val_puzzles, device,
                beam_width=args.beam_width, max_mistakes=args.max_mistakes, seed=0, score_mode=args.score_mode,
            )
            write_json(args.output_dir / 'eval-synthetic-val.json', val_eval)
            print('Synthetic val summary:', json.dumps(val_eval['summary'], indent=2), flush=True)
        for split_name, puzzles in eval_nyt_sets.items():
            print(
                f'Evaluating {args.eval_checkpoint} on NYT ({split_name}: {len(puzzles)} puzzles, score_mode={args.score_mode})...',
                flush=True,
            )
            nyt_eval = evaluate_puzzles(
                model, nodes, active_edges, puzzles, device,
                beam_width=args.beam_width, max_mistakes=args.max_mistakes, seed=0, score_mode=args.score_mode,
            )
            write_json(args.output_dir / f'eval-nyt-{split_name}.json', nyt_eval)
            print(f'NYT ({split_name}) summary:', json.dumps(nyt_eval['summary'], indent=2), flush=True)
        return

    uses_edges = args.model_class in EDGE_MODEL_CLASSES
    train_frames = []
    if args.include_nyt_train:
        nyt_train = nyt_frame[nyt_frame['date'].isin(splits['train'])].copy()
        if set(nyt_train['date']) != set(splits['train']):
            raise ValueError('NYT CSV is missing configured training dates')
        train_frames.append(nyt_train)
    for idx, path in enumerate(args.train_json):
        train_frames.append(load_synthetic_connections(
            path,
            prefix=f'syn{idx}_{path.stem}',
            max_puzzles=args.max_train_puzzles,
            subsample_seed=args.subsample_seed,
        ))
    train_frame = pd.concat(train_frames, ignore_index=True)

    val_frame = load_synthetic_connections(args.val_json, prefix=f'val_{args.val_json.stem}') if args.val_json else None

    if args.model_class == 'StandaloneCandidateGINE':
        model_config = dict(config['model_config'])
    elif args.model_class == 'QuotientGridCandidateGINE':
        extra_discrete = tuple(args.pruned_extra_discrete)
        model_config = {
            **config['model_config'],
            'prefix_edge_dim': 8 + len(extra_discrete),
            'out_quotient_dim': 8,
            'candidate_edge_channels': [5],
        }
    elif args.model_class == 'DisjointComplementGINE':
        model_config = {
            **config['model_config'],
            'comp_hidden': args.comp_hidden,
            'edge_cut_width': 0 if args.no_complement_edge_cut else args.edge_cut_width,
            'use_edge_cut': not args.no_complement_edge_cut and args.edge_cut_width > 0,
            'comp_dropout': args.dropout,
        }
    elif args.model_class == 'BoardGINE':
        model_config = {
            'in_dim': config['model_config']['in_dim'],
            'edge_dim': config['model_config']['edge_dim'],
            'projection_width': config['model_config']['projection_width'],
            'edge_hidden': config['model_config']['edge_hidden'],
            'board_layers': args.attn_layers,
            'gine_layers': config['model_config']['gine_layers'],
            'edge_summary_width': 64,
            'readout_width': config['model_config']['readout_width'],
            'dropout': args.dropout,
        }
    elif args.model_class == 'RelationalGraphTransformer':
        model_config = {
            'in_dim': config['model_config']['in_dim'],
            'edge_dim': config['model_config']['edge_dim'],
            'attn_width': args.attn_width,
            'attn_layers': args.attn_layers,
            'subset_layers': args.subset_layers,
            'attn_heads': args.attn_heads,
            'lin_width': args.lin_width,
            'dropout': args.dropout,
            'input_dropout': args.input_dropout,
            'use_external_edges': not args.no_external_edges,
        }
    elif args.model_class == 'SetTransformer':
        model_config = {
            'in_dim': config['model_config']['in_dim'],
            'lin_layers': args.lin_layers,
            'lin_width': args.lin_width,
            'attn_layers': args.attn_layers,
            'attn_width': args.attn_width,
            'attn_heads': args.attn_heads,
            'dropout': args.dropout,
        }
    else:
        model_config = {
            'in_dim': config['model_config']['in_dim'],
            'attn_width': args.attn_width,
            'attn_layers': args.attn_layers,
            'subset_layers': args.subset_layers,
            'attn_heads': args.attn_heads,
            'lin_width': args.lin_width,
            'dropout': args.dropout,
            'input_dropout': args.input_dropout,
            'pair_heads': args.pair_heads,
            'fusion_mode': args.fusion_mode,
            'gate_init_bias': args.gate_init_bias,
        }

    emb_name = args.embedding_model or config['embedding_model_name']
    if args.embedding_model:
        emb_rev = args.embedding_revision
        if emb_rev is None:
            ref_path = Path.home() / '.cache/huggingface/hub' / f'models--{emb_name.replace("/", "--")}' / 'refs/main'
            if ref_path.is_file():
                emb_rev = ref_path.read_text(encoding='utf-8').strip() or None
    else:
        emb_rev = args.embedding_revision or config['feature_options']['revision']
    feature_options = {
        **config['feature_options'],
        'revision': emb_rev,
        'include_phonetics': args.include_phonetics,
        'include_letter_edits': args.include_letter_edits,
        'include_concept_witnesses': args.include_concept_witnesses,
        'include_edit_targets': args.include_edit_targets,
    }

    print(
        f"Preparing features ({args.model_class}, uses_edges={uses_edges}, emb={emb_name}): "
        f"train={train_frame['date'].nunique()} puzzles, "
        f"val={val_frame['date'].nunique() if val_frame is not None else 0}, "
        f"eval_nyt={ {k: len(v) for k, v in eval_nyt_sets.items()} } | device={device}",
        flush=True,
    )
    t0 = perf_counter()
    if args.cache_only:
        encoder = CacheOnlyEncoder(infer_cache_embed_dim(emb_name, config, args.cache_embed_dim))
        print(f'Cache-only mode enabled ({emb_name}, dim={encoder.dimension})', flush=True)
    else:
        encoder = load_sentence_encoder(
            emb_name,
            emb_rev,
            device,
            gpu_embed_layers=args.gpu_embed_layers,
        )
    visual_centering = None
    if args.model_class == 'QuotientGridCandidateGINE':
        train_words = sorted({w for group in train_frame['connections'] for w in group})
        visual_centering, t_map, f_map, c_map = _prepare_visual_centering_and_maps(
            train_words,
            centering_path=args.visual_centering_path,
            clip_model_id=args.clip_model,
            device=device,
        )
        nodes, edges, metadata = build_pruned_quotient_features(
            encoder,
            emb_name,
            visual_centering,
            extra_discrete_names=tuple(args.pruned_extra_discrete),
            tight_cls_map=t_map,
            fixed_cls_map=f_map,
            cols7_map=c_map,
            clip_model_id=args.clip_model,
            device=device,
            cache_dir=args.cache_dir,
            revision=emb_rev,
            char_dim=feature_options['char_dim'],
            min_fragment_length=feature_options.get('min_fragment_length', 3),
        )
    else:
        nodes, edges, metadata = build_graph_features(
            encoder,
            emb_name,
            cache_dir=args.cache_dir,
            **feature_options,
        )
    if args.model_class == 'ModernSetTransformer' and args.fusion_mode != 'none':
        nodes = MultiModalNodeFeatures(nodes.embeddings)
        model_config['in_dim'] = nodes.dim
        model_config['sem_dim'] = nodes.sem_dim
        model_config['phon_dim'] = nodes.phon_dim
        model_config['max_chars'] = nodes.max_chars
        metadata = {**metadata, 'nodes': nodes.cache_identity}
    else:
        model_config['in_dim'] = nodes.dim
    extra_edges_enabled = any((
        args.include_phonetics,
        args.include_letter_edits,
        args.include_concept_witnesses,
        args.include_edit_targets,
    ))
    if uses_edges:
        if args.model_class == 'QuotientGridCandidateGINE':
            model_config.update(edges.model_options)
        else:
            model_config['edge_dim'] = edges.dim
            if edges.candidate_feature_channels:
                if args.model_class not in ('StandaloneCandidateGINE', 'DisjointComplementGINE'):
                    raise ValueError('Candidate witness channels currently require StandaloneCandidateGINE or DisjointComplementGINE')
                model_config.update(edges.model_options)
            if args.edge_summary_width > 0:
                if args.model_class not in ('StandaloneCandidateGINE', 'DisjointComplementGINE'):
                    raise ValueError('--edge-summary-width currently requires StandaloneCandidateGINE or DisjointComplementGINE')
                model_config['edge_summary_width'] = args.edge_summary_width
            base_names = config['edge_feature_names']
            actual_names = list(edges.feature_names)
            if not extra_edges_enabled and actual_names != base_names:
                raise ValueError('Edge feature definitions differ from config/gine-baseline.json')
            if extra_edges_enabled and actual_names[:len(base_names)] != base_names:
                raise ValueError('Leading core edge channels must match config/gine-baseline.json')
    if (
        uses_edges
        and args.model_class != 'QuotientGridCandidateGINE'
        and not extra_edges_enabled
        and emb_name == config['embedding_model_name']
        and metadata != config['feature_metadata']
    ):
        raise ValueError('Feature definitions/resources differ from config/gine-baseline.json')
    active_edges = edges if uses_edges else None

    run_meta = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'config': str(args.config),
        'embedding_model_name': emb_name,
        'embedding_revision': metadata['nodes'].get('embedding', {}).get('revision') if isinstance(metadata.get('nodes'), dict) else emb_rev,
        'gpu_embed_layers': args.gpu_embed_layers,
        'model_class': args.model_class,
        'model_config': model_config,
        'uses_edges': uses_edges,
        'include_phonetics': args.include_phonetics,
        'include_letter_edits': args.include_letter_edits,
        'include_concept_witnesses': args.include_concept_witnesses,
        'include_edit_targets': args.include_edit_targets,
        'edge_dim': model_config.get('edge_dim'),
        'candidate_edge_channels': model_config.get('candidate_edge_channels', []),
        'edge_summary_width': args.edge_summary_width,
        'train_json': [str(p) for p in args.train_json],
        'max_train_puzzles': args.max_train_puzzles,
        'subsample_seed': args.subsample_seed if args.max_train_puzzles is not None else None,
        'cache_only': args.cache_only,
        'val_json': str(args.val_json) if args.val_json else None,
        'include_nyt_train': args.include_nyt_train,
        'train_puzzles': int(train_frame['date'].nunique()),
        'val_puzzles': int(val_frame['date'].nunique()) if val_frame is not None else 0,
        'eval_nyt_split': args.eval_nyt_split,
        'eval_nyt_puzzles': {k: len(v) for k, v in eval_nyt_sets.items()},
        'training': training,
        'loss': args.loss,
        'full_board_only': args.full_board_only,
        'state_sizes': [4] if args.full_board_only else [2, 3, 4],
        'bipart_weight': args.bipart_weight if args.loss == 'peel_off_plackett_luce' else 0.0,
        'grad_accum': args.grad_accum,
        'amp': args.amp,
        'eval_every': args.eval_every,
        'beam_width': args.beam_width,
        'score_mode': args.score_mode,
        'max_mistakes': args.max_mistakes,
        'device': str(device),
    }
    write_json(args.output_dir / 'run-config.json', run_meta)

    if not args.cache_only:
        all_words = {w for group in train_frame['connections'] for w in group}
        if val_frame is not None:
            all_words.update(w for group in val_frame['connections'] for w in group)
        for puzzles in eval_nyt_sets.values():
            for puzzle in puzzles:
                all_words.update(puzzle.words)
        prewarm_embeddings(
            nodes.embeddings,
            all_words,
            active_edges,
            uses_edges=uses_edges,
            min_fragment_length=feature_options.get('min_fragment_length', 3),
        )

    state_sizes = (4,) if args.full_board_only else (2, 3, 4)
    train_datasets, _ = make_state_loaders(
        train_frame, encoder, None, training['batch_size'],
        shuffle=False, feature_builder=nodes, edge_providers=active_edges, sizes=state_sizes,
    )
    val_loaders = None
    if val_frame is not None:
        _, val_loaders = make_state_loaders(
            val_frame, encoder, None, training['batch_size'],
            shuffle=False, feature_builder=nodes, edge_providers=active_edges, sizes=state_sizes,
        )
    # Pre-warm cache for any NYT eval puzzles so encoder can stay off GPU during training & eval.
    seen_eval = set()
    for puzzles in eval_nyt_sets.values():
        for puzzle in puzzles:
            if puzzle.date not in seen_eval:
                seen_eval.add(puzzle.date)
                nodes.encode(puzzle.words, convert_to_tensor=True)
                if active_edges is not None:
                    active_edges.encode(puzzle.words)
                    if active_edges.candidate_feature_channels:
                        active_edges.encode_candidates(puzzle.words)
    print(f'Features prepared/cached in {perf_counter() - t0:.1f}s', flush=True)

    if args.model_class == 'QuotientGridCandidateGINE' and active_edges is not None:
        active_edges._clip_model = None
        active_edges._clip_processor = None
    encoder.to('cpu')
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    artifacts = peel_off_artifacts()
    model = build_experiment_model(args.model_class, model_config, artifacts[4]['idx'], training['seed'])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Model {args.model_class}: {n_params:,} trainable params | '
          f'micro_batch={training["batch_size"]} x grad_accum={args.grad_accum} '
          f'(effective={training["batch_size"] * args.grad_accum}) | amp={args.amp}', flush=True)
    train_loaders = {
        size: DataLoader(
            data,
            batch_size=training['batch_size'],
            shuffle=True,
            collate_fn=collate_keep_wordlists,
            generator=torch.Generator().manual_seed(training['seed'] + size),
        )
        for size, data in train_datasets.items()
    }

    if val_loaders is not None:
        model, train_summary = train_with_val_selection(
            model,
            train_loaders,
            val_loaders,
            artifacts,
            device,
            seed=training['seed'],
            updates=training['updates'],
            eval_every=args.eval_every,
            lr=training['lr'],
            weight_decay=training['weight_decay'],
            state_sizes=state_sizes,
            loss_name=args.loss,
            floor_weight=training['floor_weight'],
            floor_beta=training['floor_beta'],
            bipart_weight=args.bipart_weight,
            uses_edges=uses_edges,
            grad_accum=args.grad_accum,
            use_amp=args.amp,
            warmup_steps=args.warmup_steps,
            cosine_lr=args.cosine_lr,
        )
    else:
        if (
            not uses_edges
            or args.grad_accum != 1
            or args.amp
            or args.full_board_only
            or args.loss != 'probability_mass_with_floor'
            or (active_edges is not None and active_edges.candidate_feature_channels)
        ):
            raise ValueError('Fixed training without --val-json currently requires StandaloneCandidateGINE with grad_accum=1, mixed states, probability_mass_with_floor, and no candidate witness channels')
        model, train_summary = train_fixed(
            model,
            train_loaders,
            artifacts,
            device,
            seed=training['seed'],
            updates=training['updates'],
            lr=training['lr'],
            weight_decay=training['weight_decay'],
            floor_weight=training['floor_weight'],
            floor_beta=training['floor_beta'],
            log_every=args.eval_every,
        )

    if visual_centering is not None:
        torch.save(visual_centering, args.output_dir / 'visual_centering.pt')
    checkpoint_path = args.output_dir / 'model.pt'
    checkpoint_payload = {
        'model_class': args.model_class,
        'model_config': model_config,
        'model_state_dict': model.state_dict(),
        'embedding_model_name': emb_name,
        'feature_metadata': metadata,
        'edge_feature_names': list(edges.feature_names) if uses_edges else [],
        'dataset_path': str((ROOT / config['dataset_path']).resolve()),
        'split_dates': splits,
        'training_config': {**training, 'run_meta': run_meta},
        'training_summary': train_summary,
    }
    if visual_centering is not None:
        checkpoint_payload['visual_centering'] = visual_centering
    torch.save(checkpoint_payload, checkpoint_path)
    with checkpoint_path.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    write_json(args.output_dir / 'training-summary.json', train_summary)
    print(f'Saved checkpoint {checkpoint_path} (sha256={checksum[:12]}...)', flush=True)

    if args.eval_val_games and val_frame is not None:
        val_puzzles = frame_to_puzzles(val_frame)
        print(f'Evaluating on synthetic val ({len(val_puzzles)} puzzles, score_mode={args.score_mode})...', flush=True)
        val_eval = evaluate_puzzles(
            model, nodes, active_edges, val_puzzles, device,
            beam_width=args.beam_width, max_mistakes=args.max_mistakes, seed=0, score_mode=args.score_mode,
        )
        write_json(args.output_dir / 'eval-synthetic-val.json', val_eval)
        print('Synthetic val summary:', json.dumps(val_eval['summary'], indent=2), flush=True)

    for split_name, puzzles in eval_nyt_sets.items():
        print(f'Evaluating on NYT ({split_name}: {len(puzzles)} puzzles, score_mode={args.score_mode})...', flush=True)
        nyt_eval = evaluate_puzzles(
            model, nodes, active_edges, puzzles, device,
            beam_width=args.beam_width, max_mistakes=args.max_mistakes, seed=0, score_mode=args.score_mode,
        )
        write_json(args.output_dir / f'eval-nyt-{split_name}.json', nyt_eval)
        print(f'NYT ({split_name}) summary:', json.dumps(nyt_eval['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
