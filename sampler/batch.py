#!/usr/bin/env python3
"""Multi-threaded stratified batch Connections puzzle generator with zero-leakage split lockout."""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'graph'))
sys.path.insert(0, str(ROOT / 'sampler'))

from generate import CypherStore, canonical_base_key, sample_puzzle  # noqa: E402
from tiers import DEFAULT_VOCAB_PATH, TIERS, FamiliarityIndex  # noqa: E402

# (name, min_diff, max_diff, min_bridges, target_bridges, share)
DIFFICULTY_BANDS = (
    ('low', 0.0, 5.0, 0, 1, 0.25),
    ('medium', 5.0, 8.0, 1, 2, 0.35),
    ('hard', 8.0, 12.0, 2, 2, 0.30),
    ('very_hard', 12.0, 999.0, 2, 3, 0.10),
)


def extract_lockout_keys(puzzles: list[dict]) -> tuple[set[str], set[str]]:
    """Collect all relation_ids and canonical base keys from an existing puzzle list."""
    rel_ids: set[str] = set()
    base_keys: set[str] = set()
    for puzzle in puzzles:
        for group in puzzle['groups']:
            rel_ids.add(group['relation_id'])
            base_keys.add(canonical_base_key(group['relation_type'], group['relation_key']))
    return rel_ids, base_keys


def verify_split_disjointness(split_a: list[dict], split_b: list[dict]) -> dict:
    """Assert zero relation_id and zero canonical base_pool_key overlap between two splits."""
    ids_a, bases_a = extract_lockout_keys(split_a)
    ids_b, bases_b = extract_lockout_keys(split_b)
    shared_ids = ids_a & ids_b
    shared_bases = bases_a & bases_b
    return {
        'disjoint': len(shared_ids) == 0 and len(shared_bases) == 0,
        'shared_relation_ids': len(shared_ids),
        'shared_base_keys': len(shared_bases),
        'split_a_relations': len(ids_a),
        'split_b_relations': len(ids_b),
    }


def write_audit_shards(puzzles: list[dict], out_dir: Path, n_shards: int) -> list[Path]:
    """Write compact JSON shards for parallel LLM auditing/curation."""
    paths = []
    if n_shards <= 0 or not puzzles:
        return paths
    shard_size = (len(puzzles) + n_shards - 1) // n_shards
    for s in range(n_shards):
        chunk = puzzles[s * shard_size:(s + 1) * shard_size]
        if not chunk:
            continue
        compact = [
            {
                'puzzle_id': p['puzzle_id'],
                'difficulty_band': p['difficulty_band'],
                'difficulty_score': p['metrics']['difficulty_score'],
                'bridges_5_for_4': p['metrics']['bridges_5_for_4'],
                'bridges_detail': p['metrics']['bridges_detail'],
                'traps_3_of_4': p['metrics']['traps_3_of_4'],
                'traps_3_examples': p['metrics']['traps_3_examples'],
                'groups': [
                    {
                        'tier': g['tier'],
                        'relation_type': g['relation_type'],
                        'label': g['label'],
                        'tiles': g['tiles'],
                        'witnesses': g['witnesses'],
                        'mean_core_rank': g['mean_core_rank'],
                    }
                    for g in p['groups']
                ],
            }
            for p in chunk
        ]
        path = out_dir / f'shard_{s}.json'
        path.write_text(json.dumps(compact, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        paths.append(path)
    return paths


def generate_batch(
    *,
    count: int,
    out_dir: Path,
    seed: int,
    workers: int,
    max_relation_reuse: int,
    seed_max_rank: int,
    database: str,
    url: str,
    password_file: Path,
    vocab_path: Path,
    lockout_paths: list[Path],
    n_shards: int,
) -> list[dict]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    familiarity = FamiliarityIndex.load(vocab_path)
    seed_pool = familiarity.top_seeds(seed_max_rank)

    locked_ids: set[str] = set()
    locked_bases: set[str] = set()
    for lp in lockout_paths:
        prior = json.loads(lp.read_text(encoding='utf-8'))
        rids, bkeys = extract_lockout_keys(prior)
        locked_ids.update(rids)
        locked_bases.update(bkeys)
    if locked_ids:
        print(f'Locked out {len(locked_ids)} relation_ids and {len(locked_bases)} base keys from {len(lockout_paths)} prior split(s)', flush=True)

    # Pre-fetch all Blue Relation vertices once so workers sample Blue pools directly
    # without wasting seed queries on words with no Blue memberships.
    bootstrap_store = CypherStore(url, password_file, database)
    blue_pool_cache = bootstrap_store.run(
        'relations_by_types', {'relation_types': list(TIERS['blue'])}, limit=20_000
    )
    print(f'Pre-fetched {len(blue_pool_cache)} Blue candidate relations', flush=True)

    band_targets = {name: int(round(count * share)) for name, *_, share in DIFFICULTY_BANDS}
    # Adjust rounding residual on 'medium' so targets sum to exact count
    band_targets['medium'] += count - sum(band_targets.values())

    lock = threading.Lock()
    buckets: dict[str, list[dict]] = {name: [] for name, *_ in DIFFICULTY_BANDS}
    rel_uses: Counter[str] = Counter()
    blocked_ids: set[str] = set(locked_ids)
    dead_blue_ids: set[str] = set()
    attempts = 0
    max_total_attempts = max(count * 8, 500)

    def _band_for(d: float) -> str | None:
        for name, lo, hi, *_ in DIFFICULTY_BANDS:
            if lo <= d < hi and len(buckets[name]) < band_targets[name]:
                return name
        return None

    def _worker(worker_idx: int):
        nonlocal attempts
        rng = random.Random(seed + worker_idx * 10_007)
        store = CypherStore(url, password_file, database)
        while True:
            with lock:
                total = sum(len(v) for v in buckets.values())
                if total >= count or attempts >= max_total_attempts:
                    return
                attempts += 1
                remaining = [b for b in DIFFICULTY_BANDS if len(buckets[b[0]]) < band_targets[b[0]]]
                chosen = rng.choice(remaining)
                _, lo, hi, min_b, tgt_b, _ = chosen
                min_diff = lo if len(remaining) == 1 else 0.0
                snapshot_blocked_ids = set(blocked_ids)

            puzzle = sample_puzzle(
                store,
                familiarity,
                seed_pool,
                rng,
                target_bridges=tgt_b,
                min_bridges=min_b,
                min_difficulty=min_diff,
                max_attempts=40,
                exclude_relation_ids=snapshot_blocked_ids,
                exclude_base_keys=locked_bases,
                blue_pool_cache=blue_pool_cache,
                dead_blue_ids=dead_blue_ids,
            )
            if puzzle is None:
                continue

            with lock:
                d = puzzle['metrics']['difficulty_score']
                band = _band_for(d)
                if band is None:
                    continue
                if any(rel_uses[g['relation_id']] >= max_relation_reuse for g in puzzle['groups']):
                    continue
                puzzle['difficulty_band'] = band
                buckets[band].append(puzzle)
                for g in puzzle['groups']:
                    rid = g['relation_id']
                    rel_uses[rid] += 1
                    if rel_uses[rid] >= max_relation_reuse:
                        blocked_ids.add(rid)
                total = sum(len(v) for v in buckets.values())
                if total % 50 == 0 or total == count:
                    counts = {k: len(v) for k, v in buckets.items()}
                    print(
                        f'Progress: {total}/{count} ({time.perf_counter() - t0:.1f}s) | '
                        f'{counts} | blocked_rels={len(blocked_ids)}',
                        flush=True,
                    )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker, i) for i in range(workers)]
        for fut in futures:
            fut.result()

    # Interleave bands evenly and assign deterministic puzzle_ids
    all_puzzles = []
    max_len = max((len(v) for v in buckets.values()), default=0)
    for i in range(max_len):
        for name, *_ in DIFFICULTY_BANDS:
            if i < len(buckets[name]):
                all_puzzles.append(buckets[name][i])

    for idx, p in enumerate(all_puzzles, 1):
        p['puzzle_id'] = idx

    (out_dir / 'puzzles.json').write_text(
        json.dumps(all_puzzles, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    if n_shards > 0:
        write_audit_shards(all_puzzles, out_dir, n_shards)

    band_counts = Counter(p['difficulty_band'] for p in all_puzzles)
    print(
        f'\nGenerated {len(all_puzzles)} puzzles in {time.perf_counter() - t0:.1f}s '
        f'(workers={workers}, attempts={attempts}, unique_relations={len(rel_uses)}/{len(all_puzzles) * 4})',
        flush=True,
    )
    print('Difficulty bands:', dict(band_counts), flush=True)
    return all_puzzles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, required=True, help='Number of puzzles to generate')
    parser.add_argument('--out-dir', type=Path, required=True, help='Output directory for puzzles.json and shards')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=4, help='Concurrent OpenCypher worker threads')
    parser.add_argument('--max-relation-reuse', type=int, default=3)
    parser.add_argument('--seed-max-rank', type=int, default=18_000)
    parser.add_argument('--shards', type=int, default=0, help='Number of compact audit shard files to write')
    parser.add_argument('--lockout-from', type=Path, action='append', default=[],
                        help='Prior split puzzles.json whose relation_ids and base keys must be excluded')
    parser.add_argument('--database', default='connections')
    parser.add_argument('--url', default='http://127.0.0.1:2480')
    parser.add_argument('--password-file', type=Path, default=ROOT / '.local/arcadedb/root-password')
    parser.add_argument('--vocab', type=Path, default=DEFAULT_VOCAB_PATH)
    args = parser.parse_args()

    generate_batch(
        count=args.count,
        out_dir=args.out_dir,
        seed=args.seed,
        workers=args.workers,
        max_relation_reuse=args.max_relation_reuse,
        seed_max_rank=args.seed_max_rank,
        database=args.database,
        url=args.url,
        password_file=args.password_file,
        vocab_path=args.vocab,
        lockout_paths=args.lockout_from,
        n_shards=args.shards,
    )


if __name__ == '__main__':
    main()
