#!/usr/bin/env python3
"""Constructive 4-tier chain-walk Connections puzzle sampler over ArcadeDB (OpenCypher)."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'graph'))
sys.path.insert(0, str(ROOT / 'sampler'))

from arcade import Arcade, database_name  # noqa: E402
from tiers import (  # noqa: E402
    DEFAULT_MAX_POOL_DEGREE,
    DEFAULT_VOCAB_PATH,
    MAX_COMPOSITIONAL_TARGET_RANK,
    MIN_BLUE_MEMBER_SITELINKS,
    TIER_MAX_CORE_RANK,
    TIER_ORDER,
    TIERS,
    UNBOUNDED_POOL_FAMILIES,
    FamiliarityIndex,
    base_pool_key,
    extract_max_sitelinks,
    extract_target_witnesses,
    is_compositional,
    is_function_word,
    is_pronoun_clause,
    is_self_referential,
    stem_or_token_collision,
)

QUERIES_DIR = Path(__file__).resolve().parent / 'queries'


class CypherStore:
    """Thin ArcadeDB OpenCypher query runner loading standalone .cypher files."""

    def __init__(self, url: str, password_file: Path, database: str):
        database_name(database)
        self.client = Arcade(url, password_file)
        self.database = database
        self._queries = {
            p.stem: p.read_text(encoding='utf-8')
            for p in sorted(QUERIES_DIR.glob('*.cypher'))
        }
        self._members_cache: dict[str, list[dict]] = {}

    def run(self, query_name: str, params: dict, *, limit: int = 5000) -> list[dict]:
        if query_name == 'members_of_relation':
            rid = params['relation_id']
            cached = self._members_cache.get(rid)
            if cached is not None:
                return cached
        resp = self.client.request(
            'query/' + self.database,
            {
                'language': 'opencypher',
                'command': self._queries[query_name],
                'params': params,
                'limit': limit,
            },
        )
        rows = resp.get('result', [])
        if query_name == 'members_of_relation' and len(self._members_cache) < 50_000:
            self._members_cache[params['relation_id']] = rows
        return rows


def _pick_group_tiles(
    members: list[dict],
    *,
    relation_type: str,
    label: str,
    tier: str,
    used_folded: set[str],
    placed_words: list[str],
    familiarity: FamiliarityIndex,
    rng: random.Random,
    max_pool_degree: int = DEFAULT_MAX_POOL_DEGREE,
    max_target_rank: int = MAX_COMPOSITIONAL_TARGET_RANK,
    min_blue_sitelinks: int = MIN_BLUE_MEMBER_SITELINKS,
    exclude_words: set[str] | None = None,
) -> tuple[list[str], dict[str, str], list[dict]] | None:
    """Pick 4 familiar, distinct, non-colliding tiles from a relation's member list."""
    if len(members) < 4:
        return None
    if relation_type not in UNBOUNDED_POOL_FAMILIES and len(members) > max_pool_degree:
        return None

    max_rank = TIER_MAX_CORE_RANK[tier]
    comp = is_compositional(relation_type)
    exclude_folded = {w.casefold() for w in (exclude_words or ())}

    # In Blue proper-noun pools (e.g. Human Biblical Figure), prefer capitalized
    # TextualForms when >=4 exist so lowercase common-word homographs ('put', 'salmon')
    # do not win on English word frequency.
    require_capitalized = (
        tier == 'blue'
        and sum(1 for row in members if row['text'] and row['text'][0].isupper()) >= 4
    )

    candidates = []
    seen_folded = set()
    for row in members:
        text = row['text']
        folded = text.casefold()
        if folded in used_folded or folded in exclude_folded or folded in seen_folded:
            continue
        if is_function_word(text) or is_pronoun_clause(text):
            continue
        if require_capitalized and not text[0].isupper():
            continue
        if is_self_referential(text, label):
            continue
        if tier == 'blue' and min_blue_sitelinks > 0:
            sl = extract_max_sitelinks(row.get('tags'))
            if sl is not None and sl < min_blue_sitelinks:
                continue
        if any(stem_or_token_collision(text, prev) for prev in placed_words):
            continue
        score, rank = familiarity.get(text)
        if rank > max_rank:
            continue
        witnesses = ()
        if comp:
            raw_witnesses = extract_target_witnesses(row.get('tags'))
            witnesses = tuple(
                w for w in raw_witnesses
                if not is_function_word(w) and familiarity.core_rank(w) <= max_target_rank
            )
            if not witnesses:
                continue
        seen_folded.add(folded)
        candidates.append({
            'text': text,
            'folded': folded,
            'score': score,
            'rank': rank,
            'witnesses': witnesses,
        })

    if len(candidates) < 4:
        return None

    # Soft-weight toward higher familiarity (and gently prefer 1-word tiles in Blue
    # so 2-word proper names don't visually dominate the board).
    def _sort_key(c: dict) -> float:
        bonus = 0.03 if (tier == 'blue' and ' ' not in c['text']) else 0.0
        return c['score'] + bonus + rng.uniform(-0.04, 0.04)

    candidates.sort(key=_sort_key, reverse=True)

    selected: list[dict] = []
    used_witnesses: set[str] = set()
    assigned_witness: dict[str, str] = {}
    rhyme_suffix_counts: dict[str, int] = defaultdict(int)
    rhyme_has_pair = False

    for cand in candidates:
        if any(stem_or_token_collision(cand['text'], prev['text']) for prev in selected):
            continue
        if relation_type == 'rhyme':
            suf = cand['folded'][-3:]
            # Guarantee >=3 distinct 3-letter spelling endings across the 4 rhyming tiles.
            if rhyme_suffix_counts[suf] >= 2 or (rhyme_suffix_counts[suf] == 1 and rhyme_has_pair):
                continue
        if comp:
            avail = [w for w in cand['witnesses'] if w not in used_witnesses]
            if not avail:
                continue
            chosen_w = rng.choice(avail)
            used_witnesses.add(chosen_w)
            assigned_witness[cand['text']] = chosen_w
        if relation_type == 'rhyme':
            suf = cand['folded'][-3:]
            rhyme_suffix_counts[suf] += 1
            if rhyme_suffix_counts[suf] == 2:
                rhyme_has_pair = True
        selected.append(cand)
        if len(selected) == 4:
            break

    if len(selected) < 4:
        return None

    selected_texts = [c['text'] for c in selected]
    selected_set = set(selected_texts)
    remaining = [c for c in candidates if c['text'] not in selected_set]
    return selected_texts, assigned_witness, remaining


def _stratified_candidates(rows: list[dict], rng: random.Random, *, max_types: int = 8, per_type: int = 4) -> list[dict]:
    """Stratify candidate relations by relation_type so large families don't drown out rare ones."""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_type[row['relation_type']].append(row)
    types = list(by_type.keys())
    rng.shuffle(types)
    ordered = []
    for rtype in types[:max_types]:
        bucket = by_type[rtype]
        rng.shuffle(bucket)
        ordered.extend(bucket[:per_type])
    return ordered


def score_board_incidence(
    groups: list[dict],
    incidence_rows: list[dict],
    *,
    tightness_cap: int = DEFAULT_MAX_POOL_DEGREE,
) -> dict:
    """Compute validity and incidence-based structural difficulty metrics over the 16 board tiles."""
    chosen_ids = {g['relation_id'] for g in groups}
    word_to_tier = {w: g['tier'] for g in groups for w in g['tiles']}

    collisions_ge4 = []
    bridges_detail = []
    traps_3 = []
    cross_links_2_count = 0
    cross_links_2_weighted = 0.0

    for row in incidence_rows:
        rid = row['id']
        matched = row['matched_words']
        k = len(matched)
        deg = int(row['degree'])
        if rid in chosen_ids:
            if k > 4:
                group_tier = next(g['tier'] for g in groups if g['relation_id'] == rid)
                extras = [w for w in matched if word_to_tier.get(w) != group_tier]
                if extras:
                    bridges_detail.append({
                        'target_tier': group_tier,
                        'relation_type': row['relation_type'],
                        'label': row['label'],
                        'bridge_words': sorted(extras),
                        'from_tiers': sorted({word_to_tier[w] for w in extras if w in word_to_tier}),
                    })
            continue

        # Unused relation touching >=2 board tiles
        if k >= 4:
            collisions_ge4.append({
                'relation_id': rid,
                'relation_type': row['relation_type'],
                'label': row['label'],
                'matched_words': sorted(matched),
                'degree': deg,
            })
            continue

        if deg > tightness_cap:
            continue

        spanned_tiers = {word_to_tier[w] for w in matched if w in word_to_tier}
        if len(spanned_tiers) < 2:
            continue

        weight = 1.0 / math.log2(max(4, deg))
        if k == 3:
            traps_3.append({
                'relation_type': row['relation_type'],
                'label': row['label'],
                'matched_words': sorted(matched),
                'degree': deg,
                'weight': round(weight, 4),
            })
        elif k == 2:
            cross_links_2_count += 1
            cross_links_2_weighted += weight

    bridges_count = sum(len(b['bridge_words']) for b in bridges_detail)
    traps_weighted = sum(t['weight'] for t in traps_3)
    difficulty_score = round(
        3.0 * bridges_count + 2.0 * traps_weighted + 0.5 * cross_links_2_weighted,
        3,
    )
    return {
        'valid': len(collisions_ge4) == 0,
        'collisions_ge4': collisions_ge4,
        'bridges_5_for_4': bridges_count,
        'bridges_detail': bridges_detail,
        'traps_3_of_4': len(traps_3),
        'traps_3_weighted': round(traps_weighted, 3),
        'traps_3_examples': sorted(traps_3, key=lambda t: t['degree'])[:5],
        'cross_links_2': cross_links_2_count,
        'cross_links_2_weighted': round(cross_links_2_weighted, 3),
        'difficulty_score': difficulty_score,
    }


def _try_swap_repair(
    store: CypherStore,
    groups: list[dict],
    remainders: dict[str, list[dict]],
    incidence_rows: list[dict],
    rng: random.Random,
    *,
    max_repairs: int = 3,
) -> tuple[bool, list[dict]]:
    """Attempt 1-tile swap repair when an unused relation covers >=4 board tiles."""
    for _ in range(max_repairs):
        metrics = score_board_incidence(groups, incidence_rows)
        if metrics['valid']:
            return True, incidence_rows
        collision = metrics['collisions_ge4'][0]
        offending_words = set(collision['matched_words'])
        repaired = False
        used_folded = {w.casefold() for g in groups for w in g['tiles']}

        for group in reversed(groups):
            hit_tiles = [w for w in group['tiles'] if w in offending_words]
            if not hit_tiles:
                continue
            rem = remainders.get(group['relation_id'], [])
            if not rem:
                continue
            target_tile = hit_tiles[0]
            comp = is_compositional(group['relation_type'])
            other_tiles = [w for w in group['tiles'] if w != target_tile]
            other_witnesses = {
                group['witnesses'][w] for w in other_tiles if w in group['witnesses']
            }
            for cand in rem:
                if cand['folded'] in used_folded:
                    continue
                all_other = [w for g in groups for w in g['tiles'] if w != target_tile]
                if any(stem_or_token_collision(cand['text'], o) for o in all_other):
                    continue
                new_witness = None
                if comp:
                    avail = [w for w in cand['witnesses'] if w not in other_witnesses]
                    if not avail:
                        continue
                    new_witness = rng.choice(avail)
                # Perform swap
                idx = group['tiles'].index(target_tile)
                group['tiles'][idx] = cand['text']
                if comp:
                    group['witnesses'].pop(target_tile, None)
                    group['witnesses'][cand['text']] = new_witness
                rem.remove(cand)
                repaired = True
                break
            if repaired:
                break

        if not repaired:
            return False, incidence_rows

        all_words = [w for g in groups for w in g['tiles']]
        incidence_rows = store.run('board_incidence', {'words': all_words})

    return score_board_incidence(groups, incidence_rows)['valid'], incidence_rows


def canonical_base_key(relation_type: str, relation_key: str) -> str:
    """Normalize both base pools and derived compositional pools to a shared base key for leakage checks."""
    bkey = base_pool_key(relation_key)
    return bkey if bkey is not None else f'{relation_type}:{relation_key}'


def sample_puzzle(
    store: CypherStore,
    familiarity: FamiliarityIndex,
    seed_pool: list[str],
    rng: random.Random,
    *,
    target_bridges: int = 2,
    min_bridges: int = 2,
    min_difficulty: float = 6.0,
    max_pool_degree: int = DEFAULT_MAX_POOL_DEGREE,
    max_attempts: int = 120,
    exclude_relation_ids: set[str] | None = None,
    exclude_base_keys: set[str] | None = None,
    blue_pool_cache: list[dict] | None = None,
    dead_blue_ids: set[str] | None = None,
) -> dict | None:
    """Construct one valid 4-tier, 4-distinct-relation_type Connections board via chain walk."""
    blocked_ids = exclude_relation_ids or set()
    blocked_bases = exclude_base_keys or set()
    dead_blue = dead_blue_ids if dead_blue_ids is not None else set()
    for _ in range(max_attempts):
        # Start with Blue & Purple first so bridge expansion naturally connects
        # Blue/Purple to the rest of the board (filtering out isolated obscure pools).
        bp = ['blue', 'purple']
        yg = ['yellow', 'green']
        rng.shuffle(bp)
        rng.shuffle(yg)
        tier_order = bp + yg

        groups: list[dict] = []
        remainders: dict[str, list[dict]] = {}
        used_types: set[str] = set()
        used_rel_ids: set[str] = set()
        used_base_keys: set[str] = set()
        used_folded: set[str] = set()
        bridged_tiers: set[str] = set()
        bridges_built = 0
        failed_board = False

        for tier in tier_order:
            allowed_types = [t for t in TIERS[tier] if t not in used_types]
            if not allowed_types:
                failed_board = True
                break

            placed_group = None

            # 1) Try bridge expansion from already-placed tiles, prioritizing unbridged tiers
            #    (especially Blue & Purple) so red herrings are distributed across the board.
            if groups and bridges_built < target_bridges:
                unbridged_words = [
                    w for g in groups if g['tier'] not in bridged_tiers for w in g['tiles']
                ]
                placed_words = [w for g in groups for w in g['tiles']]
                bridge_seed_words = unbridged_words or placed_words
                bridge_rows = store.run(
                    'bridge_relations',
                    {'words': bridge_seed_words, 'relation_types': allowed_types},
                )
                if not bridge_rows and unbridged_words and len(unbridged_words) < len(placed_words):
                    bridge_rows = store.run(
                        'bridge_relations',
                        {'words': placed_words, 'relation_types': allowed_types},
                    )
                for rel in _stratified_candidates(bridge_rows, rng, max_types=10, per_type=3):
                    rid = rel['id']
                    ckey = canonical_base_key(rel['relation_type'], rel['relation_key'])
                    bkey = base_pool_key(rel['relation_key'])
                    if (rid in used_rel_ids or rid in blocked_ids
                            or ckey in blocked_bases
                            or (bkey and bkey in used_base_keys)):
                        continue
                    members = store.run('members_of_relation', {'relation_id': rid})
                    picked = _pick_group_tiles(
                        members,
                        relation_type=rel['relation_type'],
                        label=rel['label'],
                        tier=tier,
                        used_folded=used_folded,
                        placed_words=placed_words,
                        familiarity=familiarity,
                        rng=rng,
                        max_pool_degree=max_pool_degree,
                    )
                    if picked is None:
                        continue
                    tiles, witnesses, rem = picked
                    # Incremental forward check: reject if partial board already has >=4 unused collision
                    trial_words = placed_words + tiles
                    trial_inc = store.run('board_incidence', {'words': trial_words})
                    trial_ids = used_rel_ids | {rid}
                    if any(r['id'] not in trial_ids and len(r['matched_words']) >= 4 for r in trial_inc):
                        continue
                    placed_group = {
                        'tier': tier,
                        'relation_id': rid,
                        'relation_type': rel['relation_type'],
                        'relation_key': rel['relation_key'],
                        'label': rel['label'],
                        'tiles': tiles,
                        'witnesses': witnesses,
                        'pool_degree': len(members),
                        'mean_core_rank': round(sum(familiarity.core_rank(w) for w in tiles) / 4.0, 1),
                    }
                    remainders[rid] = rem
                    bridges_built += 1
                    bridged_tiers.add(tier)
                    bridge_word_set = set(rel.get('bridge_words', ()))
                    for g in groups:
                        if bridge_word_set & set(g['tiles']):
                            bridged_tiers.add(g['tier'])
                    break

            # 2) Fallback: sample Blue directly from pre-fetched Blue pool list when available
            #    (avoids wasting seed lookups on words with no Blue relations), otherwise expand
            #    from a fresh familiar seed word in this tier.
            if placed_group is None and tier == 'blue' and blue_pool_cache:
                eligible_blue = [
                    rel for rel in blue_pool_cache
                    if rel['relation_type'] in allowed_types
                    and rel['id'] not in used_rel_ids
                    and rel['id'] not in blocked_ids
                    and rel['id'] not in dead_blue
                    and canonical_base_key(rel['relation_type'], rel['relation_key']) not in blocked_bases
                ]
                for rel in _stratified_candidates(eligible_blue, rng, max_types=10, per_type=4):
                    rid = rel['id']
                    members = store.run('members_of_relation', {'relation_id': rid})
                    placed_words = [w for g in groups for w in g['tiles']]
                    picked = _pick_group_tiles(
                        members,
                        relation_type=rel['relation_type'],
                        label=rel['label'],
                        tier=tier,
                        used_folded=used_folded,
                        placed_words=placed_words,
                        familiarity=familiarity,
                        rng=rng,
                        max_pool_degree=max_pool_degree,
                    )
                    if picked is None:
                        if not placed_words:
                            dead_blue.add(rid)
                        continue
                    tiles, witnesses, rem = picked
                    if placed_words:
                        trial_inc = store.run('board_incidence', {'words': placed_words + tiles})
                        trial_ids = used_rel_ids | {rid}
                        if any(r['id'] not in trial_ids and len(r['matched_words']) >= 4 for r in trial_inc):
                            continue
                    placed_group = {
                        'tier': tier,
                        'relation_id': rid,
                        'relation_type': rel['relation_type'],
                        'relation_key': rel['relation_key'],
                        'label': rel['label'],
                        'tiles': tiles,
                        'witnesses': witnesses,
                        'pool_degree': len(members),
                        'mean_core_rank': round(sum(familiarity.core_rank(w) for w in tiles) / 4.0, 1),
                    }
                    remainders[rid] = rem
                    break

            if placed_group is None:
                for _seed_try in range(18):
                    seed_word = rng.choice(seed_pool)
                    if seed_word.casefold() in used_folded:
                        continue
                    rel_rows = store.run(
                        'relations_for_word',
                        {'text': seed_word, 'relation_types': allowed_types},
                    )
                    for rel in _stratified_candidates(rel_rows, rng, max_types=6, per_type=2):
                        rid = rel['id']
                        ckey = canonical_base_key(rel['relation_type'], rel['relation_key'])
                        bkey = base_pool_key(rel['relation_key'])
                        if (rid in used_rel_ids or rid in blocked_ids
                                or ckey in blocked_bases
                                or (bkey and bkey in used_base_keys)):
                            continue
                        members = store.run('members_of_relation', {'relation_id': rid})
                        placed_words = [w for g in groups for w in g['tiles']]
                        picked = _pick_group_tiles(
                            members,
                            relation_type=rel['relation_type'],
                            label=rel['label'],
                            tier=tier,
                            used_folded=used_folded,
                            placed_words=placed_words,
                            familiarity=familiarity,
                            rng=rng,
                            max_pool_degree=max_pool_degree,
                        )
                        if picked is None:
                            continue
                        tiles, witnesses, rem = picked
                        if placed_words:
                            trial_inc = store.run('board_incidence', {'words': placed_words + tiles})
                            trial_ids = used_rel_ids | {rid}
                            if any(r['id'] not in trial_ids and len(r['matched_words']) >= 4 for r in trial_inc):
                                continue
                        placed_group = {
                            'tier': tier,
                            'relation_id': rid,
                            'relation_type': rel['relation_type'],
                            'relation_key': rel['relation_key'],
                            'label': rel['label'],
                            'tiles': tiles,
                            'witnesses': witnesses,
                            'pool_degree': len(members),
                            'mean_core_rank': round(sum(familiarity.core_rank(w) for w in tiles) / 4.0, 1),
                        }
                        remainders[rid] = rem
                        break
                    if placed_group is not None:
                        break

            if placed_group is None:
                failed_board = True
                break

            groups.append(placed_group)
            used_types.add(placed_group['relation_type'])
            used_rel_ids.add(placed_group['relation_id'])
            bkey = base_pool_key(placed_group['relation_key'])
            if bkey:
                used_base_keys.add(bkey)
            used_folded.update(w.casefold() for w in placed_group['tiles'])

        if failed_board or len(groups) != 4:
            continue

        # Final 1-hop incidence verification + optional 1-tile swap repair
        all_words = [w for g in groups for w in g['tiles']]
        incidence_rows = store.run('board_incidence', {'words': all_words})
        ok, incidence_rows = _try_swap_repair(store, groups, remainders, incidence_rows, rng)
        if not ok:
            continue

        # Order groups cleanly Yellow -> Green -> Blue -> Purple
        tier_rank = {t: i for i, t in enumerate(TIER_ORDER)}
        groups.sort(key=lambda g: tier_rank[g['tier']])
        metrics = score_board_incidence(groups, incidence_rows)
        if metrics['bridges_5_for_4'] < min_bridges or metrics['difficulty_score'] < min_difficulty:
            continue
        board = [w for g in groups for w in g['tiles']]
        rng.shuffle(board)

        return {
            'board': board,
            'groups': groups,
            'metrics': metrics,
        }

    return None


def format_puzzle(idx: int, puzzle: dict) -> str:
    lines = [f'=== Puzzle {idx} ===']
    board = puzzle['board']
    for row in range(0, 16, 4):
        lines.append('  ' + ' | '.join(f'{w.upper():20s}' for w in board[row:row + 4]))
    lines.append('')
    for g in puzzle['groups']:
        wit = ''
        if g['witnesses']:
            pairs = [f"{w}<-{g['witnesses'][w]}" for w in g['tiles'] if w in g['witnesses']]
            wit = f"  [{', '.join(pairs)}]"
        lines.append(
            f"  [{g['tier'].upper():6s}] ({g['relation_type']}, deg={g['pool_degree']}, avg_rank={g['mean_core_rank']:.0f}) "
            f"{g['label']}"
        )
        lines.append(f"           Tiles: {', '.join(g['tiles'])}{wit}")
    m = puzzle['metrics']
    lines.append(
        f"  Metrics: difficulty={m['difficulty_score']} | "
        f"5-for-4 bridges={m['bridges_5_for_4']} | "
        f"3-of-4 traps={m['traps_3_of_4']} (w={m['traps_3_weighted']}) | "
        f"2-word cross-links={m['cross_links_2']} (w={m['cross_links_2_weighted']})"
    )
    for b in m['bridges_detail']:
        lines.append(
            f"    Bridge -> [{b['target_tier'].upper()}] {b['label']}: {b['bridge_words']} (from {b['from_tiers']})"
        )
    for t in m['traps_3_examples'][:3]:
        lines.append(
            f"    3-of-4 trap ({t['relation_type']}, deg={t['degree']}): {t['label']} -> {t['matched_words']}"
        )
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=5, help='Number of puzzles to generate')
    parser.add_argument('--seed', type=int, default=42, help='PRNG seed')
    parser.add_argument('--target-bridges', type=int, default=2, help='Target 5-for-4 red-herring bridges per puzzle')
    parser.add_argument('--min-bridges', type=int, default=2, help='Minimum 5-for-4 bridges required to accept a board')
    parser.add_argument('--min-difficulty', type=float, default=6.0, help='Minimum structural difficulty score required')
    parser.add_argument('--max-pool-degree', type=int, default=DEFAULT_MAX_POOL_DEGREE)
    parser.add_argument('--seed-max-rank', type=int, default=15_000)
    parser.add_argument('--database', default='connections')
    parser.add_argument('--url', default='http://127.0.0.1:2480')
    parser.add_argument('--password-file', type=Path, default=ROOT / '.local/arcadedb/root-password')
    parser.add_argument('--vocab', type=Path, default=DEFAULT_VOCAB_PATH)
    parser.add_argument('--out', type=Path, default=None, help='Optional JSON output path')
    args = parser.parse_args()

    rng = random.Random(args.seed)
    familiarity = FamiliarityIndex.load(args.vocab)
    seed_pool = familiarity.top_seeds(args.seed_max_rank)
    store = CypherStore(args.url, args.password_file, args.database)

    puzzles = []
    for i in range(1, args.count + 1):
        puzzle = sample_puzzle(
            store,
            familiarity,
            seed_pool,
            rng,
            target_bridges=args.target_bridges,
            min_bridges=args.min_bridges,
            min_difficulty=args.min_difficulty,
            max_pool_degree=args.max_pool_degree,
        )
        if puzzle is None:
            print(f'Failed to sample puzzle {i} within attempt budget.', file=sys.stderr)
            continue
        puzzles.append(puzzle)
        print(format_puzzle(i, puzzle), flush=True)
        print('', flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(puzzles, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'Wrote {len(puzzles)} puzzles to {args.out}', flush=True)


if __name__ == '__main__':
    main()
