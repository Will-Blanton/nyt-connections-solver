"""Unit tests for sampler hygiene invariants and bipartite incidence scoring."""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'sampler'))

from generate import _pick_group_tiles, canonical_base_key, score_board_incidence  # noqa: E402
from batch import extract_lockout_keys, verify_split_disjointness  # noqa: E402
from tiers import (  # noqa: E402
    FamiliarityIndex,
    is_function_word,
    is_pronoun_clause,
    is_self_referential,
    stem_or_token_collision,
)


def _stub_familiarity(ranks: dict[str, int]) -> FamiliarityIndex:
    scores = {w: (1.0 - r / 400_000.0, r) for w, r in ranks.items()}
    folded = {}
    for w, val in scores.items():
        low = w.casefold()
        if low not in folded or val[1] < folded[low][1]:
            folded[low] = val
    return FamiliarityIndex(scores, folded)


def test_stem_and_token_collisions():
    assert stem_or_token_collision('driving', 'drivers')
    assert stem_or_token_collision('sleepy', 'sleepiness')
    assert stem_or_token_collision('hairy', 'long-haired')
    assert stem_or_token_collision('slippery', 'slipping')
    assert stem_or_token_collision('achieves', 'achievement')
    assert stem_or_token_collision('employ', 'employment')
    assert stem_or_token_collision('potato salad', 'tuna salad')
    assert not stem_or_token_collision('steaming', 'shaving')
    assert not stem_or_token_collision('cliffhanger', 'cut off')


def test_function_words_and_self_reference_blocked():
    assert is_function_word('in')
    assert is_function_word('The')
    assert not is_function_word('sector')
    assert is_pronoun_clause('I disagree')
    assert is_pronoun_clause("I'm fine")
    assert not is_pronoun_clause('traffic jam')
    assert not is_pronoun_clause('extra large')
    assert is_self_referential('athlete', 'Works performed by — Athlete (band): English indie rock band')
    assert not is_self_referential('tourist', 'Works performed by — Athlete (band): English indie rock band')


def test_rhyme_requires_diverse_spelling_endings():
    fam = _stub_familiarity({
        'corrects': 3000, 'detects': 4000, 'neglects': 5000, 'suspects': 2000,
        'mood': 1000, 'rude': 2000, 'sued': 3000, 'queue': 4000,
    })
    # Visually identical -cts endings must be rejected
    uniform_rhyme = [{'text': w, 'tags': []} for w in ('corrects', 'detects', 'neglects', 'suspects')]
    assert _pick_group_tiles(
        uniform_rhyme,
        relation_type='rhyme',
        label='Rhyme — EH K T S',
        tier='purple',
        used_folded=set(),
        placed_words=[],
        familiarity=fam,
        rng=random.Random(1),
    ) is None

    # Diverse spelling endings (-ood, -ude, -ued, -eue) pass
    diverse_rhyme = [{'text': w, 'tags': []} for w in ('mood', 'rude', 'sued', 'queue')]
    picked = _pick_group_tiles(
        diverse_rhyme,
        relation_type='rhyme',
        label='Rhyme — UW D',
        tier='purple',
        used_folded=set(),
        placed_words=[],
        familiarity=fam,
        rng=random.Random(1),
    )
    assert picked is not None
    assert len(picked[0]) == 4


def test_blue_proper_noun_pool_prefers_capitalized_and_blocks_homographs():
    fam = _stub_familiarity({
        'put': 100, 'salmon': 2000,  # high-frequency lowercase homographs
        'Isaac': 12000, 'Hannah': 13000, 'Moses': 14000, 'David': 5000, 'Noah': 15000,
    })
    members = [{'text': w, 'tags': []} for w in ('put', 'salmon', 'Isaac', 'Hannah', 'Moses', 'David', 'Noah')]
    picked = _pick_group_tiles(
        members,
        relation_type='entity_class',
        label='Entity class — Human Biblical Figure',
        tier='blue',
        used_folded=set(),
        placed_words=[],
        familiarity=fam,
        rng=random.Random(7),
    )
    assert picked is not None
    tiles, _, _ = picked
    assert set(tiles).issubset({'Isaac', 'Hannah', 'Moses', 'David', 'Noah'})
    assert 'put' not in tiles and 'salmon' not in tiles


def test_blue_work_sitelinks_floor_filters_minor_credits():
    fam = _stub_familiarity({
        'Harry Potter': 500, 'Thriller': 1000, 'Beat It': 1500, 'Bad': 200,
        'Billie Jean': 2000, 'Minor Credit': 300,
    })
    members = [
        {'text': 'Thriller', 'tags': ['sitelinks:80']},
        {'text': 'Beat It', 'tags': ['sitelinks:35']},
        {'text': 'Bad', 'tags': ['sitelinks:40']},
        {'text': 'Billie Jean', 'tags': ['sitelinks:55']},
        {'text': 'Minor Credit', 'tags': ['sitelinks:12']},
    ]
    picked = _pick_group_tiles(
        members,
        relation_type='performed_by',
        label='Works performed by — Michael Jackson',
        tier='blue',
        used_folded=set(),
        placed_words=[],
        familiarity=fam,
        rng=random.Random(3),
    )
    assert picked is not None
    assert 'Minor Credit' not in picked[0]
    assert set(picked[0]) == {'Thriller', 'Beat It', 'Bad', 'Billie Jean'}


def test_compositional_pool_requires_familiar_inner_targets():
    fam = _stub_familiarity({
        # Outer words are all familiar, but inner targets 'lilt' and 'lapse' are obscure (>30k)
        'crouton': 5000, 'destress': 6000, 'leaps': 4000, 'till': 3000, 'beat': 1000, 'dealt': 2000,
        'contour': 15000, 'stressed': 8000, 'lapse': 45000, 'lilt': 70000, 'beta': 9000, 'delta': 7000,
    })
    obscure_members = [
        {'text': 'crouton', 'tags': ['target:contour']},
        {'text': 'destress', 'tags': ['target:stressed']},
        {'text': 'leaps', 'tags': ['target:lapse']},
        {'text': 'till', 'tags': ['target:lilt']},
    ]
    assert _pick_group_tiles(
        obscure_members,
        relation_type='anagram_of_set',
        label='Anagrams of — [category] prosody',
        tier='purple',
        used_folded=set(),
        placed_words=[],
        familiarity=fam,
        rng=random.Random(1),
    ) is None

    familiar_members = [
        {'text': 'crouton', 'tags': ['target:contour']},
        {'text': 'destress', 'tags': ['target:stressed']},
        {'text': 'beat', 'tags': ['target:beta']},
        {'text': 'dealt', 'tags': ['target:delta']},
    ]
    picked = _pick_group_tiles(
        familiar_members,
        relation_type='anagram_of_set',
        label='Anagrams of — [category] familiar',
        tier='purple',
        used_folded=set(),
        placed_words=[],
        familiarity=fam,
        rng=random.Random(1),
    )
    assert picked is not None
    tiles, witnesses, _ = picked
    assert len(set(witnesses.values())) == 4
    assert len(tiles) == 4


def test_board_wide_stem_collision_and_incidence_scoring():
    groups = [
        {'tier': 'yellow', 'relation_id': 'r1', 'relation_type': 'category', 'tiles': ['a1', 'a2', 'a3', 'a4']},
        {'tier': 'green', 'relation_id': 'r2', 'relation_type': 'hyponym', 'tiles': ['b1', 'b2', 'b3', 'b4']},
        {'tier': 'blue', 'relation_id': 'r3', 'relation_type': 'entity_class', 'tiles': ['c1', 'c2', 'c3', 'c4']},
        {'tier': 'purple', 'relation_id': 'r4', 'relation_type': 'anagram_of_set', 'tiles': ['d1', 'd2', 'd3', 'd4']},
    ]
    incidence = [
        # Chosen r1 also covers b1 -> 1 5-for-4 bridge
        {'id': 'r1', 'relation_type': 'category', 'label': 'R1', 'matched_words': ['a1', 'a2', 'a3', 'a4', 'b1'], 'degree': 12},
        # Unused tight 3-of-4 trap spanning 3 tiers
        {'id': 'rx', 'relation_type': 'phrase_left_context', 'label': 'RX', 'matched_words': ['a1', 'b2', 'c3'], 'degree': 16},
        # Unused tight 2-word cross link
        {'id': 'ry', 'relation_type': 'synonym', 'label': 'RY', 'matched_words': ['c1', 'd2'], 'degree': 8},
    ]
    metrics = score_board_incidence(groups, incidence)
    assert metrics['valid'] is True
    assert metrics['bridges_5_for_4'] == 1
    assert metrics['traps_3_of_4'] == 1
    assert metrics['cross_links_2'] == 1
    assert metrics['difficulty_score'] > 3.0

    # Adding an unused >=4 collision invalidates the board
    incidence.append({'id': 'rz', 'relation_type': 'category', 'label': 'RZ', 'matched_words': ['a1', 'b1', 'c1', 'd1'], 'degree': 20})
    assert score_board_incidence(groups, incidence)['valid'] is False


def test_split_lockout_catches_relation_id_and_compositional_base_leakage():
    val_puzzles = [{
        'groups': [
            {'relation_id': 'r1', 'relation_type': 'category', 'relation_key': 'linguabase:1.1:herbs'},
            {'relation_id': 'r2', 'relation_type': 'prefix_of_set', 'relation_key': 'derived:category:linguabase:1.1:nations'},
        ],
    }]
    # Train puzzle reusing the SAME base pool via a different compositional transform (infix_of_set)
    leaky_train = [{
        'groups': [
            {'relation_id': 'r9', 'relation_type': 'infix_of_set', 'relation_key': 'derived:category:linguabase:1.1:nations'},
        ],
    }]
    clean_train = [{
        'groups': [
            {'relation_id': 'r10', 'relation_type': 'category', 'relation_key': 'linguabase:1.1:planets'},
        ],
    }]
    assert canonical_base_key('prefix_of_set', 'derived:category:linguabase:1.1:nations') == 'category:linguabase:1.1:nations'
    assert canonical_base_key('category', 'linguabase:1.1:nations') == 'category:linguabase:1.1:nations'
    rids, bkeys = extract_lockout_keys(val_puzzles)
    assert 'r1' in rids and 'category:linguabase:1.1:nations' in bkeys
    assert verify_split_disjointness(val_puzzles, leaky_train)['disjoint'] is False
    assert verify_split_disjointness(val_puzzles, clean_train)['disjoint'] is True
