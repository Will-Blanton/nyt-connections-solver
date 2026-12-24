"""Derived compositional wordplay pools over foundational lexical and named sets."""
from __future__ import annotations

import json
from collections import defaultdict

from pronunciation import CMU_URL

BASE_FAMILIES = (
    'category',
    'hyponym',
    'instance_hyponym',
    'entity_class',
    'member_meronym',
    'part_meronym',
    'capital_city',
    'manufactured_by',
    'member_of',
)
MIN_BASE_SIZE = 4
MAX_BASE_SIZE = 80
MAX_SUBSTRING_TARGET_FANOUT = 120
TRIVIAL_TRAILING_EDITS = frozenset({'s', 'd', 'r', 'y', 'n'})

INFLECTION_AND_DERIVATION_SUFFIXES = frozenset({
    's', 'es', 'ed', 'er', 'ers', 'est', 'ing', 'ings', 'ly', 'y',
    'ies', 'ied', 'ier', 'iest', 'ful', 'less', 'ness', 'ment', 'ish',
    'ist', 'ism', 'able', 'ible', 'ous', 'al', 'ic', 'ive', 'en', 'ern',
    'ward', 'wards', 'wise', 'like', 'hood', 'ship', 'dom', 'age',
    'ery', 'ary', 'ory', 'ion', 'tion', 'ation', 'ess', 'ble', 'ted',
})
PRODUCTIVE_PREFIXES = frozenset({
    'un', 're', 'in', 'im', 'il', 'ir', 'dis', 'mis', 'non', 'pre',
    'post', 'anti', 'auto', 'bi', 'co', 'counter', 'de', 'ex', 'fore',
    'hyper', 'inter', 'mal', 'mega', 'micro', 'mid', 'mini', 'mono',
    'multi', 'out', 'over', 'poly', 'pro', 'pseudo', 'semi', 'sub',
    'super', 'tele', 'trans', 'tri', 'ultra', 'under', 'up', 'con', 'com',
})


def _non_acronym_alpha(text):
    return text.isalpha() and sum(ch.isupper() for ch in text) <= 1


def _load_eligible_base_pools(artifact, min_targets):
    placeholders = ','.join('?' for _ in BASE_FAMILIES)
    rows = artifact.db.execute(
        f'''
        SELECT r.id, r.family, r.key, r.label
        FROM relations r JOIN memberships m ON m.relation = r.id
        WHERE r.family IN ({placeholders})
        GROUP BY r.id
        HAVING count(*) BETWEEN ? AND ?
        ORDER BY r.family, r.key
        ''',
        (*BASE_FAMILIES, MIN_BASE_SIZE, MAX_BASE_SIZE),
    ).fetchall()
    base_pools = []
    target_vocab = set()
    for rel_id, family, key, label in rows:
        members = [
            row[0]
            for row in artifact.db.execute(
                'SELECT text FROM memberships WHERE relation = ?', (rel_id,)
            )
        ]
        all_folded = {w.casefold() for w in members}
        alpha_targets = {w.casefold() for w in members if _non_acronym_alpha(w)}
        if len(alpha_targets) >= min_targets:
            url_row = artifact.db.execute(
                'SELECT url FROM memberships WHERE relation = ? LIMIT 1', (rel_id,)
            ).fetchone()
            base_url = url_row[0] if url_row else CMU_URL
            base_pools.append((family, key, label, base_url, all_folded, alpha_targets))
            target_vocab.update(alpha_targets)
    return base_pools, target_vocab


def _build_homophone_index(artifact, target_vocab):
    homo_hits = defaultdict(set)
    rows = artifact.db.execute(
        "SELECT id FROM relations WHERE family = 'homophone'"
    ).fetchall()
    for (rel_id,) in rows:
        members = [
            w for (w,) in artifact.db.execute(
                'SELECT text FROM memberships WHERE relation = ?', (rel_id,)
            )
        ]
        folded_members = {w.casefold() for w in members}
        for target_folded in folded_members & target_vocab:
            for outer in members:
                if outer.casefold() != target_folded and _non_acronym_alpha(outer):
                    homo_hits[target_folded].add(outer)
    return homo_hits


def _emit_compositions(artifact, family, label_prefix, base_pools, hit_index, *, url_override=None, min_targets=4):
    emitted = 0
    for base_family, base_key, base_label, base_url, all_folded, alpha_targets in base_pools:
        active_targets = [t for t in alpha_targets if hit_index.get(t)]
        if len(active_targets) < min_targets:
            continue
        member_tags = defaultdict(set)
        used_targets = set()
        for target in sorted(active_targets):
            valid_outers = [
                w for w in hit_index[target]
                if w.casefold() not in all_folded
            ]
            if valid_outers:
                used_targets.add(target)
                witness = f'target:{target}'
                for outer in valid_outers:
                    member_tags[outer].add(witness)
        if len(used_targets) < min_targets or len({w.casefold() for w in member_tags}) < min_targets:
            continue
        emitted += 1
        artifact.add(
            family,
            f'derived:{base_family}:{base_key}',
            f'{label_prefix} — [{base_family}] {base_label}',
            {w: [] for w in member_tags},
            url=url_override or base_url,
            tag=f'composition:{family}',
            member_tags=member_tags,
        )
        if emitted % 5000 == 0:
            artifact.db.commit()
    artifact.db.commit()
    return emitted


def _build_morphological_exclusions(artifact):
    """Collect (outer_folded, target_folded) pairs linked by attested morphology or sense identity."""
    related = set()
    rows = artifact.db.execute(
        '''
        SELECT r.key, m.text, m.tags
        FROM relations r JOIN memberships m ON m.relation = r.id
        WHERE r.family IN (
            'compound_left_context', 'compound_right_context',
            'prefix_derivation', 'suffix_derivation'
        )
        '''
    ).fetchall()
    for key, text, tags_json in rows:
        pivot = key.split(':', 2)[-1].strip('-').casefold()
        stem = text.casefold()
        for tag in json.loads(tags_json):
            if tag.startswith(('compound:wiktionary:', 'derived:wiktionary:')):
                whole = tag.split(':', 2)[-1].casefold()
                related.update({
                    (whole, stem), (whole, pivot),
                    (stem, whole), (pivot, whole),
                })

    rel_ids = artifact.db.execute(
        '''
        SELECT id FROM relations
        WHERE family IN ('derivational_relation', 'synonym')
          AND key LIKE 'wordnet:%'
        '''
    ).fetchall()
    for (rel_id,) in rel_ids:
        words = [
            w.casefold()
            for (w,) in artifact.db.execute(
                'SELECT text FROM memberships WHERE relation = ?', (rel_id,)
            )
            if w.isalpha()
        ]
        if len(words) <= 12:
            for a in words:
                for b in words:
                    if a != b:
                        related.add((a, b))
    return related


def _build_affix_substring_indexes(alpha_by_folded, target_vocab, related):
    pref_raw = defaultdict(set)
    suff_raw = defaultdict(set)
    for wf, forms in alpha_by_folded.items():
        # Hidden prefix: outer = target (>=3 chars) + remainder (>=2 chars)
        for split_idx in range(3, len(wf) - 1):
            target, rem = wf[:split_idx], wf[split_idx:]
            if (target in target_vocab
                    and target not in PRODUCTIVE_PREFIXES
                    and rem not in INFLECTION_AND_DERIVATION_SUFFIXES
                    and (wf, target) not in related):
                if not (target.endswith('e') and (target[:-1] + rem) == wf):
                    pref_raw[target].update(forms)
        # Hidden suffix: outer = prefix (>=2 chars) + target (>=3 chars)
        for split_idx in range(2, len(wf) - 2):
            pre, target = wf[:split_idx], wf[split_idx:]
            if (target in target_vocab
                    and pre not in PRODUCTIVE_PREFIXES
                    and target not in INFLECTION_AND_DERIVATION_SUFFIXES
                    and (wf, target) not in related):
                suff_raw[target].update(forms)

    pref_hits = {
        t: words for t, words in pref_raw.items()
        if len({w.casefold() for w in words}) <= MAX_SUBSTRING_TARGET_FANOUT
    }
    suff_hits = {
        t: words for t, words in suff_raw.items()
        if len({w.casefold() for w in words}) <= MAX_SUBSTRING_TARGET_FANOUT
    }
    return pref_hits, suff_hits


def _build_letter_edit_indexes(alpha_by_folded, target_vocab, related):
    add_hits = defaultdict(set)
    drop_hits = defaultdict(set)
    swap_hits = defaultdict(set)
    tails = defaultdict(list)

    for wf, forms in alpha_by_folded.items():
        if len(wf) >= 4:
            tails[wf[1:]].append(wf)
        if len(wf) >= 5:
            for idx in range(len(wf)):
                if idx > 0 and wf[idx] == wf[idx - 1]:
                    continue
                if idx == len(wf) - 1 and wf[-1] in TRIVIAL_TRAILING_EDITS:
                    continue
                target = wf[:idx] + wf[idx + 1:]
                if len(target) >= 4 and target in target_vocab and (wf, target) not in related:
                    add_hits[target].update(forms)

    for target in target_vocab:
        if len(target) >= 5:
            for idx in range(len(target)):
                if idx > 0 and target[idx] == target[idx - 1]:
                    continue
                if idx == len(target) - 1 and target[-1] in TRIVIAL_TRAILING_EDITS:
                    continue
                wf = target[:idx] + target[idx + 1:]
                if wf in alpha_by_folded and (wf, target) not in related:
                    drop_hits[target].update(alpha_by_folded[wf])
        if len(target) >= 4:
            for wf in tails.get(target[1:], ()):
                if wf != target and (wf, target) not in related:
                    swap_hits[target].update(alpha_by_folded[wf])

    return add_hits, drop_hits, swap_hits


def composition_pools(artifact, *, min_targets=4):
    base_pools, target_vocab = _load_eligible_base_pools(artifact, min_targets)
    alpha_by_folded = defaultdict(list)
    for text in artifact.forms:
        if _non_acronym_alpha(text):
            alpha_by_folded[text.casefold()].append(text)
    related = _build_morphological_exclusions(artifact)

    homo_hits = _build_homophone_index(artifact, target_vocab)
    pref_hits, suff_hits = _build_affix_substring_indexes(
        alpha_by_folded, target_vocab, related
    )
    add_hits, drop_hits, swap_hits = _build_letter_edit_indexes(
        alpha_by_folded, target_vocab, related
    )

    homophone_emitted = _emit_compositions(
        artifact,
        'homophone_of_set',
        'Homophones of',
        base_pools,
        homo_hits,
        url_override=CMU_URL,
        min_targets=min_targets,
    )
    prefix_emitted = _emit_compositions(
        artifact,
        'prefix_of_set',
        'Starting with members of',
        base_pools,
        pref_hits,
        min_targets=min_targets,
    )
    suffix_emitted = _emit_compositions(
        artifact,
        'suffix_of_set',
        'Ending with members of',
        base_pools,
        suff_hits,
        min_targets=min_targets,
    )
    add_emitted = _emit_compositions(
        artifact,
        'letter_add_to_set',
        'Plus a letter from',
        base_pools,
        add_hits,
        min_targets=min_targets,
    )
    drop_emitted = _emit_compositions(
        artifact,
        'letter_drop_to_set',
        'Minus a letter from',
        base_pools,
        drop_hits,
        min_targets=min_targets,
    )
    swap_emitted = _emit_compositions(
        artifact,
        'initial_swap_to_set',
        'Changed initial letter from',
        base_pools,
        swap_hits,
        min_targets=min_targets,
    )
    return {
        'eligible_base_pools': len(base_pools),
        'distinct_alpha_targets': len(target_vocab),
        'morphological_exclusions': len(related),
        'min_distinct_targets': min_targets,
        'emitted': {
            'homophone_of_set': homophone_emitted,
            'prefix_of_set': prefix_emitted,
            'suffix_of_set': suffix_emitted,
            'letter_add_to_set': add_emitted,
            'letter_drop_to_set': drop_emitted,
            'initial_swap_to_set': swap_emitted,
        },
        'policy': 'Derived over concrete/named base pools of size 4..80; outer words cannot belong to the base pool or be inflections/attested compounds/derivations of the target; requires >=4 distinct base targets and >=4 case-insensitively distinct outer forms, with target:<word> witnesses on edges.',
    }
