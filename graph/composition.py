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


def composition_pools(artifact, *, min_targets=4):
    base_pools, target_vocab = _load_eligible_base_pools(artifact, min_targets)
    homo_hits = _build_homophone_index(artifact, target_vocab)
    homophone_emitted = _emit_compositions(
        artifact,
        'homophone_of_set',
        'Homophones of',
        base_pools,
        homo_hits,
        url_override=CMU_URL,
        min_targets=min_targets,
    )
    return {
        'eligible_base_pools': len(base_pools),
        'distinct_alpha_targets': len(target_vocab),
        'min_distinct_targets': min_targets,
        'emitted': {
            'homophone_of_set': homophone_emitted,
        },
        'policy': 'Derived over concrete/named base pools of size 4..80; outer words cannot belong to the base pool; requires >=4 distinct base targets and >=4 case-insensitively distinct outer forms, with target:<word> witnesses on edges.',
    }
