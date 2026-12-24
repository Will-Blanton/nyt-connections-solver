"""Derived compositional wordplay pools over foundational lexical and named sets."""
from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from functools import lru_cache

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
MAX_INFIX_TARGET_FANOUT = 40
TRIVIAL_TRAILING_EDITS = frozenset({'s', 'd', 'r', 'y', 'n'})
INFIX_INFLECTION_TAILS = frozenset({'s', 'es', 'ed', 'er', 'ers', 'ing', 'ings', 'd', 'r', 'rs', 'st'})

# Exclude base categories that are themselves fill-in-the-blank templates,
# bound-affix/spelling patterns, or meta-linguistic/wordplay sets so derived
# compositional pools never stack multi-step transformations.
_TRANSFORMATION_BASE_RE = re.compile(
    r'__|___|(?:\.\.\.)'
    r'|(?:^|[\s"])-[A-Za-z]+|[A-Za-z]+-(?:[\s"]|$)'
    r'|\b(?:anagrams?|homophones?|homographs?|homonyms?|palindromes?|semordnilaps?'
    r'|rhymes?|rhyming|puns?|wordplay|acronyms?|abbreviations?|initialisms?|contractions?'
    r'|prefixes?|suffixes?|affixes?|syllables?|vowels?|consonants?|spellings?|spelled'
    r'|synonyms?|antonyms?|meanings?|phrases?|idioms?|proverbs?|function\s+words?'
    r'|starting\s+with|ending\s+with|beginning\s+with|containing|minus\s+a|plus\s+a'
    r'|words?\s+(?:with|that|ending|starting|beginning|containing))\b',
    re.IGNORECASE,
)
_QUOTED_WORD_PATTERN_RE = re.compile(
    r'"[^"]+"\s+(?:words?|verbs?|nouns?|adjectives?|adverbs?|names?|cities|claims)\b',
    re.IGNORECASE,
)


def is_transformation_base_label(label):
    """Return True if a base-pool label describes a phrase template, affix, or wordplay transformation."""
    return bool(_TRANSFORMATION_BASE_RE.search(label) or _QUOTED_WORD_PATTERN_RE.search(label))

INFLECTION_AND_DERIVATION_SUFFIXES = frozenset({
    's', 'es', 'ed', 'er', 'ers', 'est', 'ing', 'ings', 'ly', 'y',
    'ies', 'ied', 'ier', 'iest', 'ful', 'less', 'ness', 'ment', 'ish',
    'ist', 'ism', 'able', 'ible', 'ous', 'al', 'ic', 'ive', 'en', 'ern',
    'ward', 'wards', 'wise', 'like', 'hood', 'ship', 'dom', 'age',
    'ery', 'ary', 'ory', 'ion', 'tion', 'ation', 'ization', 'isation',
    'ess', 'ble', 'ted', 'ry', 'ty', 'ity', 'ize', 'ise', 'ify', 'ally',
    'ical', 'eer', 'ette', 'ling',
})
SILENT_E_SUFFIXES = frozenset({'d', 'r', 'rs', 'st', 's'})
PRODUCTIVE_PREFIXES = frozenset({
    'un', 're', 'in', 'im', 'il', 'ir', 'dis', 'mis', 'non', 'pre',
    'post', 'anti', 'auto', 'bi', 'co', 'counter', 'de', 'ex', 'fore',
    'hyper', 'inter', 'mal', 'mega', 'micro', 'mid', 'mini', 'mono',
    'multi', 'out', 'over', 'poly', 'pro', 'pseudo', 'semi', 'sub',
    'super', 'tele', 'trans', 'tri', 'ultra', 'under', 'up', 'con', 'com',
})


@lru_cache(maxsize=None)
def _is_suffix_chain(rem, target_ends_with_e=False):
    if not rem:
        return True
    if target_ends_with_e:
        for suffix in SILENT_E_SUFFIXES:
            if rem.startswith(suffix) and _is_suffix_chain(rem[len(suffix):], False):
                return True
    for suffix in INFLECTION_AND_DERIVATION_SUFFIXES:
        if rem.startswith(suffix) and _is_suffix_chain(rem[len(suffix):], False):
            return True
    return False


@lru_cache(maxsize=None)
def _is_prefix_chain(pre):
    if not pre:
        return True
    for prefix in PRODUCTIVE_PREFIXES:
        if pre.startswith(prefix) and _is_prefix_chain(pre[len(prefix):]):
            return True
    return False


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
    skipped_transform = 0
    for rel_id, family, key, label in rows:
        if is_transformation_base_label(label):
            skipped_transform += 1
            continue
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
    return base_pools, target_vocab, skipped_transform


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


def _build_morphological_exclusions(artifact, alpha_by_folded, wn=None, *, max_hops=3):
    """Collect (outer_folded, target_folded) pairs linked by attested morphology, morphy, or sense identity."""
    related = set()
    parents = defaultdict(set)
    rows = artifact.db.execute(
        '''
        SELECT r.family, r.key, m.text, m.tags
        FROM relations r JOIN memberships m ON m.relation = r.id
        WHERE r.family IN (
            'compound_left_context', 'compound_right_context',
            'prefix_derivation', 'suffix_derivation'
        )
        '''
    ).fetchall()
    for family, key, text, tags_json in rows:
        pivot = key.split(':', 2)[-1].strip('-').casefold()
        stem = text.casefold()
        for tag in json.loads(tags_json):
            if tag.startswith(('compound:wiktionary:', 'derived:wiktionary:')):
                whole = tag.split(':', 2)[-1].casefold()
                if whole != stem:
                    parents[whole].add(stem)
                if family in ('compound_left_context', 'compound_right_context') and whole != pivot:
                    parents[whole].add(pivot)

    # Transitive ancestor closure (up to max_hops) catches multi-step chains
    # such as definition -> definitional -> definitionally.
    for whole in list(parents):
        seen = {whole}
        queue = deque((anc, 1) for anc in parents[whole])
        while queue:
            anc, depth = queue.popleft()
            if anc in seen:
                continue
            seen.add(anc)
            related.add((whole, anc))
            related.add((anc, whole))
            if depth < max_hops and anc in parents:
                for next_anc in parents[anc]:
                    if next_anc not in seen:
                        queue.append((next_anc, depth + 1))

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

    if wn is not None and hasattr(wn, 'morphy'):
        for wf in alpha_by_folded:
            for pos in ('n', 'v', 'a', 'r'):
                lemma = wn.morphy(wf, pos)
                if lemma:
                    lemma = lemma.casefold()
                    if lemma != wf:
                        related.add((wf, lemma))
                        related.add((lemma, wf))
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
                    and not _is_suffix_chain(rem, target.endswith('e'))
                    and (wf, target) not in related):
                pref_raw[target].update(forms)
        # Hidden suffix: outer = prefix (>=2 chars) + target (>=3 chars)
        for split_idx in range(2, len(wf) - 2):
            pre, target = wf[:split_idx], wf[split_idx:]
            if (target in target_vocab
                    and not _is_prefix_chain(pre)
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


def _build_infix_substring_index(alpha_by_folded, target_vocab, related):
    infix_raw = defaultdict(set)
    for wf, forms in alpha_by_folded.items():
        n = len(wf)
        if n < 6:
            continue
        # Strictly interior substring: pre (>=1 char) + target (>=4 chars) + rem (>=1 char)
        for start in range(1, n - 4):
            for end in range(start + 4, n):
                target = wf[start:end]
                if target not in target_vocab:
                    continue
                if target in PRODUCTIVE_PREFIXES or target in INFLECTION_AND_DERIVATION_SUFFIXES:
                    continue
                pre, rem = wf[:start], wf[end:]
                if rem in INFIX_INFLECTION_TAILS:
                    continue
                if _is_prefix_chain(pre) and _is_suffix_chain(rem, target.endswith('e')):
                    continue
                if _is_suffix_chain(rem, target.endswith('e')) and wf[:end] in alpha_by_folded:
                    continue
                if _is_prefix_chain(pre) and wf[start:] in alpha_by_folded:
                    continue
                if (wf, target) in related:
                    continue
                infix_raw[target].update(forms)

    return {
        t: words for t, words in infix_raw.items()
        if len({w.casefold() for w in words}) <= MAX_INFIX_TARGET_FANOUT
    }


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


def _build_anagram_and_reversal_indexes(alpha_by_folded, target_vocab, related):
    anagram_buckets = defaultdict(list)
    for wf in alpha_by_folded:
        if len(wf) >= 4:
            anagram_buckets[''.join(sorted(wf))].append(wf)

    anagram_hits = defaultdict(set)
    reversal_hits = defaultdict(set)
    for target in target_vocab:
        if len(target) >= 4:
            sig = ''.join(sorted(target))
            for wf in anagram_buckets.get(sig, ()):
                if wf != target and (wf, target) not in related:
                    anagram_hits[target].update(alpha_by_folded[wf])
        if len(target) >= 3:
            rev = target[::-1]
            if rev != target and rev in alpha_by_folded and (rev, target) not in related:
                reversal_hits[target].update(alpha_by_folded[rev])

    return anagram_hits, reversal_hits


def composition_pools(artifact, wn=None, *, min_targets=4):
    base_pools, target_vocab, skipped_transform = _load_eligible_base_pools(artifact, min_targets)
    alpha_by_folded = defaultdict(list)
    for text in artifact.forms:
        if _non_acronym_alpha(text):
            alpha_by_folded[text.casefold()].append(text)
    related = _build_morphological_exclusions(artifact, alpha_by_folded, wn=wn)

    homo_hits = _build_homophone_index(artifact, target_vocab)
    pref_hits, suff_hits = _build_affix_substring_indexes(
        alpha_by_folded, target_vocab, related
    )
    infix_hits = _build_infix_substring_index(
        alpha_by_folded, target_vocab, related
    )
    add_hits, drop_hits, swap_hits = _build_letter_edit_indexes(
        alpha_by_folded, target_vocab, related
    )
    anagram_hits, reversal_hits = _build_anagram_and_reversal_indexes(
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
    infix_emitted = _emit_compositions(
        artifact,
        'infix_of_set',
        'Containing members of',
        base_pools,
        infix_hits,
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
    anagram_emitted = _emit_compositions(
        artifact,
        'anagram_of_set',
        'Anagrams of',
        base_pools,
        anagram_hits,
        min_targets=min_targets,
    )
    reversal_emitted = _emit_compositions(
        artifact,
        'reversal_of_set',
        'Reversed members of',
        base_pools,
        reversal_hits,
        min_targets=min_targets,
    )
    return {
        'eligible_base_pools': len(base_pools),
        'excluded_transformation_base_pools': skipped_transform,
        'distinct_alpha_targets': len(target_vocab),
        'morphological_exclusions': len(related),
        'min_distinct_targets': min_targets,
        'emitted': {
            'homophone_of_set': homophone_emitted,
            'prefix_of_set': prefix_emitted,
            'suffix_of_set': suffix_emitted,
            'infix_of_set': infix_emitted,
            'letter_add_to_set': add_emitted,
            'letter_drop_to_set': drop_emitted,
            'initial_swap_to_set': swap_emitted,
            'anagram_of_set': anagram_emitted,
            'reversal_of_set': reversal_emitted,
        },
        'policy': 'Derived over concrete/named base pools of size 4..80 (excluding fill-in-the-blank, affix/spelling, phrase, synonym/meaning, and wordplay base categories to prevent multi-step transformations); outer words cannot belong to the base pool or be inflections/attested compounds/derivations of the target; requires >=4 distinct base targets and >=4 case-insensitively distinct outer forms, with target:<word> witnesses on edges.',
    }
