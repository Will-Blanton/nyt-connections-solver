"""Connections difficulty-tier mapping, familiarity index, and tile hygiene helpers."""
from __future__ import annotations

import csv
import gzip
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VOCAB_PATH = ROOT / 'data/linguabase/v1_1/vocabulary.core.tsv.gz'

TIER_ORDER = ('yellow', 'green', 'blue', 'purple')

TIERS: dict[str, tuple[str, ...]] = {
    'yellow': (
        'synonym',
        'hyponym',
        'antonym',
        'adjective_similarity',
        'attribute',
        'category',
    ),
    'green': (
        'part_meronym',
        'member_meronym',
        'substance_meronym',
        'part_holonym',
        'member_holonym',
        'substance_holonym',
        'entailment',
        'causation',
        'derivational_relation',
        'pertainym',
        'semantic_frame',
        'colligation',
        'region_domain',
        'category',
    ),
    'blue': (
        'entity_class',
        'instance_hyponym',
        'performed_by',
        'directed_by',
        'created_by',
        'manufactured_by',
        'appears_in',
        'part_of',
        'capital_city',
        'region_domain',
        'polysemy',
        'homonym',
        'compound_left_context',
        'compound_right_context',
    ),
    'purple': (
        'phrase_left_context',
        'phrase_right_context',
        'compound_left_context',
        'compound_right_context',
        'prefix_derivation',
        'suffix_derivation',
        'polysemy',
        'homonym',
        'homophone',
        'rhyme',
        'anagram',
        'orthographic_pattern',
        'homophone_of_set',
        'prefix_of_set',
        'suffix_of_set',
        'infix_of_set',
        'letter_add_to_set',
        'letter_drop_to_set',
        'initial_swap_to_set',
        'anagram_of_set',
        'reversal_of_set',
    ),
}

COMPOSITIONAL_FAMILIES = frozenset({
    'homophone_of_set',
    'prefix_of_set',
    'suffix_of_set',
    'infix_of_set',
    'letter_add_to_set',
    'letter_drop_to_set',
    'initial_swap_to_set',
    'anagram_of_set',
    'reversal_of_set',
})

# Closed-class function words / prepositions that should not appear as board tiles
# (e.g. FrameNet prepositional LUs like "in" evoking Fields).
FUNCTION_WORDS = frozenset({
    'a', 'an', 'the', 'in', 'on', 'at', 'to', 'of', 'for', 'by', 'with', 'from',
    'as', 'into', 'onto', 'upon', 'out', 'up', 'down', 'off', 'over', 'under',
    'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being',
    'do', 'does', 'did', 'has', 'have', 'had',
    'can', 'could', 'will', 'would', 'shall', 'should', 'may', 'might', 'must',
    'and', 'or', 'but', 'if', 'nor', 'so', 'yet', 'though', 'although', 'unless',
    'however', 'either', 'neither', 'also', 'than', 'then', 'while', 'not',
    'very', 'just', 'too',
    'it', 'its', 'he', 'him', 'his', 'she', 'her', 'hers', 'we', 'us', 'our',
    'they', 'them', 'their', 'me', 'my', 'you', 'your',
    'this', 'that', 'these', 'those', 'who', 'whom', 'whose', 'which', 'what',
    'where', 'when', 'why', 'how',
})

# Default familiarity ceilings (Linguabase core_rank, 1 = most familiar).
TIER_MAX_CORE_RANK = {
    'yellow': 50_000,
    'green': 60_000,
    'blue': 100_000,
    'purple': 80_000,
}

# Hidden targets inside compositional Purple pools must also be familiar words.
MAX_COMPOSITIONAL_TARGET_RANK = 30_000

# Minimum Wikipedia sitelinks on individual YAGO Blue member works/entities
# (filters out minor TV guest credits / obscure works under famous pivots).
MIN_BLUE_MEMBER_SITELINKS = 15

DEFAULT_MAX_POOL_DEGREE = 150
UNBOUNDED_POOL_FAMILIES = frozenset({'orthographic_pattern'})

_TOKEN_RE = re.compile(r'[a-z]+')
_STEM_SUFFIXES = (
    'ation', 'iness', 'tion', 'ment', 'ness', 'ings', 'ing', 'ers', 'er',
    'est', 'ery', 'ies', 'ied', 'ity', 'ed', 'es', 'ly', 's', 'y',
)


def is_compositional(relation_type: str) -> bool:
    return relation_type in COMPOSITIONAL_FAMILIES


_SUBJECT_PRONOUNS = frozenset({
    'i', 'you', 'we', 'he', 'she', 'they', 'it',
    "i'm", "i've", "i'll", "i'd", "you're", "we're", "they're", "he's", "she's", "it's",
})


def is_function_word(text: str) -> bool:
    return text.casefold() in FUNCTION_WORDS


def is_pronoun_clause(text: str) -> bool:
    """Reject clause-like multi-word tiles starting with a subject pronoun (e.g. 'I disagree')."""
    if ' ' not in text:
        return False
    first = text.split(' ', 1)[0].casefold()
    return first in _SUBJECT_PRONOUNS


def base_pool_key(relation_key: str) -> str | None:
    """For derived compositional keys ('derived:<family>:<key>'), return '<family>:<key>'."""
    if relation_key.startswith('derived:'):
        return relation_key[len('derived:'):]
    return None


def extract_target_witnesses(tags: list[str] | None) -> tuple[str, ...]:
    if not tags:
        return ()
    return tuple(sorted(t[len('target:'):] for t in tags if t.startswith('target:')))


def extract_max_sitelinks(tags: list[str] | None) -> int | None:
    """Return the highest sitelinks:<N> tag value on an edge, or None if absent."""
    if not tags:
        return None
    best = None
    for t in tags:
        if t.startswith('sitelinks:'):
            try:
                val = int(t[len('sitelinks:'):])
            except ValueError:
                continue
            if best is None or val > best:
                best = val
    return best


def extract_label_pivot(label: str) -> str | None:
    """Extract the named entity/subject pivot from structured relation labels (e.g. 'Works performed by — Athlete (band): ...')."""
    if '—' not in label:
        return None
    tail = label.split('—', 1)[1].strip()
    for sep in (':', '('):
        if sep in tail:
            tail = tail.split(sep, 1)[0].strip()
    return tail.casefold() if tail else None


def is_self_referential(tile: str, label: str) -> bool:
    """Reject tiles that literally repeat the relation's pivot name (e.g. 'athlete' in 'Works performed by — Athlete (band)')."""
    pivot = extract_label_pivot(label)
    if not pivot:
        return False
    return tile.casefold() == pivot


def _rough_stem(token: str) -> str:
    stem = token
    for suffix in _STEM_SUFFIXES:
        if suffix == 'y' and len(stem) >= 2 and stem[-2] in 'aeou':
            continue
        if len(stem) - len(suffix) >= 3 and stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    # Collapse doubled final consonant from inflection (slipping -> slipp -> slip)
    if len(stem) >= 4 and stem[-1] == stem[-2] and stem[-1] not in 'lsz':
        stem = stem[:-1]
    # Strip trailing silent 'e' so drive / driving / drivers align to 'driv'
    if len(stem) >= 4 and stem.endswith('e'):
        stem = stem[:-1]
    return stem


def _content_stems(text: str) -> set[str]:
    tokens = _TOKEN_RE.findall(text.casefold())
    stems = set()
    for tok in tokens:
        if tok in FUNCTION_WORDS or len(tok) < 3:
            continue
        stems.add(_rough_stem(tok))
    return stems


def stem_or_token_collision(word_a: str, word_b: str) -> bool:
    """Detect shared tokens or morphological roots (e.g. driving/drivers, hairy/long-haired, sleepy/sleepiness, potato salad/tuna salad)."""
    a, b = word_a.casefold(), word_b.casefold()
    if a == b:
        return True
    stems_a = _content_stems(a)
    stems_b = _content_stems(b)
    return bool(stems_a and stems_b and (stems_a & stems_b))


class FamiliarityIndex:
    """Linguabase core familiarity lookup (familiarity_score, core_rank)."""

    def __init__(self, scores: dict[str, tuple[float, int]], folded: dict[str, tuple[float, int]]):
        self.scores = scores
        self.folded = folded
        self.ranked_words = sorted(scores.keys(), key=lambda w: scores[w][1])

    @classmethod
    def load(cls, path: Path = DEFAULT_VOCAB_PATH) -> FamiliarityIndex:
        scores: dict[str, tuple[float, int]] = {}
        folded: dict[str, tuple[float, int]] = {}
        with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                if row['in_core'].lower() != 'true':
                    continue
                word = unicodedata.normalize('NFC', row['word'].strip())
                if not word:
                    continue
                raw_score = row['familiarity_score'].strip()
                raw_rank = row['core_rank'].strip()
                if not raw_score or not raw_rank:
                    continue
                score = float(raw_score)
                rank = int(raw_rank)
                scores[word] = (score, rank)
                low = word.casefold()
                if low not in folded or rank < folded[low][1]:
                    folded[low] = (score, rank)
        return cls(scores, folded)

    def get(self, word: str) -> tuple[float, int]:
        entry = self.scores.get(word)
        if entry is not None:
            return entry
        entry = self.folded.get(word.casefold())
        if entry is not None:
            return entry
        return (0.0, 999_999)

    def core_rank(self, word: str) -> int:
        return self.get(word)[1]

    def familiarity_score(self, word: str) -> float:
        return self.get(word)[0]

    def top_seeds(self, max_rank: int = 20_000) -> list[str]:
        return [w for w in self.ranked_words if self.scores[w][1] <= max_rank and not is_function_word(w)]
