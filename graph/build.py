"""Build source-derived lexical pools in a disk-backed import artifact."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import sqlite3
import unicodedata
from collections import defaultdict
from pathlib import Path
from composition import composition_pools
from framenet import framenet_pools
from pronunciation import sound_pools
from wiktionary import wiktionary_pools
from yago import yago_pools

ROOT = Path(__file__).resolve().parents[1]
LINGUABASE_URL = 'https://huggingface.co/datasets/linguabase/linguabase'
WORDNET_URL = 'https://wordnet.princeton.edu/'
ALLOWED_TILE_PUNCT = frozenset({'-', "'", '’', '.', '&', '/'})
DOTTED_INITIALISM_RE = re.compile(r'^(?:[A-Za-z]\.){2,}$')


def normalize(text):
    return unicodedata.normalize('NFC', text.strip())


def is_playable_form(text):
    """Restrict TextualForm vertices to <=2-word Connections-style tile strings."""
    if not text or '  ' in text:
        return False
    tokens = text.split(' ')
    if not (1 <= len(tokens) <= 2):
        return False
    for token in tokens:
        if not token or token[0] == '-' or token[-1] == '-':
            return False
        if not any(ch.isalnum() for ch in token):
            return False
    return all(ch.isalnum() or ch == ' ' or ch in ALLOWED_TILE_PUNCT for ch in text)


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Artifact:
    def __init__(self, path):
        if path.exists():
            raise FileExistsError(f'Use a fresh artifact path: {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript('''
            PRAGMA journal_mode=WAL;
            PRAGMA cache_size=-32768;
            CREATE TABLE forms(text TEXT PRIMARY KEY, rid TEXT) WITHOUT ROWID;
            CREATE TABLE relations(id INTEGER PRIMARY KEY, family TEXT NOT NULL,
                key TEXT NOT NULL, label TEXT NOT NULL, rid TEXT,
                UNIQUE(family,key));
            CREATE TABLE memberships(relation INTEGER NOT NULL, text TEXT NOT NULL,
                senses TEXT NOT NULL, tags TEXT NOT NULL, url TEXT NOT NULL,
                PRIMARY KEY(relation,text)) WITHOUT ROWID;
            CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        ''')
        self.forms = set()
        self.core_phrases = set()

    def add(self, family, key, label, members, *, url, tag, member_tags=None):
        # members maps written forms to supporting source senses, where present.
        members = {text: senses for text, senses in members.items() if text in self.forms}
        if len(members) < 2:
            return
        row = self.db.execute('''INSERT INTO relations(family,key,label) VALUES(?,?,?)
            ON CONFLICT(family,key) DO UPDATE SET label=excluded.label RETURNING id''',
            (family, key, label)).fetchone()
        for text, senses in members.items():
            old = self.db.execute('SELECT senses,tags FROM memberships WHERE relation=? AND text=?',
                                  (row[0], text)).fetchone()
            tags = {tag} | set((member_tags or {}).get(text, ()))
            senses = set(senses)
            if old:
                senses.update(json.loads(old[0]))
                tags.update(json.loads(old[1]))
            self.db.execute('INSERT OR REPLACE INTO memberships VALUES(?,?,?,?,?)',
                            (row[0], text, json.dumps(sorted(senses)), json.dumps(sorted(tags)), url))

    def summary(self):
        return {
            'forms': self.db.execute('SELECT count(*) FROM forms').fetchone()[0],
            'memberships': self.db.execute('SELECT count(*) FROM memberships').fetchone()[0],
            'families': {family: {'relations': n, 'memberships': edges, 'eligible_ge4': eligible}
                for family, n, edges, eligible in self.db.execute('''
                SELECT family,count(*),sum(degree),sum(degree>=4) FROM (
                    SELECT r.family,count(*) degree FROM relations r
                    JOIN memberships m ON m.relation=r.id GROUP BY r.id) GROUP BY family''')},
        }


def vocabulary(artifact, path):
    raw_core = dropped = 0
    raw_admitted = set()
    dotted_aliases = set()
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            text = normalize(row['word'])
            if not text or row['in_core'].lower() != 'true':
                continue
            raw_core += 1
            if ' ' in text:
                artifact.core_phrases.add(text)
            if is_playable_form(text):
                raw_admitted.add(text)
                if DOTTED_INITIALISM_RE.match(text):
                    dotted_aliases.add(text.replace('.', ''))
            else:
                dropped += 1
    added_aliases = dotted_aliases - raw_admitted
    artifact.forms = raw_admitted | dotted_aliases
    artifact.db.executemany('INSERT INTO forms(text) VALUES(?)', ((w,) for w in sorted(artifact.forms)))
    artifact.db.commit()
    return {
        'raw_core_forms': raw_core,
        'admitted_forms': len(artifact.forms),
        'dropped_non_tile_forms': dropped,
        'undotted_initialisms_added': len(added_aliases),
        'policy': '1-2 space-separated tokens; Unicode alphanumerics plus standard tile punctuation (- \' ’ . & /); commas, non-tile symbols and leading/trailing hyphen affixes excluded; dotted initialisms (e.g. D.C.) ensure undotted forms (DC) exist.',
    }


def category_members(raw, forms):
    """Parse literal comma lists, preserving a whole known comma-bearing form."""
    if raw.strip() in {'', '-'}:
        return [], False
    chunks = [normalize(x) for x in raw.split(',')]
    # Recognize punctuation-bearing entries only when the whole field is one
    # known form. General comma-list ambiguity cannot be resolved from this TSV.
    if normalize(raw) in forms:
        return [normalize(raw)], len(chunks) > 1
    return list(dict.fromkeys(w for w in chunks if w in forms)), False


def categories(artifact, path):
    rows = missing = ambiguous = 0
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            rows += 1
            members, ambiguity = category_members(row['members_core'], artifact.forms)
            ambiguous += ambiguity
            missing += row['members_core'].strip() in {'', '-'}
            artifact.add('category', 'linguabase:1.1:' + row['category'], row['category'],
                         {w: [] for w in members}, url=LINGUABASE_URL, tag='source:members_core')
    artifact.db.commit()
    return {'rows': rows, 'empty_core_lists': missing, 'whole_field_comma_forms': ambiguous,
            'parsing': 'Literal comma separation, except whole fields matching a vocabulary form; unmatched members excluded. Commas embedded within longer lists remain ambiguous.'}


def wordnet(artifact, wn):
    version = wn.get_version()
    key = lambda s: f'wordnet:{version}:{s.name()}'
    # Only explicitly written English lemma forms are matched. No stemming or
    # case folding: these would assert senses for distinct forms without evidence.
    def members(senses):
        found = defaultdict(set)
        for sense in senses:
            for lemma in sense.lemma_names():
                text = normalize(lemma.replace('_', ' '))
                if text in artifact.forms:
                    found[text].add(key(sense))
        return found

    def add(family, pivot, senses, label=None):
        descriptions = {
            'synonym': 'Synonyms', 'hyponym': 'Hyponyms', 'instance_hyponym': 'Named instances',
            'part_meronym': 'Parts', 'member_meronym': 'Members', 'substance_meronym': 'Substances',
            'part_holonym': 'Wholes containing this part', 'member_holonym': 'Collections containing this member',
            'substance_holonym': 'Wholes containing this substance', 'attribute': 'Adjective values',
            'adjective_similarity': 'Similar adjectives', 'entailment': 'Verbs entailing',
            'causation': 'Verbs causing', 'topic_domain': 'Terms in topic',
            'region_domain': 'Terms used in region', 'usage_domain': 'Terms in usage domain',
        }
        artifact.add(family, key(pivot), label or f'{descriptions[family]} — {pivot.lemma_names()[0].replace("_", " ")}: {pivot.definition()}',
                     members(senses), url=WORDNET_URL, tag='source:wordnet_direct')

    pivots = defaultdict(list)
    inverse = defaultdict(list)
    for index, synset in enumerate(wn.all_synsets()):
        add('synonym', synset, [synset])
        add('hyponym', synset, synset.hyponyms())
        add('instance_hyponym', synset, synset.instance_hyponyms())
        for name in ('part_meronym', 'member_meronym', 'substance_meronym',
                     'part_holonym', 'member_holonym', 'substance_holonym'):
            add(name, synset, getattr(synset, name + 's')())
        if synset.pos() == 'a':
            add('adjective_similarity', synset, [synset] + [s for s in synset.similar_tos() if s.pos() == 's'])
        if synset.pos() == 'n':
            add('attribute', synset, synset.attributes())
        for family, targets in (
            ('entailment', synset.entailments()), ('causation', synset.causes()),
            ('topic_domain', synset.topic_domains()), ('region_domain', synset.region_domains()),
            ('usage_domain', synset.usage_domains()),
        ):
            for target in targets:
                inverse[family, target].append(synset)
        for lemma in synset.lemmas():
            text = normalize(lemma.name().replace('_', ' '))
            if text in artifact.forms:
                pivots[text].append(synset)
            # Pools share a particular target lemma and sense, preserving the
            # direction of each lexical pointer (e.g. antonyms of that lemma).
            for family, linked in (('antonym', lemma.antonyms()),
                                   ('pertainym', lemma.pertainyms()),
                                   ('derivational_relation', lemma.derivationally_related_forms())):
                for target in linked:
                    inverse[family, target].append(lemma)
        if index % 10000 == 0:
            artifact.db.commit()
            print(f'WordNet synsets processed: {index}', flush=True)
    for (family, target), sources in inverse.items():
        if hasattr(target, 'lemmas'):
            add(family, target, sources)
        else:
            pool = defaultdict(set)
            for source in sources:
                text = normalize(source.name().replace('_', ' '))
                pool[text].add(key(source.synset()))
            target_text = target.name().replace('_', ' ')
            artifact.add(family, key(target.synset()) + ':' + target.name(),
                         f'{family.replace("_", " ")} of {target_text}: {target.synset().definition()}',
                         pool, url=WORDNET_URL, tag='source:wordnet_lemma_pointer')
    for text, senses in pivots.items():
        if len({s.name() for s in senses}) > 1:
            pool = members(senses)
            pool.pop(text, None)
            if len({sense for evidence in pool.values() for sense in evidence}) < 2:
                continue
            artifact.add('polysemy', f'wordnet:{version}:{text}', f'Meanings of {text}',
                         pool, url=WORDNET_URL, tag='source:wordnet_senses')
    artifact.db.commit()
    return version


def phrases_and_spelling(artifact):
    phrases = defaultdict(dict)
    anagrams = defaultdict(dict)
    spelling = defaultdict(dict)
    phrase_sources = artifact.core_phrases or artifact.forms
    for text in sorted(phrase_sources):
        words = text.split(' ')
        if len(words) > 1 and all(words):
            for i in range(1, len(words)):
                left, right = ' '.join(words[:i]), ' '.join(words[i:])
                if right in artifact.forms:
                    phrases['phrase_left_context', left][right] = []
                if left in artifact.forms:
                    phrases['phrase_right_context', right][left] = []
    non_acronym_alpha_folded = {
        text.casefold()
        for text in artifact.forms
        if text.isalpha() and sum(ch.isupper() for ch in text) <= 1
    }
    for text in sorted(artifact.forms):
        # Anagrams preserve all characters except case; phrases and punctuation
        # are excluded rather than silently stripped to manufacture word forms.
        if text.isalpha():
            folded = text.casefold()
            non_acronym = sum(ch.isupper() for ch in text) <= 1
            anagrams[''.join(sorted(folded))][text] = []
            if len(folded) > 1 and folded == folded[::-1]:
                spelling['palindrome'][text] = []
            if non_acronym and len(folded) >= 4 and folded != folded[::-1] and folded[::-1] in non_acronym_alpha_folded:
                spelling['semordnilap'][text] = []
            if len(folded) > 1 and folded[0] == folded[1]:
                spelling['initial_double_letters'][text] = []
            if re.search(r'(.)\1(.)\2', folded):
                spelling['consecutive_double_letters'][text] = []
            if non_acronym and len(folded) >= 5 and len(set(folded)) >= 4 and list(folded) == sorted(folded):
                spelling['alphabetical_letters'][text] = []
            if non_acronym and len(folded) >= 4 and 'y' in folded and not (set(folded) & {'a', 'e', 'i', 'o', 'u'}):
                spelling['y_only_vowels'][text] = []
    for (family, context), pool in phrases.items():
        label = f'{context} ___' if family == 'phrase_left_context' else f'___ {context}'
        artifact.add(family, 'linguabase:1.1:' + context, label, pool,
                     url=LINGUABASE_URL, tag='source:core_phrase')
    for letters, pool in anagrams.items():
        if len({w.casefold() for w in pool}) > 1:
            artifact.add('anagram', letters, f'Anagrams of {letters}', pool,
                         url=LINGUABASE_URL, tag='extraction:exact_letter_multiset')
    for name, pool in spelling.items():
        artifact.add('orthographic_pattern', name, name.replace('_', ' ').capitalize(), pool,
                     url=LINGUABASE_URL, tag='extraction:literal_spelling')
    artifact.db.commit()


def build(path, source_dir, wn, cmu_entries, fn_entries=(), wiki_records=(), yago_source=()):
    artifact = Artifact(path)
    files = {name: source_dir / filename for name, filename in (
        ('vocabulary', 'vocabulary.core.tsv.gz'), ('categories', 'categories.full.tsv.gz'))}
    vocab_report = vocabulary(artifact, files['vocabulary'])
    print(f'Core vocabulary: {len(artifact.forms)} playable forms (from {vocab_report["raw_core_forms"]} raw core entries)', flush=True)
    category_report = categories(artifact, files['categories'])
    version = wordnet(artifact, wn)
    phrases_and_spelling(artifact)
    sound_report = sound_pools(artifact, cmu_entries)
    framenet_report = framenet_pools(artifact, fn_entries)
    wiktionary_report = wiktionary_pools(artifact, wiki_records)
    yago_report = yago_pools(artifact, yago_source)
    composition_report = composition_pools(artifact, wn=wn)
    artifact.db.execute('CREATE INDEX membership_text ON memberships(text)')
    report = artifact.summary() | {'wordnet_version': version, 'vocabulary': vocab_report, 'categories': category_report,
        'pronunciation': sound_report, 'framenet': framenet_report,
        'wiktionary': wiktionary_report, 'yago': yago_report, 'composition': composition_report,
        'sources': {name: {'path': str(p.relative_to(ROOT)), 'sha256': checksum(p)} for name, p in files.items()},
        'wordnet_sha256': checksum(ROOT / 'data/nltk_data/corpora/wordnet.zip'),
        'cmudict_sha256': checksum(ROOT / 'data/nltk_data/corpora/cmudict.zip'),
        'framenet_sha256': checksum(ROOT / 'data/nltk_data/corpora/framenet_v17.zip'),
        'wiktionary_sha256': checksum(ROOT / 'data/wiktionary/raw-wiktextract-data.jsonl.gz'),
        'yago_sha256': checksum(ROOT / 'data/yago/yago-4.6-facts.zip'),
        'pipeline_sha256': {p.name: checksum(p) for p in sorted((ROOT / 'graph').glob('*.py'))},
        'schema_sha256': {p.name: checksum(p) for p in sorted((ROOT / 'schema/arcadedb').glob('*.sql'))},
        'identity': 'NFC, trim, English, <=2-word tile-filtered case-sensitive vertices (commas/non-tile punctuation excluded; dotted initialisms paired with undotted forms; CMUdict and YAGO entity titles matched case-insensitively to existing vertices with source witnesses on edges); minimum two distinct forms per relation',
        'scope': 'Linguabase core vocabulary/categories; WordNet pointers; phrase and spelling pools; CMUdict rhyme, homophone and alliteration; FrameNet 1.7 semantic frames and syntactic colligations; Wiktionary sense synonyms, en:* topical categories, etymological homonyms, preposition colligations, closed/hyphenated compounds and prefix/suffix derivations; YAGO 4.6 Wikipedia-backed encyclopedic classes, capital cities and role pools; derived compositional pools. No model inference.'}
    artifact.db.execute('INSERT INTO metadata VALUES(?,?)', ('build', json.dumps(report)))
    artifact.db.commit()
    artifact.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    artifact.db.close()
    path.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
