"""English Wiktionary (Kaikki/Wiktextract) lexical pools for core forms."""
from __future__ import annotations

import gzip
import json
import unicodedata
from collections import defaultdict

WIKTIONARY_URL = 'https://en.wiktionary.org/'
WIKTIONARY_VERSION = '2026-10-30'


def _normalize(text):
    return unicodedata.normalize('NFC', text.strip())


def wiktionary_records(archive_path):
    """Stream English Wiktextract JSON records with a lossless line pre-filter."""
    with gzip.open(archive_path, 'rt', encoding='utf-8') as stream:
        for index, line in enumerate(stream):
            if '"lang_code": "en"' not in line and '"lang_code":"en"' not in line:
                continue
            record = json.loads(line)
            if record.get('lang_code') == 'en':
                yield record
            if index and index % 1000000 == 0:
                print(f'Wiktionary lines scanned: {index}', flush=True)


def _record_synonyms(record):
    for item in record.get('synonyms', ()):
        word = item.get('word', '')
        if word and 'Thesaurus:' not in word:
            yield _normalize(word)
    for sense in record.get('senses', ()):
        if sense.get('form_of') or sense.get('alt_of'):
            continue
        for item in sense.get('synonyms', ()):
            word = item.get('word', '')
            if word and 'Thesaurus:' not in word:
                yield _normalize(word)


def wiktionary_pools(artifact, records):
    homonyms = defaultdict(lambda: defaultdict(set))
    english_records = matched_records = 0
    for record in records:
        if record.get('lang_code') != 'en':
            continue
        english_records += 1
        word = _normalize(record.get('word', ''))
        if word not in artifact.forms:
            continue
        matched_records += 1
        etym = record.get('etymology_number')
        if etym is not None and str(etym).strip():
            etym_key = f'wiktionary:{WIKTIONARY_VERSION}:{word}:etym.{str(etym).strip()}'
            for alt in _record_synonyms(record):
                if alt in artifact.forms and alt != word:
                    homonyms[word][alt].add(etym_key)

    homonym_pivots = 0
    for pivot, members in sorted(homonyms.items()):
        all_etyms = {ek for eks in members.values() for ek in eks}
        if len(members) < 2 or len(all_etyms) < 2:
            continue
        # Reject pools where a single etymology already accounts for every member.
        if any(sum(ek in eks for eks in members.values()) == len(members) for ek in all_etyms):
            continue
        homonym_pivots += 1
        artifact.add(
            'homonym',
            f'wiktionary:{WIKTIONARY_VERSION}:{pivot}',
            f'Homonyms of {pivot}',
            members,
            url=WIKTIONARY_URL,
            tag='source:wiktionary_etymology',
        )
    artifact.db.commit()
    return {
        'version': WIKTIONARY_VERSION,
        'english_records_scanned': english_records,
        'core_records_matched': matched_records,
        'homonym_pivots': homonym_pivots,
        'policy': 'English entries in core vocabulary; homonym pools require core alternatives across >=2 distinct numbered Wiktionary etymologies where no single etymology covers the entire pool.',
    }
