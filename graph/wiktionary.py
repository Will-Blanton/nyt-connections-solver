"""English Wiktionary (Kaikki/Wiktextract) lexical pools for core forms."""
from __future__ import annotations

import gzip
import json
import re
import unicodedata
from collections import defaultdict

WIKTIONARY_URL = 'https://en.wiktionary.org/'
WIKTIONARY_VERSION = '2026-10-30'
ENGLISH_PREPOSITIONS = frozenset({
    'about', 'above', 'across', 'after', 'against', 'along', 'amid', 'among',
    'around', 'as', 'at', 'before', 'behind', 'below', 'beneath', 'beside',
    'between', 'beyond', 'by', 'down', 'during', 'except', 'for', 'from',
    'in', 'inside', 'into', 'like', 'near', 'of', 'off', 'off of', 'on',
    'onto', 'out', 'out of', 'outside', 'over', 'past', 'round', 'since',
    'through', 'throughout', 'to', 'toward', 'towards', 'under', 'underneath',
    'until', 'unto', 'up', 'upon', 'via', 'with', 'within', 'without',
})
WITH_PREP_RE = re.compile(r'^with\s+["“\'‘]?([A-Za-z]+(?:\s+of)?)["”\'’]?$', re.IGNORECASE)
MORPHOLOGY_TEMPLATES = frozenset({
    'compound', 'com', 'affix', 'af', 'prefix', 'pre', 'suffix', 'suf',
})
EXCLUDED_TOPIC_SUBSTRINGS = (
    'all topics', 'list of sets', 'terms with', 'entries with',
    'pages with', 'lemmas', 'requests for', 'undefined derivations',
)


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


def _sense_colligations(sense):
    """Extract governed prepositions from +obj/+preposition templates and strict sense labels."""
    if sense.get('form_of') or sense.get('alt_of'):
        return
    sids = [
        f'wiktionary:{WIKTIONARY_VERSION}:senseid.{_normalize(str(sid))}'
        for sid in sense.get('senseid', ())
        if str(sid).strip()
    ]
    for tmpl in sense.get('info_templates', ()):
        if tmpl.get('name') not in {'+obj', '+preposition'}:
            continue
        args = tmpl.get('args', {})
        if args.get('1') != 'en':
            continue
        for key in sorted((k for k in args if k.isdigit() and int(k) >= 2), key=int):
            cleaned = re.sub(r'<[^>]*>', '', args[key])
            for chunk in cleaned.split('/'):
                token = chunk.strip()
                if '(' in token or ')' in token:
                    # Exclude syntactic markers like :to(inf) or :that(clause).
                    continue
                token = ' '.join(token.lstrip(':').split()).casefold()
                if token in ENGLISH_PREPOSITIONS:
                    yield token, sids, 'extraction:info_template_obj'
    for raw_tag in sense.get('raw_tags', ()):
        match = WITH_PREP_RE.match(raw_tag.strip())
        if match:
            token = ' '.join(match.group(1).split()).casefold()
            if token in ENGLISH_PREPOSITIONS:
                yield token, sids, 'extraction:sense_label_with'


def _record_morphology(record, word, forms):
    """Yield attested, surface-transparent binary compounds and affix derivations."""
    for tmpl in record.get('etymology_templates', ()):
        name = tmpl.get('name')
        args = tmpl.get('args', {})
        if name not in MORPHOLOGY_TEMPLATES or args.get('1') != 'en':
            continue
        pos_keys = sorted((k for k in args if k.isdigit() and int(k) >= 2), key=int)
        parts = [
            _normalize(re.sub(r'<[^>]*>', '', args[k]))
            for k in pos_keys
        ]
        # Strip empty slots and bound interfixes like -s- or -o-.
        parts = [p for p in parts if p and not (p.startswith('-') and p.endswith('-'))]
        if len(parts) != 2:
            continue
        left, right = parts
        if name in {'prefix', 'pre'} and not left.endswith('-'):
            left = left + '-'
        if name in {'suffix', 'suf'} and not right.startswith('-'):
            right = '-' + right

        folded_word = word.casefold()
        if (name not in {'compound', 'com'}
                and left.endswith('-') and not left.startswith('-')
                and not right.startswith('-') and not right.endswith('-')):
            stem = left[:-1]
            if (stem.isalpha() and right in forms and right != word
                    and folded_word in {(stem + right).casefold(), (stem + '-' + right).casefold()}):
                yield 'prefix_derivation', left, f'{left}___', right, f'derived:wiktionary:{word}'
        elif (name not in {'compound', 'com'}
                and right.startswith('-') and not right.endswith('-')
                and not left.startswith('-') and not left.endswith('-')):
            stem = right[1:]
            if (stem.isalpha() and left in forms and left != word
                    and folded_word in {(left + stem).casefold(), (left + '-' + stem).casefold()}):
                yield 'suffix_derivation', right, f'___{right}', left, f'derived:wiktionary:{word}'
        elif (name in {'compound', 'com', 'affix', 'af'}
                and not left.startswith('-') and not left.endswith('-')
                and not right.startswith('-') and not right.endswith('-')):
            if (left in forms and right in forms and left != word and right != word
                    and folded_word in {(left + right).casefold(), (left + '-' + right).casefold()}):
                witness = f'compound:wiktionary:{word}'
                yield 'compound_left_context', left, f'{left}___', right, witness
                yield 'compound_right_context', right, f'___{right}', left, witness


def _valid_topic_category(raw_cat):
    if not raw_cat.startswith('en:'):
        return None
    topic = _normalize(raw_cat[3:])
    if not topic:
        return None
    lowered = topic.casefold()
    if any(bad in lowered for bad in EXCLUDED_TOPIC_SUBSTRINGS):
        return None
    return topic


def wiktionary_pools(artifact, records):
    homonyms = defaultdict(lambda: defaultdict(set))
    colligations = defaultdict(lambda: defaultdict(set))
    colligation_tags = defaultdict(lambda: defaultdict(set))
    morphology = defaultdict(lambda: defaultdict(set))
    morphology_labels = {}
    topics = defaultdict(lambda: defaultdict(set))
    sense_ordinals = defaultdict(int)
    seen_sense_synsets = set()
    sense_synonym_pools = 0
    english_records = matched_records = 0
    for record in records:
        if record.get('lang_code') != 'en':
            continue
        english_records += 1
        word = _normalize(record.get('word', ''))
        if word not in artifact.forms:
            continue
        matched_records += 1
        pos = _normalize(str(record.get('pos') or 'term'))
        etym = record.get('etymology_number')
        etym_tag = str(etym).strip() if etym is not None and str(etym).strip() else '1'
        if etym is not None and str(etym).strip():
            etym_key = f'wiktionary:{WIKTIONARY_VERSION}:{word}:etym.{etym_tag}'
            for alt in _record_synonyms(record):
                if alt in artifact.forms and alt != word:
                    homonyms[word][alt].add(etym_key)

        senses = record.get('senses', ())
        has_lexical_sense = False
        for sense in senses:
            if not (sense.get('form_of') or sense.get('alt_of')):
                has_lexical_sense = True
                sense_ordinals[word, etym_tag, pos] += 1
                ord_num = sense_ordinals[word, etym_tag, pos]
                sense_key = f'wiktionary:{WIKTIONARY_VERSION}:{word}:{etym_tag}:{pos}.{ord_num}'
                syns = {word}
                for item in sense.get('synonyms', ()):
                    raw_syn = item.get('word', '')
                    if raw_syn and 'Thesaurus:' not in raw_syn:
                        norm_syn = _normalize(raw_syn)
                        if norm_syn in artifact.forms:
                            syns.add(norm_syn)
                if len(syns) >= 2:
                    dedup_key = (word, pos, frozenset(syns))
                    if dedup_key not in seen_sense_synsets:
                        seen_sense_synsets.add(dedup_key)
                        glosses = sense.get('glosses') or ()
                        gloss = _normalize(glosses[0]) if glosses else ''
                        label = f'Synonyms — {word} ({pos}): {gloss}' if gloss else f'Synonyms — {word} ({pos})'
                        artifact.add(
                            'synonym',
                            sense_key,
                            label,
                            {member: [sense_key] for member in syns},
                            url=WIKTIONARY_URL,
                            tag='source:wiktionary_sense',
                        )
                        sense_synonym_pools += 1
                        if sense_synonym_pools % 10000 == 0:
                            artifact.db.commit()

                sids = [
                    f'wiktionary:{WIKTIONARY_VERSION}:senseid.{_normalize(str(sid))}'
                    for sid in sense.get('senseid', ())
                    if str(sid).strip()
                ]
                for raw_cat in sense.get('categories', ()):
                    topic = _valid_topic_category(raw_cat)
                    if topic:
                        topics[topic][word].update(sids)

            for prep, sids, witness_tag in _sense_colligations(sense):
                colligations[prep][word].update(sids)
                colligation_tags[prep][word].add(witness_tag)

        if has_lexical_sense or not senses:
            for raw_cat in record.get('categories', ()):
                topic = _valid_topic_category(raw_cat)
                if topic:
                    topics[topic][word].update(())

        for family, pivot, label, member, witness_tag in _record_morphology(record, word, artifact.forms):
            morphology[family, pivot][member].add(witness_tag)
            morphology_labels[family, pivot] = label

    seen_sense_synsets.clear()
    sense_ordinals.clear()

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
    for prep, members in sorted(colligations.items()):
        artifact.add(
            'colligation',
            f'wiktionary:{WIKTIONARY_VERSION}:prep:{prep}',
            f'Colligation — governed preposition "{prep}"',
            members,
            url=WIKTIONARY_URL,
            tag='source:wiktionary_colligation',
            member_tags=colligation_tags[prep],
        )
    for (family, pivot), member_tags in sorted(morphology.items()):
        artifact.add(
            family,
            f'wiktionary:{WIKTIONARY_VERSION}:{pivot}',
            morphology_labels[family, pivot],
            {member: [] for member in member_tags},
            url=WIKTIONARY_URL,
            tag='source:wiktionary_morphology',
            member_tags=member_tags,
        )
    for topic, members in sorted(topics.items()):
        artifact.add(
            'category',
            f'wiktionary:{WIKTIONARY_VERSION}:en:{topic}',
            topic,
            members,
            url=WIKTIONARY_URL,
            tag='source:wiktionary_category',
        )
    artifact.db.commit()
    return {
        'version': WIKTIONARY_VERSION,
        'english_records_scanned': english_records,
        'core_records_matched': matched_records,
        'sense_synonym_pools': sense_synonym_pools,
        'topical_categories': len(topics),
        'homonym_pivots': homonym_pivots,
        'preposition_colligations': len(colligations),
        'morphology_candidates': len(morphology),
        'policy': 'English entries in core vocabulary; sense-level synonym pools (deduplicated per headword/POS); en:* topical categories (maintenance categories excluded); homonym pools across >=2 distinct numbered etymologies; governed-preposition colligations; surface-transparent closed/hyphenated compounds and bound prefix/suffix derivations.',
    }
