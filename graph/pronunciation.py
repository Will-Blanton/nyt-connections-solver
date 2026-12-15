"""CMUdict pronunciation pools for the existing textual-form vocabulary."""
import re
from collections import defaultdict

CMU_URL = 'http://www.speech.cs.cmu.edu/cgi-bin/cmudict'


def sound_pools(artifact, entries):
    # CMUdict lowercases written keys. Keep distinct core forms on separate
    # vertices, while matching case-insensitively to the dictionary entry.
    vocabulary = defaultdict(list)
    for text in artifact.forms:
        if text.isalpha():
            vocabulary[text.casefold()].append(text)
    pools = defaultdict(lambda: defaultdict(set))
    matched = set()
    for word, phones in entries:
        forms = vocabulary.get(word.casefold(), ())
        if not forms or not phones:
            continue
        phones = tuple(phones)
        clean = tuple(re.sub(r'[012]$', '', p) for p in phones)
        witness = 'pronunciation:cmudict:' + '-'.join(phones)
        matched.update(forms)
        for form in forms:
            pools['homophone', clean][form].add(witness)
        # Last primary stress anchors the rhyme; if absent, last secondary.
        primary = [i for i, phone in enumerate(phones) if phone.endswith('1')]
        secondary = [i for i, phone in enumerate(phones) if phone.endswith('2')]
        if primary or secondary:
            rhyme = clean[(primary or secondary)[-1]:]
            for form in forms:
                pools['rhyme', rhyme][form].add(witness)
        # Alliteration is shared initial consonant SOUND, not spelling. Vowel
        # onsets are excluded: unrelated vowels do not alliterate by default.
        if not phones[0][-1].isdigit():
            for form in forms:
                pools['alliteration', (clean[0],)][form].add(witness)
    for (family, phones), members in sorted(pools.items()):
        if len({form.casefold() for form in members}) < 2:
            continue
        key = 'cmudict:0.7a:' + '-'.join(phones)
        label = f'{family.capitalize()} — {" ".join(phones)}'
        artifact.add(family, key, label, {form: [] for form in members}, url=CMU_URL,
                     tag='source:cmudict', member_tags=members)
    artifact.db.commit()
    return {'matched_core_forms': len(matched),
            'policy': 'Exact single-token spelling matched case-insensitively; all dictionary pronunciations; ARPAbet stress retained on edges; no inferred multiword pronunciations.'}
