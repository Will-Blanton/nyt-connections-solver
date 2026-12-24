"""YAGO 4.6 Wikipedia-backed encyclopedic pools for core vocabulary forms."""
from __future__ import annotations

import re
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path

YAGO_URL = 'https://yago-knowledge.org/'
YAGO_VERSION = '4.6'
MIN_ENTITY_SITELINKS = 50
MIN_ROLE_MEMBER_SITELINKS = 10
DISAMBIG_SUFFIX_RE = re.compile(r'\s+\([^()]+\)$')
UNICODE_ESCAPE_RE = re.compile(r'\\u([0-9A-Fa-f]{4})|\\U([0-9A-Fa-f]{8})')
SITELINKS_RE = re.compile(r'"(\d+)"')

UPPER_ONTOLOGY_CLASSES = frozenset({
    'schema:Thing', 'schema:Person', 'schema:Taxon', 'schema:Place',
    'schema:Organization', 'schema:CreativeWork', 'schema:Event',
    'schema:Product', 'schema:Intangible', 'schema:BioChemEntity',
    'rdfs:Class', 'owl:Thing',
})

PREDICATE_SPECS = {
    b'rdf:type': ('entity_class', 'type', 'Entity class'),
    b'schema:performer': ('performed_by', 'performer', 'Works performed by'),
    b'schema:director': ('directed_by', 'director', 'Directed by'),
    b'yago:creator': ('created_by', 'creator', 'Created by'),
    b'schema:musicBy': ('created_by', 'musicBy', 'Music by'),
    b'schema:lyricist': ('created_by', 'lyricist', 'Lyrics by'),
    b'schema:illustrator': ('created_by', 'illustrator', 'Illustrated by'),
    b'schema:productionCompany': ('produced_by', 'productionCompany', 'Produced by'),
    b'schema:publisher': ('produced_by', 'publisher', 'Published by'),
    b'schema:manufacturer': ('manufactured_by', 'manufacturer', 'Manufactured by'),
    b'yago:appearsIn': ('appears_in', 'appearsIn', 'Appears in'),
    b'yago:partOf': ('part_of', 'partOf', 'Part of'),
    b'schema:memberOf': ('member_of', 'memberOf', 'Member of'),
    b'yago:playsIn': ('member_of', 'playsIn', 'Plays in'),
}
TARGET_PREDICATES = frozenset(PREDICATE_SPECS)


def _normalize(text):
    return unicodedata.normalize('NFC', text.strip())


def _unescape_turtle(raw):
    if '\\' not in raw:
        return raw
    raw = UNICODE_ESCAPE_RE.sub(
        lambda m: chr(int(m.group(1) or m.group(2), 16)),
        raw,
    )
    return (
        raw.replace(r'\"', '"')
        .replace(r'\t', '\t')
        .replace(r'\n', '\n')
        .replace(r'\\', '\\')
    )


def _parse_lang_literal(obj_str):
    if obj_str.endswith('@en'):
        lang, lit = 'en', obj_str[:-3]
    elif obj_str.endswith('@mul'):
        lang, lit = 'mul', obj_str[:-4]
    else:
        return None, None
    if len(lit) >= 2 and lit[0] == '"' and lit[-1] == '"':
        return lang, _normalize(_unescape_turtle(lit[1:-1]))
    return None, None


def _humanize_uri(uri):
    slug = uri.split(':', 1)[-1]
    slug = re.sub(r'_u([0-9A-Fa-f]{4})_', lambda m: chr(int(m.group(1), 16)), slug)
    slug = re.sub(r'_Q\d+$', '', slug)
    return _normalize(slug.replace('_', ' '))


def _is_character_class(class_uri):
    lowered = class_uri.casefold()
    return 'fictional' in lowered or 'character' in lowered


def _iter_ttl_lines(source):
    """Stream raw UTF-8 byte lines from yago-4.6-facts.zip using 8 MiB chunks."""
    if isinstance(source, (str, Path)):
        with zipfile.ZipFile(source) as archive:
            names = [n for n in archive.namelist() if n.endswith('.ttl')]
            if not names:
                return
            with archive.open(names[0]) as stream:
                carry = b''
                while chunk := stream.read(8 * 1024 * 1024):
                    parts = (carry + chunk).split(b'\n')
                    carry = parts.pop()
                    for line in parts:
                        yield line.rstrip(b'\r')
                if carry:
                    yield carry.rstrip(b'\r')
    else:
        for line in source:
            yield (line.encode('utf-8') if isinstance(line, str) else line).rstrip(b'\r\n')


def yago_pools(
    artifact,
    source,
    *,
    min_entity_sitelinks=MIN_ENTITY_SITELINKS,
    min_role_member_sitelinks=MIN_ROLE_MEMBER_SITELINKS,
):
    core_by_folded = defaultdict(list)
    for text in artifact.forms:
        # Exclude trailing-dot abbreviations/honorifics (e.g. 'Mr.', 'Dr.') from YAGO entity matching.
        if text.endswith('.'):
            continue
        core_by_folded[text.casefold()].append(text)

    # Pass 1: identify Wikipedia-backed YAGO entities whose stripped English
    # title (or schema:familyName surname for people) matches an existing core
    # vocabulary form (no leading-"The" stripping), recovering comma-qualified
    # place names ("Lincoln, Nebraska"@en + "Lincoln"@mul), and collect
    # yago:siteLinks notability counts and raw (polity, city) capital links.
    subj_folded = {}
    family_name_folded = {}
    sitelinks = {}
    has_en_label = set()
    mul_folded = {}
    pending_comma_en = {}
    disambig_subjects = set()
    raw_capitals = []
    min_tracked_sitelinks = min(min_entity_sitelinks, min_role_member_sitelinks)
    for raw in _iter_ttl_lines(source):
        if b'_generic_instance' in raw:
            continue
        if b'\tyago:siteLinks\t' in raw:
            cols = raw.decode('utf-8', 'ignore').split('\t')
            if len(cols) >= 3:
                m = SITELINKS_RE.search(cols[2])
                if m:
                    count = int(m.group(1))
                    if count >= min_tracked_sitelinks:
                        sitelinks[cols[0].strip().encode('utf-8')] = count
            continue
        if b'\tschema:familyName\t' in raw:
            cols = raw.decode('utf-8', 'ignore').split('\t')
            if len(cols) >= 3:
                val = cols[2].strip().rstrip(' .').strip('"')
                val = _normalize(_unescape_turtle(re.sub(r'_surname$', '', val).replace('_', ' ')))
                if val and ' ' not in val and val.casefold() in core_by_folded:
                    family_name_folded[cols[0].strip().encode('utf-8')] = val.casefold()
            continue
        if b'\tyago:capital\t' in raw:
            cols = raw.decode('utf-8', 'ignore').split('\t')
            if len(cols) >= 3:
                pol_b = cols[0].strip().encode('utf-8')
                city_b = cols[2].strip().rstrip(' .').encode('utf-8')
                if pol_b and city_b.startswith((b'yago:', b'schema:')):
                    raw_capitals.append((pol_b, city_b))
            continue
        if b'\trdfs:label\t' not in raw:
            continue
        if not (raw.endswith(b'@en\t.') or raw.endswith(b'@mul\t.')
                or raw.endswith(b'@en .') or raw.endswith(b'@mul .')):
            continue
        cols = raw.decode('utf-8', 'ignore').split('\t')
        if len(cols) < 3:
            continue
        subj_b = cols[0].strip().encode('utf-8')
        obj_str = cols[2].strip()
        if obj_str.endswith(' .'):
            obj_str = obj_str[:-2].strip()
        lang, label = _parse_lang_literal(obj_str)
        if not label:
            continue
        if '(disambiguation)' in label.casefold():
            disambig_subjects.add(subj_b)
            subj_folded.pop(subj_b, None)
            continue
        if subj_b in disambig_subjects:
            continue
        clean = _normalize(DISAMBIG_SUFFIX_RE.sub('', label))
        folded = clean.casefold()
        if lang == 'mul':
            if folded in core_by_folded:
                mul_folded[subj_b] = folded
                if subj_b not in has_en_label or pending_comma_en.get(subj_b) == folded:
                    subj_folded[subj_b] = folded
        elif lang == 'en':
            has_en_label.add(subj_b)
            if folded in core_by_folded:
                subj_folded[subj_b] = folded
            elif ', ' in clean:
                comma_prefix = _normalize(clean.split(', ', 1)[0]).casefold()
                if mul_folded.get(subj_b) == comma_prefix:
                    subj_folded[subj_b] = comma_prefix
                else:
                    subj_folded.pop(subj_b, None)
                    if comma_prefix in core_by_folded:
                        pending_comma_en[subj_b] = comma_prefix
            else:
                subj_folded.pop(subj_b, None)

    # Prefer structured core-matched surnames for people (e.g. 'McCartney', 'Franklin')
    # over full 'First Last' names so person pools stay Connections-style tiles.
    for subj_b, sur_folded in family_name_folded.items():
        if subj_b not in disambig_subjects:
            subj_folded[subj_b] = sur_folded
    family_name_folded.clear()

    if min_role_member_sitelinks > 0:
        subj_folded = {
            subj_b: folded
            for subj_b, folded in subj_folded.items()
            if sitelinks.get(subj_b, 0) >= min_role_member_sitelinks
        }

    has_en_label.clear()
    mul_folded.clear()
    pending_comma_en.clear()
    disambig_subjects.clear()

    polity_capitals = defaultdict(set)
    for pol_b, city_b in raw_capitals:
        if city_b in subj_folded and sitelinks.get(city_b, 0) >= min_entity_sitelinks:
            polity_capitals[pol_b].add(city_b)
    raw_capitals.clear()

    # Pass 2: stream target encyclopedic edges for matched core subjects,
    # collect polity rdf:type classes for capital_city grouping, and detect
    # fictional-character subjects so actor roles stay separate from works.
    raw_edges = defaultdict(lambda: defaultdict(set))
    polity_types = defaultdict(set)
    character_subjects = set()
    for raw in _iter_ttl_lines(source):
        tab1 = raw.find(b'\t')
        if tab1 <= 0:
            continue
        subj_b = raw[:tab1]
        in_core = subj_b in subj_folded
        in_polity = subj_b in polity_capitals
        if not in_core and not in_polity:
            continue
        tab2 = raw.find(b'\t', tab1 + 1)
        if tab2 <= tab1:
            continue
        pred_b = raw[tab1 + 1:tab2]
        if pred_b not in TARGET_PREDICATES:
            continue
        if not in_core and pred_b != b'rdf:type':
            continue
        tab3 = raw.find(b'\t', tab2 + 1)
        obj_b = raw[tab2 + 1:tab3] if tab3 > tab2 else raw[tab2 + 1:]
        obj_b = obj_b.rstrip(b' .\t')
        if not obj_b or obj_b.endswith(b'_generic_instance'):
            continue
        if not obj_b.startswith((b'yago:', b'schema:')):
            continue
        obj_uri = obj_b.decode('utf-8', 'ignore')
        if pred_b == b'rdf:type':
            if in_core and _is_character_class(obj_uri):
                character_subjects.add(subj_b)
            if obj_uri in UPPER_ONTOLOGY_CLASSES or 'disambiguation' in obj_uri.casefold():
                continue
            if in_polity:
                polity_types[subj_b].add(obj_b)
        if in_core:
            if pred_b == b'rdf:type':
                if sitelinks.get(subj_b, 0) < min_entity_sitelinks:
                    continue
            else:
                if sitelinks.get(obj_b, 0) < min_entity_sitelinks:
                    continue
            raw_edges[pred_b, obj_b][subj_b].add(subj_folded[subj_b])

    # Partition schema:performer into creative-work performers vs character portrayals,
    # build capital_city pools grouped by polity class and multi-capital polities,
    # and retain only pools backed by >=2 distinct YAGO entities and >=2 distinct folded forms.
    surviving = {}
    needed_pivots = set()
    for (pred_b, obj_b), subj_map in raw_edges.items():
        family, role_key, title_prefix = PREDICATE_SPECS[pred_b]
        if pred_b == b'schema:performer':
            buckets = [
                (role_key, title_prefix, {s: f for s, f in subj_map.items() if s not in character_subjects}),
                ('character_performer', 'Characters portrayed by', {s: f for s, f in subj_map.items() if s in character_subjects}),
            ]
        else:
            buckets = [(role_key, title_prefix, subj_map)]
        for r_key, prefix, bucket in buckets:
            if len(bucket) < 2:
                continue
            folded_set = {f for folds in bucket.values() for f in folds}
            if len(folded_set) < 2:
                continue
            surviving[family, r_key, obj_b] = (prefix, bucket)
            needed_pivots.add(obj_b)

    capitals_by_type = defaultdict(lambda: defaultdict(set))
    for pol_b, cities in polity_capitals.items():
        for cls_b in polity_types.get(pol_b, ()):
            for city_b in cities:
                capitals_by_type[cls_b][city_b].add(subj_folded[city_b])
        if len(cities) >= 2:
            bucket = {city_b: {subj_folded[city_b]} for city_b in cities}
            if len({f for folds in bucket.values() for f in folds}) >= 2:
                surviving['capital_city', 'capital_of_polity', pol_b] = ('Capitals of', bucket)
                needed_pivots.add(pol_b)
    for cls_b, bucket in capitals_by_type.items():
        if len(bucket) >= 2 and len({f for folds in bucket.values() for f in folds}) >= 2:
            surviving['capital_city', 'capital_of_type', cls_b] = ('Capitals of', bucket)
            needed_pivots.add(cls_b)

    raw_edges.clear()
    polity_capitals.clear()
    polity_types.clear()
    capitals_by_type.clear()
    character_subjects.clear()

    # Pass 3: collect official English labels and glosses only for surviving pivots.
    pivot_labels = {}
    pivot_en = set()
    pivot_comments = {}
    if needed_pivots:
        for raw in _iter_ttl_lines(source):
            tab1 = raw.find(b'\t')
            if tab1 <= 0:
                continue
            subj_b = raw[:tab1]
            if subj_b not in needed_pivots:
                continue
            if b'\trdfs:label\t' in raw:
                cols = raw.decode('utf-8', 'ignore').split('\t')
                if len(cols) >= 3:
                    obj_str = cols[2].strip()
                    if obj_str.endswith(' .'):
                        obj_str = obj_str[:-2].strip()
                    lang, val = _parse_lang_literal(obj_str)
                    if val and (lang == 'en' or subj_b not in pivot_en):
                        pivot_labels[subj_b] = val
                        if lang == 'en':
                            pivot_en.add(subj_b)
            elif b'\trdfs:comment\t' in raw and raw.endswith((b'@en\t.', b'@en .')):
                cols = raw.decode('utf-8', 'ignore').split('\t')
                if len(cols) >= 3:
                    obj_str = cols[2].strip()
                    if obj_str.endswith(' .'):
                        obj_str = obj_str[:-2].strip()
                    lang, val = _parse_lang_literal(obj_str)
                    if lang == 'en' and val:
                        pivot_comments[subj_b] = val

    emitted_by_family = defaultdict(int)
    for (family, role_key, obj_b), (prefix, bucket) in sorted(
        surviving.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])
    ):
        obj_uri = obj_b.decode('utf-8', 'ignore')
        pivot_name = pivot_labels.get(obj_b) or _humanize_uri(obj_uri)
        comment = pivot_comments.get(obj_b)
        label = f'{prefix} — {pivot_name}: {comment}' if comment else f'{prefix} — {pivot_name}'
        member_tags = defaultdict(set)
        for subj_b, folds in bucket.items():
            subj_slug = subj_b.decode('utf-8', 'ignore').split(':', 1)[-1]
            witness = f'entity:yago:{YAGO_VERSION}:{subj_slug}'
            sl_count = sitelinks.get(subj_b)
            sl_tag = f'sitelinks:{sl_count}' if sl_count is not None else None
            for folded in folds:
                for form in core_by_folded[folded]:
                    member_tags[form].add(witness)
                    if sl_tag:
                        member_tags[form].add(sl_tag)
        if len({form.casefold() for form in member_tags}) < 2:
            continue
        emitted_by_family[family] += 1
        artifact.add(
            family,
            f'yago:{YAGO_VERSION}:{role_key}:{obj_uri}',
            label,
            {form: [] for form in member_tags},
            url=YAGO_URL,
            tag='source:yago_facts',
            member_tags=member_tags,
        )
    artifact.db.commit()
    return {
        'version': YAGO_VERSION,
        'min_entity_sitelinks': min_entity_sitelinks,
        'min_role_member_sitelinks': min_role_member_sitelinks,
        'matched_yago_entities': len(subj_folded),
        'emitted_relations': dict(sorted(emitted_by_family.items())),
        'policy': f'Wikipedia-backed YAGO 4.6 entities filtered by yago:siteLinks (>={min_entity_sitelinks} for entity_class, capital_city, and role pivots; >={min_role_member_sitelinks} for role work/member entities); people with schema:familyName match their core surname when already in vocabulary; trailing-dot abbreviations (Mr., Dr.) excluded; trailing parenthetical disambiguators stripped (no leading-"The " stripping); character portrayals separated from creative-work performers; >=2 distinct YAGO entities and >=2 case-insensitively distinct core forms per pool, with entity and sitelinks:<N> tags.',
    }
