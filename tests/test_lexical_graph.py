"""Checks on source direction, sense boundaries, and lexical identity."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'graph'))
from build import Artifact, category_members, is_playable_form, normalize, phrases_and_spelling, vocabulary, wordnet
from arcade import database_name, stable_id, validate_artifact
from composition import composition_pools
from framenet import framenet_entries, framenet_pools
from pronunciation import sound_pools
from wiktionary import wiktionary_pools
from yago import yago_pools


class Sense:
    def __init__(self, name, words, pos='n'):
        self.ident, self.words, self.part_of_speech = name, words, pos
        self.links = {}

    def name(self):
        return self.ident

    def lemma_names(self):
        return self.words

    def lemmas(self):
        return [Lemma(w, self) for w in self.words]

    def pos(self):
        return self.part_of_speech

    def definition(self):
        return 'test definition ' + self.ident

    def __getattr__(self, name):
        return lambda: self.links.get(name, [])


class Lemma:
    def __init__(self, text, sense):
        self.text, self.sense = text, sense

    def name(self):
        return self.text

    def synset(self):
        return self.sense

    def __getattr__(self, name):
        return lambda: []


class Corpus:
    def __init__(self, senses):
        self.senses = senses

    def get_version(self):
        return 'test'

    def all_synsets(self):
        return iter(self.senses)


def artifact(tmp_path, words):
    a = Artifact(tmp_path / 'artifact.sqlite')
    a.forms = set(words)
    a.db.executemany('INSERT INTO forms(text) VALUES(?)', ((w,) for w in words))
    return a


def pools(a, family):
    return {key: {w for w, in a.db.execute('SELECT text FROM memberships WHERE relation=?', (ident,))}
            for ident, key in a.db.execute('SELECT id,key FROM relations WHERE family=?', (family,))}


def test_explicit_direction_and_case(tmp_path):
    whole = Sense('vehicle.n.01', ['vehicle'])
    child1, child2 = Sense('car.n.01', ['car']), Sense('bus.n.01', ['bus'])
    wheel = Sense('wheel.n.01', ['wheel', 'round_part'])
    whole.links = {'hyponyms': [child1, child2], 'part_meronyms': [wheel]}
    wheel.links = {'part_holonyms': [child1, child2]}
    a = artifact(tmp_path, ['vehicle', 'car', 'bus', 'wheel', 'round part', 'Wheel'])
    wordnet(a, Corpus([whole, child1, child2, wheel]))
    assert pools(a, 'hyponym')['wordnet:test:vehicle.n.01'] == {'car', 'bus'}
    assert pools(a, 'part_meronym')['wordnet:test:vehicle.n.01'] == {'wheel', 'round part'}
    assert pools(a, 'part_holonym')['wordnet:test:wheel.n.01'] == {'car', 'bus'}
    assert pools(a, 'synonym')['wordnet:test:wheel.n.01'] == {'wheel', 'round part'}
    assert not pools(a, 'member_meronym')
    a.db.close()


def test_polysemy_requires_two_supported_senses(tmp_path):
    a = artifact(tmp_path, ['base', 'bottom', 'foundation', 'headquarters', 'center'])
    s1 = Sense('base.n.01', ['base', 'bottom', 'foundation'])
    s2 = Sense('base.n.02', ['base', 'headquarters', 'center'])
    wordnet(a, Corpus([s1, s2]))
    assert pools(a, 'polysemy')['wordnet:test:base'] == {'bottom', 'foundation', 'headquarters', 'center'}
    assert len(pools(a, 'synonym')) == 2
    a.db.close()


def test_unmatched_sense_does_not_manufacture_polysemy(tmp_path):
    a = artifact(tmp_path, ['base', 'bottom', 'foundation'])
    wordnet(a, Corpus([Sense('base.n.01', ['base', 'bottom', 'foundation']),
                       Sense('base.n.02', ['base', 'unindexed'])]))
    assert pools(a, 'polysemy') == {}
    a.db.close()


def test_inverse_entailment_keeps_pivot_out(tmp_path):
    target = Sense('sleep.v.01', ['sleep'], 'v')
    snore, dream = Sense('snore.v.01', ['snore'], 'v'), Sense('dream.v.01', ['dream'], 'v')
    snore.links['entailments'] = [target]
    dream.links['entailments'] = [target]
    a = artifact(tmp_path, ['sleep', 'snore', 'dream'])
    wordnet(a, Corpus([target, snore, dream]))
    assert pools(a, 'entailment')['wordnet:test:sleep.v.01'] == {'snore', 'dream'}
    a.db.close()


def test_phrase_direction_and_exact_anagrams(tmp_path):
    words = ['prime minister', 'prime number', 'prime', 'minister', 'number',
             'red ball', 'blue ball', 'red', 'blue', 'ball', 'rat', 'art', 'Rat', 'r-at',
             'llama', 'ooze', 'almost', 'ghost', 'ACHOO', 'myth', 'lynx', 'CMYK',
             'straw', 'warts', 'level', 'NATO', 'otan']
    a = artifact(tmp_path, words)
    phrases_and_spelling(a)
    assert pools(a, 'phrase_left_context')['linguabase:1.1:prime'] == {'minister', 'number'}
    assert pools(a, 'phrase_right_context')['linguabase:1.1:ball'] == {'red', 'blue'}
    assert pools(a, 'anagram')['art'] == {'rat', 'art', 'Rat'}
    assert pools(a, 'orthographic_pattern')['initial_double_letters'] == {'llama', 'ooze'}
    assert pools(a, 'orthographic_pattern')['alphabetical_letters'] == {'almost', 'ghost'}
    assert pools(a, 'orthographic_pattern')['y_only_vowels'] == {'myth', 'lynx'}
    assert pools(a, 'orthographic_pattern')['semordnilap'] == {'straw', 'warts'}
    a.db.close()


def test_membership_evidence_union_and_minimum_two(tmp_path):
    a = artifact(tmp_path, ['one', 'two'])
    a.add('synonym', 'x', 'X', {'one': ['a']}, url='source', tag='direct')
    assert not pools(a, 'synonym')
    for sense in ['a', 'b']:
        a.add('synonym', 'x', 'X', {'one': [sense], 'two': [sense]}, url='source', tag='direct')
    assert a.db.execute('SELECT count(*) FROM memberships').fetchone()[0] == 2
    assert json.loads(a.db.execute('SELECT senses FROM memberships WHERE text="one"').fetchone()[0]) == ['a', 'b']
    a.db.close()


def test_core_list_scope_and_normalization():
    assert category_members('wheel, axle, not in core', {'wheel', 'axle'}) == (['wheel', 'axle'], False)
    assert category_members('-', {'-'}) == ([], False)
    assert normalize(' cafe\u0301 ') == 'café'
    assert stable_id('TextualForm', 'US') != stable_id('TextualForm', 'us')
    with pytest.raises(ValueError):
        database_name('connections; drop database other')


def test_artifact_validation_rejects_missing_source_membership(tmp_path):
    a = artifact(tmp_path, ['one', 'two'])
    a.add('synonym', 'x', 'X', {'one': [], 'two': []}, url='source', tag='direct')
    a.db.execute('INSERT INTO metadata VALUES(?,?)', ('build', json.dumps(a.summary())))
    a.db.commit()
    assert validate_artifact(tmp_path / 'artifact.sqlite')['memberships'] == 2
    a.db.execute('DELETE FROM forms WHERE text="one"')
    a.db.commit()
    with pytest.raises(ValueError):
        validate_artifact(tmp_path / 'artifact.sqlite')
    a.db.close()


def test_sound_pools_retain_witnesses_and_word_identity(tmp_path):
    a = artifact(tmp_path, ['cat', 'Cat', 'bat', 'knew', 'new', 'knead', 'need', 'read', 'reed', 'vow', 'oil', 'ghost'])
    entries = [('cat', ['K', 'AE1', 'T']), ('bat', ['B', 'AE1', 'T']),
               ('knew', ['N', 'UW1']), ('new', ['N', 'UW1']),
               ('knead', ['N', 'IY1', 'D']), ('need', ['N', 'IY1', 'D']),
               ('read', ['R', 'IY1', 'D']), ('read', ['R', 'EH1', 'D']),
               ('reed', ['R', 'IY1', 'D']), ('vow', ['V', 'AW1']), ('oil', ['OY1', 'L'])]
    result = sound_pools(a, entries)
    assert pools(a, 'rhyme')['cmudict:0.7a:AE-T'] == {'cat', 'Cat', 'bat'}
    assert pools(a, 'homophone')['cmudict:0.7a:N-UW'] == {'new', 'knew'}
    assert pools(a, 'alliteration') == {}
    assert result['matched_core_forms'] == 11
    tags = json.loads(a.db.execute('''SELECT m.tags FROM memberships m JOIN relations r ON r.id=m.relation
        WHERE r.family='rhyme' AND r.key='cmudict:0.7a:IY-D' AND m.text='read' ''').fetchone()[0])
    assert 'pronunciation:cmudict:R-IY1-D' in tags
    assert 'pronunciation:cmudict:R-EH1-D' not in tags
    a.db.close()


def test_rhyme_uses_last_primary_stress_then_secondary(tmp_path):
    a = artifact(tmp_path, ['one', 'two', 'three', 'four'])
    sound_pools(a, [('one', ['AA1', 'B', 'IY2']), ('two', ['AA1', 'B', 'IY2']),
                    ('three', ['B', 'IY2']), ('four', ['D', 'IY2'])])
    groups = pools(a, 'rhyme')
    assert groups['cmudict:0.7a:AA-B-IY'] == {'one', 'two'}
    assert groups['cmudict:0.7a:IY'] == {'three', 'four'}
    a.db.close()


def test_framenet_frames_and_overt_colligation_valences(tmp_path):
    import zipfile
    zpath = tmp_path / 'framenet_v17.zip'
    lu_count = '''<lexUnit ID="100" name="count (on).v" POS="V" frame="Reliance">
        <lexeme order="1" name="count" POS="V"/>
        <valences><FERealization total="1"><pattern total="1">
            <valenceUnit GF="Ext" PT="NP" FE="Cognizer"/>
            <valenceUnit GF="Dep" PT="PP[on]" FE="Expectation"/>
            <valenceUnit GF="" PT="DNI" FE="Purpose"/>
        </pattern></FERealization></valences>
    </lexUnit>'''
    lu_rely = '''<lexUnit ID="101" name="rely.v" POS="V" frame="Reliance">
        <lexeme name="rely" POS="V"/>
        <valences><FERealization total="1"><pattern total="1">
            <valenceUnit GF="Ext" PT="NP" FE="Cognizer"/>
            <valenceUnit GF="Dep" PT="PP[on]" FE="Expectation"/>
            <valenceUnit GF="Dep" PT="VPto" FE="Outcome"/>
        </pattern></FERealization></valences>
    </lexUnit>'''
    lu_get_back = '''<lexUnit ID="102" name="get back (at).v" POS="V" frame="Revenge">
        <lexeme order="2" name="back" POS="ADV"/>
        <lexeme order="1" name="get" POS="V"/>
        <valences><FERealization total="1"><pattern total="1">
            <valenceUnit GF="Dep" PT="VPto" FE="Punishment"/>
        </pattern></FERealization></valences>
    </lexUnit>'''
    with zipfile.ZipFile(zpath, 'w') as zf:
        zf.writestr('framenet_v17/lu/lu100.xml', lu_count)
        zf.writestr('framenet_v17/lu/lu101.xml', lu_rely)
        zf.writestr('framenet_v17/lu/lu102.xml', lu_get_back)
    a = artifact(tmp_path, ['count', 'rely', 'get back', 'Count'])
    report = framenet_pools(a, framenet_entries(zpath))
    assert report['matched_core_forms'] == 3
    assert pools(a, 'semantic_frame') == {'framenet:1.7:Reliance': {'count', 'rely'}}
    assert pools(a, 'colligation') == {
        'framenet:1.7:Dep:PP[on]': {'count', 'rely'},
        'framenet:1.7:Dep:VPto': {'rely', 'get back'},
    }
    senses = json.loads(a.db.execute('''SELECT m.senses FROM memberships m JOIN relations r ON r.id=m.relation
        WHERE r.family='colligation' AND r.key='framenet:1.7:Dep:PP[on]' AND m.text='count' ''').fetchone()[0])
    assert senses == ['framenet:1.7:lu.100']
    a.db.close()


def test_wiktionary_homonym_requires_distinct_etymologies_and_separation(tmp_path):
    a = artifact(tmp_path, ['pound', 'impound', 'reach', 'hit', 'strike', 'book', 'reserve', 'tome'])
    records = [
        # True homonym: etymology 2 vs etymology 3 contribute non-overlapping core alternatives
        {'lang_code': 'en', 'word': 'pound', 'etymology_number': 2,
         'senses': [{'synonyms': [{'word': 'impound'}, {'word': 'reach'}]}]},
        {'lang_code': 'en', 'word': 'pound', 'etymology_number': 3,
         'synonyms': [{'word': 'pound'}, {'word': 'Thesaurus:hit'}],
         'senses': [{'synonyms': [{'word': 'hit'}, {'word': 'strike'}]},
                    {'form_of': [{'word': 'pounded'}], 'synonyms': [{'word': 'reserve'}]}]},
        # Single-etymology polysemy without etymology_number must NOT emit homonym
        {'lang_code': 'en', 'word': 'book',
         'senses': [{'synonyms': [{'word': 'tome'}]}, {'synonyms': [{'word': 'reserve'}]}]},
        # Disguised single-etymology pool: etym 1 already covers every member {tome, reserve}
        {'lang_code': 'en', 'word': 'tome', 'etymology_number': 1,
         'senses': [{'synonyms': [{'word': 'book'}, {'word': 'reserve'}]}]},
        {'lang_code': 'en', 'word': 'tome', 'etymology_number': 2,
         'senses': [{'synonyms': [{'word': 'book'}]}]},
    ]
    wiktionary_pools(a, records)
    assert pools(a, 'homonym') == {
        'wiktionary:2026-10-30:pound': {'impound', 'reach', 'hit', 'strike'},
    }
    senses = json.loads(a.db.execute('''SELECT m.senses FROM memberships m JOIN relations r ON r.id=m.relation
        WHERE r.family='homonym' AND m.text='hit' ''').fetchone()[0])
    assert senses == ['wiktionary:2026-10-30:pound:etym.3']
    a.db.close()


def test_wiktionary_preposition_colligation_filters_non_prepositions(tmp_path):
    a = artifact(tmp_path, ['abound', 'rely', 'depend', 'decide'])
    records = [
        {'lang_code': 'en', 'word': 'abound', 'senses': [
            {'senseid': ['abound_1'], 'info_templates': [
                {'name': '+obj', 'args': {'1': 'en', '2': ':in/:with<something>'}},
            ]},
        ]},
        {'lang_code': 'en', 'word': 'rely', 'senses': [
            {'info_templates': [{'name': '+obj', 'args': {'1': 'en', '2': ':on/:to(inf)'}}]},
            {'raw_tags': ['with "with"', 'with the', 'with capital']},
        ]},
        {'lang_code': 'en', 'word': 'depend', 'senses': [
            {'raw_tags': ['with “on”']},
            {'form_of': [{'word': 'depended'}], 'raw_tags': ['with "in"']},
        ]},
        {'lang_code': 'en', 'word': 'decide', 'senses': [
            {'info_templates': [{'name': '+obj', 'args': {'1': 'en', '2': ':to(inf)/:that(clause)'}}]},
        ]},
    ]
    wiktionary_pools(a, records)
    assert pools(a, 'colligation') == {
        'wiktionary:2026-10-30:prep:on': {'rely', 'depend'},
        'wiktionary:2026-10-30:prep:with': {'abound', 'rely'},
    }
    row = a.db.execute('''SELECT m.senses, m.tags FROM memberships m JOIN relations r ON r.id=m.relation
        WHERE r.family='colligation' AND r.key='wiktionary:2026-10-30:prep:with' AND m.text='abound' ''').fetchone()
    assert json.loads(row[0]) == ['wiktionary:2026-10-30:senseid.abound_1']
    assert 'extraction:info_template_obj' in json.loads(row[1])
    a.db.close()


def test_wiktionary_morphology_splits_compounds_from_affixes_and_rejects_fossils(tmp_path):
    words = [
        'sun', 'spot', 'flower', 'sunspot', 'sunflower',
        'ball', 'fire', 'soft', 'fireball', 'soft-ball',
        'cast', 'tell', 'forecast', 'foretell',
        'patron', 'out', 'patronage', 'outage',
        'about', 'on', 'but', 'Monday', 'Moon', 'day',
    ]
    a = artifact(tmp_path, words)
    records = [
        {'lang_code': 'en', 'word': 'sunspot', 'etymology_templates': [
            {'name': 'compound', 'args': {'1': 'en', '2': 'sun', '3': 'spot'}},
        ]},
        {'lang_code': 'en', 'word': 'sunflower', 'etymology_templates': [
            {'name': 'af', 'args': {'1': 'en', '2': 'sun', '3': 'flower'}},
        ]},
        {'lang_code': 'en', 'word': 'fireball', 'etymology_templates': [
            {'name': 'compound', 'args': {'1': 'en', '2': 'fire', '3': 'ball'}},
        ]},
        {'lang_code': 'en', 'word': 'soft-ball', 'etymology_templates': [
            {'name': 'compound', 'args': {'1': 'en', '2': 'soft', '3': 'ball'}},
        ]},
        {'lang_code': 'en', 'word': 'forecast', 'etymology_templates': [
            {'name': 'prefix', 'args': {'1': 'en', '2': 'fore<t:before>', '3': 'cast'}},
        ]},
        {'lang_code': 'en', 'word': 'foretell', 'etymology_templates': [
            {'name': 'af', 'args': {'1': 'en', '2': 'fore-', '3': 'tell'}},
        ]},
        {'lang_code': 'en', 'word': 'patronage', 'etymology_templates': [
            {'name': 'suffix', 'args': {'1': 'en', '2': 'patron', '3': 'age'}},
        ]},
        {'lang_code': 'en', 'word': 'outage', 'etymology_templates': [
            {'name': 'af', 'args': {'1': 'en', '2': 'out', '3': '-age'}},
        ]},
        # Opaque historical etymologies must be rejected by surface transparency
        {'lang_code': 'en', 'word': 'about', 'etymology_templates': [
            {'name': 'compound', 'args': {'1': 'en', '2': 'on', '3': 'but'}},
        ]},
        {'lang_code': 'en', 'word': 'Monday', 'etymology_templates': [
            {'name': 'af', 'args': {'1': 'en', '2': 'Moon', '3': 'day'}},
        ]},
    ]
    wiktionary_pools(a, records)
    assert pools(a, 'compound_left_context') == {'wiktionary:2026-10-30:sun': {'spot', 'flower'}}
    assert pools(a, 'compound_right_context') == {'wiktionary:2026-10-30:ball': {'fire', 'soft'}}
    assert pools(a, 'prefix_derivation') == {'wiktionary:2026-10-30:fore-': {'cast', 'tell'}}
    assert pools(a, 'suffix_derivation') == {'wiktionary:2026-10-30:-age': {'patron', 'out'}}
    tags = json.loads(a.db.execute('''SELECT m.tags FROM memberships m JOIN relations r ON r.id=m.relation
        WHERE r.family='compound_right_context' AND r.key='wiktionary:2026-10-30:ball' AND m.text='soft' ''').fetchone()[0])
    assert 'compound:wiktionary:soft-ball' in tags
    a.db.close()


def test_yago_granular_roles_case_insensitive_matching_and_character_split(tmp_path):
    words = [
        'dogma', 'Dogma', 'downsizing', 'The Martian', 'martian',
        'Tom Ripley', 'Jason Bourne', 'jaws', 'Vertigo',
    ]
    a = artifact(tmp_path, words)
    ttl = [
        'yago:Matt_Damon\trdfs:label\t"Matt Damon"@en\t.',
        'yago:Matt_Damon\trdfs:comment\t"American actor"@en\t.',
        'yago:Dogma_film\trdfs:label\t"Dogma (film)"@en\t.',
        'yago:Dogma_film\tschema:performer\tyago:Matt_Damon\t.',
        'yago:Dogma_film\trdf:type\tschema:CreativeWork\t.',
        'yago:Dogma_film\trdf:type\tyago:Buddy_film\t.',
        'yago:Downsizing_film\trdfs:label\t"Downsizing (film)"@en\t.',
        'yago:Downsizing_film\tschema:performer\tyago:Matt_Damon\t.',
        'yago:Downsizing_film\trdf:type\tyago:Buddy_film\t.',
        # Leading "The " is NOT stripped: matches "The Martian", not "martian"
        'yago:The_Martian_film\trdfs:label\t"The Martian (film)"@en\t.',
        'yago:The_Martian_film\tschema:performer\tyago:Matt_Damon\t.',
        # Fictional characters must separate from creative-work performers
        'yago:Tom_Ripley\trdfs:label\t"Tom Ripley"@en\t.',
        'yago:Tom_Ripley\trdf:type\tyago:Fictional_Human\t.',
        'yago:Tom_Ripley\tschema:performer\tyago:Matt_Damon\t.',
        'yago:Jason_Bourne\trdfs:label\t"Jason Bourne"@en\t.',
        'yago:Jason_Bourne\trdf:type\tyago:Film_Character\t.',
        'yago:Jason_Bourne\tschema:performer\tyago:Matt_Damon\t.',
        # Single entity matching two capitalizations (dogma/Dogma) alone must not form a pool
        'yago:Kevin_Smith\trdfs:label\t"Kevin Smith"@en\t.',
        'yago:Dogma_film\tschema:director\tyago:Kevin_Smith\t.',
        # Disambiguation and generic_instance nodes must be excluded
        'yago:Jaws_disambig\trdfs:label\t"Jaws (disambiguation)"@en\t.',
        'yago:Jaws_disambig\trdf:type\tyago:Buddy_film\t.',
        'yago:Vertigo_generic_instance\trdfs:label\t"Vertigo"@en\t.',
        'yago:Vertigo_generic_instance\trdf:type\tyago:Buddy_film\t.',
    ]
    report = yago_pools(a, ttl, min_entity_sitelinks=0, min_role_member_sitelinks=0)
    assert report['matched_yago_entities'] == 5
    # schema:CreativeWork root superclass excluded; yago:Buddy_film retained
    assert pools(a, 'entity_class') == {
        'yago:4.6:type:yago:Buddy_film': {'dogma', 'Dogma', 'downsizing'},
    }
    assert pools(a, 'performed_by') == {
        'yago:4.6:performer:yago:Matt_Damon': {'dogma', 'Dogma', 'downsizing', 'The Martian'},
        'yago:4.6:character_performer:yago:Matt_Damon': {'Tom Ripley', 'Jason Bourne'},
    }
    assert 'martian' not in pools(a, 'performed_by')['yago:4.6:performer:yago:Matt_Damon']
    assert pools(a, 'directed_by') == {}
    tags = json.loads(a.db.execute('''SELECT m.tags FROM memberships m JOIN relations r ON r.id=m.relation
        WHERE r.family='performed_by' AND r.key='yago:4.6:performer:yago:Matt_Damon' AND m.text='downsizing' ''').fetchone()[0])
    assert 'entity:yago:4.6:Downsizing_film' in tags
    a.db.close()


def test_wiktionary_sense_synonyms_and_topical_categories_exclude_maintenance(tmp_path):
    a = artifact(tmp_path, ['cone', 'arrow', 'limit', 'chug', 'bolt'])
    records = [
        {'lang_code': 'en', 'word': 'cone', 'pos': 'noun', 'senses': [
            {'glosses': ['categorical cone'],
             'synonyms': [{'word': 'limit'}, {'word': 'Thesaurus:cone'}],
             'categories': ['en:Category theory', 'English terms with quotations', 'en:All topics']},
            # Duplicate synonym set on a subsense must be deduplicated
            {'glosses': ['special cone'], 'synonyms': [{'word': 'limit'}]},
            # form_of redirect must not contribute synonyms or categories
            {'form_of': [{'word': 'cones'}], 'synonyms': [{'word': 'bolt'}], 'categories': ['en:Category theory']},
        ]},
        {'lang_code': 'en', 'word': 'arrow', 'pos': 'noun',
         'categories': ['en:Category theory', 'English lemmas'],
         'senses': [{'glosses': ['morphism']}]},
    ]
    wiktionary_pools(a, records)
    assert pools(a, 'synonym') == {'wiktionary:2026-10-30:cone:1:noun.1': {'cone', 'limit'}}
    assert pools(a, 'category') == {'wiktionary:2026-10-30:en:Category theory': {'cone', 'arrow'}}
    a.db.close()


def test_yago_capital_cities_group_by_polity_type_and_recover_comma_places(tmp_path):
    a = artifact(tmp_path, ['Austin', 'Lincoln', 'lincoln', 'Pretoria', 'Cape Town'])
    ttl = [
        # Comma-disambiguated US state capitals (@mul before @en, and @en before @mul)
        'yago:Austin_Texas\trdfs:label\t"Austin"@mul\t.',
        'yago:Austin_Texas\trdfs:label\t"Austin, Texas"@en\t.',
        'yago:Lincoln_Nebraska\trdfs:label\t"Lincoln, Nebraska"@en\t.',
        'yago:Lincoln_Nebraska\trdfs:label\t"Lincoln"@mul\t.',
        'yago:Texas\trdfs:label\t"State of Texas"@en\t.',
        'yago:Texas\trdf:type\tyago:U_S_state\t.',
        'yago:Texas\tyago:capital\tyago:Austin_Texas\t.',
        'yago:Nebraska\trdfs:label\t"Nebraska"@en\t.',
        'yago:Nebraska\trdf:type\tyago:U_S_state\t.',
        'yago:Nebraska\tyago:capital\tyago:Lincoln_Nebraska\t.',
        'yago:U_S_state\trdfs:label\t"U.S. state"@en\t.',
        # Multi-capital polity
        'yago:South_Africa\trdfs:label\t"South Africa"@en\t.',
        'yago:Pretoria\trdfs:label\t"Pretoria"@en\t.',
        'yago:Cape_Town\trdfs:label\t"Cape Town"@en\t.',
        'yago:South_Africa\tyago:capital\tyago:Pretoria\t.',
        'yago:South_Africa\tyago:capital\tyago:Cape_Town\t.',
    ]
    yago_pools(a, ttl, min_entity_sitelinks=0, min_role_member_sitelinks=0)
    assert pools(a, 'capital_city') == {
        'yago:4.6:capital_of_type:yago:U_S_state': {'Austin', 'Lincoln', 'lincoln'},
        'yago:4.6:capital_of_polity:yago:South_Africa': {'Pretoria', 'Cape Town'},
    }
    a.db.close()


def test_yago_sitelinks_threshold_surnames_and_honorific_exclusion(tmp_path):
    a = artifact(tmp_path, [
        'Paul McCartney', 'McCartney', 'Aretha Franklin', 'Franklin',
        'Obscure Guy', 'Guy', 'Mr.', 'Thriller', 'Beat It', 'Stub Song',
    ])
    ttl = [
        # Mainstream pianists (>=50 sitelinks) with core-matched surnames -> emit surnames only
        'yago:Paul_McCartney\trdfs:label\t"Paul McCartney"@en\t.',
        'yago:Paul_McCartney\tschema:familyName\t"McCartney_surname"\t.',
        'yago:Paul_McCartney\tyago:siteLinks\t"180"^^xsd:integer\t.',
        'yago:Paul_McCartney\trdf:type\tyago:Pianist\t.',
        'yago:Aretha_Franklin\trdfs:label\t"Aretha Franklin"@en\t.',
        'yago:Aretha_Franklin\tschema:familyName\t"Franklin"\t.',
        'yago:Aretha_Franklin\tyago:siteLinks\t"140"^^xsd:integer\t.',
        'yago:Aretha_Franklin\trdf:type\tyago:Pianist\t.',
        # Low-sitelinks stub pianist (<50) must be excluded
        'yago:Obscure_Guy\trdfs:label\t"Obscure Guy"@en\t.',
        'yago:Obscure_Guy\tschema:familyName\t"Guy"\t.',
        'yago:Obscure_Guy\tyago:siteLinks\t"12"^^xsd:integer\t.',
        'yago:Obscure_Guy\trdf:type\tyago:Pianist\t.',
        # Trailing-dot honorific 'Mr.' must never match
        'yago:Mr_Artist\trdfs:label\t"Mr."@en\t.',
        'yago:Mr_Artist\tyago:siteLinks\t"90"^^xsd:integer\t.',
        'yago:Mr_Artist\trdf:type\tyago:Pianist\t.',
        'yago:Pianist\trdfs:label\t"Pianist"@en\t.',
        # Role pool: pivot >=50, works >=10 pass; stub work (<10) excluded
        'yago:Michael_Jackson\trdfs:label\t"Michael Jackson"@en\t.',
        'yago:Michael_Jackson\tyago:siteLinks\t"320"^^xsd:integer\t.',
        'yago:Thriller\trdfs:label\t"Thriller"@en\t.',
        'yago:Thriller\tyago:siteLinks\t"80"^^xsd:integer\t.',
        'yago:Thriller\tschema:performer\tyago:Michael_Jackson\t.',
        'yago:Beat_It\trdfs:label\t"Beat It"@en\t.',
        'yago:Beat_It\tyago:siteLinks\t"25"^^xsd:integer\t.',
        'yago:Beat_It\tschema:performer\tyago:Michael_Jackson\t.',
        'yago:Stub_Song\trdfs:label\t"Stub Song"@en\t.',
        'yago:Stub_Song\tyago:siteLinks\t"3"^^xsd:integer\t.',
        'yago:Stub_Song\tschema:performer\tyago:Michael_Jackson\t.',
    ]
    yago_pools(a, ttl)
    assert pools(a, 'entity_class') == {
        'yago:4.6:type:yago:Pianist': {'McCartney', 'Franklin'},
    }
    assert pools(a, 'performed_by') == {
        'yago:4.6:performer:yago:Michael_Jackson': {'Thriller', 'Beat It'},
    }
    tags = json.loads(a.db.execute('''SELECT m.tags FROM memberships m JOIN relations r ON r.id=m.relation
        WHERE r.family='entity_class' AND m.text='McCartney' ''').fetchone()[0])
    assert 'sitelinks:180' in tags
    a.db.close()


def test_vocabulary_tile_filter_drops_commas_long_phrases_and_adds_undotted_initialisms(tmp_path):
    import gzip
    tsv = tmp_path / 'vocabulary.core.tsv.gz'
    rows = [
        'word\tin_core\n',
        'Columbus\ttrue\n',
        'Ohio\ttrue\n',
        'Columbus, Ohio\ttrue\n',
        'D.C.\ttrue\n',
        'M.D.\ttrue\n',
        'café\ttrue\n',
        '.com\ttrue\n',
        'rock & roll\ttrue\n',
        'prime minister\ttrue\n',
        'out of bounds\ttrue\n',
        'out of sight\ttrue\n',
        'bounds\ttrue\n',
        'sight\ttrue\n',
        '-ology\ttrue\n',
        '401(k)\ttrue\n',
        '100%\ttrue\n',
    ]
    with gzip.open(tsv, 'wt', encoding='utf-8') as f:
        f.writelines(rows)
    a = Artifact(tmp_path / 'filtered.sqlite')
    rep = vocabulary(a, tsv)
    assert is_playable_form('Columbus') and is_playable_form('prime minister') and is_playable_form('café')
    assert not is_playable_form('Columbus, Ohio') and not is_playable_form('rock & roll')
    assert not is_playable_form('-ology') and not is_playable_form('401(k)')
    assert {'Columbus', 'Ohio', 'D.C.', 'DC', 'M.D.', 'MD', 'café', '.com', 'prime minister', 'bounds', 'sight'} == a.forms
    assert rep['undotted_initialisms_added'] == 2
    # Multiword core phrases (>2 words) still license phrase completions for <=2-word vertices
    phrases_and_spelling(a)
    assert pools(a, 'phrase_left_context')['linguabase:1.1:out of'] == {'bounds', 'sight'}
    a.db.close()


def test_homophone_of_set_requires_four_distinct_base_targets_and_excludes_base_members(tmp_path):
    words = ['bear', 'bare', 'deer', 'dear', 'hare', 'hair', 'moose', 'mousse', 'boar', 'bore']
    a = artifact(tmp_path, words)
    a.add('hyponym', 'wordnet:test:animal.n.01', 'Animals',
          {w: [] for w in ('bear', 'deer', 'hare', 'moose')}, url='wn', tag='direct')
    # Pool with only 3 distinct homophone-bearing targets must NOT emit homophone_of_set
    a.add('hyponym', 'wordnet:test:small.n.01', 'Too few',
          {w: [] for w in ('bear', 'deer', 'hare', 'boar')}, url='wn', tag='direct')
    sound_pools(a, [
        ('bear', ['B', 'EH1', 'R']), ('bare', ['B', 'EH1', 'R']),
        ('deer', ['D', 'IH1', 'R']), ('dear', ['D', 'IH1', 'R']),
        ('hare', ['HH', 'EH1', 'R']), ('hair', ['HH', 'EH1', 'R']),
        ('moose', ['M', 'UW1', 'S']), ('mousse', ['M', 'UW1', 'S']),
    ])
    composition_pools(a)
    assert pools(a, 'homophone_of_set') == {
        'derived:hyponym:wordnet:test:animal.n.01': {'bare', 'dear', 'hair', 'mousse'},
    }
    tags = json.loads(a.db.execute('''SELECT m.tags FROM memberships m JOIN relations r ON r.id=m.relation
        WHERE r.family='homophone_of_set' AND m.text='mousse' ''').fetchone()[0])
    assert 'target:moose' in tags
    a.db.close()


def test_prefix_and_suffix_of_set_exclude_inflections_and_attested_compounds(tmp_path):
    words = [
        'arm', 'ear', 'hand', 'leg',
        'armor', 'earnest', 'handsome', 'legend',
        'arms', 'armful', 'armpit', 'pit',
        'charm', 'spear', 'gear', 'shorthand', 'bootleg', 'unarm',
    ]
    a = artifact(tmp_path, words)
    a.add('category', 'linguabase:1.1:Body parts', 'Body parts',
          {w: [] for w in ('arm', 'ear', 'hand', 'leg')}, url='lb', tag='source:members_core')
    # Attested Wiktionary compound armpit = arm + pit must be excluded from hidden prefix wordplay
    a.add('compound_left_context', 'wiktionary:2026-10-30:arm', 'arm___',
          {'pit': [], 'armor': []}, url='wk', tag='source:wiktionary_morphology',
          member_tags={'pit': {'compound:wiktionary:armpit'}, 'armor': set()})
    composition_pools(a)
    assert pools(a, 'prefix_of_set') == {
        'derived:category:linguabase:1.1:Body parts': {'armor', 'earnest', 'handsome', 'legend'},
    }
    assert pools(a, 'suffix_of_set') == {
        'derived:category:linguabase:1.1:Body parts': {'charm', 'spear', 'shorthand', 'bootleg'},
    }
    a.db.close()


def test_letter_edit_compositions_add_drop_and_initial_swap(tmp_path):
    words = [
        # Currencies (>=4 letters) + 1 letter, plus trivial plural euros to reject
        'euro', 'peso', 'lira', 'rand',
        'neuro', 'pesto', 'libra', 'brand', 'euros', 'rands',
        # Gems (>=5 letters) - 1 letter -> >=4-letter words
        'pearl', 'coral', 'agate', 'amber',
        'pear', 'coal', 'gate', 'amen',
        # Colors (>=4 letters) with swapped initial letter (amber->ember? no, gold/lime/teal/rose)
        'gold', 'lime', 'teal', 'rose',
        'bold', 'time', 'seal', 'hose',
    ]
    a = artifact(tmp_path, words)
    a.add('category', 'linguabase:1.1:Currencies', 'Currencies',
          {w: [] for w in ('euro', 'peso', 'lira', 'rand')}, url='lb', tag='source:members_core')
    a.add('category', 'linguabase:1.1:Gems', 'Gems',
          {w: [] for w in ('pearl', 'coral', 'agate', 'amber')}, url='lb', tag='source:members_core')
    a.add('category', 'linguabase:1.1:Colors', 'Colors',
          {w: [] for w in ('gold', 'lime', 'teal', 'rose')}, url='lb', tag='source:members_core')
    # Note: amber -> amen is not a 1-letter drop; add beryl -> berm? No: crane/slate/flute/grape -> cane/late/lute/rape
    a.add('category', 'linguabase:1.1:FiveLetterSet', 'FiveLetterSet',
          {w: [] for w in ('pearl', 'coral', 'agate', 'brand')}, url='lb', tag='source:members_core')
    composition_pools(a)
    assert pools(a, 'letter_add_to_set')['derived:category:linguabase:1.1:Currencies'] == {
        'neuro', 'pesto', 'libra', 'brand',
    }
    assert pools(a, 'letter_drop_to_set')['derived:category:linguabase:1.1:FiveLetterSet'] == {
        'pear', 'coal', 'gate', 'rand',
    }
    assert pools(a, 'initial_swap_to_set')['derived:category:linguabase:1.1:Colors'] == {
        'bold', 'time', 'seal', 'hose',
    }
    tags = json.loads(a.db.execute('''SELECT m.tags FROM memberships m JOIN relations r ON r.id=m.relation
        WHERE r.family='letter_add_to_set' AND m.text='pesto' ''').fetchone()[0])
    assert 'target:peso' in tags
    a.db.close()


def test_compositions_filter_chained_affixes_multihop_derivations_and_morphy(tmp_path):
    class StubWN:
        def morphy(self, word, pos=None):
            return {'redder': 'red', 'lithest': 'lithe'}.get(word)

    words = [
        'arm', 'ear', 'hand', 'leg', 'lithe', 'corset', 'definition', 'definitional', 'definitionally',
        'armor', 'earnest', 'handsome', 'legend',
        'lithest', 'corsetry', 'armfulness', 'unrearm',
        'charm', 'spear', 'shorthand', 'bootleg',
    ]
    a = artifact(tmp_path, words)
    a.add('category', 'linguabase:1.1:Mixed', 'Mixed',
          {w: [] for w in ('arm', 'ear', 'hand', 'leg', 'lithe', 'corset', 'definition')},
          url='lb', tag='source:members_core')
    # Two-hop Wiktionary derivation chain: definition -> definitional -> definitionally
    a.add('suffix_derivation', 'wiktionary:2026-10-30:-al', '___-al',
          {'definition': [], 'arm': []}, url='wk', tag='source:wiktionary_morphology',
          member_tags={'definition': {'derived:wiktionary:definitional'}, 'arm': set()})
    a.add('suffix_derivation', 'wiktionary:2026-10-30:-ly', '___-ly',
          {'definitional': [], 'ear': []}, url='wk', tag='source:wiktionary_morphology',
          member_tags={'definitional': {'derived:wiktionary:definitionally'}, 'ear': set()})
    composition_pools(a, wn=StubWN())
    pref = pools(a, 'prefix_of_set')['derived:category:linguabase:1.1:Mixed']
    suff = pools(a, 'suffix_of_set')['derived:category:linguabase:1.1:Mixed']
    assert pref == {'armor', 'earnest', 'handsome', 'legend'}
    assert not ({'lithest', 'corsetry', 'armfulness', 'definitionally'} & pref)
    assert suff == {'charm', 'spear', 'shorthand', 'bootleg'}
    assert 'unrearm' not in suff
    a.db.close()


def test_anagram_and_reversal_of_set_compositions(tmp_path):
    words = [
        # Greek letters (>=4 chars) -> anagrams
        'beta', 'delta', 'gamma', 'sigma', 'omicron',
        'beat', 'dealt', 'magma', 'agism', 'moronic',
        # Short animals (>=3 chars) -> reversals, plus palindrome 'pup' excluded
        'dog', 'rat', 'bat', 'ram', 'pup',
        'god', 'tar', 'tab', 'mar',
    ]
    a = artifact(tmp_path, words)
    a.add('category', 'linguabase:1.1:Greek letters', 'Greek letters',
          {w: [] for w in ('beta', 'delta', 'gamma', 'sigma', 'omicron')},
          url='lb', tag='source:members_core')
    a.add('category', 'linguabase:1.1:Short animals', 'Short animals',
          {w: [] for w in ('dog', 'rat', 'bat', 'ram', 'pup')},
          url='lb', tag='source:members_core')
    composition_pools(a)
    assert pools(a, 'anagram_of_set') == {
        'derived:category:linguabase:1.1:Greek letters': {'beat', 'dealt', 'magma', 'agism', 'moronic'},
    }
    assert pools(a, 'reversal_of_set') == {
        'derived:category:linguabase:1.1:Short animals': {'god', 'tar', 'tab', 'mar'},
    }
    tags = json.loads(a.db.execute('''SELECT m.tags FROM memberships m JOIN relations r ON r.id=m.relation
        WHERE r.family='anagram_of_set' AND m.text='moronic' ''').fetchone()[0])
    assert 'target:omicron' in tags
    rev_tags = json.loads(a.db.execute('''SELECT m.tags FROM memberships m JOIN relations r ON r.id=m.relation
        WHERE r.family='reversal_of_set' AND m.text='mar' ''').fetchone()[0])
    assert 'target:ram' in rev_tags
    a.db.close()


def test_infix_of_set_excludes_inflection_tails_and_boundary_compounds(tmp_path):
    words = [
        'china', 'peru', 'russia', 'spain',
        'echinacea', 'superunleaded', 'prussian', 'mispainted',
        # Pluralized/inflected tails and boundary compounds must be excluded
        'inchinas', 'perus', 'prussia', 'unspained', 'hayspain', 'hayspains',
    ]
    a = artifact(tmp_path, words)
    a.add('category', 'linguabase:1.1:Nations', 'Nations',
          {w: [] for w in ('china', 'peru', 'russia', 'spain')},
          url='lb', tag='source:members_core')
    composition_pools(a)
    assert pools(a, 'infix_of_set') == {
        'derived:category:linguabase:1.1:Nations': {
            'echinacea', 'superunleaded', 'prussian', 'mispainted',
        },
    }
    tags = json.loads(a.db.execute('''SELECT m.tags FROM memberships m JOIN relations r ON r.id=m.relation
        WHERE r.family='infix_of_set' AND m.text='echinacea' ''').fetchone()[0])
    assert 'target:china' in tags
    a.db.close()


def test_compositions_skip_transformation_and_blank_base_categories(tmp_path):
    words = [
        'china', 'peru', 'russia', 'spain',
        'echinacea', 'superunleaded', 'prussian', 'mispainted',
    ]
    a = artifact(tmp_path, words)
    # Concrete base category should emit infix_of_set
    a.add('category', 'linguabase:1.1:Nations', 'Nations',
          {w: [] for w in ('china', 'peru', 'russia', 'spain')},
          url='lb', tag='source:members_core')
    # Transformation / blank / meta-linguistic base categories must be skipped
    for bad_label in ('carve out a ___', '-tion words', '"OO" words', 'homographs', '"gets" synonyms'):
        a.add('category', f'linguabase:1.1:{bad_label}', bad_label,
              {w: [] for w in ('china', 'peru', 'russia', 'spain')},
              url='lb', tag='source:members_core')
    report = composition_pools(a)
    assert report['excluded_transformation_base_pools'] == 5
    assert set(pools(a, 'infix_of_set')) == {'derived:category:linguabase:1.1:Nations'}
    a.db.close()
