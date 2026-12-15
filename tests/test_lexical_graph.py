"""Checks on source direction, sense boundaries, and lexical identity."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'graph'))
from build import Artifact, category_members, normalize, phrases_and_spelling, wordnet
from arcade import database_name, stable_id, validate_artifact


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
             'red ball', 'blue ball', 'red', 'blue', 'ball', 'rat', 'art', 'Rat', 'r-at']
    a = artifact(tmp_path, words)
    phrases_and_spelling(a)
    assert pools(a, 'phrase_left_context')['linguabase:1.1:prime'] == {'minister', 'number'}
    assert pools(a, 'phrase_right_context')['linguabase:1.1:ball'] == {'red', 'blue'}
    assert pools(a, 'anagram')['art'] == {'rat', 'art', 'Rat'}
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
