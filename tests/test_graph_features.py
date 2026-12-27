"""Baseline graph features, persistent caching, and subset alignment."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd
import torch

_local_nltk = Path(__file__).resolve().parents[1] / 'data' / 'nltk_data'
if _local_nltk.is_dir():
    import nltk
    if str(_local_nltk) not in nltk.data.path:
        nltk.data.path.insert(0, str(_local_nltk))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from nyt_connections_solver.feature_cache import TensorCache
from nyt_connections_solver.edge_features import (
    CharacterOverlap, Anagrams, SpellingStructure, PhraseCompletions,
    SubstringSimilarity, EnglishLexicon, EmbeddingStore, EdgeFeatureComposer,
    SharedLetterEditTargets, default_edge_providers,
)
from nyt_connections_solver.graph_models import DisjointComplementGINE, StandaloneCandidateGINE
from nyt_connections_solver.training import candidate_artifacts
from nyt_connections_solver.node_features import TextSpellingFeatures
from nyt_connections_solver.data_loader import make_state_loaders, GraphConnectionsDataset
from nyt_connections_solver.graph_features import build_graph_features


class FakeEmbedder:
    def __init__(self): self.calls = []
    def get_sentence_embedding_dimension(self): return 8
    def eval(self): return self
    def requires_grad_(self, value): return self
    def to(self, device): return self
    def encode(self, words, **kwargs):
        self.calls.extend(words)
        return torch.tensor([list(hashlib.sha256(w.encode()).digest()[:8]) for w in words], dtype=torch.float32) / 255


def frame(words):
    return pd.DataFrame({'date': ['2026-01-01'] * 4, 'connections': [words[i:i+4] for i in range(0, 16, 4)]})




class GraphFeatureTests(unittest.TestCase):
    def test_historical_spelling_examples(self):
        self.assertAlmostEqual(CharacterOverlap().encode(['bough', 'cough'])[0, 1, 0].item(), .8)
        self.assertEqual(CharacterOverlap().encode(['a', 'cat'])[0, 1, 0], 0)
        self.assertEqual(Anagrams().encode(['least', 'tesla'])[0, 1, 0], 1)
        self.assertEqual(Anagrams().encode(['beer hat', 'breathe'])[0, 1, 0], 1)
        self.assertEqual(Anagrams().encode(['!!!', '???'])[0, 1, 0], 0)
        for words, channel in [(['kayak', 'race car'], 0), (['aardvark', 'eerie'], 1), (['balloon', 'coffee'], 2)]:
            self.assertEqual(SpellingStructure().encode(words)[0, 1, channel], 1)
        self.assertEqual(SpellingStructure().encode(['dog', 'cat']).sum(), 0)

    def test_phrases_and_fragments_without_categories(self):
        lexicon = EnglishLexicon(['prime_number', 'prime_time', 'alarm_clock', 'biological_clock',
                                 'ball', 'base', 'bat', 'cap', 'bus', 'car', 'train', 'ship'])
        phrase = PhraseCompletions(lexicon)
        self.assertEqual(phrase.encode(['number', 'time'])[0, 1, 0], 1)
        self.assertEqual(phrase.encode(['alarm', 'biological'])[0, 1, 1], 1)
        self.assertEqual(phrase.encode(['unknown', 'absent']).sum(), 0)
        model = FakeEmbedder()
        store = EmbeddingStore(model, 'fake', revision='1')
        provider = SubstringSimilarity(lexicon, store)
        words = ['ballroom', 'basement', 'batmobile', 'capstone', 'incubus', 'oscar', 'quatrain', 'situationship']
        values = provider.encode(words)
        self.assertGreater(values[0, 1, 0], 0)
        self.assertGreater(values[4, 5, 1], 0)
        self.assertEqual(set(model.calls), {'ball', 'base', 'bat', 'cap', 'bus', 'car', 'train', 'ship'})
        provider.encode(words)
        self.assertEqual(len(model.calls), 8)

    def test_disk_cache_reuse_versions_resources_and_provider_order(self):
        class Counting(CharacterOverlap):
            calls = 0
            def encode(self, words):
                self.calls += 1
                return super().encode(words)
        with tempfile.TemporaryDirectory() as directory:
            a = Counting()
            result = EdgeFeatureComposer([a], cache=TensorCache(directory)).encode(['bough', 'cough'])
            b = Counting()
            reused = EdgeFeatureComposer([b, Anagrams()], cache=TensorCache(directory)).encode(['bough', 'cough'])
            self.assertEqual(b.calls, 0)
            torch.testing.assert_close(reused[..., :3], result)
            b.cache_identity = dict(b.cache_identity, version=2)
            EdgeFeatureComposer([b], cache=TensorCache(directory)).encode(['bough', 'cough'])
            self.assertEqual(b.calls, 1)
            EdgeFeatureComposer([b], cache=TensorCache(directory, refresh=True)).encode(['bough', 'cough'])
            self.assertEqual(b.calls, 2)
            lex1, lex2 = EnglishLexicon(['prime_time']), EnglishLexicon(['prime_time', 'prime_number'])
            first = EdgeFeatureComposer([PhraseCompletions(lex1)], cache=TensorCache(directory)).encode(['time', 'number'])
            second = EdgeFeatureComposer([PhraseCompletions(lex2)], cache=TensorCache(directory)).encode(['time', 'number'])
            self.assertEqual(first[0, 1, 0], 0)
            self.assertEqual(second[0, 1, 0], 1)
            model = FakeEmbedder()
            EmbeddingStore(model, 'fake', revision='1', cache=TensorCache(directory)).encode(['word'])
            other = FakeEmbedder()
            EmbeddingStore(other, 'fake', revision='1', cache=TensorCache(directory)).encode(['word'])
            self.assertEqual(other.calls, [])
            EmbeddingStore(other, 'fake', revision='2', cache=TensorCache(directory)).encode(['word'])
            self.assertEqual(other.calls, ['word'])

    def test_real_wordnet_bounds_permutation_and_partial_states(self):
        words = ['ballroom', 'basement', 'batmobile', 'capstone', 'least', 'slate', 'stale', 'tesla',
                 'number', 'time', 'suspect', 'minister', 'kayak', 'level', 'mom', 'race car']
        model = FakeEmbedder()
        nodes, edges, _ = build_graph_features(model, 'fake', revision='1', char_dim=16)
        full_x, full_e = nodes.encode(words), edges.encode(words)
        perm = torch.randperm(16)
        torch.testing.assert_close(nodes.encode([words[i] for i in perm]), full_x[perm])
        torch.testing.assert_close(edges.encode([words[i] for i in perm]), full_e[perm][:, perm])
        self.assertEqual(full_e.shape, (16, 16, 15))
        datasets, loaders = make_state_loaders(frame(words), model, None, 2,
                                               feature_builder=nodes, edge_providers=edges)
        self.assertEqual([len(datasets[s]) for s in (2, 3, 4)], [6, 4, 1])
        for size, dataset in datasets.items():
            self.assertIsInstance(dataset, GraphConnectionsDataset)
            for sample in dataset:
                positions = [words.index(w) for w in sample['word_list']]
                torch.testing.assert_close(sample['x'], full_x[positions])
                torch.testing.assert_close(sample['edge_features'], full_e[positions][:, positions])
            self.assertEqual(next(iter(loaders[size]))['x'].shape[1], 4 * size)

    def test_optional_invariant_edges_and_candidate_witnesses_end_to_end(self):
        import itertools

        words = [
            'wind', 'wine', 'wing', 'wink',
            'gnu', 'knew', 'new', 'nu',
            'least', 'slate', 'stale', 'tesla',
            'cat', 'dog', 'horse', 'sheep',
        ]
        lexicon = EnglishLexicon()
        target_provider = SharedLetterEditTargets(lexicon)
        gidx = torch.tensor(list(itertools.combinations(range(16), 4)), dtype=torch.long)
        fast = target_provider.encode_candidates(words, gidx)
        # Verify bit-for-bit equivalence with the naive intersection loop across all 1,820 quartets.
        naive = torch.zeros_like(fast)
        ops = ('substitution', 'deletion')
        aligns = ('first', 'last', 'internal_from_start', 'internal_from_end', 'anywhere')
        for ch, (op, align) in enumerate((o, a) for o in ops for a in aligns):
            groups = [target_provider.witnesses(w, op, align) for w in words]
            for row, positions in enumerate(gidx.tolist()):
                shared = frozenset.intersection(*(groups[i] for i in positions))
                naive[row, ch] = target_provider.score(shared, op)
        torch.testing.assert_close(fast, naive)
        # Quartet (0, 1, 2, 3) is ['wind', 'wine', 'wing', 'wink'] -> shared deletion target 'win'.
        self.assertGreater(fast[0].sum().item(), 0.0)

        model = FakeEmbedder()
        nodes, edges, _ = build_graph_features(
            model, 'fake', revision='1', char_dim=16, use_spelling=False,
            include_phonetics=True, include_letter_edits=True,
            include_concept_witnesses=True, include_edit_targets=True,
        )
        self.assertEqual(edges.dim, 52)
        self.assertEqual(len(edges.candidate_feature_channels), 11)
        _, loaders = make_state_loaders(frame(words), model, None, 2,
                                        feature_builder=nodes, edge_providers=edges)
        artifacts = candidate_artifacts()
        scorer = StandaloneCandidateGINE(
            in_dim=nodes.dim, edge_dim=edges.dim, group_idx=artifacts[4]['idx'],
            edge_hidden=16, gine_layers=2, readout_width=16, projection_width=16,
            lin_layers=1, lin_width=16, attn_layers=1, attn_width=16, attn_heads=4,
            edge_summary_width=16, **edges.model_options,
        )
        scorer.eval()
        with torch.inference_mode():
            for size in (2, 3, 4):
                batch = next(iter(loaders[size]))
                scores = scorer(
                    batch['x'],
                    group_idx=artifacts[size]['idx'],
                    edge_features=batch['edge_features'],
                    candidate_edge_features=batch['candidate_edge_features'],
                )
                self.assertEqual(scores.shape, (batch['x'].shape[0], artifacts[size]['idx'].shape[0], 1))
                self.assertTrue(torch.isfinite(scores).all())

    def test_disjoint_complement_gine_zero_init_equivariance_and_gradients(self):
        import itertools

        words = [
            'wind', 'wine', 'wing', 'wink',
            'gnu', 'knew', 'new', 'nu',
            'least', 'slate', 'stale', 'tesla',
            'cat', 'dog', 'horse', 'sheep',
        ]
        model = FakeEmbedder()
        nodes, edges, _ = build_graph_features(
            model, 'fake', revision='1', char_dim=16, use_spelling=False,
            include_phonetics=True, include_letter_edits=True,
            include_concept_witnesses=True, include_edit_targets=True,
        )
        _, loaders = make_state_loaders(frame(words), model, None, 1,
                                        feature_builder=nodes, edge_providers=edges)
        artifacts = candidate_artifacts()
        base_kwargs = dict(
            in_dim=nodes.dim, edge_dim=edges.dim,
            edge_hidden=16, gine_layers=2, readout_width=16, projection_width=16,
            lin_layers=1, lin_width=16, attn_layers=1, attn_width=16, attn_heads=4,
            **edges.model_options,
        )
        torch.manual_seed(10)
        ref = StandaloneCandidateGINE(group_idx=artifacts[4]['idx'], **base_kwargs).eval()
        for use_edge_cut in (False, True):
            torch.manual_seed(10)
            disj = DisjointComplementGINE(
                group_idx=artifacts[4]['idx'],
                comp_hidden=16, edge_cut_width=8 if use_edge_cut else 0,
                use_edge_cut=use_edge_cut, comp_dropout=0.0, **base_kwargs,
            ).eval()
            with torch.inference_mode():
                for size in (2, 3, 4):
                    batch = next(iter(loaders[size]))
                    r_out = ref(
                        batch['x'], group_idx=artifacts[size]['idx'],
                        edge_features=batch['edge_features'],
                        candidate_edge_features=batch['candidate_edge_features'],
                    )
                    d_out = disj(
                        batch['x'], group_idx=artifacts[size]['idx'],
                        edge_features=batch['edge_features'],
                        candidate_edge_features=batch['candidate_edge_features'],
                    )
                    torch.testing.assert_close(d_out, r_out)

            # Activate residual head and verify exact permutation equivariance on 16- and 12-word states.
            with torch.no_grad():
                torch.manual_seed(99)
                disj.complement_head[-1].weight.normal_(0.0, 0.5)
                disj.complement_head[-1].bias.fill_(0.1)
            for size in (3, 4):
                n_w = size * 4
                batch = next(iter(loaders[size]))
                perm = torch.randperm(n_w)
                x_p = batch['x'][:, perm]
                e_p = batch['edge_features'][:, perm][:, :, perm]
                idx = artifacts[size]['idx']
                idx_list = idx.tolist()
                row_of = {tuple(row): r for r, row in enumerate(idx_list)}
                perm_list = perm.tolist()
                # Map each quartet in the permuted board back to its row in the original board.
                mapped = torch.tensor(
                    [row_of[tuple(sorted(perm_list[i] for i in row))] for row in idx_list],
                    dtype=torch.long,
                )
                c_orig = batch['candidate_edge_features']
                c_p = c_orig[:, mapped]
                with torch.inference_mode():
                    out_orig = disj(batch['x'], group_idx=idx, edge_features=batch['edge_features'], candidate_edge_features=c_orig)
                    out_perm = disj(x_p, group_idx=idx, edge_features=e_p, candidate_edge_features=c_p)
                torch.testing.assert_close(out_perm, out_orig[:, mapped], atol=1e-5, rtol=1e-5)

            # Confirm finite non-zero gradients flow to both complement_head and base encoder.
            disj.train()
            batch = next(iter(loaders[4]))
            out = disj(
                batch['x'], group_idx=artifacts[4]['idx'],
                edge_features=batch['edge_features'],
                candidate_edge_features=batch['candidate_edge_features'],
            )
            loss = out[:, 0, 0].sum()
            loss.backward()
            self.assertTrue(torch.isfinite(disj.complement_head[-1].weight.grad).all())
            self.assertGreater(disj.complement_head[-1].weight.grad.abs().sum().item(), 0.0)
            self.assertTrue(torch.isfinite(disj.base.proj[0].weight.grad).all())
            self.assertGreater(disj.base.proj[0].weight.grad.abs().sum().item(), 0.0)

    def test_tensor_cache_put_many_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = TensorCache(directory)
            ident = {'type': 'test_emb', 'version': 1}
            entries = [
                (ident, ['alpha'], torch.tensor([1.0, 2.0, 3.0])),
                (ident, ['beta'], torch.tensor([4.0, 5.0, 6.0])),
                (ident, ['gamma'], torch.tensor([7.0, 8.0, 9.0])),
            ]
            cache.put_many(entries)
            for _, words, expected in entries:
                torch.testing.assert_close(cache.get(ident, words), expected)
            reloaded = TensorCache(directory)
            for _, words, expected in entries:
                torch.testing.assert_close(reloaded.get(ident, words), expected)
            self.assertIsNone(reloaded.get(ident, ['missing']))



if __name__ == '__main__':
    unittest.main()
