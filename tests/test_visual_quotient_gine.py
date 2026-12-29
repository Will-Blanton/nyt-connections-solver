"""Unit tests for the locked `quotient_16e` visual-quotient provider and model."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

_local_nltk = Path(__file__).resolve().parents[1] / "data" / "nltk_data"
if _local_nltk.is_dir():
    import nltk
    if str(_local_nltk) not in nltk.data.path:
        nltk.data.path.insert(0, str(_local_nltk))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nyt_connections_solver.edge_features import (
    EmbeddingStore,
    PrunedLexicalSubset,
    VisualQuotientGridComposer,
    fit_visual_centering,
    render_tile_fixed_font_1line,
    render_tile_tight_crop_1line,
)
from nyt_connections_solver.graph_features import build_graph_features, build_pruned_quotient_features
from nyt_connections_solver.graph_models import QuotientGridCandidateGINE
from nyt_connections_solver.harness import SearchHarness
from nyt_connections_solver.training import candidate_artifacts


class _DummyEncoder:
    dim = 16

    def get_embedding_dimension(self):
        return self.dim

    def eval(self):
        return self

    def requires_grad_(self, _flag):
        return self

    def encode(self, words, **_kwargs):
        out = []
        for w in words:
            g = torch.Generator().manual_seed(sum(ord(c) * (i + 1) for i, c in enumerate(w)))
            out.append(torch.randn(self.dim, generator=g))
        return torch.stack(out) if out else torch.empty(0, self.dim)


class _DummyNodeBuilder:
    def __init__(self, dim: int = 16):
        self.dim = dim
        self._enc = _DummyEncoder()
        self._enc.dim = dim

    def encode(self, words, convert_to_tensor: bool = True):
        t = self._enc.encode(words)
        return t if convert_to_tensor else t.numpy()


def _synthetic_visual_maps(words: list[str], dim: int = 512):
    tight, fixed, cols7 = {}, {}, {}
    for idx, w in enumerate(words):
        g = torch.Generator().manual_seed(1000 + idx)
        tight[w] = F.normalize(torch.randn(dim, generator=g), dim=-1)
        fixed[w] = F.normalize(torch.randn(dim, generator=g), dim=-1)
        cols7[w] = F.normalize(torch.randn(7, dim, generator=g), dim=-1)
    return tight, fixed, cols7


class VisualQuotientGINETests(unittest.TestCase):
    def test_single_line_borderless_renderers(self):
        for word in ("cat", "broken heart", "supercalifragilisticexpialidocious", "i"):
            fx = render_tile_fixed_font_1line(word)
            tg = render_tile_tight_crop_1line(word)
            self.assertEqual(fx.size, (224, 224))
            self.assertEqual(tg.size, (224, 224))
            self.assertEqual(fx.mode, "RGB")
            self.assertEqual(tg.mode, "RGB")

    def test_pruned_subset_and_quotient_grid_bounds_and_symmetry(self):
        words = [f"word{i}" for i in range(16)]
        enc = _DummyEncoder()
        _, base_edges, _ = build_graph_features(
            enc, "dummy", revision="1", use_spelling=False, include_wordnet=True,
            include_concept_witnesses=True, include_edit_targets=True,
        )
        tight, fixed, cols7 = _synthetic_visual_maps(words)
        centering = fit_visual_centering(words[:8], tight, fixed, cols7)
        self.assertEqual(centering["n_train_words"], 8)

        sub16 = PrunedLexicalSubset(base_edges, extra_discrete_names=())
        self.assertEqual(sub16.dim, 6)
        self.assertEqual(sub16.candidate_feature_channels, (5,))
        self.assertEqual(sub16.encode_candidates(words).shape[-1], 1)

        sub17 = PrunedLexicalSubset(base_edges, extra_discrete_names=("exact_anagram",))
        self.assertEqual(sub17.dim, 7)
        self.assertEqual(sub17.candidate_feature_channels, (5,))

        with self.assertRaises(ValueError):
            PrunedLexicalSubset(base_edges, extra_discrete_names=("common_suffix",))

        comp = VisualQuotientGridComposer(
            sub16, centering, tight_cls_map=tight, fixed_cls_map=fixed, cols7_map=cols7, allow_lazy_encode=False,
        )
        self.assertEqual(comp.dim, 57)  # 6 + 2 + 49
        self.assertEqual(comp.prefix_edge_dim, 8)
        e = comp.encode(words)
        self.assertEqual(e.shape, (16, 16, 57))
        self.assertTrue(torch.isfinite(e).all())
        self.assertGreaterEqual(float(e.min()), 0.0)
        self.assertLessEqual(float(e.max()), 1.0)
        # Diagonal self-edges on visual channels must be zero
        self.assertEqual(float(e[torch.arange(16), torch.arange(16), 6:].abs().max()), 0.0)

    def test_quotient_model_param_count_symmetry_and_harness_solve(self):
        words = [
            "alpha", "beta", "gamma", "delta",
            "red", "blue", "green", "yellow",
            "cat", "dog", "bird", "fish",
            "apple", "pear", "plum", "peach",
        ]
        enc = _DummyEncoder()
        _, base_edges, _ = build_graph_features(
            enc, "dummy", revision="1", use_spelling=False, include_wordnet=True,
            include_concept_witnesses=True, include_edit_targets=True,
        )
        tight, fixed, cols7 = _synthetic_visual_maps(words)
        centering = fit_visual_centering(words, tight, fixed, cols7)
        sub16 = PrunedLexicalSubset(base_edges)
        comp = VisualQuotientGridComposer(
            sub16, centering, tight_cls_map=tight, fixed_cls_map=fixed, cols7_map=cols7, allow_lazy_encode=False,
        )

        artifacts = candidate_artifacts()
        model = QuotientGridCandidateGINE(
            group_idx=artifacts[4]["idx"],
            prefix_edge_dim=8,
            out_quotient_dim=8,
            candidate_edge_channels=(5,),
            in_dim=16,
        )
        self.assertEqual(model.adapter_param_count, 360)

        e = comp.encode(words).unsqueeze(0)
        eq = model.compute_quotient_edges(e[..., 8:])
        self.assertEqual(eq.shape, (1, 16, 16, 8))
        self.assertEqual(float((eq - eq.transpose(1, 2)).abs().max()), 0.0)
        self.assertEqual(float(eq[0, torch.arange(16), torch.arange(16)].abs().max()), 0.0)

        harness = SearchHarness.from_model(
            model,
            None,
            input_dim=16,
            device="cpu",
            node_feature_builder=_DummyNodeBuilder(16),
            edge_feature_builder=comp.encode,
            beam_width=4,
        )
        res = harness.solve(words)
        self.assertEqual(len(res.best_groups), 4)
        self.assertEqual(set(w for g in res.best_groups for w in g), set(words))

    def test_eval_synthetic_gine_quotient_feature_and_checkpoint_roundtrip(self):
        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from eval_synthetic_gine import build_experiment_model, evaluate_puzzles
        from nyt_connections_solver.evaluation.search import Puzzle

        words = [
            "alpha", "beta", "gamma", "delta",
            "red", "blue", "green", "yellow",
            "cat", "dog", "bird", "fish",
            "apple", "pear", "plum", "peach",
        ]
        groups = tuple(tuple(words[i : i + 4]) for i in range(0, 16, 4))
        puzzle = Puzzle("test-0", tuple(words), frozenset(map(frozenset, groups)), groups)

        enc = _DummyEncoder()
        tight, fixed, cols7 = _synthetic_visual_maps(words)
        centering = fit_visual_centering(words, tight, fixed, cols7)
        nodes, edges, meta = build_pruned_quotient_features(
            enc, "dummy", centering,
            tight_cls_map=tight, fixed_cls_map=fixed, cols7_map=cols7,
            allow_lazy_encode=False, revision="1",
        )
        self.assertEqual(meta["preset"], "quotient_16e")
        self.assertEqual(edges.dim, 57)
        self.assertEqual(edges.model_options["edge_dim"], 16)

        artifacts = candidate_artifacts()
        model_config = {"in_dim": nodes.dim, **edges.model_options}
        model = build_experiment_model("QuotientGridCandidateGINE", model_config, artifacts[4]["idx"], seed=10)
        self.assertEqual(model.adapter_param_count, 360)
        self.assertEqual(model.edge_dim, 16)

        ev_before = evaluate_puzzles(model, nodes, edges, [puzzle], "cpu", beam_width=4, max_mistakes=4, seed=0)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "model.pt"
            torch.save(
                {
                    "model_class": "QuotientGridCandidateGINE",
                    "model_config": model_config,
                    "model_state_dict": model.state_dict(),
                    "visual_centering": centering,
                },
                ckpt_path,
            )
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            reloaded = build_experiment_model(payload["model_class"], payload["model_config"], artifacts[4]["idx"], seed=0)
            reloaded.load_state_dict(payload["model_state_dict"], strict=True)
            ev_after = evaluate_puzzles(reloaded, nodes, edges, [puzzle], "cpu", beam_width=4, max_mistakes=4, seed=0)
        self.assertEqual(ev_before["games"][0]["solved_colors"], ev_after["games"][0]["solved_colors"])
        self.assertEqual(ev_before["summary"]["mean_correct_groups"], ev_after["summary"]["mean_correct_groups"])


if __name__ == "__main__":
    unittest.main()
