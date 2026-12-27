"""Floor behavior, numerical stability, and preserved mass objective."""
import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from nyt_connections_solver.training import (
    peel_off_artifacts,
    peel_off_plackett_luce,
    probability_mass_with_floor,
)


def state_loss(scores, relevance):
    log_probs = scores.squeeze(-1).log_softmax(dim=1)
    return -torch.logsumexp(log_probs[:, relevance], dim=1).mean()


class ProbabilityFloorTests(unittest.TestCase):
    def test_zero_weight_and_already_satisfied_floor_preserve_mass(self):
        logits = torch.tensor([[3., 1., -2.]])
        labels = torch.tensor([True, True, False])
        expected = state_loss(logits[..., None], labels)
        torch.testing.assert_close(probability_mass_with_floor(logits, labels, weight=0), expected, rtol=0, atol=0)
        torch.testing.assert_close(probability_mass_with_floor(logits, labels, weight=.1), expected, rtol=0, atol=0)

    def test_only_correct_candidates_below_floor_are_penalized(self):
        probabilities = torch.tensor([[.97, .001, .029]])
        logits = probabilities.log().requires_grad_()
        labels = torch.tensor([True, True, False])
        difference = probability_mass_with_floor(logits, labels, weight=.1) - state_loss(logits[..., None], labels)
        self.assertAlmostEqual(difference.item(), .1 * math.log(.05/.001)/2, places=6)
        difference.backward()
        self.assertLess(logits.grad[0, 1].item(), -.049)
        # The unrelated incorrect candidate is not itself assigned a probability floor.
        self.assertGreater(logits.grad[0, 2].item(), 0)

    def test_variable_positive_counts_shift_permutation_and_extremes(self):
        logits = torch.tensor([[1000., -1000., 0., 1.], [1., 2., 3., 4.]], requires_grad=True)
        labels = torch.tensor([[True, True, False, False], [True, True, True, False]])
        value = probability_mass_with_floor(logits, labels)
        expected = sum(probability_mass_with_floor(s[None], p) for s, p in zip(logits, labels))/2
        torch.testing.assert_close(value, expected)
        perm = torch.tensor([3, 0, 2, 1])
        torch.testing.assert_close(value, probability_mass_with_floor(logits[:, perm]+50, labels[:, perm]))
        value.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_invalid_settings_and_labels_rejected(self):
        logits, labels = torch.zeros(1, 3), torch.tensor([True, False, False])
        for kwargs in ({'beta': 0}, {'beta': 1}, {'weight': -1}, {'weight': float('nan')}):
            with self.assertRaises(ValueError):
                probability_mass_with_floor(logits, labels, **kwargs)
        with self.assertRaises(ValueError):
            probability_mass_with_floor(logits, torch.zeros(3, dtype=torch.bool))


class PeelOffPlackettLuceTests(unittest.TestCase):
    def test_size_two_reduces_exactly_to_probability_mass_with_floor(self):
        art = peel_off_artifacts()[2]
        torch.manual_seed(7)
        logits = torch.randn(4, art['idx'].shape[0])
        got = peel_off_plackett_luce(logits, art, floor_weight=0.1, floor_beta=0.1, bipart_weight=0.0)
        expected = probability_mass_with_floor(logits, art['y'], weight=0.1, beta=0.1)
        torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)

    def test_secondary_group_suppression_gradient_and_shift_invariance(self):
        art = peel_off_artifacts()[4]
        pos_idx = art['pos_idx']
        logits = torch.zeros(1, art['idx'].shape[0], requires_grad=True)
        with torch.no_grad():
            logits[0, pos_idx[0]] = 20.0
            logits[0, pos_idx[1:]] = -3.0
        base_loss = probability_mass_with_floor(logits, art['y'], weight=0.0)
        self.assertLess(base_loss.item(), 1e-4)

        pl_loss = peel_off_plackett_luce(logits, art, floor_weight=0.1, floor_beta=0.1, bipart_weight=0.0)
        self.assertGreater(pl_loss.item(), 3.5)
        shifted = peel_off_plackett_luce(logits + 50.0, art, floor_weight=0.1, floor_beta=0.1, bipart_weight=0.0)
        torch.testing.assert_close(pl_loss, shifted, atol=1e-5, rtol=1e-5)

        pl_loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        for idx_i in pos_idx[1:].tolist():
            self.assertLess(logits.grad[0, idx_i].item(), 0.0)

    def test_final_eight_word_bipartition_lifts_fourth_group(self):
        art = peel_off_artifacts()[4]
        pos_idx = art['pos_idx']
        logits_no_bp = torch.zeros(1, art['idx'].shape[0], requires_grad=True)
        logits_bp = torch.zeros(1, art['idx'].shape[0], requires_grad=True)
        with torch.no_grad():
            for t in (logits_no_bp, logits_bp):
                t[0, pos_idx[0]] = 12.0
                t[0, pos_idx[1]] = 9.0
                t[0, pos_idx[2]] = 6.0
                t[0, pos_idx[3]] = -12.0
        loss_no_bp = peel_off_plackett_luce(logits_no_bp, art, floor_weight=0.1, floor_beta=0.1, bipart_weight=0.0)
        loss_bp = peel_off_plackett_luce(logits_bp, art, floor_weight=0.1, floor_beta=0.1, bipart_weight=0.25)
        self.assertGreater(loss_bp.item(), loss_no_bp.item() + 0.5)
        loss_bp.backward()
        self.assertLess(logits_bp.grad[0, pos_idx[3].item()].item(), -0.1)

    def test_rejects_invalid_bipart_weight(self):
        art = peel_off_artifacts()[2]
        logits = torch.zeros(1, art['idx'].shape[0])
        for bad in (-0.1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                peel_off_plackett_luce(logits, art, bipart_weight=bad)
