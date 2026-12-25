"""Tests for adapting synthetic sampler JSON into the GINE data loader."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from nyt_connections_solver.data_loader import (
    ConnectionsDataset,
    SYNTHETIC_TIER_ORDER,
    load_synthetic_connections,
    make_state_loaders,
)


class DummyEmbedder:
    def encode(self, words, convert_to_tensor=True):
        return torch.arange(len(words) * 4, dtype=torch.float32).view(len(words), 4)


def _sample_puzzle(offset=0):
    return {
        'board': [f'w{offset}_{i}' for i in range(16)],
        'groups': [
            {
                'tier': 'yellow',
                'label': f'yellow-{offset}',
                'tiles': [f'Y{offset}_0', f'y{offset}_1', f'y{offset}_2', f'y{offset}_3'],
            },
            {
                'tier': 'green',
                'label': f'green-{offset}',
                'tiles': [f'g{offset}_0', f'g{offset}_1', f'g{offset}_2', f'g{offset}_3'],
            },
            {
                'tier': 'blue',
                'label': f'blue-{offset}',
                'tiles': [f'b{offset}_0', f'b{offset}_1', f'b{offset}_2', f'b{offset}_3'],
            },
            {
                'tier': 'purple',
                'label': f'purple-{offset}',
                'tiles': [f'p{offset}_0', f'p{offset}_1', f'p{offset}_2', f'p{offset}_3'],
            },
        ],
    }


class SyntheticDataLoaderTests(unittest.TestCase):
    def test_loads_synthetic_json_in_canonical_tier_order_and_prepares_states(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'train_silver_plus.json'
            path.write_text(json.dumps([_sample_puzzle(0), _sample_puzzle(1)]), encoding='utf-8')
            frame = load_synthetic_connections(path)

            self.assertEqual(list(frame.columns), ['date', 'category', 'connections'])
            self.assertEqual(len(frame), 8)
            self.assertEqual(
                frame['date'].tolist(),
                ['train_silver_plus:00000'] * 4 + ['train_silver_plus:00001'] * 4,
            )
            self.assertEqual(
                frame['category'].iloc[:4].tolist(),
                [f'{tier}-0' for tier in SYNTHETIC_TIER_ORDER],
            )
            # Lowercasing normalized 'Y0_0' -> 'y0_0' in the last (yellow) row.
            self.assertEqual(frame['connections'].iloc[3][0], 'y0_0')

            datasets, loaders = make_state_loaders(frame, DummyEmbedder(), None, batch_size=2, shuffle=False)
            self.assertEqual({k: len(v) for k, v in datasets.items()}, {2: 12, 3: 8, 4: 2})
            batch4 = next(iter(loaders[4]))
            self.assertEqual(tuple(batch4['x'].shape), (2, 16, 4))
            self.assertEqual(len(batch4['word_list']), 2)
            self.assertEqual(len(batch4['word_list'][0]), 16)

    def test_custom_prefix_and_dict_wrapper(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'wrapped.json'
            path.write_text(json.dumps({'puzzles': [_sample_puzzle(0)]}), encoding='utf-8')
            frame = load_synthetic_connections(path, prefix='pilot-val')
            self.assertEqual(frame['date'].unique().tolist(), ['pilot-val:00000'])

    def test_rejects_malformed_puzzles(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            empty = Path(tmpdir) / 'empty.json'
            empty.write_text('[]', encoding='utf-8')
            with self.assertRaises(ValueError):
                load_synthetic_connections(empty)

            dup_tile = _sample_puzzle(0)
            dup_tile['groups'][1]['tiles'][0] = dup_tile['groups'][0]['tiles'][0].lower()
            bad_dup = Path(tmpdir) / 'dup.json'
            bad_dup.write_text(json.dumps([dup_tile]), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_synthetic_connections(bad_dup)

            dup_tier = _sample_puzzle(0)
            dup_tier['groups'][1]['tier'] = 'yellow'
            bad_tier = Path(tmpdir) / 'tier.json'
            bad_tier.write_text(json.dumps([dup_tier]), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_synthetic_connections(bad_tier)

    def test_loads_pilot_val_if_present(self):
        pilot_val = ROOT / 'data/datasets/pilot-v1/val_silver_plus.json'
        if not pilot_val.is_file():
            self.skipTest('Local pilot-v1 dataset not present')
        frame = load_synthetic_connections(pilot_val)
        self.assertEqual(frame['date'].nunique(), 74)
        self.assertEqual(len(frame), 74 * 4)
        boards = ConnectionsDataset.prepare(frame.iloc[:12], DummyEmbedder(), None, None)
        self.assertEqual(len(boards), 3)


if __name__ == '__main__':
    unittest.main()
