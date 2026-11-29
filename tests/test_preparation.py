"""Checks for irreversible data loss and leakage mistakes in preparation rules."""
import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.features import validate_text
from src.preparation import (clean_rows, connected_groups, find_near_edges, text_keys,
                             verify_partitions, prepare_papluca, load_prepared_report)


class PreparationTests(unittest.TestCase):
    def test_saved_result_checks_sources_and_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, out = Path(directory) / 'raw', Path(directory) / 'prepared'
            raw.mkdir()
            for split, text in zip(['train', 'valid', 'test'],
                                   ['apple fruit orchard', 'deep ocean waves', 'brisk winter snow']):
                pd.DataFrame({'text': [text], 'labels': ['en']}).to_csv(raw / f'{split}.csv', index=False)
            with self.assertRaises(ValueError):
                prepare_papluca(raw, raw, progress=None)
            prepare_papluca(raw, out, batch_size=2, progress=None)
            report = load_prepared_report(raw, out)
            self.assertEqual(report['sizes']['after'].sum(), 3)
            output = out / 'train.csv'
            original = output.read_bytes()
            output.write_bytes(original + b'\n')
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                load_prepared_report(raw, out)
            output.write_bytes(original)
            with (raw / 'train.csv').open('a') as stream:
                stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'Source train changed'):
                load_prepared_report(raw, out)

    def test_full_search_and_transitive_groups(self):
        # A-B and B-C exceed 0.90, A-C does not; isolated zero vector stays separate.
        angles = np.deg2rad([0, 20, 40])
        matrix = csr_matrix(np.vstack([np.c_[np.cos(angles), np.sin(angles)], [0, 0]]))
        edges = find_near_edges(matrix, batch_size=1)
        self.assertEqual(set(edges[['left', 'right']].itertuples(index=False, name=None)), {(0, 1), (1, 2)})
        keys = ['alpha', 'beta', 'gamma', 'zero']
        groups = connected_groups(keys, edges)
        self.assertEqual(groups['alpha'], groups['gamma'])
        self.assertNotEqual(groups['alpha'], groups['zero'])
        raw = pd.DataFrame({'text': keys, 'labels': ['en'] * 4,
                            'source_split': ['train', 'valid', 'test', 'test'], 'source_index': [0, 0, 0, 1]})
        raw['text_key'] = text_keys(raw.text)
        audit, _ = clean_rows(raw, groups)
        self.assertEqual(audit.retained.tolist(), [True, False, False, True])
        self.assertEqual(verify_partitions(audit, edges, keys).shared_groups.sum(), 0)

    def test_cleanup_order_conflicts_and_overlapping_reasons(self):
        rows = [
            (' Hello  WORLD ', 'en', 'train'), ('shared', 'en', 'train'),
            ('a' * 1000, 'en', 'train'), ('a' * 1001, 'en', 'train'),
            ('123', 'en', 'train'), ('', 'en', 'train'), (None, 'en', 'train'),
            ('hello world', 'en', 'valid'), ('SHARED', 'de', 'valid'),
        ]
        raw = pd.DataFrame(rows, columns=['text', 'labels', 'source_split']).astype({'text': 'string'})
        raw['source_index'] = range(len(raw))
        raw['text_key'] = text_keys(raw.text)
        keys = raw.text_key.dropna().drop_duplicates().tolist()
        groups = connected_groups(keys, pd.DataFrame(columns=['left', 'right']))
        audit, flags = clean_rows(raw, groups)
        self.assertEqual(audit.removal_reason.tolist(), [
            '', 'label_conflict', '', 'too_long', 'no_letters', 'empty_text', 'missing_text',
            'duplicate_key', 'label_conflict',
        ])
        self.assertTrue(flags.at[5, 'empty_text'] and flags.at[5, 'no_letters'])
        self.assertEqual(audit.at[0, 'text'], 'Hello  WORLD')  # Never train on the casefolded key.
        self.assertEqual(sum(audit.retained), 2)
        self.assertEqual(raw.at[0, 'text'], ' Hello  WORLD ')

    def test_inference_contract_preserves_content(self):
        text = '  Hello  Мир 🤷🏽\u200d♀️!  '
        self.assertEqual(validate_text(text), text.strip())
        self.assertEqual(len(validate_text('a' * 1000)), 1000)
        self.assertEqual(validate_text('я'), 'я')
        for bad in ['', '   ', '🙂123', 'a' * 1001]:
            with self.subTest(value=bad[:10]), self.assertRaises(ValueError):
                validate_text(bad)
        with self.assertRaises(TypeError):
            validate_text(None)


if __name__ == '__main__':
    unittest.main()
