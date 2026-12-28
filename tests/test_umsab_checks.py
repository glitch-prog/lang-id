"""Regression checks for the supplemental reports without performing new test inference."""

import unittest

import numpy as np
import pandas as pd

from scripts.umsab_checks import (
    LABELS, REFERENCES, REPORTS, SUPPLEMENT, complete_predictions, important_features,
    load_frozen, read_csv, review_hi, summarize_predictions,
)


class SupplementalChecks(unittest.TestCase):
    def test_paired_validation_changes_reproduce_metrics(self):
        _, manifest = load_frozen()
        directory = SUPPLEMENT / "validation"
        changes = read_csv(directory / "changes.csv")
        scores = read_csv(directory / "validation.csv")
        for task, reference in REFERENCES.items():
            saved = read_csv(REPORTS / reference / "validation_predictions.csv")
            model = manifest["selection"][task]["config"]["model"]
            rows = saved[(saved.task == task) & (saved.model == model)].set_index("source_id")
            delta = changes[changes.task == task].set_index("source_id")
            self.assertTrue(delta.index.is_unique)
            self.assertTrue(delta.original.equals(rows.loc[delta.index, "predicted_label"]))
            self.assertTrue(delta.true_label.equals(rows.loc[delta.index, "true_label"]))
            for weight, key in [("None", "unweighted"), ("balanced", "balanced")]:
                pred = rows.predicted_label.copy()
                pred.loc[delta.index] = delta[key]
                result, _, _ = summarize_predictions(rows.true_label, pred, LABELS[task])
                expected = scores[(scores.task == task) & (scores.class_weight == weight)].iloc[0]
                for metric, value in result.items():
                    self.assertAlmostEqual(value, float(expected[metric]))

    def test_only_missing_rows_are_scored(self):
        models, manifest = load_frozen()
        added = read_csv(SUPPLEMENT / "audit/added_predictions.csv")
        calls = []

        class RecordedModel:
            def __init__(self, task):
                self.task = task

            def predict(self, texts):
                calls.append((self.task, list(texts.index)))
                return added.set_index("source_id").loc[texts.index, self.task + "_pred"].to_numpy()

        data = complete_predictions({task: RecordedModel(task) for task in models}, manifest)
        self.assertEqual(len(data), 6960)
        self.assertEqual(data.accepted.sum(), 6956)
        self.assertEqual(calls, [(task, added.source_id.tolist()) for task in models])
        self.assertEqual(len(added), 14)
        groups, sample = review_hi(data)
        self.assertEqual(len(sample), 200)
        self.assertEqual(sample.source_id.nunique(), 200)
        self.assertTrue(sample.source_id.str.startswith("hi:test:").all())
        pd.testing.assert_frame_equal(groups, pd.read_csv(SUPPLEMENT / "audit/hi_groups.csv"))

    def test_feature_ranks_and_signs(self):
        models, _ = load_frozen()
        rows = important_features(models)
        self.assertEqual(len(rows), 420)
        self.assertTrue((rows.loc[rows.direction == "positive", "coefficient"] > 0).all())
        self.assertTrue((rows.loc[rows.direction == "negative", "coefficient"] < 0).all())
        for task, model in models.items():
            for label, coef in zip(model.classes_, model[-1].coef_, strict=True):
                top = rows[(rows.task == task) & (rows.label == label) & (rows.global_rank == 1)]
                np.testing.assert_allclose(sorted(top.coefficient), [coef.min(), coef.max()])
        pd.testing.assert_frame_equal(rows, pd.read_csv(SUPPLEMENT / "audit/features.csv", keep_default_na=False))
