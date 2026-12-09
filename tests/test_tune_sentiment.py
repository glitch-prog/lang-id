"""Bounded tuning checks on synthetic data; real reports are never modified."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.train_umsab import load_train_valid, run_experiment as first_experiment, sha256
from src.tune_sentiment import C_VALUES, FEATURE_SETS, load_reference, make_pipeline, run_experiment
from test_train_umsab import fixture


class SentimentTuningTests(unittest.TestCase):
    def test_union_retains_post_tokens_and_normalizes_combined_features(self):
        model = make_pipeline("word_char", 0.3)
        texts = ["I am not happy 🙂!", "I am happy 🙂!", "not happy today !", "happy today 🙂!"]
        model.fit(texts, ["negative", "positive", "negative", "positive"])
        features = model.named_steps["features"]
        word = dict(features.transformer_list)["word"]
        for token in ("not", "I", "🙂", "!", "not happy"):
            self.assertIn(token, word.vocabulary_)
        matrix = model[:-1].transform(texts)
        np.testing.assert_allclose(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel(), 1.0, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "Unknown feature"):
            make_pipeline("unsupported", 1.0)

    def test_full_grid_reads_no_test_and_fits_both_branches_on_train_only(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            data, reference, output = (Path(temp) / name for name in ("data", "first", "second"))
            fixture(data)
            first_experiment(data, reference)
            reference_before = {p.name: sha256(p) for p in reference.iterdir()}
            (data / "test.csv").mkdir()
            original_open, original_fit = Path.open, TfidfVectorizer.fit_transform
            fitted_analyzers = set()
            def no_test(path, *args, **kwargs):
                self.assertNotEqual(path.name, "test.csv")
                return original_open(path, *args, **kwargs)
            def fit_train(vectorizer, texts, *args, **kwargs):
                self.assertTrue(all("trainingtoken" in text for text in texts))
                self.assertFalse(any("validationonlytoken" in text for text in texts))
                fitted_analyzers.add(vectorizer.analyzer)
                return original_fit(vectorizer, texts, *args, **kwargs)
            with patch.object(Path, "open", no_test), patch.object(TfidfVectorizer, "fit_transform", fit_train):
                comparison = run_experiment(data, output, reference)
            self.assertEqual(fitted_analyzers, {"word", "char_wb"})
            self.assertEqual(len(comparison), 1 + len(C_VALUES) * len(FEATURE_SETS))
            meta = json.loads((output / "metadata.json").read_text())
            self.assertTrue(meta["anchor_predictions_match"])
            self.assertFalse(meta["test_split_loaded"])
            self.assertFalse(meta["language_retrained"])
            selected = json.loads((output / "selected_configs.json").read_text())
            previous = json.loads((reference / "selected_configs.json").read_text())
            self.assertEqual(selected["language"], previous["language"])
            learned = comparison[comparison.model.ne("majority_baseline")]
            self.assertAlmostEqual(selected["sentiment"]["validation_macro_f1"], learned.macro_f1.max())
            predictions = pd.read_csv(output / "validation_predictions.csv")
            self.assertEqual(len(predictions), len(comparison) * 24)
            self.assertNotIn("text", predictions.columns)
            self.assertTrue(predictions.source_id.str.contains(":valid:").all())
            paired = pd.read_csv(output / "comparison_vs_first.csv")
            self.assertTrue(paired[["both_correct", "new_only_correct", "reference_only_correct", "both_wrong"]].sum(axis=1).eq(24).all())
            anchor = paired[paired.model.eq("char_wb_2_5_C1")].iloc[0]
            self.assertEqual(anchor.new_only_correct, 0)
            self.assertEqual(anchor.reference_only_correct, 0)
            self.assertEqual(len(pd.read_csv(output / "language_deltas.csv")), len(learned) * 8)
            for name, digest in meta["artifact_sha256"].items():
                self.assertEqual(sha256(output / name), digest)
            self.assertEqual(reference_before, {p.name: sha256(p) for p in reference.iterdir()})
            with self.assertRaises(FileExistsError):
                run_experiment(data, output, reference)

    def test_reference_hash_and_dataset_mismatch_are_rejected(self):
        for mismatch in ("artifact", "dataset"):
            with self.subTest(mismatch=mismatch), tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
                data, reference = Path(temp) / "data", Path(temp) / "reference"
                fixture(data)
                first_experiment(data, reference)
                _, valid, passport, hashes = load_train_valid(data)
                if mismatch == "artifact":
                    with (reference / "comparison.csv").open("a") as f:
                        f.write("\n")
                    message = "artifact mismatch"
                else:
                    path = reference / "metadata.json"
                    meta = json.loads(path.read_text())
                    meta["train_sha256"] = "0" * 64
                    path.write_text(json.dumps(meta))
                    message = "different datasets"
                with self.assertRaisesRegex(ValueError, message):
                    load_reference(reference, valid, passport, hashes)


if __name__ == "__main__":
    unittest.main()
