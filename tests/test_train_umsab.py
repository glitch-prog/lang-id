"""Isolated experiment fixtures: no real corpus changes or test-split reads."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.train_umsab import CONFIGS, load_train_valid, make_pipeline, run_experiment, sha256
from src.umsab import LANGUAGES, SENTIMENTS


def fixture(data_dir):
    data_dir.mkdir()
    passport = dict(dataset="cardiffnlp/tweet_sentiment_multilingual", revision="a" * 40,
                    policy_version="umsab-preparation-v1", artifact_sha256={}, sizes={}, versions={})
    for split in ("train", "valid"):
        rows = []
        for language in LANGUAGES:
            for sentiment in SENTIMENTS:
                # All 24 joint classes; held-out-only token tests vocabulary isolation.
                marker = "trainingtoken" if split == "train" else "validationonlytoken"
                text = f"{marker} {language} {sentiment} unique example 🙂"
                identity = f"{language}:{split}:{sentiment}"
                rows.append(dict(text=text, original_text=text, language=language,
                                 sentiment=sentiment, split=split, source_id=identity,
                                 group_id=hashlib.sha256(identity.encode()).hexdigest()))
        path = data_dir / f"{split}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        passport["artifact_sha256"][path.name] = sha256(path)
        passport["sizes"][split] = {"after": len(rows)}
    (data_dir / "passport.json").write_text(json.dumps(passport))


def rewrite_valid(data_dir, mutation):
    path = data_dir / "valid.csv"
    part = pd.read_csv(path, keep_default_na=False)
    mutation(part)
    part.to_csv(path, index=False)
    passport_path = data_dir / "passport.json"
    passport = json.loads(passport_path.read_text())
    passport["artifact_sha256"]["valid.csv"] = sha256(path)
    passport_path.write_text(json.dumps(passport))


class UMSABExperimentTests(unittest.TestCase):
    def test_hash_corruption_and_semantic_leakage_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            data_dir = Path(temp) / "data"
            fixture(data_dir)
            path = data_dir / "valid.csv"
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "passport"):
                load_train_valid(data_dir)
            path.write_bytes(original)
            train = pd.read_csv(data_dir / "train.csv")
            rewrite_valid(data_dir, lambda part: part.loc.__setitem__((0, "group_id"), train.loc[0, "group_id"]))
            with self.assertRaisesRegex(ValueError, "leakage in group_id"):
                load_train_valid(data_dir)

    def test_missing_joint_class_and_wrong_original_text_are_rejected(self):
        for column, value, message in (("sentiment", "neutral", "24 language/sentiment"),
                                       ("original_text", "unrelated text", "Original/model")):
            with self.subTest(column=column), tempfile.TemporaryDirectory() as temp:
                data_dir = Path(temp) / "data"
                fixture(data_dir)
                rewrite_valid(data_dir, lambda part: part.loc.__setitem__((0, column), value))
                with self.assertRaisesRegex(ValueError, message):
                    load_train_valid(data_dir)

    def test_post_tokens_preserve_negation_punctuation_and_emoji(self):
        config = next(c for c in CONFIGS if c["model"] == "word_posts_1_2")
        vectorizer = make_pipeline(config).named_steps["tfidf"]
        tokens = vectorizer.build_analyzer()("  I am not happy 🙂!  ")
        self.assertIn("not", tokens)
        self.assertIn("I", tokens)
        self.assertIn("🙂", tokens)
        self.assertIn("!", tokens)
        self.assertIn("not happy", tokens)

    def test_two_task_run_fits_train_only_and_never_opens_test(self):
        with tempfile.TemporaryDirectory() as temp:
            data_dir, report_dir = Path(temp) / "data", Path(temp) / "reports"
            fixture(data_dir)
            # A deliberately unusable sentinel: any attempt to read it fails the test.
            (data_dir / "test.csv").mkdir()
            original_fit = TfidfVectorizer.fit_transform
            fitted_vocabularies = []
            def fit_on_train(vectorizer, texts, *args, **kwargs):
                self.assertEqual(len(texts), 24)
                self.assertTrue(all("trainingtoken" in text for text in texts))
                self.assertFalse(any("validationonlytoken" in text for text in texts))
                result = original_fit(vectorizer, texts, *args, **kwargs)
                fitted_vocabularies.append(vectorizer.vocabulary_)
                self.assertNotIn("validationonlytoken", vectorizer.vocabulary_)
                return result
            original_open = Path.open
            def open_without_test(path, *args, **kwargs):
                self.assertNotEqual(path.name, "test.csv", "Experiment accessed test split")
                return original_open(path, *args, **kwargs)
            with patch.object(TfidfVectorizer, "fit_transform", fit_on_train), patch.object(Path, "open", open_without_test):
                comparison = run_experiment(data_dir, report_dir)
            self.assertEqual(len(fitted_vocabularies), 6)
            self.assertEqual(len(comparison), 8)
            self.assertEqual(set(comparison.task), {"language", "sentiment"})
            meta = json.loads((report_dir / "metadata.json").read_text())
            self.assertFalse(meta["test_split_loaded"])
            self.assertEqual(meta["majority_labels"], {"language": "ar", "sentiment": "negative"})
            selected = json.loads((report_dir / "selected_configs.json").read_text())
            self.assertEqual(set(selected), {"language", "sentiment"})
            predictions = pd.read_csv(report_dir / "validation_predictions.csv")
            self.assertEqual(len(predictions), 8 * 24)
            self.assertNotIn("text", predictions.columns)
            self.assertTrue(predictions.source_id.str.contains(":valid:").all())
            self.assertEqual(len(pd.read_csv(report_dir / "sentiment_by_language.csv")), 4 * 8)
            short = pd.read_csv(report_dir / "validation_slices.csv")
            empty_slice = short.loc[short.slice.eq("lt20")]
            self.assertTrue(empty_slice.rows.eq(0).all())
            self.assertTrue(empty_slice.macro_f1.isna().all())
            for name, digest in meta["artifact_sha256"].items():
                self.assertEqual(sha256(report_dir / name), digest)
            with self.assertRaises(FileExistsError):
                run_experiment(data_dir, report_dir)


if __name__ == "__main__":
    unittest.main()
