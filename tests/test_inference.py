"""Prediction contract and artifact round trip on an isolated synthetic bundle."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src import inference
from src.export_models import export_models
from src.inference import ModelLoadError, PredictionInputError, Predictor, file_sha256
from src.train_umsab import run_experiment as first_experiment
from src.tune_sentiment import run_experiment as tune_experiment
from test_train_umsab import fixture


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.data, cls.first, cls.tuning, cls.bundle = (root / name for name in ("data", "first", "tuning", "bundle"))
        fixture(cls.data)
        (cls.data / "test.csv").mkdir()
        with redirect_stdout(io.StringIO()):
            first_experiment(cls.data, cls.first)
            tune_experiment(cls.data, cls.tuning, cls.first)
            # The sentinel directory makes any accidental test read fail.
            cls.manifest = export_models(cls.data, cls.bundle, cls.tuning, cls.first)
        cls.predictor = Predictor.from_directory(cls.bundle)

    @classmethod
    def tearDownClass(cls):
        inference._cached_predictor.cache_clear()
        cls.temp.cleanup()

    def test_roundtrip_and_single_prediction_contract(self):
        self.assertTrue(self.manifest["serialization_validation_predictions_match"])
        self.assertFalse(self.manifest["test_split_loaded"])
        for task in ("language", "sentiment"):
            self.assertTrue(self.manifest["fitted"][task]["validation_predictions_match"])
        text = "Hello @user, I am not happy 🙂!"
        result = self.predictor.predict(text)
        self.assertEqual(result, self.predictor.predict("  " + text + "  "))
        self.assertEqual(set(result), {"lang", "confidence", "top3", "sentiment", "sentiment_confidence"})
        self.assertEqual(len(result["top3"]), 3)
        self.assertEqual(len({item["lang"] for item in result["top3"]}), 3)
        self.assertEqual(result["lang"], result["top3"][0]["lang"])
        self.assertEqual(result["confidence"], result["top3"][0]["probability"])
        scores = [item["probability"] for item in result["top3"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for score in [*scores, result["sentiment_confidence"]]:
            self.assertGreaterEqual(score, 0)
            self.assertLessEqual(score, 1)
        self.assertIn(result["sentiment"], inference.SENTIMENTS)
        json.dumps(result, allow_nan=False)
        self.assertEqual(self.predictor.predict_batch([text, text]), [result, result])
        self.assertEqual(self.predictor.predict_batch([]), [])
        self.assertIn(self.predictor.predict("a" * 1000)["lang"], inference.LANGUAGES)

    def test_input_errors_have_stable_codes(self):
        for value, code in ((None, "invalid_type"), (123, "invalid_type"), ([], "invalid_type"),
                            ("", "empty_text"), ("  ", "empty_text"), ("123🙂", "no_letters"),
                            ("a" * 1001, "text_too_long")):
            with self.subTest(value=repr(value)[:30]), self.assertRaises(PredictionInputError) as caught:
                self.predictor.predict(value)
            self.assertEqual(caught.exception.code, code)

    def test_corruption_and_environment_mismatch_fail_before_deserialization(self):
        for failure in ("corrupt", "version"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temp:
                dest = Path(temp) / "bundle"
                shutil.copytree(self.bundle, dest)
                if failure == "corrupt":
                    with (dest / "language.joblib").open("ab") as stream:
                        stream.write(b"corrupt")
                else:
                    path = dest / "manifest.json"
                    manifest = json.loads(path.read_text())
                    manifest["runtime_versions"]["scikit-learn"] = "0.0.0"
                    path.write_text(json.dumps(manifest))
                with patch("src.inference.joblib.load") as load:
                    with self.assertRaises(ModelLoadError):
                        Predictor.from_directory(dest)
                    load.assert_not_called()

    def test_module_predict_caches_models_and_cli_returns_json_errors(self):
        inference._cached_predictor.cache_clear()
        with patch("src.inference.Predictor.from_directory", return_value=self.predictor) as load:
            inference.predict("hello", self.bundle)
            inference.predict("world", self.bundle)
            load.assert_called_once()
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = inference.main(["123", "--model-dir", str(self.bundle)])
        self.assertEqual(status, 2)
        self.assertEqual(json.loads(stderr.getvalue())["error"]["code"], "no_letters")
        self.assertEqual(stdout.getvalue(), "")

    def test_invalid_probability_output_is_rejected(self):
        with patch.object(self.predictor.language_model, "predict_proba", return_value=np.full((1, 8), np.nan)):
            with self.assertRaisesRegex(RuntimeError, "invalid probabilities"):
                self.predictor.predict("hello")

    def test_export_refuses_to_replace_bundle(self):
        original = file_sha256(self.bundle / "manifest.json")
        with self.assertRaises(FileExistsError):
            export_models(self.data, self.bundle, self.tuning, self.first)
        self.assertEqual(file_sha256(self.bundle / "manifest.json"), original)


if __name__ == "__main__":
    unittest.main()
