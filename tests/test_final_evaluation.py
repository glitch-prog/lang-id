"""Freeze-before-test and unchanged-artifact checks on a synthetic test split."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from sklearn.pipeline import Pipeline

from src.benchmark_inference import benchmark, summarize_latency
from src.benchmark_boundaries import LENGTHS, boundary_text
from src.features import validate_text
from src.export_models import export_models
from src.final_evaluation import evaluate, freeze_protocol
from src.inference import file_sha256
from src.train_umsab import run_experiment as first_experiment, sha256
from src.tune_sentiment import run_experiment as tune_experiment
from test_train_umsab import fixture


class FinalEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.data, cls.first, cls.tuning, cls.bundle = (root / name for name in ("data", "first", "tuning", "bundle"))
        fixture(cls.data)
        test = pd.read_csv(cls.data / "valid.csv", keep_default_na=False)
        for column in ("text", "original_text"):
            test[column] = test[column].str.replace("validationonlytoken", "heldoutonlytoken", regex=False)
        test["split"] = "test"
        test["source_id"] = test.source_id.str.replace(":valid:", ":test:", regex=False)
        test["group_id"] = test.source_id.map(lambda value: hashlib.sha256(value.encode()).hexdigest())
        test.to_csv(cls.data / "test.csv", index=False)
        path = cls.data / "passport.json"
        passport = json.loads(path.read_text())
        passport["sizes"]["test"] = {"after": len(test)}
        passport["artifact_sha256"]["test.csv"] = sha256(cls.data / "test.csv")
        path.write_text(json.dumps(passport))
        with redirect_stdout(io.StringIO()):
            first_experiment(cls.data, cls.first)
            tune_experiment(cls.data, cls.tuning, cls.first)
            export_models(cls.data, cls.bundle, cls.tuning, cls.first)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_freeze_does_not_read_test_and_cannot_overwrite_protocol(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            path = Path(temp) / "protocol.json"
            original_open = Path.open
            def no_test(file, *args, **kwargs):
                self.assertNotEqual(file.name, "test.csv")
                return original_open(file, *args, **kwargs)
            with patch.object(Path, "open", no_test):
                protocol = freeze_protocol(self.bundle, self.data, path)
            self.assertEqual(protocol["minimum_macro_f1"], {"language": 0.95, "sentiment": 0.55})
            self.assertIsNone(protocol["per_language_minimum"])
            self.assertFalse(protocol["test_loaded_by_freeze"])
            with self.assertRaises(FileExistsError):
                freeze_protocol(self.bundle, self.data, path)

    def test_changed_bundle_is_rejected_before_test_access(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            path, bundle = Path(temp) / "protocol.json", Path(temp) / "bundle"
            shutil.copytree(self.bundle, bundle)
            freeze_protocol(bundle, self.data, path)
            with (bundle / "manifest.json").open("a") as stream:
                stream.write("\n")
            original_open = Path.open
            def no_test(file, *args, **kwargs):
                self.assertNotEqual(file.name, "test.csv")
                return original_open(file, *args, **kwargs)
            with patch.object(Path, "open", no_test), self.assertRaisesRegex(ValueError, "Models changed"):
                evaluate(bundle, self.data, path, Path(temp) / "results")

    def test_evaluation_uses_frozen_models_and_preserves_every_input(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            protocol_path, output = Path(temp) / "protocol.json", Path(temp) / "results"
            freeze_protocol(self.bundle, self.data, protocol_path)
            protected = [*self.data.iterdir(), *self.bundle.iterdir(), protocol_path]
            before = {path: file_sha256(path) for path in protected}
            with patch.object(Pipeline, "fit", side_effect=AssertionError("No fitting during final test")):
                meta = evaluate(self.bundle, self.data, protocol_path, output)
            self.assertTrue(meta["test_split_loaded"])
            self.assertEqual(meta["test_rows"], 24)
            self.assertEqual(meta["protocol_sha256"], before[protocol_path])
            self.assertLessEqual(meta["frozen_at_utc"], meta["evaluated_at_utc"])
            self.assertEqual(before, {path: file_sha256(path) for path in protected})
            results = pd.read_csv(output / "comparison.csv")
            self.assertEqual(len(results), 4)
            for task in ("language", "sentiment"):
                selected = results[results.task.eq(task) & results.model.ne("majority_baseline")].iloc[0]
                self.assertAlmostEqual(meta["quality"][task]["value"], selected.macro_f1)
                self.assertEqual(meta["quality"][task]["passed"], selected.macro_f1 >= meta["quality"][task]["minimum"])
            predictions = pd.read_csv(output / "test_predictions.csv")
            self.assertTrue(predictions.source_id.str.contains(":test:").all())
            self.assertNotIn("text", predictions.columns)
            for name, digest in meta["artifact_sha256"].items():
                self.assertEqual(file_sha256(output / name), digest)
            with self.assertRaises(FileExistsError):
                evaluate(self.bundle, self.data, protocol_path, output)

    def test_latency_summary_and_minimum_measurement_count(self):
        summary = summarize_latency([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(summary["p95_ms"], 4.8)
        self.assertEqual(summary["requests"], 5)
        with self.assertRaisesRegex(ValueError, "1000"):
            benchmark(requests=10)

    def test_synthetic_boundary_inputs_have_exact_admissible_lengths(self):
        for length in LENGTHS:
            text = boundary_text(length)
            self.assertEqual(len(text), length)
            self.assertEqual(validate_text(text), text)


if __name__ == "__main__":
    unittest.main()
