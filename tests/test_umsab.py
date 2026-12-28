"""Synthetic fixtures only: source integrity, dual-label cleanup and notebook run.

No fixture is saved in project data/ or presented as a UMSAB EDA result.
"""

import io
import json
import shutil
import ssl
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.umsab import (
    LANGUAGES, SENTIMENTS, SOURCE_SPLITS, clean_umsab, create_https_context, download_umsab,
    expected_source_files, load_umsab, load_prepared, save_prepared,
    source_label_id, template_key, verify_partitions, verify_raw,
)

ROOT = Path(__file__).resolve().parents[1]
REVISION = "a" * 40


def fake_source():
    """All 8×3×3 joint classes, deliberately distinguishable fixture texts."""
    files = {
        "README.md": b"Synthetic fixture for tests, not actual corpus metadata.\n",
        "tweet_sentiment_multilingual.py": b'names = ["negative", "neutral", "positive"]\n',
    }
    for language, config in LANGUAGES.items():
        for split, source_split in SOURCE_SPLITS.items():
            rows = [{"text": f"Fixture {language} {split} {sentiment} unique text", "label": str(label)}
                    for label, sentiment in enumerate(SENTIMENTS)]
            # Empty strings and 'NA' strings exercise pandas missing-value handling.
            if language == "en" and split == "train":
                rows.extend([{"text": "NA", "label": 1}, {"text": None, "label": 1},
                             {"text": "", "label": 0}, {"text": "123🙂", "label": 2}])
            files[f"data/{config}/{source_split}.jsonl"] = (
                "\n".join(json.dumps(row) for row in rows) + "\n"
            ).encode()
    return files


def fake_urlopen(files, calls):
    def open_url(request, timeout, context):
        if not context.check_hostname or context.verify_mode != ssl.CERT_REQUIRED:
            raise AssertionError("HTTPS verification must remain enabled for every request")
        url = request.full_url
        calls.append(url)
        if "/api/datasets/" in url:
            return io.BytesIO(json.dumps({"sha": REVISION}).encode())
        prefix = f"/resolve/{REVISION}/"
        if prefix not in url:
            raise AssertionError(f"Not an immutable revision: {url}")
        return io.BytesIO(files[url.split(prefix, 1)[1]])
    return open_url


def create_snapshot(raw_dir):
    calls = []
    with patch("urllib.request.urlopen", side_effect=fake_urlopen(fake_source(), calls)):
        download_umsab(raw_dir, progress=None)
    return calls


def frame_from_rows(rows):
    frame = pd.DataFrame(rows, columns=["text", "language", "sentiment", "split"])
    frame["source_id"] = [f"fixture:{i}" for i in frame.index]
    return frame.astype({"text": "string"})


class UMSABTests(unittest.TestCase):
    def test_string_source_labels_and_rejection_of_ambiguous_values(self):
        for label in range(len(SENTIMENTS)):
            self.assertEqual(source_label_id(label, SENTIMENTS), label)
            self.assertEqual(source_label_id(str(label), SENTIMENTS), label)
        for invalid in (None, True, False, 0.0, -1, 3, "3", "-1", "01", " 1", "1 ", "positive", ""):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                source_label_id(invalid, SENTIMENTS)

    def test_missing_macos_ca_uses_system_bundle_without_disabling_tls(self):
        # A real default context retains verification settings; only the
        # platform CA-loading operations are mocked for a deterministic test.
        context = ssl.create_default_context()
        with patch("src.umsab.sys.platform", "darwin"), \
             patch("src.umsab.ssl.create_default_context", return_value=context), \
             patch.object(ssl.SSLContext, "cert_store_stats", return_value={"x509_ca": 0}), \
             patch("src.umsab.Path.is_file", return_value=True), \
             patch.object(ssl.SSLContext, "load_verify_locations") as load:
            self.assertIs(create_https_context(), context)
            load.assert_called_once_with(cafile=str(Path("/etc/ssl/cert.pem")))
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)

    def test_configured_ca_store_is_preserved_and_custom_bundle_is_added(self):
        context = ssl.create_default_context()
        with patch("src.umsab.sys.platform", "darwin"), \
             patch("src.umsab.ssl.create_default_context", return_value=context), \
             patch.object(ssl.SSLContext, "cert_store_stats", return_value={"x509_ca": 1}), \
             patch.object(ssl.SSLContext, "load_verify_locations") as load:
            create_https_context()
            load.assert_not_called()
            self.assertIs(create_https_context(Path("custom-ca.pem")), context)
            load.assert_called_once_with(cafile="custom-ca.pem")
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)

    def test_certificate_failure_is_actionable_without_insecure_retry(self):
        for error in (ssl.SSLCertVerificationError(1, "untrusted issuer"),
                      urllib.error.URLError(ssl.SSLCertVerificationError(1, "untrusted issuer"))):
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as temporary:
                raw_dir = Path(temporary) / "raw"
                context = ssl.create_default_context()
                with patch("urllib.request.urlopen", side_effect=error) as request, \
                     patch("src.umsab.create_https_context", return_value=context) as make_context:
                    with self.assertRaisesRegex(RuntimeError, "CA_FILE"):
                        download_umsab(raw_dir, progress=None, ca_file="custom-ca.pem")
                    make_context.assert_called_once_with("custom-ca.pem")
                    self.assertEqual(request.call_count, 1)
                    self.assertIs(request.call_args.kwargs["context"], context)
                    self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
                    self.assertTrue(context.check_hostname)
                self.assertFalse(raw_dir.exists())

    def test_pinned_download_offline_reuse_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw_dir = Path(temporary) / "raw"
            calls = create_snapshot(raw_dir)
            self.assertEqual(len(calls), 1 + len(expected_source_files()))
            self.assertEqual(verify_raw(raw_dir)["revision"], REVISION)
            with patch("urllib.request.urlopen", side_effect=AssertionError("Unexpected network")):
                download_umsab(raw_dir, progress=None)
            raw = load_umsab(raw_dir)
            self.assertIn("NA", raw.text.tolist())
            self.assertEqual(raw.text.isna().sum(), 1)
            with self.assertRaisesRegex(ValueError, "differs from existing"):
                download_umsab(raw_dir, revision="b" * 40, progress=None)
            path = raw_dir / "data/english/train.jsonl"
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "Raw source changed"):
                verify_raw(raw_dir)

    def test_failed_download_does_not_publish_partial_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw_dir = Path(temporary) / "raw"
            with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
                with self.assertRaisesRegex(RuntimeError, "Cannot download UMSAB"):
                    download_umsab(raw_dir, revision=REVISION, progress=None)
            self.assertFalse(raw_dir.exists())
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_exact_conflicts_consider_both_targets_and_precedence(self):
        raw = frame_from_rows([
            (" Same text ", "en", "positive", "train"),
            ("Same text", "en", "negative", "valid"),
            ("Another text", "en", "neutral", "train"),
            ("Another text", "de", "neutral", "test"),
            (" hello WORLD! 🙂 ", "en", "positive", "train"),
            ("hello WORLD! 🙂", "en", "positive", "valid"),
            (None, "en", "neutral", "train"),
            ("", "en", "neutral", "train"),
            ("123🙂", "en", "neutral", "train"),
            ("a" * 1001, "en", "neutral", "train"),
            ("a" * 1000, "en", "neutral", "train"),
        ])
        audit, flags = clean_umsab(raw)
        by_id = audit.set_index("source_id")
        self.assertTrue(by_id.loc[[f"fixture:{i}" for i in range(4)], "removal_reason"].eq("exact_label_conflict").all())
        self.assertEqual(by_id.at["fixture:5", "removal_reason"], "duplicate_exact")
        self.assertEqual(by_id.at["fixture:4", "text"], "hello WORLD! 🙂")
        self.assertEqual(by_id.at["fixture:4", "original_text"], " hello WORLD! 🙂 ")
        self.assertEqual(by_id.loc[[f"fixture:{i}" for i in range(6, 11)], "removal_reason"].tolist(),
                         ["missing_text", "empty_text", "no_letters", "too_long", ""])
        verify_partitions(audit.loc[audit.retained], require_coverage=False)
        self.assertEqual(len(flags), len(raw))

    def test_templates_preserve_negations_and_variants_within_train(self):
        body = "I really love this beautiful product very much!"
        self.assertEqual(template_key(f"RT @alice: {body} https://a.example"),
                         template_key(f"@bob: {body} https://b.example"))
        self.assertNotEqual(template_key(f"@alice: {body}"),
                            template_key(f"@alice: I do not really love this beautiful product very much!"))
        self.assertIsNone(template_key("@alice thanks"))
        raw = frame_from_rows([
            (f"@alice: {body}", "en", "positive", "train"),
            (f"@bob: {body}", "en", "positive", "train"),
            (f"@carol: {body}", "en", "positive", "valid"),
            ("I LOVE YOU!", "en", "positive", "train"),
            ("i love you!", "en", "neutral", "train"),
            ("i love YOU!", "en", "negative", "test"),
        ])
        audit, _ = clean_umsab(raw)
        self.assertEqual(audit.retained.tolist(), [True, True, True, True, False, False])
        kept = audit.loc[audit.retained]
        self.assertEqual(len(kept), 4)  # Non-identical train variants are preserved.
        self.assertEqual(kept.group_id.nunique(), 2)
        verify_partitions(kept, require_coverage=False)

    def test_saved_roundtrip_and_missing_joint_class(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw_dir, out = Path(temporary) / "raw", Path(temporary) / "processed"
            create_snapshot(raw_dir)
            raw = load_umsab(raw_dir)
            audit, flags = clean_umsab(raw)
            result = save_prepared(raw_dir, out, raw, audit, flags)
            self.assertEqual(sum(map(len, result["splits"].values())), 73)
            self.assertIn("NA", result["splits"]["train"].text.tolist())
            save_prepared(raw_dir, out, raw, audit, flags)
            broken = pd.concat(result["splits"].values(), ignore_index=True)
            broken = broken.loc[~(broken.split.eq("test") & broken.language.eq("hi") & broken.sentiment.eq("neutral"))]
            with self.assertRaisesRegex(AssertionError, "Missing language/sentiment"):
                verify_partitions(broken)
            path = out / "valid.csv"
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "Prepared artifact changed"):
                load_prepared(raw_dir, out)

    def test_notebook_in_fresh_kernel_with_isolated_fixture(self):
        original_notebook = (ROOT / "notebooks/02_eda_umsab.ipynb").read_bytes()
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            for name in ("src", "scripts"):
                shutil.copytree(ROOT / name, project / name, ignore=shutil.ignore_patterns("__pycache__"))
            (project / "docs").mkdir()
            (project / "docs/01_task_definition.md").write_text("Fixture project\n")
            (project / "notebooks").mkdir()
            path = project / "notebooks/02_eda_umsab.ipynb"
            shutil.copyfile(ROOT / "notebooks/02_eda_umsab.ipynb", path)
            create_snapshot(project / "data/umsab/raw")
            command = [sys.executable, str(project / "scripts/run_eda.py"), "--notebook", str(path)]
            for _ in range(2):
                run = subprocess.run(command, cwd=project, text=True, capture_output=True, timeout=90)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            notebook = json.loads(path.read_text())
            code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
            self.assertTrue(all(cell["execution_count"] for cell in code_cells))
            self.assertFalse(any(output["output_type"] == "error" for cell in code_cells for output in cell["outputs"]))
            report = json.loads(path.with_name(path.stem + "_run.json").read_text())
            self.assertEqual(report["errors"], 0)
            self.assertTrue(report["fresh_kernel"])
            # Fixture outputs never replace the user's real notebook/results.
            self.assertEqual((ROOT / "notebooks/02_eda_umsab.ipynb").read_bytes(), original_notebook)


if __name__ == "__main__":
    unittest.main()
