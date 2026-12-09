"""Load the local UMSAB bundle once and predict language and sentiment."""

import argparse
from functools import lru_cache
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

import joblib
import numpy as np

from src.features import MAX_TEXT_LENGTH, validate_text


DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models/umsab"
LANGUAGES = ("ar", "de", "en", "es", "fr", "hi", "it", "pt")
SENTIMENTS = ("negative", "neutral", "positive")
RUNTIME_PACKAGES = ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")


class PredictionInputError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class ModelLoadError(RuntimeError):
    pass


def file_sha256(path):
    """Hash exact bytes, including binary joblib files."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_versions():
    return {"python": platform.python_version(),
            **{name: importlib.metadata.version(name) for name in RUNTIME_PACKAGES}}


def _validated(text):
    try:
        return validate_text(text)
    except TypeError as exc:
        raise PredictionInputError("invalid_type", "Text must be a Unicode string") from exc
    except ValueError as exc:
        normalized = text.strip()
        code = "empty_text" if not normalized else "text_too_long" if len(normalized) > MAX_TEXT_LENGTH else "no_letters"
        raise PredictionInputError(code, str(exc)) from exc


def _check_probabilities(values, rows, classes):
    values = np.asarray(values, dtype=float)
    if (values.shape != (rows, len(classes)) or not np.isfinite(values).all()
            or (values < 0).any() or (values > 1).any()
            or not np.allclose(values.sum(axis=1), 1.0, atol=1e-5)):
        raise RuntimeError("Model returned invalid probabilities")
    return values


class Predictor:
    """Two independent fitted pipelines. Construct once at application startup."""

    def __init__(self, language_model, sentiment_model, manifest=None):
        self.language_model = language_model
        self.sentiment_model = sentiment_model
        self.manifest = manifest or {}
        self.language_classes = tuple(str(value) for value in language_model.classes_)
        self.sentiment_classes = tuple(str(value) for value in sentiment_model.classes_)
        if (len(self.language_classes) != len(LANGUAGES) or set(self.language_classes) != set(LANGUAGES)
                or len(self.sentiment_classes) != len(SENTIMENTS) or set(self.sentiment_classes) != set(SENTIMENTS)):
            raise ModelLoadError("Model class lists do not match the prediction contract")

    @classmethod
    def from_directory(cls, model_dir=DEFAULT_MODEL_DIR):
        """Load only trusted local bundles; checksums detect corruption, not authorship."""
        model_dir = Path(model_dir)
        try:
            manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("schema_version") != 1:
                raise ModelLoadError("Unsupported bundle schema")
            actual_versions = runtime_versions()
            expected_versions = manifest["runtime_versions"]
            for name in RUNTIME_PACKAGES:
                if actual_versions[name] != expected_versions[name]:
                    raise ModelLoadError(f"Runtime version mismatch for {name}: expected {expected_versions[name]}, got {actual_versions[name]}")
            if actual_versions["python"].split(".")[:2] != expected_versions["python"].split(".")[:2]:
                raise ModelLoadError("Use the bundle's Python major/minor version")
            for name in ("language.joblib", "sentiment.joblib"):
                expected = manifest["model_files"][name]
                path = model_dir / name
                if path.stat().st_size != expected["bytes"] or file_sha256(path) != expected["sha256"]:
                    raise ModelLoadError(f"Model checksum/size mismatch: {name}")
            language = joblib.load(model_dir / "language.joblib")
            sentiment = joblib.load(model_dir / "sentiment.joblib")
            result = cls(language, sentiment, manifest)
            if (list(result.language_classes) != manifest["classes"]["language"]
                    or list(result.sentiment_classes) != manifest["classes"]["sentiment"]):
                raise ModelLoadError("Manifest and model classes differ")
            return result
        except ModelLoadError:
            raise
        except (OSError, KeyError, ValueError, TypeError) as exc:
            raise ModelLoadError(f"Cannot load model bundle: {exc}") from exc

    def predict_batch(self, texts):
        if isinstance(texts, str):
            raise TypeError("predict_batch expects a sequence of strings")
        normalized = [_validated(text) for text in texts]
        if not normalized:
            return []
        language = _check_probabilities(self.language_model.predict_proba(normalized), len(normalized), self.language_classes)
        sentiment = _check_probabilities(self.sentiment_model.predict_proba(normalized), len(normalized), self.sentiment_classes)
        results = []
        for lang_scores, sent_scores in zip(language, sentiment):
            lang_order = sorted(range(len(self.language_classes)), key=lambda index: (-lang_scores[index], self.language_classes[index]))
            sent_index = min(range(len(self.sentiment_classes)), key=lambda index: (-sent_scores[index], self.sentiment_classes[index]))
            top3 = [{"lang": self.language_classes[index], "probability": float(lang_scores[index])} for index in lang_order[:3]]
            results.append(dict(lang=top3[0]["lang"], confidence=top3[0]["probability"], top3=top3,
                                sentiment=self.sentiment_classes[sent_index], sentiment_confidence=float(sent_scores[sent_index])))
        return results

    def predict(self, text):
        return self.predict_batch([text])[0]


@lru_cache(maxsize=1)
def _cached_predictor(model_dir):
    return Predictor.from_directory(model_dir)


def predict(text, model_dir=DEFAULT_MODEL_DIR):
    """Convenient single-call interface; models are cached per resolved directory."""
    _validated(text)
    return _cached_predictor(str(Path(model_dir).resolve())).predict(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(predict(args.text, args.model_dir), ensure_ascii=False))
        return 0
    except PredictionInputError as exc:
        print(json.dumps({"error": {"code": exc.code, "message": str(exc)}}), file=sys.stderr)
        return 2
    except ModelLoadError as exc:
        print(json.dumps({"error": {"code": "model_unavailable", "message": str(exc)}}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
