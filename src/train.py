"""Train and compare papluca language identification baselines.

Run from the repository root with ``python -m src.train``. Only the prepared
train and validation splits are loaded; the test split is never opened here.
"""

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluate import alphabet_predictions, majority_label, summarize_predictions
from src.features import normalize_text


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT_DIR / "data" / "processed" / "papluca"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "reports" / "papluca_language_experiment"
RANDOM_STATE = 42
NGRAM_RANGES = ((1, 4), (2, 5), (3, 5))
LOGISTIC_REGRESSION_PARAMS = {
    "C": 1.0,
    "max_iter": 1000,
    "random_state": RANDOM_STATE,
    "solver": "lbfgs",
}


def _sha256(path):
    digest = hashlib.sha256()
    # CSV files can acquire Windows CRLF endings on checkout. Normalize only
    # line endings so the passport check remains portable across platforms.
    content = Path(path).read_bytes().replace(b"\r\n", b"\n")
    digest.update(content)
    return digest.hexdigest()


def _load_prepared_splits(data_dir):
    data_dir = Path(data_dir)
    passport_path = data_dir / "passport.json"
    if not passport_path.is_file():
        raise FileNotFoundError(f"Prepared data passport not found: {passport_path}")
    passport = json.loads(passport_path.read_text(encoding="utf-8"))

    frames = {}
    hashes = {}
    for split in ("train", "valid"):
        path = data_dir / f"{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Prepared {split} split not found: {path}")
        expected = passport.get("artifact_sha256", {}).get(path.name)
        actual = _sha256(path)
        if expected is None or actual != expected:
            raise ValueError(f"Prepared {split} split does not match the passport: {path}")
        frame = pd.read_csv(path, dtype={"text": "string", "labels": "string"})
        if not {"text", "labels"}.issubset(frame.columns):
            raise ValueError(f"{path} must contain text and labels columns")
        if frame[["text", "labels"]].isna().any().any():
            raise ValueError(f"{path} contains missing text or labels")
        frame["text"] = frame["text"].map(normalize_text)
        frames[split] = frame
        hashes[split] = actual

    train_labels = set(frames["train"]["labels"])
    valid_labels = set(frames["valid"]["labels"])
    if train_labels != valid_labels:
        raise ValueError("Train and validation must contain the same language classes")
    return frames["train"], frames["valid"], passport, hashes


def _package_version(distribution):
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _result_record(name, y_true, y_pred, labels, extra=None):
    summary, per_class, confusion = summarize_predictions(y_true, y_pred, labels)
    row = {"model": name, **summary}
    if extra:
        row.update(extra)
    for item in per_class:
        item["model"] = name
    return row, per_class, confusion


def _pipeline(ngram_range):
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=ngram_range,
                    lowercase=False,
                    norm="l2",
                    dtype=np.float32,
                    preprocessor=normalize_text,
                ),
            ),
            ("classifier", LogisticRegression(**LOGISTIC_REGRESSION_PARAMS)),
        ]
    )


def run_experiment(data_dir=DEFAULT_DATA_DIR, output_dir=DEFAULT_OUTPUT_DIR):
    train, valid, passport, split_hashes = _load_prepared_splits(data_dir)
    x_train = train["text"].tolist()
    y_train = train["labels"].tolist()
    x_valid = valid["text"].tolist()
    y_valid = valid["labels"].tolist()
    labels = sorted(set(y_train))
    majority = majority_label(y_train)

    results = []
    class_rows = []
    confusion_tables = []

    baseline_predictions = [majority] * len(y_valid)
    row, class_report, confusion = _result_record(
        "majority_baseline", y_valid, baseline_predictions, labels,
        {"majority_label": majority, "fit_seconds": 0.0, "vocabulary_size": 0},
    )
    results.append(row)
    class_rows.extend(class_report)
    confusion_tables.append(confusion.rename_axis(index="true_label", columns="predicted_label").stack().rename("count").reset_index().assign(model="majority_baseline"))

    alphabet_predictions_list, alphabet_resolved = alphabet_predictions(x_valid, majority)
    coverage = float(np.mean(alphabet_resolved))
    row, class_report, confusion = _result_record(
        "alphabet_rule", y_valid, alphabet_predictions_list, labels,
        {
            "majority_label": majority,
            "rule_coverage": coverage,
            "fit_seconds": 0.0,
            "vocabulary_size": 0,
        },
    )
    results.append(row)
    class_rows.extend(class_report)
    confusion_tables.append(confusion.stack().rename("count").reset_index().assign(model="alphabet_rule"))

    model_configs = []
    for ngram_range in NGRAM_RANGES:
        model_name = f"tfidf_char_wb_{ngram_range[0]}_{ngram_range[1]}_lr"
        print(f"Training {model_name} on {len(x_train):,} rows; validating on {len(x_valid):,} rows...", flush=True)
        model = _pipeline(ngram_range)
        start = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        predictions = model.predict(x_valid)
        predict_seconds = time.perf_counter() - start
        vocabulary_size = len(model.named_steps["tfidf"].vocabulary_)
        row, class_report, confusion = _result_record(
            model_name,
            y_valid,
            predictions,
            labels,
            {
                "ngram_range": f"{ngram_range[0]}-{ngram_range[1]}",
                "fit_seconds": fit_seconds,
                "valid_predict_seconds": predict_seconds,
                "vocabulary_size": vocabulary_size,
                "C": LOGISTIC_REGRESSION_PARAMS["C"],
                "max_iter": LOGISTIC_REGRESSION_PARAMS["max_iter"],
            },
        )
        results.append(row)
        class_rows.extend(class_report)
        confusion_tables.append(confusion.stack().rename("count").reset_index().assign(model=model_name))
        model_configs.append(
            {
                "model": model_name,
                "analyzer": "char_wb",
                "ngram_range": list(ngram_range),
                "lowercase": False,
                "norm": "l2",
                "dtype": "float32",
                "classifier": "LogisticRegression",
                **LOGISTIC_REGRESSION_PARAMS,
                "vocabulary_size": vocabulary_size,
                "fit_seconds": fit_seconds,
                "valid_predict_seconds": predict_seconds,
            }
        )
        del model, predictions
        gc.collect()
        print(f"  macro-F1={row['macro_f1']:.4f}, accuracy={row['accuracy']:.4f}, vocabulary={vocabulary_size:,}", flush=True)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_frame = pd.DataFrame(results)
    results_frame.to_csv(output_dir / "comparison.csv", index=False, encoding="utf-8")
    pd.DataFrame(class_rows).to_csv(output_dir / "per_class_metrics.csv", index=False, encoding="utf-8")
    pd.concat(confusion_tables, ignore_index=True).to_csv(
        output_dir / "confusion_matrices.csv", index=False, encoding="utf-8"
    )

    metadata = {
        "experiment": "papluca_language_identification_first_pass",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "data_dir": str(Path(data_dir).resolve()),
        "train_sha256": split_hashes["train"],
        "valid_sha256": split_hashes["valid"],
        "train_rows": len(train),
        "valid_rows": len(valid),
        "labels": labels,
        "majority_label": majority,
        "alphabet_rule": {
            "description": "dominant Unicode script and distinctive alphabet characters; unresolved Latin text falls back to the train majority label",
            "valid_coverage": coverage,
        },
        "model_configs": model_configs,
        "prepared_data_versions": passport.get("versions", {}),
        "experiment_environment": {
            "python": platform.python_version(),
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "scipy": _package_version("scipy"),
            "scikit-learn": _package_version("scikit-learn"),
            "joblib": _package_version("joblib"),
            "threadpoolctl": _package_version("threadpoolctl"),
            "narwhals": _package_version("narwhals"),
            "cloudpickle": _package_version("cloudpickle"),
        },
        "test_split_loaded": False,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    best_row = max(
        (row for row in results if row["model"].startswith("tfidf_")),
        key=lambda row: row["macro_f1"],
    )
    summary_lines = [
        "# Первый эксперимент определения языка: papluca",
        "",
        "Все метрики ниже рассчитаны только на validation. Модель обучалась на train; test не загружался.",
        "",
        f"- Размеры: train — {len(train):,}, valid — {len(valid):,}.",
        f"- Классов: {len(labels)}; самый частый язык в train — `{majority}`.",
        f"- Покрытие алфавитного правила: {coverage:.1%}; для неоднозначного латинского текста правило возвращает самый частый класс train.",
        f"- Лучший проверенный вариант по macro-F1: `{best_row['model']}` — **{best_row['macro_f1']:.4f}** (accuracy {best_row['accuracy']:.4f}).",
        "",
        "## Сравнение на validation",
        "",
        "| Вариант | Macro-F1 | Accuracy | Weighted-F1 |",
        "|---|---:|---:|---:|",
    ]
    for row in results:
        summary_lines.append(
            f"| `{row['model']}` | {row['macro_f1']:.4f} | {row['accuracy']:.4f} | {row['weighted_f1']:.4f} |"
        )
    summary_lines.extend(
        [
            "",
            "## Параметры",
            "",
            f"- TF-IDF: `char_wb`, `lowercase=False`, L2, `float32`; проверены диапазоны n-грамм {', '.join(f'`{low}-{high}`' for low, high in NGRAM_RANGES)}.",
            f"- LogisticRegression: `C={LOGISTIC_REGRESSION_PARAMS['C']}`, `solver={LOGISTIC_REGRESSION_PARAMS['solver']}`, `max_iter={LOGISTIC_REGRESSION_PARAMS['max_iter']}`, `random_state={RANDOM_STATE}`.",
            "- Подготовленные train и valid проверяются по SHA-256 из паспорта данных; вход модели обрабатывается только через `strip()`.",
            "- См. `per_class_metrics.csv`, `confusion_matrices.csv` и `metadata.json` для разбивки по языкам, ошибок и версий окружения.",
            "",
        ]
    )
    (output_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    display_columns = ["model", "macro_f1", "accuracy", "weighted_f1"]
    print("\nValidation comparison:")
    print(results_frame[display_columns].to_string(index=False, formatters={
        "macro_f1": "{:.4f}".format,
        "accuracy": "{:.4f}".format,
        "weighted_f1": "{:.4f}".format,
    }))
    print(f"\nAlphabet-rule coverage: {coverage:.1%}")
    print(f"Results saved to {output_dir.resolve()}")
    return results_frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    run_experiment(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
