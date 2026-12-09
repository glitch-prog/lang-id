"""First UMSAB experiment: independent language and sentiment classifiers.

Run ``python3 -m src.train_umsab`` from the repository root. Only prepared train
and valid CSVs are read. Reports contain identifiers and predictions, not texts.
Final model export, test evaluation and request latency belong to the next step.
"""

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_info, threadpool_limits

from src.evaluate import majority_label, summarize_predictions
from src.features import validate_text, normalize_text
from src.umsab import LANGUAGES, SENTIMENTS, diagnostic_keys, template_key


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data/umsab/processed"
DEFAULT_OUTPUT_DIR = ROOT / "reports/umsab_first_experiment"
RANDOM_STATE = 42
CLASSIFIER_PARAMS = dict(C=1.0, solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE)
# This is a fixed first-pass comparison, not a search tuned on test.
CONFIGS = (
    dict(task="language", model="char_wb_1_4", analyzer="char_wb", ngram_range=(1, 4)),
    dict(task="language", model="char_wb_2_5", analyzer="char_wb", ngram_range=(2, 5)),
    dict(task="language", model="char_wb_3_5", analyzer="char_wb", ngram_range=(3, 5)),
    dict(task="sentiment", model="word_1_2", analyzer="word", ngram_range=(1, 2),
         token_pattern=r"(?u)\b\w\w+\b"),
    dict(task="sentiment", model="word_posts_1_2", analyzer="word", ngram_range=(1, 2),
         token_pattern=r"(?u)\b\w+\b|[^\w\s]"),
    dict(task="sentiment", model="char_wb_2_5", analyzer="char_wb", ngram_range=(2, 5)),
)
LABELS = {"language": sorted(LANGUAGES), "sentiment": list(SENTIMENTS)}


def sha256(path):
    """Use the preparation passport's portable LF representation for CSVs."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_train_valid(data_dir):
    """Validate only train/valid; deliberately avoid the all-split EDA loader."""
    data_dir = Path(data_dir)
    passport_path = data_dir / "passport.json"
    passport = json.loads(passport_path.read_text(encoding="utf-8"))
    if passport.get("dataset") != "cardiffnlp/tweet_sentiment_multilingual":
        raise ValueError("Expected the prepared UMSAB dataset passport")
    if passport.get("policy_version") != "umsab-preparation-v1":
        raise ValueError("Preparation policy changed; review the experiment before running")
    frames, hashes = {}, {}
    required = {"text", "original_text", "language", "sentiment", "split", "source_id", "group_id"}
    for split in ("train", "valid"):
        path = data_dir / f"{split}.csv"
        actual = sha256(path)
        if actual != passport.get("artifact_sha256", {}).get(path.name):
            raise ValueError(f"{split} does not match the preparation passport")
        part = pd.read_csv(path, keep_default_na=False, dtype=str)
        if not required.issubset(part.columns):
            raise ValueError(f"Missing columns in {split}: {sorted(required - set(part.columns))}")
        if part.empty or not part.split.eq(split).all():
            raise ValueError(f"Empty or misassigned split: {split}")
        if not part.source_id.is_unique or part.group_id.eq("").any():
            raise ValueError(f"Invalid identifiers in {split}")
        if not part.text.map(validate_text).eq(part.text).all():
            raise ValueError(f"Invalid model input in {split}")
        if not part.original_text.map(normalize_text).eq(part.text).all():
            raise ValueError(f"Original/model text mismatch in {split}")
        expected = {(lang, sentiment) for lang in LANGUAGES for sentiment in SENTIMENTS}
        if set(part[["language", "sentiment"]].itertuples(index=False, name=None)) != expected:
            raise ValueError(f"Expected all 24 language/sentiment combinations in {split}")
        if len(part) != passport.get("sizes", {}).get(split, {}).get("after"):
            raise ValueError(f"Row count differs from passport in {split}")
        frames[split], hashes[split] = part, actual

    # Check leakage independently of the stored group ID, using the fixed EDA keys.
    keyed = []
    for part in frames.values():
        if part.text.duplicated().any():
            raise ValueError("Duplicate exact text within a split")
        keyed.append(part.assign(normalized_key=diagnostic_keys(part.text),
                                 template_key=part.text.map(template_key)))
    for column in ("source_id", "group_id", "text", "normalized_key", "template_key"):
        if set(keyed[0][column].dropna()) & set(keyed[1][column].dropna()):
            raise ValueError(f"Train/valid leakage in {column}")
    return frames["train"], frames["valid"], passport, hashes


def make_pipeline(config):
    vectorizer_params = dict(
        analyzer=config["analyzer"], ngram_range=config["ngram_range"],
        lowercase=False, norm="l2", dtype=np.float32, min_df=2,
        max_features=300_000, preprocessor=normalize_text,
    )
    if config["analyzer"] == "word":
        vectorizer_params["token_pattern"] = config["token_pattern"]
    return Pipeline([
        ("tfidf", TfidfVectorizer(**vectorizer_params)),
        ("classifier", LogisticRegression(**CLASSIFIER_PARAMS)),
    ])


def _record(task, name, valid, predictions, extra, tables):
    labels = LABELS[task]
    summary, per_class, confusion = summarize_predictions(valid[task], predictions, labels)
    row = dict(task=task, model=name, **summary, **extra)
    tables["comparison"].append(row)
    tables["per_class_metrics"].extend(dict(task=task, model=name, **item) for item in per_class)
    tables["confusion_matrices"].append(
        confusion.stack().rename("count").reset_index().assign(task=task, model=name))
    prediction_frame = pd.DataFrame(dict(
        task=task, model=name, source_id=valid.source_id,
        language=valid.language, true_label=valid[task], predicted_label=predictions,
        text_length=valid.text.str.len(),
    ))
    prediction_frame["correct"] = prediction_frame.true_label.eq(prediction_frame.predicted_label)
    tables["validation_predictions"].append(prediction_frame)
    lengths = valid.text.str.len()
    for name_slice, mask in (("all", lengths.ge(0)), ("lt20", lengths.lt(20)), ("ge20", lengths.ge(20))):
        part = valid.loc[mask]
        present = sorted(set(part[task]))
        metrics = {"accuracy": None, "macro_f1": None, "weighted_f1": None}
        present_macro = None
        if len(part):
            metrics, _, _ = summarize_predictions(part[task], np.asarray(predictions)[mask], labels)
            present_metrics, _, _ = summarize_predictions(part[task], np.asarray(predictions)[mask], present)
            present_macro = present_metrics["macro_f1"]
        tables["validation_slices"].append(dict(
            task=task, model=name, slice=name_slice, rows=len(part),
            averaging_labels="|".join(labels), present_true_labels="|".join(present),
            language_count=part.language.nunique(), macro_f1_present_true_labels=present_macro, **metrics,
        ))
    if task == "sentiment":
        for language in sorted(LANGUAGES):
            mask = valid.language.eq(language)
            part = valid.loc[mask]
            metrics, _, _ = summarize_predictions(part.sentiment, np.asarray(predictions)[mask], labels)
            counts = part.sentiment.value_counts()
            tables["sentiment_by_language"].append(dict(
                model=name, language=language, rows=len(part),
                **{f"support_{label}": int(counts.get(label, 0)) for label in labels}, **metrics,
            ))
    return row


def _summary(comparison, selected, train_rows, valid_rows):
    lines = [
        "# Первый эксперимент UMSAB: язык и тональность", "",
        f"Train: **{train_rows}**, validation: **{valid_rows}**. Test не загружался.", "",
        "| Задача | Вариант | Macro-F1 | Accuracy | Weighted-F1 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in comparison.to_dict(orient="records"):
        lines.append(f"| {row['task']} | `{row['model']}` | {row['macro_f1']:.4f} | {row['accuracy']:.4f} | {row['weighted_f1']:.4f} |")
    lines.extend(["", "## Выбор по validation", ""])
    for task, row in selected.items():
        lines.append(f"- {task}: `{row['model']}`, macro-F1 **{row['macro_f1']:.4f}**; выбор только среди проверенных обучаемых вариантов.")
    lines.extend([
        "", "## Методика и ограничения", "",
        "- Две независимые модели; только текст является признаком. Язык не подаётся модели тональности.",
        "- TF-IDF: float32, lowercase=False, min_df=2, max_features=300000, L2; вход — strip(). Стоп-слова не удаляются.",
        "- LogisticRegression: C=1, lbfgs, max_iter=1000, random_state=42. Векторизатор и классификатор обучаются только на train.",
        "- Сравнение word_posts с word включает однобуквенные слова, пунктуацию и отдельные Unicode-символы, включая эмодзи. Это совместное изменение токенизации, не изолированное доказательство пользы эмодзи.",
        "- Для short-среза macro_f1 использует полный список классов задачи; отдельно сохранён macro_f1_present_true_labels. Нужно учитывать размер и покрытие.",
        "- Метка language соответствует конфигурации источника. Английские строки и хинди латиницей в hi ограничивают вывод о фактическом языке поста.",
        "- Тональность зависит от контекста и правил исходных наборов; темы связаны с языком/источником. Условия распространения текстов остаются частично непроверенными.",
        "- fit_seconds и valid_predict_seconds — длительности обучения и пакетного predict. Это не p95 одиночного запроса и не проверка лимита 50 мс.",
        "- Финальные модели не экспортировались. Это первый validation-эксперимент, а не test-результат или готовая система.",
        "", "Раздельные метрики: per_class_metrics.csv, confusion_matrices.csv, sentiment_by_language.csv и validation_slices.csv.",
        "validation_predictions.csv и validation_error_examples.csv содержат только ID/метки/длины, без исходных текстов.",
        "Параметры, версии, хеши входов и отчётов — в metadata.json; выбранные конфигурации — в selected_configs.json.", "",
    ])
    return "\n".join(lines)


def run_experiment(data_dir=DEFAULT_DATA_DIR, output_dir=DEFAULT_OUTPUT_DIR):
    output_dir = Path(output_dir).resolve()
    data_dir = Path(data_dir).resolve()
    if output_dir == data_dir or data_dir in output_dir.parents or output_dir in data_dir.parents:
        raise ValueError("Reports must be separate from prepared data")
    if output_dir.exists():
        raise FileExistsError(f"Report directory exists: {output_dir}; use a new --output-dir")
    train, valid, passport, hashes = load_train_valid(data_dir)
    passport_hash = sha256(data_dir / "passport.json")
    implementation_hashes = {
        name: sha256(ROOT / name)
        for name in ("src/train_umsab.py", "src/evaluate.py", "src/features.py", "src/umsab.py", "requirements.txt")
    }
    started = datetime.now(timezone.utc).isoformat()
    tables = {name: [] for name in (
        "comparison", "per_class_metrics", "confusion_matrices", "validation_predictions",
        "sentiment_by_language", "validation_slices",
    )}
    model_metadata, majorities = [], {}
    for task in LABELS:
        majority = majority_label(train[task])
        majorities[task] = majority
        _record(task, "majority_baseline", valid, [majority] * len(valid),
                dict(majority_label=majority, fit_seconds=0.0, vocabulary_size=0), tables)

    with threadpool_limits(limits=1):
        native_pools = threadpool_info()
        for config in CONFIGS:
            task, name = config["task"], config["model"]
            print(f"Training {task}/{name}: train={len(train)}, valid={len(valid)}", flush=True)
            model = make_pipeline(config)
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(train.text.tolist(), train[task].tolist())
            if any(issubclass(item.category, ConvergenceWarning) for item in caught):
                raise RuntimeError(f"{task}/{name} did not converge; inspect before reporting")
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            predictions = model.predict(valid.text.tolist())
            predict_seconds = time.perf_counter() - start
            vectorizer, classifier = model.named_steps["tfidf"], model.named_steps["classifier"]
            extra = dict(fit_seconds=fit_seconds, valid_predict_seconds=predict_seconds,
                         vocabulary_size=len(vectorizer.vocabulary_), n_iter=int(classifier.n_iter_.max()))
            row = _record(task, name, valid, predictions, extra, tables)
            model_metadata.append(dict(
                **config, **extra, classifier_params=CLASSIFIER_PARAMS,
                vectorizer_params=dict(lowercase=False, min_df=2, max_features=300_000,
                                       norm="l2", dtype="float32", preprocessor="src.features.normalize_text"),
                classes=classifier.classes_.tolist(),
                warnings=[str(item.message) for item in caught],
            ))
            print(f"  macro-F1={row['macro_f1']:.4f}, accuracy={row['accuracy']:.4f}, fit={fit_seconds:.2f}s", flush=True)
            del model, predictions
            gc.collect()

    selected = {}
    for task in LABELS:
        candidates = [r for r in tables["comparison"] if r["task"] == task and r["model"] != "majority_baseline"]
        selected[task] = sorted(candidates, key=lambda r: (-r["macro_f1"], r["model"]))[0]
    config_selection = {
        task: dict(config=next(c for c in model_metadata if c["task"] == task and c["model"] == best["model"]),
                   validation_macro_f1=best["macro_f1"], validation_accuracy=best["accuracy"])
        for task, best in selected.items()
    }
    # Refuse to publish results if input files changed during a long fit.
    for split, expected in hashes.items():
        if sha256(data_dir / f"{split}.csv") != expected:
            raise ValueError(f"{split} changed during training")
    if sha256(data_dir / "passport.json") != passport_hash:
        raise ValueError("Preparation passport changed during training")
    if any(sha256(ROOT / name) != expected for name, expected in implementation_hashes.items()):
        raise ValueError("Experiment implementation changed during training")
    comparison = pd.DataFrame(tables["comparison"])
    predictions = pd.concat(tables["validation_predictions"], ignore_index=True)
    error_examples = []
    for task, best in selected.items():
        errors = predictions.loc[predictions.task.eq(task) & predictions.model.eq(best["model"]) & ~predictions.correct]
        error_examples.append(errors.sort_values("source_id").groupby(["true_label", "predicted_label"], sort=True).head(2))
    metadata = dict(
        experiment="umsab_dual_task_first_pass", started_at_utc=started,
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        dataset=passport["dataset"], revision=passport["revision"], policy_version=passport["policy_version"],
        passport_sha256=passport_hash, train_sha256=hashes["train"], valid_sha256=hashes["valid"],
        implementation_sha256=implementation_hashes,
        train_rows=len(train), valid_rows=len(valid), labels=LABELS, majority_labels=majorities,
        random_state=RANDOM_STATE, model_configs=model_metadata,
        selection_rule="Maximum validation macro-F1 per task among learned configs; tie break by model name",
        environment=dict(python=platform.python_version(), platform=platform.platform(),
                         packages={p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl")}),
        native_thread_limit=1, native_pools=native_pools, prepared_data_versions=passport.get("versions", {}),
        features="text only; strip; task-independent pipelines; fit on train only",
        test_split_loaded=False, final_models_exported=False,
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".umsab-experiment-", dir=output_dir.parent) as temp:
        staging = Path(temp) / "results"
        staging.mkdir()
        for name, values in tables.items():
            frame = pd.concat(values, ignore_index=True) if name in {"confusion_matrices", "validation_predictions"} else pd.DataFrame(values)
            frame.to_csv(staging / f"{name}.csv", index=False)
        pd.concat(error_examples, ignore_index=True).to_csv(staging / "validation_error_examples.csv", index=False)
        (staging / "selected_configs.json").write_text(json.dumps(config_selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (staging / "summary.md").write_text(_summary(comparison, selected, len(train), len(valid)), encoding="utf-8")
        metadata["artifact_sha256"] = {p.name: sha256(p) for p in sorted(staging.iterdir())}
        (staging / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)
    print(comparison[["task", "model", "macro_f1", "accuracy"]].to_string(index=False), flush=True)
    print(f"Reports saved to {output_dir}", flush=True)
    return comparison


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    run_experiment(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
