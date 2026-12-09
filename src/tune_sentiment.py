"""Bounded UMSAB sentiment comparison on the existing train/valid split.

Run ``python3 -m src.tune_sentiment``. The first experiment is an immutable
reference; language is not retrained, test is not read, fitted models are not
exported. Report directories are created only after all checks succeed.
"""

import argparse
from datetime import datetime, timezone
import gc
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
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer
from threadpoolctl import threadpool_info, threadpool_limits

from src.evaluate import majority_label, summarize_predictions
from src.features import normalize_text
from src.train_umsab import CLASSIFIER_PARAMS, DEFAULT_DATA_DIR, LABELS, ROOT, _record, load_train_valid, sha256


DEFAULT_REFERENCE_DIR = ROOT / "reports/umsab_first_experiment"
DEFAULT_OUTPUT_DIR = ROOT / "reports/umsab_sentiment_tuning"
C_VALUES = (0.1, 0.3, 1.0, 3.0, 10.0)
FEATURE_SETS = ("char_wb_2_5", "word_char")
POST_TOKEN_PATTERN = r"(?u)\b\w+\b|[^\w\s]"
VECTORIZER_PARAMS = dict(lowercase=False, min_df=2, max_features=300_000, norm="l2", dtype=np.float32)


def make_pipeline(feature_set, C):
    """Use text only; both union branches are fitted on the same train rows."""
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                           preprocessor=normalize_text, **VECTORIZER_PARAMS)
    if feature_set == "char_wb_2_5":
        steps = [("features", char)]
    elif feature_set == "word_char":
        word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                               token_pattern=POST_TOKEN_PATTERN,
                               preprocessor=normalize_text, **VECTORIZER_PARAMS)
        steps = [("features", FeatureUnion([("word", word), ("char", char)], n_jobs=1)),
                 ("normalize", Normalizer(norm="l2"))]
    else:
        raise ValueError(f"Unknown feature set: {feature_set}")
    return Pipeline([*steps, ("classifier", LogisticRegression(**{**CLASSIFIER_PARAMS, "C": C}))])


def load_reference(reference_dir, valid, passport, hashes):
    """Require the same data and validate every referenced report artifact."""
    reference_dir = Path(reference_dir)
    metadata_path = reference_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("experiment") != "umsab_dual_task_first_pass":
        raise ValueError("Expected first UMSAB experiment as the reference")
    for key, expected in {"revision": passport["revision"], "policy_version": passport["policy_version"],
                          "train_sha256": hashes["train"], "valid_sha256": hashes["valid"]}.items():
        if metadata.get(key) != expected:
            raise ValueError(f"Reference {key} differs; cannot compare different datasets")
    input_hashes = {"metadata.json": sha256(metadata_path)}
    for name, digest in metadata["artifact_sha256"].items():
        if Path(name).name != name or sha256(reference_dir / name) != digest:
            raise ValueError(f"Reference artifact mismatch: {name}")
        input_hashes[name] = digest
    required = {"comparison.csv", "validation_predictions.csv", "selected_configs.json"}
    if not required.issubset(input_hashes):
        raise ValueError("Reference is missing required reports")
    predictions = pd.read_csv(reference_dir / "validation_predictions.csv", keep_default_na=False)
    reference = predictions.loc[predictions.task.eq("sentiment") & predictions.model.eq("char_wb_2_5")]
    if not reference.source_id.is_unique or set(reference.source_id) != set(valid.source_id):
        raise ValueError("Reference validation IDs differ")
    reference = reference.set_index("source_id").loc[valid.source_id].reset_index()
    if not reference.true_label.eq(valid.sentiment).all():
        raise ValueError("Reference gold labels differ")
    if not reference.predicted_label.isin(LABELS["sentiment"]).all():
        raise ValueError("Reference has invalid sentiment predictions")
    metrics, _, _ = summarize_predictions(valid.sentiment, reference.predicted_label, LABELS["sentiment"])
    comparison = pd.read_csv(reference_dir / "comparison.csv")
    anchor = comparison.loc[comparison.task.eq("sentiment") & comparison.model.eq("char_wb_2_5")]
    if len(anchor) != 1 or any(abs(anchor.iloc[0][key] - value) > 1e-12 for key, value in metrics.items()):
        raise ValueError("Reference metrics disagree with its predictions")
    configs = json.loads((reference_dir / "selected_configs.json").read_text(encoding="utf-8"))
    return reference, metrics, configs, input_hashes


def _recipe(feature_set, C):
    return dict(feature_set=feature_set, classifier="LogisticRegression",
                classifier_params={**CLASSIFIER_PARAMS, "C": C},
                vectorizer_params=dict(lowercase=False, min_df=2, max_features_per_branch=300_000,
                                       norm="l2", dtype="float32", preprocessor="src.features.normalize_text"),
                char_ngram_range=[2, 5],
                word_ngram_range=[1, 2] if feature_set == "word_char" else None,
                word_token_pattern=POST_TOKEN_PATTERN if feature_set == "word_char" else None,
                union_weights={"word": 1.0, "char": 1.0} if feature_set == "word_char" else None,
                union_output_normalization="l2" if feature_set == "word_char" else None)


def _summary(comparison, selected, reference_metrics, delta, train_rows, valid_rows):
    lines = ["# Второй эксперимент UMSAB: тональность", "",
             f"Train: **{train_rows}**, validation: **{valid_rows}**. Test не загружался.", "",
             "Сетка зафиксирована до запуска: char_wb (2,5) и word (1,2) + char_wb (2,5),",
             f"C = {', '.join(str(value) for value in C_VALUES)}. Языковая модель не переобучалась.", "",
             "| Вариант | C | Macro-F1 | Accuracy | Weighted-F1 |",
             "|---|---:|---:|---:|---:|"]
    for row in comparison.to_dict(orient="records"):
        c = "—" if pd.isna(row.get("C")) else f"{row['C']:g}"
        lines.append(f"| `{row['model']}` | {c} | {row['macro_f1']:.4f} | {row['accuracy']:.4f} | {row['weighted_f1']:.4f} |")
    lines.extend(["", f"Выбран `{selected['model']}`: macro-F1 **{selected['macro_f1']:.4f}**.",
                  f"Первый эксперимент: **{reference_metrics['macro_f1']:.4f}**; изменение **{selected['macro_f1'] - reference_metrics['macro_f1']:+.4f}**.",
                  f"Исправлено ошибок исходной модели: {delta['new_only_correct']}; появилось новых: {delta['reference_only_correct']}.", "",
                  "Обе ветви FeatureUnion обучаются только на train; их выход объединяется с равными весами и нормализуется L2.",
                  "Это совместное изменение представления; вклад одних только эмодзи не выделяется.",
                  "Контроль char_wb C=1 должен в точности воспроизвести предсказания первого эксперимента.",
                  "Выбор выполнен по macro-F1 на том же validation, поэтому улучшение ещё не является независимым test-результатом.",
                  "Предсказания, классовые метрики, матрицы ошибок, короткие срезы и изменения по языкам сохранены отдельно.",
                  "Исходные тексты в отчёт не копируются. Сохраняются конфигурации, а не обученные финальные Pipeline.", ""])
    return "\n".join(lines)


def run_experiment(data_dir=DEFAULT_DATA_DIR, output_dir=DEFAULT_OUTPUT_DIR, reference_dir=DEFAULT_REFERENCE_DIR):
    data_dir, output_dir, reference_dir = map(lambda path: Path(path).resolve(), (data_dir, output_dir, reference_dir))
    for protected in (data_dir, reference_dir):
        if output_dir == protected or protected in output_dir.parents or output_dir in protected.parents:
            raise ValueError("Output must be separate from data and reference reports")
    if output_dir.exists():
        raise FileExistsError(f"Report directory exists: {output_dir}; use a new --output-dir")
    train, valid, passport, hashes = load_train_valid(data_dir)
    reference, reference_metrics, reference_configs, reference_hashes = load_reference(reference_dir, valid, passport, hashes)
    passport_hash = sha256(data_dir / "passport.json")
    implementation_hashes = {name: sha256(ROOT / name) for name in (
        "src/tune_sentiment.py", "src/train_umsab.py", "src/evaluate.py", "src/features.py", "src/umsab.py", "requirements.txt")}
    started = datetime.now(timezone.utc).isoformat()
    tables = {name: [] for name in ("comparison", "per_class_metrics", "confusion_matrices",
                                   "validation_predictions", "sentiment_by_language", "validation_slices")}
    majority = majority_label(train.sentiment)
    _record("sentiment", "majority_baseline", valid, [majority] * len(valid),
            dict(majority_label=majority, fit_seconds=0.0, vocabulary_size=0), tables)
    model_metadata, anchor_verified = [], False
    with threadpool_limits(limits=1):
        native_pools = threadpool_info()
        for feature_set in FEATURE_SETS:
            for C in C_VALUES:
                name = f"{feature_set}_C{C:g}"
                print(f"Training {name}: train={len(train)}, valid={len(valid)}", flush=True)
                model = make_pipeline(feature_set, C)
                start = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    model.fit(train.text.tolist(), train.sentiment.tolist())
                if any(issubclass(item.category, ConvergenceWarning) for item in caught):
                    raise RuntimeError(f"{name} did not converge; inspect before reporting")
                fit_seconds = time.perf_counter() - start
                start = time.perf_counter()
                predictions = model.predict(valid.text.tolist())
                predict_seconds = time.perf_counter() - start
                if feature_set == "char_wb_2_5" and C == 1.0:
                    if not np.array_equal(predictions, reference.predicted_label.to_numpy()):
                        raise ValueError("C=1 anchor does not reproduce the first experiment")
                    anchor_verified = True
                features = model.named_steps["features"]
                vocabularies = ({key: len(branch.vocabulary_) for key, branch in features.transformer_list}
                                if isinstance(features, FeatureUnion) else {"char": len(features.vocabulary_)})
                extra = dict(feature_set=feature_set, C=C, fit_seconds=fit_seconds,
                             valid_predict_seconds=predict_seconds, vocabulary_size=sum(vocabularies.values()),
                             n_iter=int(model.named_steps["classifier"].n_iter_.max()))
                row = _record("sentiment", name, valid, predictions, extra, tables)
                model_metadata.append(dict(model=name, **{**_recipe(feature_set, C), **extra},
                                           vocabulary_sizes=vocabularies,
                                           warnings=[str(item.message) for item in caught]))
                print(f"  macro-F1={row['macro_f1']:.4f}, accuracy={row['accuracy']:.4f}, fit={fit_seconds:.2f}s", flush=True)
                del model, predictions
                gc.collect()
    if not anchor_verified:
        raise ValueError("The grid must include the first experiment's char C=1 anchor")
    comparison = pd.DataFrame(tables["comparison"])
    learned = [row for row in tables["comparison"] if row["model"] != "majority_baseline"]
    selected = sorted(learned, key=lambda row: (-row["macro_f1"], row["C"], row["feature_set"]))[0]
    predictions = pd.concat(tables["validation_predictions"], ignore_index=True)
    ref_correct = reference.predicted_label.eq(valid.sentiment).to_numpy()
    paired_rows, language_deltas = [], []
    reference_by_language = {}
    for language in sorted(valid.language.unique()):
        mask = valid.language.eq(language)
        reference_by_language[language], _, _ = summarize_predictions(
            valid.loc[mask, "sentiment"], reference.loc[mask, "predicted_label"], LABELS["sentiment"])
    for row in learned:
        part = predictions.loc[predictions.model.eq(row["model"])]
        current_correct = part.correct.to_numpy()
        paired_rows.append(dict(model=row["model"], rows=len(valid),
                                both_correct=int((current_correct & ref_correct).sum()),
                                new_only_correct=int((current_correct & ~ref_correct).sum()),
                                reference_only_correct=int((~current_correct & ref_correct).sum()),
                                both_wrong=int((~current_correct & ~ref_correct).sum()),
                                delta_macro_f1=row["macro_f1"] - reference_metrics["macro_f1"],
                                delta_accuracy=row["accuracy"] - reference_metrics["accuracy"]))
    for row in tables["sentiment_by_language"]:
        if row["model"] != "majority_baseline":
            ref = reference_by_language[row["language"]]
            language_deltas.append(dict(model=row["model"], language=row["language"], rows=row["rows"],
                                       reference_macro_f1=ref["macro_f1"], macro_f1=row["macro_f1"],
                                       delta_macro_f1=row["macro_f1"] - ref["macro_f1"],
                                       reference_accuracy=ref["accuracy"], accuracy=row["accuracy"]))
    selected_delta = next(row for row in paired_rows if row["model"] == selected["model"])
    errors = predictions.loc[predictions.model.eq(selected["model"]) & ~predictions.correct]
    error_examples = errors.sort_values("source_id").groupby(["true_label", "predicted_label"], sort=True).head(2)
    selection = dict(language=reference_configs["language"], sentiment=dict(
        config=next(row for row in model_metadata if row["model"] == selected["model"]),
        validation_macro_f1=selected["macro_f1"], validation_accuracy=selected["accuracy"]))
    if sha256(data_dir / "passport.json") != passport_hash or any(sha256(data_dir / f"{split}.csv") != digest for split, digest in hashes.items()):
        raise ValueError("Prepared inputs changed during training")
    if any(sha256(ROOT / name) != digest for name, digest in implementation_hashes.items()):
        raise ValueError("Implementation changed during training")
    if any(sha256(reference_dir / name) != digest for name, digest in reference_hashes.items()):
        raise ValueError("Reference reports changed during training")
    metadata = dict(
        experiment="umsab_sentiment_bounded_tuning", started_at_utc=started,
        completed_at_utc=datetime.now(timezone.utc).isoformat(), dataset=passport["dataset"],
        revision=passport["revision"], policy_version=passport["policy_version"],
        train_rows=len(train), valid_rows=len(valid), train_sha256=hashes["train"], valid_sha256=hashes["valid"],
        passport_sha256=passport_hash, implementation_sha256=implementation_hashes,
        reference_report_sha256=reference_hashes, reference_metrics=reference_metrics,
        grid=dict(feature_sets=list(FEATURE_SETS), C=list(C_VALUES)), model_configs=model_metadata,
        selection_rule="Maximum validation macro-F1; tie break by lower C, then feature set name",
        anchor_predictions_match=True, language_retrained=False, test_split_loaded=False,
        final_models_exported=False, native_thread_limit=1, native_pools=native_pools,
        random_state=CLASSIFIER_PARAMS["random_state"], prepared_data_versions=passport.get("versions", {}),
        environment=dict(python=platform.python_version(), platform=platform.platform(), packages={
            p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl")}),
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sentiment-tuning-", dir=output_dir.parent) as temp:
        staging = Path(temp) / "results"
        staging.mkdir()
        for name, values in tables.items():
            frame = pd.concat(values, ignore_index=True) if name in {"confusion_matrices", "validation_predictions"} else pd.DataFrame(values)
            frame.to_csv(staging / f"{name}.csv", index=False)
        pd.DataFrame(paired_rows).to_csv(staging / "comparison_vs_first.csv", index=False)
        pd.DataFrame(language_deltas).to_csv(staging / "language_deltas.csv", index=False)
        error_examples.to_csv(staging / "validation_error_examples.csv", index=False)
        (staging / "selected_configs.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (staging / "summary.md").write_text(_summary(comparison, selected, reference_metrics, selected_delta, len(train), len(valid)), encoding="utf-8")
        metadata["artifact_sha256"] = {p.name: sha256(p) for p in sorted(staging.iterdir())}
        (staging / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)
    print(comparison[["model", "macro_f1", "accuracy"]].to_string(index=False), flush=True)
    print(f"Selected {selected['model']}; reports: {output_dir}", flush=True)
    return comparison


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    args = parser.parse_args(argv)
    run_experiment(args.data_dir, args.output_dir, args.reference_dir)


if __name__ == "__main__":
    main()
