"""Freeze owner-selected criteria, then evaluate fixed exported models on test."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

import pandas as pd
from threadpoolctl import threadpool_limits

from src.features import validate_text
from src.inference import DEFAULT_MODEL_DIR, Predictor, file_sha256, runtime_versions
from src.train_umsab import DEFAULT_DATA_DIR, ROOT, _record, load_train_valid, sha256
from src.umsab import verify_partitions


DEFAULT_PROTOCOL = ROOT / "reports/umsab_final_protocol.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports/umsab_final_evaluation"


def freeze_protocol(model_dir=DEFAULT_MODEL_DIR, data_dir=DEFAULT_DATA_DIR, output_path=DEFAULT_PROTOCOL):
    """Does not read test.csv. Criteria were selected by the owner before test."""
    model_dir, data_dir, output_path = map(Path, (model_dir, data_dir, output_path))
    if output_path.exists():
        raise FileExistsError(f"Protocol already frozen: {output_path}")
    predictor = Predictor.from_directory(model_dir)
    manifest = predictor.manifest
    passport_path = data_dir / "passport.json"
    passport = json.loads(passport_path.read_text(encoding="utf-8"))
    if file_sha256(passport_path) != manifest["prepared_passport_sha256"]:
        raise ValueError("Preparation passport differs from exported bundle")
    protocol = dict(
        schema_version=1, frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        criteria_origin="Project owner selected on 2026-12-09 before final test; not supervisor approval",
        model_id=manifest["model_id"], model_manifest_sha256=file_sha256(model_dir / "manifest.json"),
        model_files=manifest["model_files"], selected_configs=manifest["selection"],
        dataset=passport["dataset"], revision=passport["revision"], policy_version=passport["policy_version"],
        passport_sha256=file_sha256(passport_path), train_sha256=manifest["train_sha256"], valid_sha256=manifest["valid_sha256"],
        test_sha256_from_passport=passport["artifact_sha256"]["test.csv"],
        test_expected_rows=passport["sizes"]["test"]["after"], primary_metric="macro_f1",
        minimum_macro_f1=dict(language=0.95, sentiment=0.55), per_language_minimum=None,
        hi_policy="Known weak source-configuration slice; report separately as a limitation, no minimum floor",
        additional_metrics=["accuracy", "weighted_f1", "per-class precision/recall/F1", "confusion matrices"],
        slice_policy="language and sentiment <20 characters; sentiment by all eight source-language configurations with supports",
        error_review="Up to 5 language errors, then sentiment errors to total 15; deterministic pair/language stratification and random_state=42",
        training_policy="Train only; use frozen validation-selected settings; do not tune or relabel after test results",
        test_loaded_by_freeze=False,
        implementation_sha256={name: file_sha256(ROOT / name) for name in (
            "src/final_evaluation.py", "src/inference.py", "src/evaluate.py", "src/train_umsab.py", "src/umsab.py", "src/features.py")},
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    print(f"Frozen protocol {output_path}; test.csv not read")
    return protocol


def evaluate(model_dir=DEFAULT_MODEL_DIR, data_dir=DEFAULT_DATA_DIR, protocol_path=DEFAULT_PROTOCOL, output_dir=DEFAULT_OUTPUT_DIR):
    model_dir, data_dir, protocol_path, output_dir = map(lambda value: Path(value).resolve(),
                                                       (model_dir, data_dir, protocol_path, output_dir))
    if output_dir.exists():
        raise FileExistsError(f"Final report exists: {output_dir}; no automatic rerun")
    for protected in (model_dir, data_dir):
        if output_dir == protected or protected in output_dir.parents or output_dir in protected.parents:
            raise ValueError("Evaluation reports must be separate from models/data")
    # All checks in this block occur before any test.csv access.
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_hash = file_sha256(protocol_path)
    if protocol.get("schema_version") != 1 or protocol.get("primary_metric") != "macro_f1":
        raise ValueError("Unsupported evaluation protocol")
    if file_sha256(model_dir / "manifest.json") != protocol["model_manifest_sha256"]:
        raise ValueError("Models changed after protocol freeze")
    if file_sha256(data_dir / "passport.json") != protocol["passport_sha256"]:
        raise ValueError("Passport changed after protocol freeze")
    if any(file_sha256(ROOT / name) != digest for name, digest in protocol["implementation_sha256"].items()):
        raise ValueError("Evaluation implementation changed after protocol freeze")
    train, valid, _, hashes = load_train_valid(data_dir)
    if any(hashes[split] != protocol[f"{split}_sha256"] for split in ("train", "valid")):
        raise ValueError("Train/valid changed after protocol freeze")
    predictor = Predictor.from_directory(model_dir)
    test_path = data_dir / "test.csv"
    if sha256(test_path) != protocol["test_sha256_from_passport"]:
        raise ValueError("Test does not match the frozen preparation passport")
    test = pd.read_csv(test_path, keep_default_na=False, dtype=str)
    if len(test) != protocol["test_expected_rows"] or not test.split.eq("test").all():
        raise ValueError("Unexpected test rows or split labels")
    if not test.text.map(validate_text).eq(test.text).all():
        raise ValueError("Test violates the input contract")
    verify_partitions(pd.concat([train, valid, test], ignore_index=True))
    with threadpool_limits(limits=1):
        responses = predictor.predict_batch(test.text.tolist())
    predictions = dict(language=[row["lang"] for row in responses], sentiment=[row["sentiment"] for row in responses])
    tables = {name: [] for name in ("comparison", "per_class_metrics", "confusion_matrices",
                                   "validation_predictions", "sentiment_by_language", "validation_slices")}
    model_names = {task: predictor.manifest["selection"][task]["config"]["model"] for task in predictions}
    selected_rows, error_examples = {}, []
    for task in predictions:
        baseline = predictor.manifest["majority_labels"][task]
        _record(task, "majority_baseline", test, [baseline] * len(test), {"majority_label": baseline}, tables)
        selected_rows[task] = _record(task, model_names[task], test, predictions[task], {}, tables)
        frame = tables["validation_predictions"][-1].copy()
        confidence_key = "confidence" if task == "language" else "sentiment_confidence"
        frame["confidence"] = [row[confidence_key] for row in responses]
        errors = frame.loc[~frame.correct].sort_values("source_id")
        group_keys = ["true_label", "predicted_label"] if task == "language" else ["language"]
        candidates = errors.groupby(group_keys, sort=True).head(2)
        budget = 5 if task == "language" else 15 - sum(len(part) for part in error_examples)
        chosen = candidates.sample(n=min(budget, len(candidates)), random_state=42)
        # If too few error groups, fill from remaining errors to the fixed budget.
        remaining = errors.loc[~errors.source_id.isin(chosen.source_id)]
        if len(chosen) < budget and len(remaining):
            chosen = pd.concat([chosen, remaining.sample(n=min(budget - len(chosen), len(remaining)), random_state=42)])
        error_examples.append(chosen)
    quality = {task: dict(metric="macro_f1", value=row["macro_f1"], minimum=protocol["minimum_macro_f1"][task],
                          passed=row["macro_f1"] >= protocol["minimum_macro_f1"][task])
               for task, row in selected_rows.items()}
    comparison = pd.DataFrame(tables["comparison"])
    if file_sha256(protocol_path) != protocol_hash or file_sha256(model_dir / "manifest.json") != protocol["model_manifest_sha256"]:
        raise ValueError("Frozen protocol or model manifest changed during evaluation")
    if sha256(test_path) != protocol["test_sha256_from_passport"]:
        raise ValueError("Test changed during evaluation")
    metadata = dict(evaluated_at_utc=datetime.now(timezone.utc).isoformat(), frozen_at_utc=protocol["frozen_at_utc"],
                    model_id=protocol["model_id"], model_manifest_sha256=protocol["model_manifest_sha256"],
                    protocol_sha256=protocol_hash, dataset=protocol["dataset"], revision=protocol["revision"],
                    test_sha256=protocol["test_sha256_from_passport"], test_rows=len(test), test_split_loaded=True,
                    runtime_versions=runtime_versions(), quality=quality, quality_pass=all(item["passed"] for item in quality.values()),
                    hi_policy=protocol["hi_policy"], baseline_labels=predictor.manifest["majority_labels"],
                    error_review_rows=sum(len(part) for part in error_examples), models_modified=False)
    summary = ["# Финальная оценка UMSAB на test", "", f"Test: **{len(test)}** строк. Модели и критерии зафиксированы до чтения test.", "",
               "| Задача | Вариант | Macro-F1 | Accuracy | Weighted-F1 |", "|---|---|---:|---:|---:|"]
    for row in comparison.to_dict(orient="records"):
        summary.append(f"| {row['task']} | {row['model']} | {row['macro_f1']:.4f} | {row['accuracy']:.4f} | {row['weighted_f1']:.4f} |")
    summary += ["", "Критерии владельца проекта: язык macro-F1 ≥0,95, тональность ≥0,55 в целом; hi — отдельное ограничение, без порога.",
                f"Результат по общим критериям: **{'выполнены' if metadata['quality_pass'] else 'не выполнены'}**.",
                "Порог не означает согласования с преподавателем или готовности всей системы.",
                "Языковые метки — конфигурации источников; confidence не проверен на калибровку.",
                "После этой оценки модели не подстраиваются по test. Размер и p95 — в отдельном benchmark.",
                "Примеры расхождений сохранены по ID без исходных текстов; содержательный разбор выполняется отдельно.", ""]
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".final-evaluation-", dir=output_dir.parent) as temp:
        staging = Path(temp) / "results"
        staging.mkdir()
        for name, values in tables.items():
            frame = pd.concat(values, ignore_index=True) if name in {"confusion_matrices", "validation_predictions"} else pd.DataFrame(values)
            frame.to_csv(staging / f"{name.replace('validation_', 'test_')}.csv", index=False)
        pd.concat(error_examples, ignore_index=True).to_csv(staging / "test_error_examples.csv", index=False)
        (staging / "summary.md").write_text("\n".join(summary), encoding="utf-8")
        metadata["artifact_sha256"] = {p.name: file_sha256(p) for p in staging.iterdir()}
        (staging / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)
    print(comparison[["task", "model", "macro_f1", "accuracy"]].to_string(index=False))
    print(json.dumps(quality, indent=2))
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    if args.action == "freeze":
        freeze_protocol(args.model_dir, args.data_dir, args.protocol)
    else:
        evaluate(args.model_dir, args.data_dir, args.protocol, args.output_dir)


if __name__ == "__main__":
    main()
