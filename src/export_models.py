"""Reproduce the selected UMSAB candidates and export a verified local bundle.

Only train is used for fit; valid predictions must match the saved experiments.
The test split is never opened. Existing bundles are never overwritten.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from src.evaluate import majority_label
from src.inference import DEFAULT_MODEL_DIR, PredictionInputError, Predictor, file_sha256, runtime_versions
from src.train_umsab import DEFAULT_DATA_DIR, ROOT, load_train_valid, make_pipeline as language_pipeline, sha256
from src.tune_sentiment import DEFAULT_OUTPUT_DIR as TUNING_DIR, make_pipeline as sentiment_pipeline


CONTROL_TEXTS = (
    "I really enjoyed this wonderful day!", "This service is terrible and does not work.",
    "Heute ist ein schöner Tag.", "Je suis très heureux de vous voir.",
    "Este servicio es terrible y no funciona.", "Sono molto felice di vederti!",
    "Eu gostei muito deste dia!", "أحب هذا اليوم الجميل!", "Aaj ka din bahut accha hai.",
    "आज मौसम अच्छा है।", "  Hello @user! https://example.com 🙂  ", "a" * 1000,
)


def verify_report(report_dir):
    report_dir = Path(report_dir)
    metadata = json.loads((report_dir / "metadata.json").read_text(encoding="utf-8"))
    hashes = {"metadata.json": file_sha256(report_dir / "metadata.json")}
    for name, digest in metadata["artifact_sha256"].items():
        if Path(name).name != name or sha256(report_dir / name) != digest:
            raise ValueError(f"Report artifact mismatch: {name}")
        hashes[name] = file_sha256(report_dir / name)
    return metadata, hashes


def _expected_predictions(report_dir, task, model, valid):
    frame = pd.read_csv(Path(report_dir) / "validation_predictions.csv", keep_default_na=False)
    part = frame.loc[frame.task.eq(task) & frame.model.eq(model)]
    if not part.source_id.is_unique or set(part.source_id) != set(valid.source_id):
        raise ValueError(f"Reference validation IDs differ for {task}")
    part = part.set_index("source_id").loc[valid.source_id]
    if part.true_label.tolist() != valid[task].tolist():
        raise ValueError(f"Reference labels differ for {task}")
    return part.predicted_label.to_numpy()


def export_models(data_dir=DEFAULT_DATA_DIR, output_dir=DEFAULT_MODEL_DIR, selection_dir=TUNING_DIR,
                  first_dir=ROOT / "reports/umsab_first_experiment"):
    data_dir, output_dir, selection_dir, first_dir = map(lambda value: Path(value).resolve(),
                                                       (data_dir, output_dir, selection_dir, first_dir))
    if output_dir.exists():
        raise FileExistsError(f"Bundle exists: {output_dir}; use a new --output-dir")
    for protected in (data_dir, selection_dir, first_dir):
        if output_dir == protected or protected in output_dir.parents or output_dir in protected.parents:
            raise ValueError("Bundle must be separate from data and reports")
    train, valid, passport, hashes = load_train_valid(data_dir)
    reports = {}
    for label, path in (("first", first_dir), ("selection", selection_dir)):
        metadata, report_hashes = verify_report(path)
        if any(metadata.get(f"{split}_sha256") != hashes[split] for split in ("train", "valid")):
            raise ValueError(f"{label} report uses different data")
        if metadata["revision"] != passport["revision"]:
            raise ValueError(f"{label} report uses a different revision")
        reports[label] = dict(path=path, hashes=report_hashes)
    selection = json.loads((selection_dir / "selected_configs.json").read_text(encoding="utf-8"))
    if "selected_configs.json" not in reports["selection"]["hashes"]:
        raise ValueError("Selection is not covered by the report checksums")
    first_selection = json.loads((first_dir / "selected_configs.json").read_text(encoding="utf-8"))
    if selection["language"] != first_selection["language"]:
        raise ValueError("Language selection changed after the first experiment")
    lang_config, sent_config = (selection[task]["config"] for task in ("language", "sentiment"))
    models = dict(language=language_pipeline({**lang_config, "ngram_range": tuple(lang_config["ngram_range"])}),
                  sentiment=sentiment_pipeline(sent_config["feature_set"], sent_config["classifier_params"]["C"]))
    for task, config in (("language", lang_config), ("sentiment", sent_config)):
        classifier_params = models[task].named_steps["classifier"].get_params()
        if any(classifier_params[key] != value for key, value in config["classifier_params"].items()):
            raise ValueError(f"Factory does not reproduce selected {task} classifier settings")
    expected = dict(language=_expected_predictions(first_dir, "language", lang_config["model"], valid),
                    sentiment=_expected_predictions(selection_dir, "sentiment", sent_config["model"], valid))
    passport_hash = file_sha256(data_dir / "passport.json")
    implementation_hashes = {name: file_sha256(ROOT / name) for name in (
        "src/export_models.py", "src/inference.py", "src/train_umsab.py", "src/tune_sentiment.py",
        "src/features.py", "src/evaluate.py", "src/umsab.py", "requirements.txt")}
    fitted = {}
    with threadpool_limits(limits=1):
        for task, model in models.items():
            print(f"Fitting selected {task} pipeline on {len(train)} train rows", flush=True)
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(train.text.tolist(), train[task].tolist())
            if any(issubclass(item.category, ConvergenceWarning) for item in caught):
                raise RuntimeError(f"Selected {task} pipeline did not converge")
            if not np.array_equal(model.predict(valid.text.tolist()), expected[task]):
                raise ValueError(f"Exported {task} does not reproduce validation predictions")
            fitted[task] = dict(fit_seconds=time.perf_counter() - start,
                                n_iter=int(model.named_steps["classifier"].n_iter_.max()),
                                validation_predictions_match=True)
            print(f"  {task}: all {len(valid)} validation predictions match", flush=True)
        candidate = Predictor(models["language"], models["sentiment"])
        before = candidate.predict_batch(CONTROL_TEXTS)

    model_id = hashlib.sha256(json.dumps(dict(revision=passport["revision"], train_sha256=hashes["train"],
                                              selection=selection), sort_keys=True).encode()).hexdigest()[:16]
    manifest = dict(schema_version=1, model_id=f"umsab-{model_id}", created_at_utc=datetime.now(timezone.utc).isoformat(),
                    dataset=passport["dataset"], revision=passport["revision"], policy_version=passport["policy_version"],
                    train_rows=len(train), valid_rows=len(valid), train_sha256=hashes["train"], valid_sha256=hashes["valid"],
                    prepared_passport_sha256=passport_hash, selection=selection, fitted=fitted,
                    majority_labels={task: majority_label(train[task]) for task in models},
                    classes={task: model.classes_.tolist() for task, model in models.items()},
                    runtime_versions=runtime_versions(), implementation_sha256=implementation_hashes,
                    reference_reports={label: value["hashes"] for label, value in reports.items()},
                    fit_split="train", test_split_loaded=False,
                    acceptance_status="Validation-selected candidates; final acceptance protocol is separate",
                    limitations=["Language labels are source configurations, not independently verified language per post.",
                                 f"Selected sentiment validation macro-F1: {selection['sentiment']['validation_macro_f1']:.4f}; consult per-language results, especially hi.",
                                 "Confidence is a model estimate; probability calibration is not established.",
                                 "Unsupported languages are forced into the known class set; no unknown-language detector."])
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".umsab-export-", dir=output_dir.parent) as temp:
        staging = Path(temp) / "bundle"
        staging.mkdir()
        for task, model in models.items():
            joblib.dump(model, staging / f"{task}.joblib", compress=3)
        manifest["model_files"] = {p.name: dict(sha256=file_sha256(p), bytes=p.stat().st_size)
                                   for p in sorted(staging.glob("*.joblib"))}
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        loaded = Predictor.from_directory(staging)
        with threadpool_limits(limits=1):
            after = loaded.predict_batch(CONTROL_TEXTS)
            if after != before:
                raise ValueError("Serialization changed control predictions/probabilities")
            restored = loaded.predict_batch(valid.text.tolist())
        for task, key in (("language", "lang"), ("sentiment", "sentiment")):
            if not np.array_equal([row[key] for row in restored], expected[task]):
                raise ValueError(f"Reloaded {task} predictions differ from the selected experiment")
        controls = [dict(text=text, expected=result) for text, result in zip(CONTROL_TEXTS, after)]
        for text in ("", "   ", "12345", "🙂🙂", "a" * 1001, None):
            try:
                loaded.predict(text)
            except PredictionInputError as exc:
                controls.append(dict(text=text, expected_error=dict(code=exc.code, message=str(exc))))
            else:
                raise AssertionError("Invalid control input was accepted")
        controls_path = staging / "control_examples.json"
        controls_path.write_text(json.dumps(controls, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest["control_examples_sha256"] = file_sha256(controls_path)
        manifest["serialization_validation_predictions_match"] = True
        manifest["models_total_bytes"] = sum(item["bytes"] for item in manifest["model_files"].values())
        if file_sha256(data_dir / "passport.json") != passport_hash or any(sha256(data_dir / f"{split}.csv") != digest for split, digest in hashes.items()):
            raise ValueError("Prepared inputs changed during export")
        if any(file_sha256(ROOT / name) != digest for name, digest in implementation_hashes.items()):
            raise ValueError("Implementation changed during export")
        for reference in reports.values():
            if any(file_sha256(reference["path"] / name) != digest for name, digest in reference["hashes"].items()):
                raise ValueError("Reference changed during export")
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)
    print(f"Saved {manifest['model_id']} to {output_dir}; models={manifest['models_total_bytes']} bytes", flush=True)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--selection-dir", type=Path, default=TUNING_DIR)
    parser.add_argument("--first-dir", type=Path, default=ROOT / "reports/umsab_first_experiment")
    args = parser.parse_args(argv)
    export_models(args.data_dir, args.output_dir, args.selection_dir, args.first_dir)


if __name__ == "__main__":
    main()
