"""Reproduce the supplemental validation and frozen-model audit separately."""

import argparse
import json
import random
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.class_weight import compute_class_weight
from threadpoolctl import threadpool_limits

from src.evaluate import summarize_predictions
from src.features import validate_text
from src.inference import file_sha256, runtime_versions
from src.train_umsab import DEFAULT_DATA_DIR, LABELS, ROOT, load_train_valid, sha256
from src.umsab import LANGUAGES, SENTIMENTS


MODELS = ROOT / "models/umsab"
REPORTS = ROOT / "reports"
SUPPLEMENT = REPORTS / "umsab_supplement"
RAW = DEFAULT_DATA_DIR.parent / "raw"
REFERENCES = {"language": "umsab_first_experiment", "sentiment": "umsab_sentiment_tuning"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False, dtype=str)


def load_frozen():
    """Offline analysis of this repository's trusted bundle, never the API loader."""
    protocol = read_json(REPORTS / "umsab_final_protocol.json")
    check(sha256(MODELS / "manifest.json") == protocol["model_manifest_sha256"], "Manifest changed")
    manifest = read_json(MODELS / "manifest.json")
    versions = runtime_versions()
    for package, version in versions.items():
        if package != "python":
            check(version == manifest["runtime_versions"][package], f"Wrong version of {package}")
    models = {}
    for task in LABELS:
        path = MODELS / f"{task}.joblib"
        check(file_sha256(path) == protocol["model_files"][path.name]["sha256"], f"Changed {path.name}")
        model = joblib.load(path)
        check(list(model.classes_) == LABELS[task], f"Unexpected {task} labels")
        models[task] = model
    return models, manifest


def verify_validation(models, manifest, valid):
    """Require row-for-row agreement even if Python differs from the training host."""
    check(sha256(DEFAULT_DATA_DIR / "valid.csv") == manifest["valid_sha256"], "Changed validation")
    results = {}
    for task, model in models.items():
        ref = REPORTS / REFERENCES[task]
        path = ref / "validation_predictions.csv"
        check(sha256(path) == read_json(ref / "metadata.json")["artifact_sha256"][path.name],
              "Changed validation predictions")
        rows = read_csv(path)
        name = manifest["selection"][task]["config"]["model"]
        rows = rows[(rows.task == task) & (rows.model == name)].set_index("source_id")
        check(rows.index.is_unique and set(rows.index) == set(valid.source_id), "Validation ID mismatch")
        rows = rows.loc[valid.source_id]
        check(np.array_equal(rows.true_label, valid[task]), "Validation labels changed")
        preds = model.predict(valid.text)
        check(np.array_equal(rows.predicted_label, preds), f"{task} validation predictions changed")
        results[task] = preds
    return results


def validation(models, manifest, *, refit=False):
    train, valid, _, hashes = load_train_valid(DEFAULT_DATA_DIR)
    check(hashes["train"] == manifest["train_sha256"], "Changed train")
    baseline = verify_validation(models, manifest, valid)
    metrics, weights, changes = [], [], []
    for task, model in models.items():
        # Compare on a common matrix, with a separate fit_transform sensitivity check.
        if refit:
            features = clone(model[:-1])
            x_train = features.fit_transform(train.text)
            check(np.array_equal(features.get_feature_names_out(), model[:-1].get_feature_names_out()),
                  "Refitted vocabulary differs")
        else:
            features = model[:-1]
            x_train = features.transform(train.text)
        x_valid = features.transform(valid.text)
        control = clone(model[-1]).set_params(class_weight=None)
        clf = clone(model[-1]).set_params(class_weight="balanced")
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            control.fit(x_train, train[task])
            clf.fit(x_train, train[task])
        unweighted = control.predict(x_valid)
        balanced = clf.predict(x_valid)
        values = compute_class_weight("balanced", classes=clf.classes_, y=train[task].to_numpy())
        for label, weight in zip(clf.classes_, values):
            weights.append(dict(task=task, label=label, count=int((train[task] == label).sum()), weight=weight))
        for variant, pred in [("frozen", baseline[task]), ("None", unweighted), ("balanced", balanced)]:
            scores, _, _ = summarize_predictions(valid[task], pred, LABELS[task])
            metrics.append(dict(task=task, class_weight=variant, rows=len(valid), C=clf.C, **scores))
        for idx in np.flatnonzero((balanced != unweighted) | (unweighted != baseline[task])):
            row = valid.iloc[idx]
            changes.append(dict(task=task, source_id=row.source_id, true_label=row[task],
                                original=baseline[task][idx], unweighted=unweighted[idx], balanced=balanced[idx]))
    return {"validation": pd.DataFrame(metrics), "weights": pd.DataFrame(weights),
            "changes": pd.DataFrame(changes, columns=["task", "source_id", "true_label", "original",
                                                    "unweighted", "balanced"])}


def important_features(models, limit=15):
    results = []
    for task, model in models.items():
        names = model[:-1].get_feature_names_out()
        check(len(names) == model[-1].coef_.shape[1], "Feature count mismatch")
        if task == "language":
            branches = {"char": np.arange(len(names))}
        else:
            branches = {key: np.flatnonzero([name.startswith(key + "__") for name in names])
                        for key in ("word", "char")}
            check(sum(map(len, branches.values())) == len(names), "Unknown feature branch")
        for label, coef in zip(model.classes_, model[-1].coef_, strict=True):
            for direction, sign in [("positive", 1), ("negative", -1)]:
                order = np.argsort(-sign * coef, kind="stable")
                ranks = np.empty_like(order)
                ranks[order] = np.arange(1, len(order) + 1)
                for branch, indices in branches.items():
                    top = indices[np.argsort(ranks[indices])[:limit]]
                    for rank, i in enumerate(top, 1):
                        feature = names[i] if task == "language" else names[i].removeprefix(branch + "__")
                        results.append(dict(task=task, label=label, direction=direction, branch=branch,
                                            rank=rank, global_rank=int(ranks[i]), feature=feature,
                                            display=feature.replace(" ", "␣"), coefficient=float(coef[i])))
    return pd.DataFrame(results)


def original_test():
    raw_manifest = read_json(RAW / "manifest.json")
    check(raw_manifest["label_names"] == list(SENTIMENTS), "Sentiment mapping mismatch")
    records = []
    for lang, config in LANGUAGES.items():
        name = f"data/{config}/test.jsonl"
        check(sha256(RAW / name) == raw_manifest["files"][name]["sha256"], f"Changed {name}")
        with (RAW / name).open(encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                row = json.loads(line)
                records.append(dict(source_id=f"{lang}:test:{i}", language=lang,
                                    sentiment=SENTIMENTS[int(row["label"])], text=row["text"]))
    frame = pd.DataFrame(records).set_index("source_id")
    passport = read_json(DEFAULT_DATA_DIR / "passport.json")
    path = DEFAULT_DATA_DIR / "row_audit.csv"
    check(sha256(path) == passport["artifact_sha256"][path.name], "Audit log mismatch")
    log = read_csv(path).query("split == 'test'").set_index("source_id")
    check(log.index.is_unique and set(frame.index) == set(log.index), "Raw test ID mismatch")
    check(frame[["language", "sentiment"]].equals(log.loc[frame.index, ["language", "sentiment"]]),
          "Raw test labels changed")
    return frame.join(log[["removal_reason"]])


def complete_predictions(models, manifest):
    frame = original_test()
    report = REPORTS / "umsab_final_evaluation"
    meta = read_json(report / "metadata.json")
    path = report / "test_predictions.csv"
    check(meta["model_id"] == manifest["model_id"] and meta["revision"] == manifest["revision"],
          "Test results from another bundle")
    check(sha256(path) == meta["artifact_sha256"][path.name], "Changed saved predictions")
    saved = read_csv(path)
    retained = frame.removal_reason.eq("")
    check(retained.sum() == meta["test_rows"] and (~retained).sum() == 14, "Missing-row count changed")
    for task, model in models.items():
        name = manifest["selection"][task]["config"]["model"]
        rows = saved[(saved.task == task) & (saved.model == name)].set_index("source_id")
        check(rows.index.is_unique and set(rows.index) == set(frame.index[retained]), "Saved ID mismatch")
        check(rows.true_label.equals(frame.loc[rows.index, task]), "Saved label mismatch")
        col = task + "_pred"
        frame[col] = rows.predicted_label
        # The four no-letter inputs are valid for offline vectorization only.
        frame.loc[~retained, col] = model.predict(frame.loc[~retained, "text"])
        check(frame[col].isin(LABELS[task]).all(), "Incomplete predictions")
    def accepted(text):
        try:
            validate_text(text)
            return True
        except ValueError:
            return False
    frame["accepted"] = frame.text.map(accepted)
    check((~frame.accepted).equals(frame.removal_reason.eq("no_letters")), "Unexpected rejected inputs")
    return frame.drop(columns="text")


def review_hi(frame):
    hi = frame[frame.language == "hi"]
    review = read_csv(SUPPLEMENT / "hi_review.csv").set_index("source_id")
    selected = random.Random(42).sample(range(len(hi)), 200)
    check(review.index.tolist() == [f"hi:test:{i}" for i in selected], "Review sample changed")
    check(set(review.review) == {"english", "mixed", "hi_like", "uncertain"}, "Review categories changed")
    sample = review.join(hi, how="left", validate="one_to_one")
    check(sample.language.eq("hi").all(), "Missing reviewed ID")
    groups = {"raw_hi": hi, "prepared_hi": hi[hi.removal_reason == ""], "sample": sample,
              **dict(list(sample.groupby("review")))}
    stats = []
    for name, group in groups.items():
        scores, _, _ = summarize_predictions(group.sentiment, group.sentiment_pred, LABELS["sentiment"])
        stats.append(dict(group=name, rows=len(group), predicted_hi=(group.language_pred == "hi").sum(),
                          predicted_en=(group.language_pred == "en").sum(),
                          hi_rate=(group.language_pred == "hi").mean(), sentiment_macro_f1=scores["macro_f1"]))
    return pd.DataFrame(stats), sample.reset_index()


def audit(models, manifest):
    verify_validation(models, manifest, read_csv(DEFAULT_DATA_DIR / "valid.csv"))
    frame = complete_predictions(models, manifest)
    metrics, per_class = [], []
    for name, part in [("raw", frame), ("prepared", frame[frame.removal_reason == ""]),
                       ("accepted", frame[frame.accepted])]:
        for task in LABELS:
            scores, classes, _ = summarize_predictions(part[task], part[task + "_pred"], LABELS[task])
            if name == "prepared":
                ref = read_json(REPORTS / "umsab_final_evaluation/metadata.json")["quality"][task]
                check(abs(scores["macro_f1"] - ref["value"]) < 1e-12, "Original macro-F1 mismatch")
            metrics.append(dict(split=name, task=task, rows=len(part), **scores))
            per_class.extend(dict(split=name, task=task, **row) for row in classes)
    groups, review = review_hi(frame)
    return {"metrics": pd.DataFrame(metrics), "per_class": pd.DataFrame(per_class),
            "added_predictions": frame[frame.removal_reason != ""].reset_index(),
            "hi_groups": groups, "hi_comparison": review, "features": important_features(models)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["validation", "refit", "audit"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    out = args.output_dir or SUPPLEMENT / args.step
    if out.exists():
        raise FileExistsError(f"Choose a new --output-dir, {out} exists")
    with threadpool_limits(limits=1):
        models, manifest = load_frozen()
        if args.step == "audit":
            tables = audit(models, manifest)
        else:
            tables = validation(models, manifest, refit=args.step == "refit")
    out.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
        print(name, len(table))
        if len(table) <= 16:
            print(table.to_string(index=False))
    metadata = dict(step=args.step, model_id=manifest["model_id"], versions=runtime_versions(),
                    training_python=manifest["runtime_versions"]["python"],
                    validation_matches_per_task=manifest["valid_rows"],
                    artifact_sha256={p.name: sha256(p) for p in sorted(out.glob("*.csv"))})
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
