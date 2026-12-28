"""Descriptive analysis of frozen UMSAB predictions. No fitting or inference."""

import csv
import json
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/umsab"
REPORT = ROOT / "reports/umsab_final_evaluation"
SEED = 42


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def script_group(text):
    scripts = set()
    for ch in text:
        if ch.isalpha():
            if "\u0900" <= ch <= "\u097f":
                scripts.add("Devanagari")
            elif "LATIN" in unicodedata.name(ch, ""):
                scripts.add("Latin")
            else:
                scripts.add("other")
    return "+".join(sorted(scripts)) or "no_letters"


def check_controls():
    def key(text):
        return " ".join(unicodedata.normalize("NFC", text).casefold().split())

    controls = json.loads((ROOT / "models/umsab/control_examples.json").read_text(encoding="utf-8"))
    examples = [row for row in controls if "expected" in row and row["text"] != "a" * 1000]
    corpus = set()
    for path in (DATA / "raw/data").glob("*/*.jsonl"):
        with path.open(encoding="utf-8") as stream:
            corpus.update(key(json.loads(line)["text"]) for line in stream)
    if not corpus:
        raise ValueError("Missing raw UMSAB data")
    print("Control matches:", sum(key(row["text"]) in corpus for row in examples), "/", len(examples))


def confusion(y, pred, k):
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def class_f1(matrix):
    """Last two axes are true and predicted labels. Include absent classes."""
    denom = matrix.sum(axis=-1) + matrix.sum(axis=-2)
    return 2 * matrix.diagonal(axis1=-2, axis2=-1) / np.maximum(denom, 1)


def interval(matrix, repeats=10000):
    # Sampling the cells with replacement is equivalent to bootstrapping rows
    # of paired (true, predicted) labels for a fixed fitted classifier.
    n = matrix.sum()
    counts = np.random.default_rng(SEED).multinomial(n, matrix.ravel() / n, size=repeats)
    scores = class_f1(counts.reshape(repeats, *matrix.shape)).mean(axis=1)
    return np.quantile(scores, [0.025, 0.975])


def summarize(task, rows, train, reference):
    labels = sorted({row[task] for row in train})
    k = len(labels)
    y = np.array([labels.index(row["true_label"]) for row in rows])
    pred = np.array([labels.index(row["predicted_label"]) for row in rows])
    matrix = confusion(y, pred, k)
    score = class_f1(matrix).mean()
    if not np.isclose(score, float(reference["macro_f1"]), atol=1e-12, rtol=0):
        raise ValueError(f"{task}: mismatch with the original evaluation")
    counts = Counter(row[task] for row in train)
    probs = [counts[label] / len(train) for label in labels]
    random_scores = []
    for seed in range(SEED, SEED + 100):
        sampled = np.random.default_rng(seed).choice(k, size=len(y), p=probs)
        random_scores.append(class_f1(confusion(y, sampled, k)).mean())
    low, high = interval(matrix)
    print(f"{task} (n={len(y)}): macro-F1 {score:.6f}, 95% CI [{low:.6f}, {high:.6f}]")
    print(f"Stratified mean {np.mean(random_scores):.9f}, SD {np.std(random_scores, ddof=1):.9f}")
    print("Labels:", *labels)
    print(matrix)
    if task == "sentiment":
        languages = np.array([row["language"] for row in rows])
        scores = []
        for language in sorted(set(languages)):
            mask = languages == language
            group = confusion(y[mask], pred[mask], k)
            f1 = class_f1(group)
            scores.append(f1.mean())
            print(language, mask.sum(), f1.round(6), f"macro-F1 {f1.mean():.6f}", group.tolist())
        print(f"Mean language macro-F1 {np.mean(scores):.6f}")


def main():
    train = read_csv(DATA / "processed/train.csv")
    predictions = read_csv(REPORT / "test_predictions.csv")
    comparison = read_csv(REPORT / "comparison.csv")
    metadata = json.loads((REPORT / "metadata.json").read_text(encoding="utf-8"))
    for ref in comparison:
        if ref["model"] != "majority_baseline":
            rows = [r for r in predictions if (r["task"], r["model"]) == (ref["task"], ref["model"])]
            if len(rows) != metadata["test_rows"] or len({r["source_id"] for r in rows}) != len(rows):
                raise ValueError(f"{ref['task']}: missing or duplicate predictions")
            summarize(ref["task"], rows, train, ref)
    for split in ("train", "validation", "test"):
        with (DATA / f"raw/data/hindi/{split}.jsonl").open(encoding="utf-8") as stream:
            groups = Counter(script_group(json.loads(line)["text"]) for line in stream)
        print("hi", split, groups.total(), dict(groups))
    check_controls()


if __name__ == "__main__":
    main()
