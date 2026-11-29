"""Reproducible papluca cleanup; raw CSVs are never overwritten.

Run from the project root: python3 -m src.preparation
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.features import MAX_TEXT_LENGTH, normalize_text

SPLITS = ("train", "valid", "test")
RANDOM_STATE = 42  # No random operations in this cleanup; retained for experiment metadata.
SIMILARITY_THRESHOLD = 0.90
VECTORIZER_PARAMS = dict(
    analyzer="char", ngram_range=(3, 5), lowercase=False, norm="l2", dtype=np.float32
)
REASONS = ("missing_text", "empty_text", "no_letters", "too_long", "label_conflict",
           "duplicate_key", "near_group_other_split")
POLICY_VERSION = "papluca-preparation-v1"


def seal_outputs(output_dir):
    """Record hashes of generated tables after a successful preparation run."""
    output_dir = Path(output_dir)
    path = output_dir / "passport.json"
    passport = json.loads(path.read_text())
    passport["policy_version"] = POLICY_VERSION
    passport["artifact_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(output_dir.glob("*.csv"))
    }
    path.write_text(json.dumps(passport, ensure_ascii=False, indent=2) + "\n")
    return passport


def load_prepared_report(data_dir, output_dir):
    """Reuse saved audit results only when policy, sources, versions and files match."""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    passport = json.loads((output_dir / "passport.json").read_text())
    if passport.get("policy_version") != POLICY_VERSION:
        raise ValueError("Preparation policy changed; rerun python3 -m src.preparation")
    for split, expected in passport["source_sha256"].items():
        if hashlib.sha256((data_dir / f"{split}.csv").read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source {split} changed; rerun preparation")
    required = {f"{s}.csv" for s in SPLITS} | {
        "row_audit.csv", "near_edges.csv", "sizes.csv", "language_balance.csv",
        "removal_reasons.csv", "reason_flags.csv", "overlaps.csv",
    }
    if not required.issubset(passport.get("artifact_sha256", {})):
        raise ValueError("Incomplete output manifest; rerun preparation")
    for filename, expected in passport["artifact_sha256"].items():
        if filename not in required or hashlib.sha256((output_dir / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Prepared artifact changed: {filename}")
    for name, version in passport["versions"].items():
        current = platform.python_version() if name == "python" else importlib.metadata.version(name)
        if current != version:
            raise ValueError(f"Dependency changed: {name}; rerun preparation")
    return dict(
        sizes=pd.read_csv(output_dir / "sizes.csv", index_col=0),
        balance=pd.read_csv(output_dir / "language_balance.csv", index_col=0),
        removal_reasons=pd.read_csv(output_dir / "removal_reasons.csv", index_col=0),
        reason_flags=pd.read_csv(output_dir / "reason_flags.csv", index_col=0),
        overlaps=pd.read_csv(output_dir / "overlaps.csv"), passport=passport,
    )


def text_keys(texts):
    """Diagnostic equivalence only; these keys never replace model inputs."""
    return (texts.str.normalize("NFC").str.replace(r"\s+", " ", regex=True)
            .str.strip().str.casefold())


def load_raw(data_dir):
    parts = []
    for split in SPLITS:
        part = pd.read_csv(Path(data_dir) / f"{split}.csv", dtype={"text": "string", "labels": "string"})
        if part["labels"].isna().any():
            raise ValueError(f"Missing labels in {split}")
        parts.append(part[["text", "labels"]].assign(source_split=split, source_index=part.index))
    raw = pd.concat(parts, ignore_index=True)
    raw["text_key"] = text_keys(raw["text"])
    return raw


def find_near_edges(matrix, threshold=SIMILARITY_THRESHOLD, batch_size=100, progress=None):
    """Exhaustive sparse cosine search; no sampling or top-k truncation.

    Only upper-triangular pairs are saved. The transpose is converted once,
    avoiding a repeated conversion for every batch. L2-normalized vectors are required.
    """
    if batch_size < 1 or not 0 < threshold <= 1:
        raise ValueError("Invalid batch size or similarity threshold")
    right = matrix.T.tocsr()
    rows = []
    for start in range(0, matrix.shape[0], batch_size):
        stop = min(start + batch_size, matrix.shape[0])
        similarities = (matrix[start:stop] @ right).tocoo()
        left = similarities.row + start
        keep = (similarities.data >= threshold) & (left < similarities.col)
        rows.extend(zip(left[keep].tolist(), similarities.col[keep].tolist(),
                        similarities.data[keep].astype(float).tolist()))
        if progress and (start == 0 or stop % 2000 == 0 or stop == matrix.shape[0]):
            progress(f"Near-duplicate audit: {stop}/{matrix.shape[0]} keys, {len(rows)} pairs")
    return pd.DataFrame(rows, columns=["left", "right", "similarity"])


def connected_groups(keys, edges):
    """Connected components, including isolated and zero-vector keys."""
    parent = list(range(len(keys)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left, right in edges[["left", "right"]].itertuples(index=False, name=None):
        a, b = root(int(left)), root(int(right))
        parent[max(a, b)] = min(a, b)
    return {key: hashlib.sha256(keys[root(i)].encode("utf-8")).hexdigest()
            for i, key in enumerate(keys)}


def clean_rows(raw, groups):
    """Keep original splits; deduplicate keys and give each component one owner."""
    audit = raw.copy()
    audit["text"] = raw["text"].map(lambda value: normalize_text(value) if pd.notna(value) else value)
    lengths = audit["text"].str.len()
    conflicts = raw.groupby("text_key")["labels"].transform("nunique").gt(1)
    flags = pd.DataFrame({
        "missing_text": audit["text"].isna(),
        "empty_text": lengths.eq(0).fillna(False),
        "no_letters": audit["text"].map(lambda value: not any(c.isalpha() for c in value) if pd.notna(value) else False),
        "too_long": lengths.gt(MAX_TEXT_LENGTH).fillna(False),
        "label_conflict": conflicts.fillna(False),
    }, index=raw.index)
    audit["removal_reason"] = ""
    for reason in flags:
        audit.loc[audit["removal_reason"].eq("") & flags[reason], "removal_reason"] = reason
    # Input order is train, valid, test, then original row index.
    eligible = audit["removal_reason"].eq("")
    duplicates = audit.loc[eligible, "text_key"].duplicated(keep="first")
    duplicate_indices = duplicates.index[duplicates]
    audit.loc[duplicate_indices, "removal_reason"] = "duplicate_key"
    flags["duplicate_key"] = audit.index.isin(duplicate_indices)
    audit["group_id"] = audit["text_key"].map(groups)
    eligible = audit["removal_reason"].eq("")
    owners = (audit.loc[eligible, ["group_id", "source_split"]]
              .drop_duplicates("group_id").set_index("group_id")["source_split"])
    lower_priority = eligible & audit["source_split"].ne(audit["group_id"].map(owners))
    audit.loc[lower_priority, "removal_reason"] = "near_group_other_split"
    flags["near_group_other_split"] = lower_priority
    audit["retained"] = audit["removal_reason"].eq("")
    audit["reason_flags"] = [json.dumps([reason for reason in flags if flags.at[i, reason]]) for i in audit.index]
    return audit, flags


def verify_partitions(audit, edges, keys):
    kept = audit.loc[audit["retained"]]
    if kept["text_key"].duplicated().any():
        raise AssertionError("Duplicate keys remain")
    if kept.groupby("group_id")["source_split"].nunique().gt(1).any():
        raise AssertionError("A near-duplicate component crosses splits")
    key_splits = kept.set_index("text_key")["source_split"].to_dict()
    for left, right in edges[["left", "right"]].itertuples(index=False, name=None):
        a, b = key_splits.get(keys[int(left)]), key_splits.get(keys[int(right)])
        if a is not None and b is not None and a != b:
            raise AssertionError("A near-duplicate edge crosses splits")
    rows = []
    for left, right in combinations(SPLITS, 2):
        a, b = kept.loc[kept.source_split.eq(left)], kept.loc[kept.source_split.eq(right)]
        rows.append(dict(pair=f"{left}-{right}", shared_keys=len(set(a.text_key) & set(b.text_key)),
                         shared_groups=len(set(a.group_id) & set(b.group_id))))
    return pd.DataFrame(rows)


def prepare_papluca(data_dir, output_dir, *, vectorizer=None, batch_size=100, progress=print):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    # Prevent writing generated artifacts over any source CSV.
    if output_dir == data_dir:
        raise ValueError("Prepared data must be stored separately from source CSVs")
    sources = {split: hashlib.sha256((data_dir / f"{split}.csv").read_bytes()).hexdigest() for split in SPLITS}
    raw = load_raw(data_dir)
    unique = raw.loc[raw.text_key.notna()].drop_duplicates("text_key").reset_index(drop=True)
    if vectorizer is None:
        vectorizer = TfidfVectorizer(**VECTORIZER_PARAMS)
        vectorizer.fit(raw.loc[raw.source_split.eq("train"), "text_key"].dropna().drop_duplicates())
    else:
        for name, expected in VECTORIZER_PARAMS.items():
            if vectorizer.get_params()[name] != expected:
                raise ValueError(f"Unexpected diagnostic vectorizer parameter: {name}")
    matrix = vectorizer.transform(unique["text_key"])
    if progress:
        progress(f"Frozen train TF-IDF: {matrix.shape}, {matrix.nnz} nonzeros")
    edges = find_near_edges(matrix, batch_size=batch_size, progress=progress)
    keys = unique["text_key"].tolist()
    groups = connected_groups(keys, edges)
    audit, flags = clean_rows(raw, groups)
    overlaps = verify_partitions(audit, edges, keys)
    kept = audit.loc[audit.retained]
    balance = pd.crosstab(kept["labels"], kept["source_split"]).reindex(columns=SPLITS, fill_value=0)
    if (balance == 0).any().any():
        raise AssertionError("A language is missing from a prepared split")
    sizes = pd.DataFrame({"before": raw.source_split.value_counts(), "after": kept.source_split.value_counts()}).reindex(SPLITS)
    sizes["removed"] = sizes["before"] - sizes["after"]
    sizes["percent_after"] = sizes["after"].div(len(kept)).mul(100)
    reasons = pd.crosstab(audit.removal_reason.replace("", "retained"), audit.source_split).reindex(
        index=["retained", *REASONS], columns=SPLITS, fill_value=0)
    flag_counts = flags.assign(source_split=raw.source_split).groupby("source_split").sum().reindex(SPLITS).T
    if not reasons.sum().equals(raw.source_split.value_counts().reindex(SPLITS)):
        raise AssertionError("Removal accounting does not reconcile")
    versions = {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn"]}
    passport = dict(
        dataset="papluca local CSV snapshot", source_sha256=sources, random_state=RANDOM_STATE,
        split_policy="keep original splits; train > valid > test; no random resplit",
        normalization="Python str.strip only; text_key is diagnostic NFC + whitespace + casefold",
        max_length=MAX_TEXT_LENGTH, threshold=SIMILARITY_THRESHOLD,
        diagnostic_vectorizer={"analyzer": "char", "ngram_range": [3, 5], "lowercase": False, "norm": "l2", "dtype": "float32", "fit_split": "train unique raw keys"},
        audit=dict(unique_keys=len(keys), query_keys=len(keys), near_edges=len(edges),
                   components=len(set(groups.values())), zero_vectors=int((matrix.getnnz(axis=1) == 0).sum()),
                   batch_size=batch_size, exhaustive=True),
        versions={"python": platform.python_version(), **versions},
        suspected_mojibake_train_indices=[26424, 31872, 43941, 45540, 54300],
        unconfirmed_noise_policy="Retain suspected mojibake and low-information texts unless a hard rule applies; no guessed repairs",
        limitations=["Threshold 0.90 can miss paraphrases", "Zero vectors cannot reveal near matches", "Source and language effects are confounded", "Raw test was audited for integrity only; no model tuning"],
    )
    for split in SPLITS:
        if hashlib.sha256((data_dir / f"{split}.csv").read_bytes()).hexdigest() != sources[split]:
            raise AssertionError("A source CSV changed during preparation")
    output_dir.mkdir(parents=True, exist_ok=True)
    export_columns = ["text", "labels", "source_split", "source_index", "group_id"]
    for split in SPLITS:
        kept.loc[kept.source_split.eq(split), export_columns].to_csv(output_dir / f"{split}.csv", index=False)
    audit[["source_split", "source_index", "labels", "group_id", "retained", "removal_reason", "reason_flags"]].to_csv(output_dir / "row_audit.csv", index=False)
    edges.assign(left_group=edges.left.map(lambda i: groups[keys[int(i)]]),
                 right_group=edges.right.map(lambda i: groups[keys[int(i)]]),
                 left_key_sha256=edges.left.map(lambda i: hashlib.sha256(keys[int(i)].encode()).hexdigest()),
                 right_key_sha256=edges.right.map(lambda i: hashlib.sha256(keys[int(i)].encode()).hexdigest())) .to_csv(output_dir / "near_edges.csv", index=False)
    for name, table in dict(sizes=sizes, language_balance=balance, removal_reasons=reasons,
                            reason_flags=flag_counts, overlaps=overlaps).items():
        table.to_csv(output_dir / f"{name}.csv", index=name != "overlaps")
    (output_dir / "passport.json").write_text(json.dumps(passport, ensure_ascii=False, indent=2) + "\n")
    passport = seal_outputs(output_dir)
    if progress:
        progress(sizes.to_string())
        progress(f"Saved prepared data to {output_dir}")
    return dict(sizes=sizes, balance=balance, removal_reasons=reasons, reason_flags=flag_counts,
                overlaps=overlaps, passport=passport)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/papluca"))
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()
    prepare_papluca(args.data_dir, args.output_dir, batch_size=args.batch_size)
