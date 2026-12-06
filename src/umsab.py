"""Acquisition and auditable preparation used by notebooks/02_eda_umsab.ipynb.

No Hugging Face dataset scripts are executed. Original JSONL files and metadata
are downloaded at one commit; existing raw snapshots are verified and reused.
"""

import ast
import hashlib
import importlib.metadata
import json
import platform
import re
import ssl
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import pandas as pd

from src.features import MAX_TEXT_LENGTH, normalize_text, validate_text

REPOSITORY = "cardiffnlp/tweet_sentiment_multilingual"
HUB_URL = f"https://huggingface.co/datasets/{REPOSITORY}"
LANGUAGES = {
    "ar": "arabic", "de": "german", "en": "english", "es": "spanish",
    "fr": "french", "hi": "hindi", "it": "italian", "pt": "portuguese",
}
SPLITS = ("train", "valid", "test")
SOURCE_SPLITS = {"train": "train", "valid": "validation", "test": "test"}
SENTIMENTS = ("negative", "neutral", "positive")
REFERENCE_SIZES = {"train": 1838, "valid": 323, "test": 869}
POLICY_VERSION = "umsab-preparation-v1"
REASONS = ("missing_text", "empty_text", "no_letters", "too_long",
           "exact_label_conflict", "duplicate_exact", "group_other_split")
URL_PATTERN = re.compile(r"https?://[^\s]+", re.IGNORECASE)
MENTION_PATTERN = re.compile(r"(?<!\w)@[\w]+", re.UNICODE)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def versions():
    return {"python": platform.python_version(), **{
        name: importlib.metadata.version(name)
        for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")
    }}


def label_names_from_builder(source):
    """Read ClassLabel metadata statically, without importing downloaded code."""
    tree = ast.parse(source)
    candidates = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "names" for target in node.targets
        ):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            if isinstance(value, list) and all(isinstance(item, str) for item in value):
                candidates.append(value)
    if candidates != [list(SENTIMENTS)]:
        raise ValueError(f"Unexpected source label metadata: {candidates!r}; review mapping before use")
    return candidates[0]


def source_label_id(value, label_names):
    """Accept JSON integers or canonical decimal IDs used by the source JSONL.

    Do not silently coerce booleans, floats, padded strings or unknown names.
    Raw JSONL remains unchanged; source_label in the audit stores this integer ID.
    """
    if type(value) is int and 0 <= value < len(label_names):
        return value
    if isinstance(value, str) and value in {str(i) for i in range(len(label_names))}:
        return int(value)
    raise ValueError(f"Invalid source label {value!r} ({type(value).__name__})")


def expected_source_files():
    return {"README.md", "tweet_sentiment_multilingual.py"} | {
        f"data/{config}/{source_split}.jsonl"
        for config in LANGUAGES.values() for source_split in SOURCE_SPLITS.values()
    }


def verify_raw(raw_dir):
    raw_dir = Path(raw_dir)
    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("repository") != REPOSITORY or not re.fullmatch(r"[0-9a-f]{40}", manifest.get("revision", "")):
        raise ValueError("Invalid UMSAB source/revision in manifest")
    if set(manifest["files"]) != expected_source_files():
        raise ValueError("Incomplete raw snapshot manifest")
    for name, metadata in manifest["files"].items():
        if sha256(raw_dir / name) != metadata["sha256"]:
            raise ValueError(f"Raw source changed: {name}")
    labels = label_names_from_builder((raw_dir / "tweet_sentiment_multilingual.py").read_text(encoding="utf-8"))
    if manifest["label_names"] != labels:
        raise ValueError("Label mapping differs from the saved source metadata")
    return manifest


def create_https_context(ca_file=None):
    """Keep HTTPS verification and repair the missing python.org macOS CA path.

    Some macOS Python installations point OpenSSL at a nonexistent cert.pem.
    Use Apple's existing PEM bundle when no CA certificates were loaded. Leave
    configured/default trust stores in place and never change global SSL state.
    A user-supplied CA bundle is added explicitly, e.g. for an approved proxy.
    """
    context = ssl.create_default_context()
    if ca_file is not None:
        context.load_verify_locations(cafile=str(ca_file))
    elif sys.platform == "darwin" and context.cert_store_stats()["x509_ca"] == 0:
        system_bundle = Path("/etc/ssl/cert.pem")
        if system_bundle.is_file():
            context.load_verify_locations(cafile=str(system_bundle))
    return context


def download_umsab(raw_dir, revision=None, progress=print, *, ca_file=None):
    """Download once, publish atomically, subsequently run fully offline.

    A revision may be an explicit 40-character commit. Otherwise main is
    resolved ONCE through the Hub API, before any source files are downloaded.
    An existing snapshot is never replaced implicitly.
    ca_file optionally adds a trusted PEM bundle to this download's SSL context.
    """
    raw_dir = Path(raw_dir).resolve()
    if raw_dir.exists():
        manifest = verify_raw(raw_dir)
        if revision is not None and revision != manifest["revision"]:
            raise ValueError("Requested revision differs from existing snapshot; use another raw directory")
        if progress:
            progress(f"Verified existing UMSAB snapshot: {manifest['revision']}")
        return manifest
    if revision is not None and not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("revision must be a full lowercase commit SHA")
    context = create_https_context(ca_file)

    def fetch(url):
        request = urllib.request.Request(url, headers={"User-Agent": "lang-id-umsab-eda/1"})
        try:
            with urllib.request.urlopen(request, timeout=30, context=context) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, ssl.SSLError) as error:
            reason = error.reason if isinstance(error, urllib.error.URLError) else error
            if isinstance(reason, ssl.SSLCertVerificationError):
                raise RuntimeError(
                    "Cannot download UMSAB: HTTPS certificate verification failed. "
                    "Restart the notebook kernel after updating src/umsab.py. "
                    "If the error persists, configure CA_FILE with a trusted PEM CA bundle "
                    "(or repair Python's certificate installation). HTTPS verification stays enabled. "
                    + str(error)
                ) from error
            raise RuntimeError(
                "Cannot download UMSAB. Run the notebook with access to huggingface.co; "
                "no synthetic data or partial snapshot will be used. " + str(error)
            ) from error

    if revision is None:
        info = json.loads(fetch(f"https://huggingface.co/api/datasets/{REPOSITORY}"))
        revision = info["sha"]
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Hub API did not return an immutable revision")
    raw_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".umsab-download-", dir=raw_dir.parent) as temporary:
        staging = Path(temporary) / "snapshot"
        staging.mkdir()
        files = {}
        for name in sorted(expected_source_files()):
            url = f"{HUB_URL}/resolve/{revision}/{name}"
            content = fetch(url)
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            files[name] = {"url": url, "sha256": sha256(path), "bytes": len(content)}
            if progress:
                progress(f"Downloaded {name} ({len(content)} bytes)")
        label_names = label_names_from_builder((staging / "tweet_sentiment_multilingual.py").read_text(encoding="utf-8"))
        manifest = {
            "repository": REPOSITORY, "revision": revision,
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "method": "urllib.request; original JSONL; immutable Hugging Face revision",
            "label_names": label_names, "files": files, "versions": versions(),
            "license": {
                "dataset_card": f"{HUB_URL}/blob/{revision}/README.md",
                "card_statement": "CC BY 3.0; Twitter Terms of Service and API Terms also apply",
                "upstream": "https://github.com/cardiffnlp/xlm-t#license",
                "note": "Upstream requires checking the individual source datasets and Twitter regulations. "
                        "Repository code licensing does not replace dataset terms; no automatic redistribution.",
            },
        }
        write_json(staging / "manifest.json", manifest)
        verify_raw(staging)
        # rename fails if another process has published a snapshot in the meantime.
        staging.rename(raw_dir)
    return manifest


def load_umsab(raw_dir):
    raw_dir = Path(raw_dir)
    manifest = verify_raw(raw_dir)
    rows = []
    for split, source_split in SOURCE_SPLITS.items():
        for language, config in LANGUAGES.items():
            path = raw_dir / f"data/{config}/{source_split}.jsonl"
            with path.open(encoding="utf-8") as stream:
                for index, line in enumerate(stream):
                    record = json.loads(line)
                    text = record.get("text")
                    try:
                        label = source_label_id(record.get("label"), manifest["label_names"])
                    except ValueError as error:
                        raise ValueError(f"Invalid label at {path}:{index + 1}: {error}") from error
                    if text is not None and not isinstance(text, str):
                        raise ValueError(f"Non-string text at {path}:{index + 1}")
                    rows.append({
                        "text": text, "language": language,
                        "sentiment": manifest["label_names"][label], "split": split,
                        "source_config": config, "source_split": source_split,
                        "source_index": index, "source_id": f"{language}:{source_split}:{index}",
                        "source_label": label,
                    })
    frame = pd.DataFrame(rows).astype({"text": "string"})
    if frame.empty or not frame.source_id.is_unique:
        raise ValueError("Empty corpus or non-unique source IDs")
    expected_parts = set((language, split) for language in LANGUAGES for split in SPLITS)
    if set(frame[["language", "split"]].itertuples(index=False, name=None)) != expected_parts:
        raise ValueError("A source language/split is empty")
    return frame


def diagnostic_keys(texts):
    """Candidate grouping only; never used as model input or to choose a label."""
    return (texts.str.normalize("NFC").str.replace(r"\s+", " ", regex=True)
            .str.strip().str.casefold())


def template_key(text):
    """Conservative copied-tweet detector; no edit-distance/semantic merging.

    Only URL and mention spans and a leading RT attribution marker are masked.
    Every other word (including negations), emoji, punctuation and case stays.
    Short templates (<20 literal alphabetic characters) are not grouped.
    Tokens are tuples so literal placeholder-like text cannot collide with masks.
    """
    if pd.isna(text):
        return None
    text = re.sub(r"\s+", " ", str(text)).strip()
    text = re.sub(r"^RT\s+(?=@)", "", text)
    pattern = re.compile(f"{URL_PATTERN.pattern}|{MENTION_PATTERN.pattern}", re.IGNORECASE)
    tokens, cursor, literal = [], 0, ""
    for match in pattern.finditer(text):
        segment = text[cursor:match.start()]
        tokens.append(("literal", segment))
        literal += segment
        tokens.append(("url" if match.group().lower().startswith(("http://", "https://")) else "mention", ""))
        cursor = match.end()
    tokens.append(("literal", text[cursor:]))
    literal += text[cursor:]
    if not any(kind != "literal" for kind, _ in tokens) or sum(char.isalpha() for char in literal) < 20:
        return None
    return json.dumps(tokens, ensure_ascii=False)


def text_diagnostics(frame):
    text = frame.text.str.strip()
    lengths = text.str.len()
    result = frame[["source_id", "language", "sentiment", "split"]].copy()
    result["length"] = lengths
    result["missing_text"] = text.isna()
    result["empty_text"] = lengths.eq(0).fillna(False)
    result["no_letters"] = text.map(lambda x: not any(c.isalpha() for c in x) if pd.notna(x) else False)
    result["too_long"] = lengths.gt(MAX_TEXT_LENGTH).fillna(False)
    result["short_text"] = lengths.between(1, 19).fillna(False)
    for name, pattern in {
        "url": r"https?://\S+", "mention": r"(?<!\w)@\w+", "hashtag": r"#\w+",
        "retweet": r"^RT\s+@", "repeated_punctuation": r"([!?.,])\1{2,}",
        "replacement_character": "\ufffd",
        # This is a deliberately bounded heuristic, not a Unicode emoji parser.
        "emoji_heuristic": "[\U0001F300-\U0001FAFF\u2600-\u27BF]",
    }.items():
        # count supports the backreference in repeated_punctuation without
        # str.contains issuing an irrelevant capturing-group warning.
        result[name] = text.str.count(pattern).fillna(0).gt(0)
    return result


def group_rows(frame):
    """Isolate normalized/template candidates by split; do not collapse variants."""
    parent = list(range(len(frame)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for column in ("normalized_key", "template_key"):
        first = {}
        for index, key in enumerate(frame[column]):
            if pd.isna(key):
                continue
            if key in first:
                a, b = root(first[key]), root(index)
                parent[max(a, b)] = min(a, b)
            else:
                first[key] = index
    return [hashlib.sha256(frame.iloc[root(i)].source_id.encode()).hexdigest() for i in range(len(frame))]


def clean_umsab(frame):
    """Preserve official parts and model content, with train > valid > test."""
    order = {split: index for index, split in enumerate(SPLITS)}
    audit = frame.sort_values("split", key=lambda s: s.map(order), kind="stable").reset_index(drop=True).copy()
    audit["original_text"] = audit.text
    audit["text"] = audit.text.map(lambda x: normalize_text(x) if pd.notna(x) else x).astype("string")
    audit["normalized_key"] = diagnostic_keys(audit.text)
    audit["template_key"] = audit.text.map(template_key)
    audit["group_id"] = group_rows(audit)
    flags = text_diagnostics(audit)[list(REASONS[:4])].copy()
    exact_conflicts = audit.groupby("text")[["language", "sentiment"]].transform("nunique").gt(1).any(axis=1)
    flags["exact_label_conflict"] = exact_conflicts
    audit["removal_reason"] = ""
    for reason in flags:
        audit.loc[audit.removal_reason.eq("") & flags[reason], "removal_reason"] = reason
    eligible = audit.removal_reason.eq("")
    duplicate_indices = audit.loc[eligible].index[audit.loc[eligible, "text"].duplicated()]
    flags["duplicate_exact"] = audit.index.isin(duplicate_indices)
    audit.loc[duplicate_indices, "removal_reason"] = "duplicate_exact"
    eligible = audit.removal_reason.eq("")
    owners = audit.loc[eligible].drop_duplicates("group_id").set_index("group_id").split
    flags["group_other_split"] = eligible & audit.split.ne(audit.group_id.map(owners))
    audit.loc[flags.group_other_split, "removal_reason"] = "group_other_split"
    audit["retained"] = audit.removal_reason.eq("")
    audit["reason_flags"] = [json.dumps([r for r in flags if flags.at[i, r]]) for i in audit.index]
    return audit, flags


def duplicate_report(frame):
    """Count groups, excess rows and cross-split unique keys separately."""
    keys = {
        "exact": frame.text.str.strip(), "normalized": diagnostic_keys(frame.text),
        "template": frame.text.map(template_key),
    }
    rows = []
    for method, values in keys.items():
        for scope in ("all", *SPLITS):
            selected = values if scope == "all" else values[frame.split.eq(scope)]
            counts = selected.dropna().value_counts()
            rows.append({"method": method, "scope": scope,
                         "groups": int(counts.gt(1).sum()), "excess_rows": int((counts - 1).clip(lower=0).sum()),
                         "shared_unique_keys": None})
        for left, right in combinations(SPLITS, 2):
            common = set(values[frame.split.eq(left)].dropna()) & set(values[frame.split.eq(right)].dropna())
            rows.append({"method": method, "scope": f"{left}-{right}", "groups": None,
                         "excess_rows": None, "shared_unique_keys": len(common)})
    return pd.DataFrame(rows)


def verify_partitions(frame, require_coverage=True):
    if not frame.source_id.is_unique or frame.text.duplicated().any():
        raise AssertionError("Duplicate source IDs or exact texts remain")
    if not frame.text.map(validate_text).eq(frame.text).all():
        raise AssertionError("Prepared text violates input contract")
    if not frame.original_text.str.strip().eq(frame.text).all():
        raise AssertionError("Model input differs from stripped original")
    rows = []
    keyed = frame.assign(normalized_key=diagnostic_keys(frame.text), template_key=frame.text.map(template_key))
    for left, right in combinations(SPLITS, 2):
        a, b = keyed[keyed.split.eq(left)], keyed[keyed.split.eq(right)]
        row = {"pair": f"{left}-{right}"}
        for column in ("source_id", "text", "normalized_key", "template_key", "group_id"):
            row[f"shared_{column}"] = len(set(a[column].dropna()) & set(b[column].dropna()))
        if any(value for key, value in row.items() if key != "pair"):
            raise AssertionError(f"Leakage remains: {row}")
        rows.append(row)
    if require_coverage:
        expected = {(lang, sentiment) for lang in LANGUAGES for sentiment in SENTIMENTS}
        for split in SPLITS:
            part = frame.loc[frame.split.eq(split)]
            actual = set(part[["language", "sentiment"]].itertuples(index=False, name=None))
            if actual != expected:
                raise AssertionError(f"Missing language/sentiment combinations in {split}: {expected - actual}")
    return pd.DataFrame(rows)


def joint_balance(frame):
    index = pd.MultiIndex.from_product([LANGUAGES, SENTIMENTS], names=["language", "sentiment"])
    return pd.crosstab([frame.language, frame.sentiment], frame.split).reindex(index=index, columns=SPLITS, fill_value=0)


def save_prepared(raw_dir, output_dir, raw, audit, flags):
    """Save reconciled audit, coverage, hashes; verify by reloading all CSVs."""
    raw_dir, output_dir = Path(raw_dir).resolve(), Path(output_dir).resolve()
    if output_dir == raw_dir or raw_dir in output_dir.parents or output_dir in raw_dir.parents:
        raise ValueError("Raw and prepared directories must be separate, not nested")
    manifest = verify_raw(raw_dir)
    # Do not publish a result for a different source frame or altered source rows.
    pd.testing.assert_frame_equal(raw.reset_index(drop=True), load_umsab(raw_dir))
    if set(audit.source_id) != set(raw.source_id) or not audit.source_id.is_unique:
        raise AssertionError("Audit does not reconcile with source identifiers")
    source = raw.set_index("source_id").loc[audit.source_id]
    for column in ("language", "sentiment", "split", "source_config", "source_split", "source_index", "source_label"):
        if source[column].tolist() != audit[column].tolist():
            raise AssertionError(f"Source metadata changed in preparation: {column}")
    if not source.text.reset_index(drop=True).equals(audit.original_text.reset_index(drop=True)):
        raise AssertionError("Original text changed in preparation")
    kept = audit.loc[audit.retained].copy()
    overlaps = verify_partitions(kept)
    sizes = pd.DataFrame({"before": raw.split.value_counts(), "after": kept.split.value_counts()}).reindex(SPLITS)
    sizes["removed"] = sizes.before - sizes.after
    reasons = pd.crosstab(audit.removal_reason.replace("", "retained"), audit.split).reindex(
        index=["retained", *REASONS], columns=SPLITS, fill_value=0)
    if not reasons.sum().equals(raw.split.value_counts().reindex(SPLITS)):
        raise AssertionError("Removal accounting does not reconcile")
    current_versions = versions()
    if output_dir.exists():
        passport = load_prepared(raw_dir, output_dir)["passport"]
        if passport["versions"] != current_versions:
            raise ValueError("Prepared environment changed; use a new output directory to rerun")
        # Compare actual rows as well as policy/source hashes on notebook reruns.
        for split in SPLITS:
            saved = pd.read_csv(output_dir / f"{split}.csv", keep_default_na=False)
            expected = kept.loc[kept.split.eq(split), saved.columns].reset_index(drop=True)
            pd.testing.assert_frame_equal(saved, expected, check_dtype=False)
        return load_prepared(raw_dir, output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".umsab-prepare-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "processed"
        staging.mkdir()
        export = ["text", "original_text", "language", "sentiment", "split", "source_id",
                  "source_config", "source_split", "source_index", "source_label", "group_id"]
        for split in SPLITS:
            kept.loc[kept.split.eq(split), export].to_csv(staging / f"{split}.csv", index=False)
        audit[["source_id", "language", "sentiment", "split", "group_id", "retained", "removal_reason", "reason_flags"]].to_csv(staging / "row_audit.csv", index=False)
        tables = {"sizes": sizes, "removal_reasons": reasons, "balance_before": joint_balance(raw),
                  "balance_after": joint_balance(kept),
                  "reason_flags": flags.assign(split=audit.split).groupby("split").sum().T.reindex(columns=SPLITS)}
        for name, table in tables.items():
            table.to_csv(staging / f"{name}.csv")
        overlaps.to_csv(staging / "overlaps.csv", index=False)
        duplicate_report(raw).to_csv(staging / "duplicates_before.csv", index=False)
        duplicate_report(kept).to_csv(staging / "duplicates_after.csv", index=False)
        passport = {
            "dataset": REPOSITORY, "revision": manifest["revision"], "policy_version": POLICY_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "raw_manifest_sha256": sha256(raw_dir / "manifest.json"),
            "source_sha256": {name: item["sha256"] for name, item in manifest["files"].items()},
            "versions": current_versions, "random_state": 42,
            "source_label_mapping": {str(i): label for i, label in enumerate(manifest["label_names"])},
            "source_label_encoding": "JSON integer or canonical decimal string; source_label stores the validated integer ID; original JSONL unchanged",
            "source_split_mapping": {value: key for key, value in SOURCE_SPLITS.items()},
            "languages": LANGUAGES, "license": manifest["license"],
            "source_rows": len(raw), "prepared_rows": len(kept), "sizes": sizes.to_dict(orient="index"),
            "input_normalization": "str.strip only; case, emoji, punctuation, negations preserved",
            "validity": f"1..{MAX_TEXT_LENGTH} Python characters and at least one Unicode letter",
            "split_policy": "Official splits; train > valid > test. No row moves. No independent task split.",
            "conflicts": "Exclude all EXACT stripped-text groups with conflicting language OR sentiment; "
                         "normalized/template conflicts remain candidates, no guessed relabeling.",
            "deduplication": "Deduplicate exact stripped text only; keep non-identical variants within their owning split.",
            "grouping": "Connected components of normalized NFC/whitespace/casefold keys and copied-tweet templates. "
                        "Templates mask URLs/mentions and leading RT attribution only, preserve other literal content/case, "
                        "require >=20 literal alphabetic characters. Threshold: identical token tuples. "
                        "Use groups only for split isolation, not semantic merging or deduplication.",
            "audit": {"rows_checked": len(audit), "groups": int(audit.group_id.nunique()),
                      "retained_groups": int(kept.group_id.nunique()), "all_source_rows_checked": True,
                      "method": "exhaustive key/template grouping; no fuzzy similarity search"},
            "limitations": [
                "No claim of finding paraphrases or all near duplicates; changed literal words/punctuation can be missed.",
                "Normalized/template matches are candidates; split isolation can remove distinct posts conservatively.",
                "URL masking cannot assess linked content; source/annotation effects are confounded with language.",
                "Emoji presence is heuristic; mixed language and uncertain annotations need manual train review.",
                "Source terms apply to individual datasets; prepared data are not automatically published.",
                "Test audit is limited to integrity, coverage, fixed admissibility rules and leakage; no model tuning.",
            ],
            "artifact_sha256": {p.name: sha256(p) for p in sorted(staging.glob("*.csv"))},
        }
        write_json(staging / "passport.json", passport)
        load_prepared(raw_dir, staging)
        staging.rename(output_dir)
    return load_prepared(raw_dir, output_dir)


def load_prepared(raw_dir, output_dir):
    output_dir = Path(output_dir)
    manifest = verify_raw(raw_dir)
    passport = json.loads((output_dir / "passport.json").read_text(encoding="utf-8"))
    if passport.get("policy_version") != POLICY_VERSION:
        raise ValueError("Preparation policy changed")
    if passport["revision"] != manifest["revision"] or passport["raw_manifest_sha256"] != sha256(Path(raw_dir) / "manifest.json"):
        raise ValueError("Prepared data belong to a different raw snapshot")
    required = {f"{s}.csv" for s in SPLITS} | {
        "row_audit.csv", "sizes.csv", "removal_reasons.csv", "balance_before.csv", "balance_after.csv",
        "reason_flags.csv", "overlaps.csv", "duplicates_before.csv", "duplicates_after.csv",
    }
    if set(passport["artifact_sha256"]) != required:
        raise ValueError("Incomplete prepared output manifest")
    for name, expected in passport["artifact_sha256"].items():
        if sha256(output_dir / name) != expected:
            raise ValueError(f"Prepared artifact changed: {name}")
    parts = {split: pd.read_csv(output_dir / f"{split}.csv", keep_default_na=False)
             for split in SPLITS}
    for split, part in parts.items():
        if not part.split.eq(split).all() or len(part) != passport["sizes"][split]["after"]:
            raise AssertionError(f"Prepared split/size mismatch: {split}")
    reloaded = pd.concat(parts.values(), ignore_index=True)
    verify_partitions(reloaded)
    return {"passport": passport, "splits": parts,
            "sizes": pd.read_csv(output_dir / "sizes.csv", index_col=0),
            "removal_reasons": pd.read_csv(output_dir / "removal_reasons.csv", index_col=0),
            "balance": pd.read_csv(output_dir / "balance_after.csv", index_col=[0, 1]),
            "overlaps": pd.read_csv(output_dir / "overlaps.csv")}
