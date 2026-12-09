"""Supplementary timing on explicit synthetic inputs, not a quality evaluation."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time

import pandas as pd
from threadpoolctl import threadpool_limits

from src.benchmark_inference import summarize_latency
from src.inference import DEFAULT_MODEL_DIR, Predictor, file_sha256, runtime_versions
from src.train_umsab import ROOT


LENGTHS = (1, 19, 50, 100, 500, 1000)
DEFAULT_OUTPUT_DIR = ROOT / "reports/umsab_inference_boundaries"


def boundary_text(length):
    base = "A simple performance check with letters, spaces and punctuation. 🙂 "
    text = (base * (length // len(base) + 1))[:length]
    return text[:-1] + "a" if text[-1].isspace() else text


def benchmark_boundaries(model_dir=DEFAULT_MODEL_DIR, output_dir=DEFAULT_OUTPUT_DIR):
    model_dir, output_dir = Path(model_dir).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Boundary benchmark exists: {output_dir}")
    if output_dir == model_dir or model_dir in output_dir.parents or output_dir in model_dir.parents:
        raise ValueError("Benchmark must be separate from models")
    predictor = Predictor.from_directory(model_dir)
    manifest_hash = file_sha256(model_dir / "manifest.json")
    texts = {length: boundary_text(length) for length in LENGTHS}
    measurements = []
    with threadpool_limits(limits=1):
        for index in range(100):
            predictor.predict(texts[LENGTHS[index % len(LENGTHS)]])
        for repeat in range(200):
            for length, text in texts.items():
                start = time.perf_counter_ns()
                predictor.predict(text)
                measurements.append(dict(repeat=repeat, source="synthetic", length=length,
                                         milliseconds=(time.perf_counter_ns() - start) / 1_000_000))
    frame = pd.DataFrame(measurements)
    by_length = [dict(length=int(length), **summarize_latency(part.milliseconds))
                 for length, part in frame.groupby("length", sort=True)]
    if file_sha256(model_dir / "manifest.json") != manifest_hash:
        raise ValueError("Bundle changed during boundary benchmark")
    meta = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), model_id=predictor.manifest["model_id"],
                model_manifest_sha256=manifest_hash, input_origin="Explicit synthetic strings, no corpus texts or labels",
                requests=1200, warmup=100, native_thread_limit=1, runtime_versions=runtime_versions(),
                implementation_sha256=file_sha256(__file__), by_length=by_length,
                all_length_p95_below_50ms=all(row["p95_ms"] < 50.0 for row in by_length),
                quality_estimated=False, test_split_loaded=False)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".boundary-benchmark-", dir=output_dir.parent) as temp:
        staging = Path(temp) / "results"
        staging.mkdir()
        frame.to_csv(staging / "requests.csv", index=False)
        pd.DataFrame(by_length).to_csv(staging / "latency_by_length.csv", index=False)
        (staging / "inputs.json").write_text(json.dumps(texts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        meta["artifact_sha256"] = {p.name: file_sha256(p) for p in staging.iterdir()}
        (staging / "benchmark.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)
    print(pd.DataFrame(by_length).to_string(index=False))
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    benchmark_boundaries(args.model_dir, args.output_dir)


if __name__ == "__main__":
    main()
