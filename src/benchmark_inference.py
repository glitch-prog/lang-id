"""Measure warm single-text inference on fixed validation IDs (no test reads)."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from src.inference import DEFAULT_MODEL_DIR, Predictor, file_sha256, runtime_versions
from src.train_umsab import DEFAULT_DATA_DIR, ROOT, load_train_valid


DEFAULT_OUTPUT_DIR = ROOT / "reports/umsab_inference_benchmark"
BINS = (0, 19, 49, 99, 199, 1000)
BIN_NAMES = ("1-19", "20-49", "50-99", "100-199", "200-1000")


def _sysctl(name):
    try:
        result = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def summarize_latency(values):
    values = np.asarray(values, dtype=float)
    return dict(requests=len(values), mean_ms=float(values.mean()), p50_ms=float(np.percentile(values, 50)),
                p95_ms=float(np.percentile(values, 95)), max_ms=float(values.max()))


def benchmark(model_dir=DEFAULT_MODEL_DIR, data_dir=DEFAULT_DATA_DIR, output_dir=DEFAULT_OUTPUT_DIR,
              requests=1000, warmup=100):
    model_dir, data_dir, output_dir = map(lambda value: Path(value).resolve(), (model_dir, data_dir, output_dir))
    if requests < 1000 or warmup < 1:
        raise ValueError("Benchmark requires at least 1000 requests and positive warmup")
    if output_dir.exists():
        raise FileExistsError(f"Benchmark exists: {output_dir}")
    for protected in (model_dir, data_dir):
        if output_dir == protected or protected in output_dir.parents or output_dir in protected.parents:
            raise ValueError("Benchmark must be separate from models and data")
    _, valid, _, hashes = load_train_valid(data_dir)
    start = time.perf_counter()
    predictor = Predictor.from_directory(model_dir)
    load_ms = (time.perf_counter() - start) * 1000
    manifest_hash = file_sha256(model_dir / "manifest.json")
    if predictor.manifest["valid_sha256"] != hashes["valid"]:
        raise ValueError("Benchmark validation differs from the exported model")
    pool = valid.assign(length=valid.text.str.len())
    pool["length_bin"] = pd.cut(pool.length, bins=BINS, labels=BIN_NAMES)
    # Include every nonempty length bin, then sample the rest without replacement.
    anchors = pd.concat([part.sample(n=1, random_state=42) for _, part in pool.groupby("length_bin", observed=True)])
    size = min(requests, len(pool))
    rest = pool.loc[~pool.source_id.isin(anchors.source_id)].sample(n=size - len(anchors), random_state=42)
    selected = pd.concat([anchors, rest]).sample(frac=1, random_state=42).reset_index(drop=True)
    measurements = []
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        for index in range(warmup):
            predictor.predict(selected.iloc[index % len(selected)].text)
        for index in range(requests):
            row = selected.iloc[index % len(selected)]
            start = time.perf_counter_ns()
            predictor.predict(row.text)
            elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
            measurements.append(dict(request=index, source_id=row.source_id, length=int(row.length),
                                     length_bin=str(row.length_bin), milliseconds=elapsed_ms))
    frame = pd.DataFrame(measurements)
    overall = summarize_latency(frame.milliseconds)
    by_length = [dict(length_bin=name, **summarize_latency(part.milliseconds))
                 for name, part in frame.groupby("length_bin", sort=True)]
    if file_sha256(model_dir / "manifest.json") != manifest_hash:
        raise ValueError("Bundle changed during benchmark")
    size_bytes = sum(item["bytes"] for item in predictor.manifest["model_files"].values())
    metadata = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), model_id=predictor.manifest["model_id"],
                    model_manifest_sha256=manifest_hash, valid_sha256=hashes["valid"], test_split_loaded=False,
                    sampling="one anchor per nonempty length bin, remaining random_state=42; cycle only if requests exceed selected rows",
                    unique_texts=len(selected), warmup_requests=warmup, model_load_ms=load_ms,
                    measured="validate, preprocess, both predict_proba, top3 and response; loaded warm models; no network/API/JSON encoding",
                    latency=overall, by_length=by_length, models_total_bytes=size_bytes,
                    criteria=dict(p95_less_than_ms=50.0, model_bytes_less_than=100_000_000),
                    nfr_02_pass=overall["p95_ms"] < 50.0, nfr_03_pass=size_bytes < 100_000_000,
                    hardware=dict(platform=platform.platform(), machine=platform.machine(), processor=platform.processor(),
                                  cpu_brand=_sysctl("machdep.cpu.brand_string"), logical_cpus=os.cpu_count(),
                                  memory_bytes=_sysctl("hw.memsize")),
                    runtime_versions=runtime_versions(), native_thread_limit=1, native_pools=pools,
                    implementation_sha256=file_sha256(__file__))
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".inference-benchmark-", dir=output_dir.parent) as temp:
        staging = Path(temp) / "results"
        staging.mkdir()
        frame.to_csv(staging / "requests.csv", index=False)
        pd.DataFrame(by_length).to_csv(staging / "latency_by_length.csv", index=False)
        metadata["artifact_sha256"] = {p.name: file_sha256(p) for p in staging.iterdir()}
        (staging / "benchmark.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)
    print(json.dumps({"latency": overall, "models_total_bytes": size_bytes,
                      "nfr_02_pass": metadata["nfr_02_pass"], "nfr_03_pass": metadata["nfr_03_pass"]}, indent=2))
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--requests", type=int, default=1000)
    args = parser.parse_args(argv)
    benchmark(args.model_dir, args.data_dir, args.output_dir, args.requests)


if __name__ == "__main__":
    main()
