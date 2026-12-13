"""Reproduce the Rust spec's all-latest hourly read on a checkpointed database.

    scripts/cargo-docker build --release --locked -p ge-screen --example hourly_read
    uv run python scripts/rust_hourly_bench.py /path/to/market.db --repeat 3

Use the Python baseline's private copy, decision clock, and query probe. Each
sample runs in a fresh process. The two scans step every row without decoding
column values. The third read builds tuples. Time the subsequent conversion to
grouped, usable Buckets separately. Hashing and checking the resulting series
are outside those timed intervals. The Rust example also measures the direct
production load on the same connection. No account data or API is needed.
"""

import argparse
import hashlib
import json
import multiprocessing
import sqlite3
import statistics
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .rust_baseline import _hourly, _prepare
    from .rust_score_parity import _python_only
else:
    from rust_baseline import _hourly, _prepare
    from rust_score_parity import _python_only

BINARY = Path(__file__).resolve().parents[1] / "target/release/examples/hourly_read"
KEYS = ("latest_items", "rows", "usable_rows", "buckets_sha256")


def _digest(buckets) -> str:
    """Hash sorted series including empty items, missing prices and binary64 inputs."""
    header = struct.Struct("!qQ")
    point = struct.Struct("!q?dd?dd")
    digest = hashlib.sha256()
    for item_id, values in buckets.items():
        digest.update(header.pack(item_id, len(values)))
        for b in values:
            digest.update(
                point.pack(
                    b.ts,
                    b.avg_high is not None,
                    0.0 if b.avg_high is None else b.avg_high,
                    b.high_vol,
                    b.avg_low is not None,
                    0.0 if b.avg_low is None else b.avg_low,
                    b.low_vol,
                )
            )
    return digest.hexdigest()


def _native(binary: Path, market: Path) -> dict:
    process = subprocess.run(
        [str(binary.resolve()), str(market)],
        cwd=market.parent,
        env={"HOME": str(market.parent)},
        check=True,
        stdout=subprocess.PIPE,
    )
    return json.loads(process.stdout)


def benchmark(snapshot: Path, *, binary: Path = BINARY, repeat: int = 3) -> dict:
    _python_only()
    if repeat < 1:
        raise ValueError("repeat must be positive")
    if not binary.is_file():
        raise ValueError("Build the ge-screen hourly_read release example first")
    with TemporaryDirectory(prefix="ge-hourly-") as directory:
        cfg, sha256, now = _prepare(snapshot, Path(directory))
        if now < cfg.model_epoch:
            raise ValueError("Decision time is before MODEL_EPOCH")
        inputs = {}
        versions = {"python": sqlite3.sqlite_version}
        timings = {"python": [], "rust": []}
        with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
            for i in range(repeat):
                for engine in timings if i % 2 == 0 else reversed(timings):
                    if engine == "python":
                        sample = pool.apply(_hourly, (cfg, now, _digest))
                    else:
                        sample = _native(binary, cfg.db_path)
                        if sample.pop("decision_at") != now:
                            raise ValueError("Decision clocks differ")
                        versions["rust"] = sample.pop("sqlite")
                    current = {key: sample.pop(key) for key in KEYS}
                    if inputs and current != inputs:
                        raise ValueError(f"{engine} hourly rows or Bucket values differ")
                    inputs = current
                    timings[engine].append({k: round(v, 3) for k, v in sample.items()})
    return {
        "snapshot_sha256": sha256,
        "decision_at": now,
        "sqlite": versions,
        **inputs,
        "medians": {
            name: {k: round(statistics.median(s[k] for s in rows), 3) for k in rows[0]}
            for name, rows in timings.items()
        },
        "samples": timings,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("snapshot", type=Path, help="checkpointed offline market.db")
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--repeat", type=int, default=3)
    print(json.dumps(benchmark(**vars(parser.parse_args())), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
