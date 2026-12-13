"""Check the scoring engines on an offline market snapshot and time their pure operations.

    scripts/cargo-docker build --release --locked -p ge-core --example score_batch
    uv run python scripts/rust_score_parity.py /path/to/market.db --repeat 2
    uv run python scripts/rust_score_parity.py market.db --wheel-python target/rust-ml/bin/python

With --wheel-python, run the same public Python calls in a fresh isolated interpreter
that has the compiled wheel installed. Verify that result too. The reported difference
from native Rust includes dataclass conversion, interpreter dispatch and crossing the
PyO3 boundary for each call. It is an estimate, subject to normal timing variation.

The reference is the original Python engine. Only the screen's empty-account inputs cross
the subprocess pipe. Timings exclude loading SQLite, serialization, relative-value flags and
tier annotations. The checks cover prefilter, every evaluated and ranked Candidate (including
its flags, reasons and explanation fields), plan metadata and volume flips.
"""

import argparse
import hashlib
import json
import math
import sqlite3
import struct
import subprocess
import sys
from collections import Counter
from contextlib import closing
from dataclasses import is_dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ge_advisor import db, screener, settings
from ge_advisor.engine import overnight_rule, score
from ge_advisor.engine.model import Context

if __package__:
    from .rust_baseline import BANKROLL, SLOTS, _prepare
    from .rust_wheel_replay import measure
else:
    from rust_baseline import BANKROLL, SLOTS, _prepare
    from rust_wheel_replay import measure

BINARY = Path(__file__).resolve().parents[1] / "target/release/examples/score_batch"


def _python_only():
    if "ge_advisor._ge" in sys.modules:
        raise ValueError(
            "Run the reference from the Python source checkout without the native wheel"
        )


def _encode(obj):
    if isinstance(obj, frozenset):
        return sorted(obj)
    if is_dataclass(obj):
        return vars(obj)
    raise TypeError(f"unrecognized object {type(obj)}")


def _compare(reference, rust, path: str, counts: Counter):
    """Match dict insertion order, list order, integer values and IEEE 754 bits recursively."""
    if is_dataclass(reference):
        reference = vars(reference)
    if isinstance(reference, dict):
        if not isinstance(rust, dict) or list(reference) != list(rust):
            raise ValueError(f"{path} keys differ: {list(reference)} vs {list(rust)}")
        for key, value in reference.items():
            _compare(value, rust[key], f"{path}.{key}", counts)
        return
    if isinstance(reference, list | tuple):
        if not isinstance(rust, list) or len(reference) != len(rust):
            raise ValueError(f"{path} length or container type differs")
        for i, (a, b) in enumerate(zip(reference, rust, strict=True)):
            _compare(a, b, f"{path}[{i}]", counts)
        return
    counts[type(reference).__name__] += 1
    if isinstance(reference, float):
        if not math.isfinite(reference) and rust in ("Infinity", "-Infinity"):
            rust = float(rust)
        if type(rust) in (float, int) and struct.pack("!d", reference) == struct.pack("!d", rust):
            return
    elif type(reference) is int:
        if type(rust) in (float, int) and reference == rust:
            return
    elif type(reference) is type(rust) and reference == rust:
        return
    raise ValueError(f"{path} differs: Python {reference!r}, Rust {rust!r}")


def _quotes(ranked):
    return [(c.item_id, c.bid, c.ask, c.qty, c.selected) for c in ranked]


def _capture(cfg, now: int, mode: str):
    """Keep the exact ItemData, including missing baselines and per-item calibration."""
    model = overnight_rule if mode == "overnight" else score
    evaluate = model.evaluate
    params = settings.load_params(mode)
    ctx = Context(now, BANKROLL, BANKROLL, slots=SLOTS)
    items = []
    overrides = {}

    def record(item, p, context):
        if context != ctx:
            raise ValueError("Unexpected change to the evaluation context")
        items.append(item)
        if params != p:
            overrides[item.item_id] = p
        return evaluate(item, p, context)

    with closing(db.account_connection(cfg)) as conn, patch.object(model, "evaluate", record):
        conn.execute("PRAGMA query_only=ON")
        ranked, meta = screener.run_screen(conn, now, cfg, params, ctx, mode)
    _python_only()
    if meta.get("stale") or meta["cached"] or not items or meta["considered"] != len(items):
        raise ValueError(f"{mode} needs an uncached screen with fresh market data at {now}")
    batch = dict(
        mode=mode,
        params=params,
        ctx=ctx,
        free_slots=meta["free_slots"],
        items=items,
        item_params=overrides,
    )
    return batch, _quotes(ranked)


def _reference(batch: dict, *, profile: bool):
    result = measure(batch, profile=profile)
    _python_only()
    return result


def _wheel(python: Path, payload: bytes) -> dict:
    # Preserve the venv interpreter path rather than resolving its symlink.
    worker = Path(__file__).with_name("rust_wheel_replay.py").resolve()
    child = subprocess.run(
        [str(python.absolute()), "-I", str(worker)],
        input=payload,
        stdout=subprocess.PIPE,
        check=True,
    )
    return json.loads(child.stdout)


def compare_mode(
    cfg, now: int, mode: str, binary: Path, repeat: int, wheel_python: Path | None = None
):
    batch, quotes = _capture(cfg, now, mode)
    payload = json.dumps(batch, default=_encode, separators=(",", ":"), allow_nan=False).encode()
    samples = []
    for _ in range(repeat):
        expected, profiled = _reference(batch, profile=True)
        if _quotes(expected["ranked"]) != quotes:
            raise ValueError("The captured inputs did not reproduce the original screen")
        _, bare = _reference(batch, profile=False)
        rust = json.loads(
            subprocess.run([binary], input=payload, stdout=subprocess.PIPE, check=True).stdout
        )
        timings = {f"{op}_ms": rust.pop(f"{op}_ns") / 1e6 for op in ("evaluate", "rank")}
        counts = Counter()
        _compare(expected, rust, mode, counts)
        sample = dict(python_profiled=profiled, python=bare, rust=timings)
        if wheel_python:
            wheel = _wheel(wheel_python, payload)
            _compare(expected, wheel["result"], f"{mode}.wheel", Counter())
            sample["wheel_python"] = wheel["python"]
            sample["wheel"] = wheel["timing"]
            sample["wheel_minus_native_ms"] = {
                key: value - timings[key] for key, value in wheel["timing"].items()
            }
        samples.append(sample)
    return {
        "considered": len(quotes),
        "passed": sum(c.passed for c in expected["evaluated"]),
        "selected": sum(c.selected for c in expected["ranked"]),
        "ranked_quotes_sha256": hashlib.sha256(json.dumps(quotes).encode()).hexdigest(),
        "checked_scalars_per_run": dict(counts),
        "samples": samples,
    }


def benchmark(
    snapshot: Path,
    binary: Path = BINARY,
    now=None,
    mode="both",
    repeat=1,
    wheel_python: Path | None = None,
):
    _python_only()
    if not binary.is_file():
        raise ValueError(f"Build the release score_batch example first, missing {binary}")
    if wheel_python and not wheel_python.is_file():
        raise ValueError(f"Missing wheel interpreter {wheel_python}")
    if repeat < 1:
        raise ValueError("repeat must be positive")
    with TemporaryDirectory(prefix="ge-score-") as directory:
        cfg, digest, latest = _prepare(snapshot, Path(directory))
        now = latest if now is None else now
        if now < cfg.model_epoch:
            raise ValueError("Decision time is before MODEL_EPOCH")
        modes = ("session", "overnight") if mode == "both" else (mode,)
        return {
            "snapshot_sha256": digest,
            "decision_at": now,
            "account": "empty",
            "bankroll_gp": BANKROLL,
            "slots": SLOTS,
            "parity": {m: compare_mode(cfg, now, m, binary, repeat, wheel_python) for m in modes},
        }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--wheel-python", type=Path, help="Python interpreter with ge-py installed")
    parser.add_argument("--now", type=int)
    parser.add_argument("--mode", choices=("session", "overnight", "both"), default="both")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    try:
        report = benchmark(**vars(args))
    except (OSError, sqlite3.Error, subprocess.CalledProcessError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
