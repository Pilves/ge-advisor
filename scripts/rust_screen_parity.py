"""Replay both complete screeners against a single offline market snapshot.

    scripts/cargo-docker build --release --locked -p ge-screen --example screen_replay
    uv run python scripts/rust_screen_parity.py /path/to/market.db > report.json
    uv run python scripts/rust_screen_parity.py market.db --cold-only --no-profile --repeat 2

Each reader uses the same temporary market copy and a new empty account, query-only.
Cold samples use a fresh process per mode at latest.fetched_at. Subsequent samples use the
newest 200 distinct recorded 5m fetch times. Before each earlier decision, the driver
discards later fetches from its private copy. Missing historical latest prints and
superseded bucket revisions remain unavailable. The item catalog is fixed throughout.
This is a differential test of implementation parity, not a reconstruction of past trades.

Compare all ordered Candidate fields and plan metadata, including IEEE 754 bits. Only
wall-clock timings may differ. The report contains aggregates and digests, no candidate
data. Progress is written to stderr.
"""

import argparse
import cProfile
import hashlib
import json
import multiprocessing
import sqlite3
import statistics
import subprocess
import sys
import time
from collections import Counter
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from ge_advisor import db, screener, settings
from ge_advisor.config import Config
from ge_advisor.engine.model import Context
from ge_advisor.ingest import bucket_stale_after_s

if __package__:
    from .rust_baseline import BANKROLL, SLOTS, _prepare
    from .rust_score_parity import _compare, _python_only, _quotes
else:
    from rust_baseline import BANKROLL, SLOTS, _prepare
    from rust_score_parity import _compare, _python_only, _quotes

BINARY = Path(__file__).resolve().parents[1] / "target/release/examples/screen_replay"
MODES = ("session", "overnight")


def _decisions(conn: sqlite3.Connection, cfg: Config, count: int) -> list[int]:
    """Only real nonempty fetches whose bucket had closed and was still fresh."""
    timestamps = [
        row[0]
        for row in conn.execute(
            "SELECT DISTINCT fetched_at FROM fetch_log WHERE endpoint='5m' AND n_items>0 "
            "AND ts>=? AND fetched_at>=ts+300 AND fetched_at<=ts+? "
            "ORDER BY fetched_at DESC LIMIT ?",
            (cfg.model_epoch, bucket_stale_after_s("5m", cfg), count),
        )
    ]
    if len(timestamps) != count:
        raise ValueError(f"Need {count} recorded decisions, found {len(timestamps)}")
    return timestamps


def _rewind_private_copy(conn: sqlite3.Connection, now: int) -> None:
    """Remove unobserved evidence. Only called for _prepare's scratch file."""
    with conn:
        conn.execute(
            "DELETE FROM latest WHERE fetched_at>? OR high_time>? OR low_time>?",
            (now, now, now),
        )
        for period in ("5m", "1h"):
            conn.execute(
                f"DELETE FROM bucket_{period} WHERE ts IN ("
                "SELECT ts FROM fetch_log WHERE endpoint=? AND fetched_at>?)",
                (period, now),
            )
        conn.execute("DELETE FROM fetch_log WHERE fetched_at>?", (now,))


def _reference(conn, cfg, now: int, mode: str, *, profile: bool):
    params = settings.load_params(mode)
    ctx = Context(now, BANKROLL, BANKROLL, slots=SLOTS)
    with cProfile.Profile() if profile else nullcontext():
        start = time.perf_counter_ns()
        ranked, meta = screener.run_screen(conn, now, cfg, params, ctx, mode)
        elapsed = time.perf_counter_ns() - start
    _python_only()
    if meta.get("stale") or not ranked or meta["cached"]:
        raise ValueError(f"{mode} needs a nonempty, fresh, uncached screen at {now}")
    return ranked, meta, elapsed


def _check(conn, cfg, child, now: int, mode: str, counts: Counter, *, profile: bool) -> dict:
    ranked, meta, elapsed = _reference(conn, cfg, now, mode, profile=profile)
    query = dict(now=now, mode=mode, bankroll=BANKROLL, slots=SLOTS)
    child.stdin.write(json.dumps(query).encode() + b"\n")
    child.stdin.flush()
    wire = child.stdout.readline()
    if not wire:
        raise RuntimeError(f"Rust replay exited during {mode} at {now}: {child.wait()}")
    reply = json.loads(wire)
    actual, measured = reply["screen"]
    python_ms, rust_ms = meta.pop("timings_ms"), measured.pop("timings_ms")
    if list(python_ms) != list(rust_ms):
        raise ValueError("Timing stages differ")
    path = f"{now}.{mode}"
    _compare(ranked, actual, f"{path}.ranked", counts)
    _compare(meta, measured, f"{path}.meta", counts)
    return {
        "at": now,
        "considered": meta["considered"],
        "passed": meta["passed"],
        "selected": meta["plan_selected"],
        "python_ms": round(elapsed / 1e6, 3),
        "rust_ms": round(reply["elapsed_ns"] / 1e6, 3),
        "python_stages_ms": python_ms,
        "rust_stages_ms": rust_ms,
        "ranked_quotes_sha256": hashlib.sha256(json.dumps(_quotes(ranked)).encode()).hexdigest(),
    }


def _summarize(samples: list[dict]) -> dict:
    return {
        "screens": len(samples),
        **{key: sum(s[key] for s in samples) for key in ("considered", "passed", "selected")},
        **{
            f"median_{key}": round(statistics.median(s[key] for s in samples), 3)
            for key in ("python_ms", "rust_ms")
        },
        "ordered_quotes_sha256": hashlib.sha256(
            "".join(s["ranked_quotes_sha256"] for s in samples).encode()
        ).hexdigest(),
    }


@contextmanager
def _readers(cfg: Config, binary: Path):
    with (
        closing(db.account_connection(cfg)) as conn,
        subprocess.Popen(
            [binary, cfg.db_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as child,
    ):
        conn.execute("PRAGMA query_only=ON")
        yield conn, child
        child.stdin.close()
        if status := child.wait():
            raise RuntimeError(f"Rust replay exited with status {status}")


def _cold(cfg: Config, binary: Path, now: int, mode: str, profile: bool):
    counts = Counter()
    with _readers(cfg, binary) as (conn, child):
        return _check(conn, cfg, child, now, mode, counts, profile=profile), counts


def benchmark(
    snapshot: Path, binary: Path, count: int = 200, *, profile: bool = True, repeat: int = 1
) -> dict:
    _python_only()
    if count < 0 or repeat < 1:
        raise ValueError("count must be nonnegative and repeat must be positive")
    counts = Counter()
    samples = {mode: [] for mode in MODES}
    with TemporaryDirectory(prefix="ge-screen-parity-") as directory:
        cfg, digest, latest = _prepare(snapshot, Path(directory))
        with closing(db.market_connection(cfg, readonly=True)) as reader:
            times = _decisions(reader, cfg, count)
        # Each Python and Rust process starts empty, including the liquidity
        # tier cache shared between modes within a process.
        cold = []
        with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
            for _ in range(repeat):
                results = {}
                for mode in MODES:
                    results[mode], n = pool.apply(_cold, (cfg, binary, latest, mode, profile))
                    counts.update(n)
                cold.append(results)
                print("Cold screens match", json.dumps(results), file=sys.stderr, flush=True)
        if times:
            with closing(db.market_connection(cfg)) as private, _readers(cfg, binary) as pair:
                conn, child = pair
                for i, now in enumerate(times, start=1):
                    _rewind_private_copy(private, now)
                    for mode in MODES:
                        sample = _check(conn, cfg, child, now, mode, counts, profile=False)
                        samples[mode].append(sample)
                    if i == 1 or i % 10 == 0 or i == len(times):
                        print(
                            f"{i}/{count} clocks matched through {now}", file=sys.stderr, flush=True
                        )
    return {
        "snapshot_sha256": digest,
        "latest_fetched_at": latest,
        "account": "empty",
        "bankroll_gp": BANKROLL,
        "slots": SLOTS,
        "model_epoch": cfg.model_epoch,
        "cold_python_profile": "cProfile" if profile else None,
        "cold": cold,
        "recorded_decisions": times,
        "matched": {mode: _summarize(rows) for mode, rows in samples.items() if rows},
        "compared_fields_including_cold": dict(counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("snapshot", type=Path, help="checkpointed offline market.db")
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument(
        "--repeat", type=int, default=1, help="cold samples, each in a fresh process"
    )
    parser.add_argument(
        "--no-profile", action="store_true", help="disable cProfile for cold samples"
    )
    parser.add_argument("--cold-only", action="store_true", help="skip the historical replay")
    args = parser.parse_args()
    result = benchmark(
        args.snapshot,
        args.binary,
        0 if args.cold_only else args.count,
        profile=not args.no_profile,
        repeat=args.repeat,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
