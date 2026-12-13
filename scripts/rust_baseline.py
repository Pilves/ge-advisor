"""Measure the Python reference for RUST_SPEC.md §2, offline.

    uv run python scripts/rust_baseline.py /path/to/market.db --repeat 2 > baseline.json

Supply a stopped, checkpointed market snapshot. Only its private copy is opened by SQLite.
Each screen, query probe and cockpit run gets a fresh Python process. Cold means empty app
caches, not a flushed OS page cache. The cockpit measures the default parts after a warmup
with the same empty account and budget, not the live player's requests. Service memory and
image size are separate deployment measurements, not inferred from this process.
"""

import argparse
import cProfile
import hashlib
import json
import multiprocessing
import platform
import shutil
import sqlite3
import time
from contextlib import closing, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from ge_advisor import db, quality, screener, settings
from ge_advisor.config import Config
from ge_advisor.engine.model import Bucket, Context

BANKROLL = 100_000_000
SLOTS = 8


def _snapshot_state(path: Path) -> tuple:
    if not path.is_file():
        raise ValueError(f"Expected a market snapshot file: {path}")
    for suffix in ("-wal", "-journal"):
        sidecar = Path(f"{path}{suffix}")
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError("Supply a checkpointed snapshot with no pending WAL or journal")
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _prepare(path: Path, folder: Path) -> tuple[Config, str, int]:
    cfg = Config(db_path=folder / "market.db")
    path = path.resolve()
    before = _snapshot_state(path)
    shutil.copyfile(path, cfg.db_path)
    if _snapshot_state(path) != before:
        raise ValueError("Snapshot changed while copying")
    with cfg.db_path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with closing(db.market_connection(cfg, readonly=True)) as conn:
        latest = conn.execute("SELECT max(fetched_at) FROM latest").fetchone()[0]
        if latest is None:
            raise ValueError("Snapshot has no latest prices")
    # Never call initialize_storage on the supplied file. Migrate only the new account.
    with closing(db.connect(db.account_path(cfg))) as account:
        account.execute(f"PRAGMA application_id = {db.ACCOUNT_ID}")
        db.migrate(account)
    return cfg, digest, latest


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


def _screen(cfg: Config, now: int, mode: str, profile: bool) -> dict:
    params = settings.load_params(mode)
    ctx = Context(now, BANKROLL, BANKROLL, slots=SLOTS)
    with closing(db.account_connection(cfg)) as conn:
        conn.execute("PRAGMA query_only=ON")
        with cProfile.Profile() if profile else nullcontext():
            start = time.perf_counter()
            ranked, meta = screener.run_screen(conn, now, cfg, params, ctx, mode)
            elapsed = _ms(start)
    if meta.get("stale") or not meta["considered"] or meta["cached"]:
        raise ValueError(f"{mode} needs fresh 5m data and an uncached screen at {now}")
    # Compact check on order, quotes and selections. This is not the full parity test.
    quotes = [(c.item_id, c.bid, c.ask, c.qty, c.selected) for c in ranked]
    return {
        "elapsed_ms": elapsed,
        "timings_ms": meta["timings_ms"],
        "considered": meta["considered"],
        "evaluated": meta["evaluated"],
        "passed": meta["passed"],
        "selected": sum(c.selected for c in ranked),
        "ranked_quotes_sha256": hashlib.sha256(json.dumps(quotes).encode()).hexdigest(),
    }


def _hourly(cfg: Config, now: int, fingerprint=None) -> dict:
    """Time the load_baseline query on every latest item, then group the fetched tuples."""
    since = max(cfg.model_epoch, int(now - settings.load_params().baseline_days * 86400))
    with closing(db.account_connection(cfg)) as conn:
        conn.execute("PRAGMA query_only=ON")
        suspects = quality.suspect_buckets(conn, "1h", since, now, share=cfg.suspect_share)
        ids = [int(r[0]) for r in conn.execute("SELECT item_id FROM latest ORDER BY item_id")]
        # executescript steps every row in SQLite without creating Python tuples. It has no
        # bind parameters, so interpolate only integers and the JSON array of integer IDs.
        query = f"""
            SELECT item_id, ts, avg_high, high_vol, avg_low, low_vol
            FROM bucket_1h INDEXED BY bucket_1h_item_ts
            WHERE item_id IN (SELECT value FROM json_each('{json.dumps(ids)}'))
              AND ts >= {since} AND ts <= {now - 3600}
            ORDER BY item_id, ts
        """
        start = time.perf_counter()
        conn.executescript(query)
        first = _ms(start)
        start = time.perf_counter()
        conn.executescript(query)
        warm = _ms(start)
        conn.row_factory = None
        start = time.perf_counter()
        rows = conn.execute(query).fetchall()
        tuples = _ms(start)
    if not rows:
        raise ValueError("Snapshot has no closed hourly rows for the latest items")
    start = time.perf_counter()
    out = {item_id: [] for item_id in ids}
    for item_id, ts, high, high_vol, low, low_vol in rows:
        if ts not in suspects:
            out[item_id].append(Bucket(ts, high, high_vol, low, low_vol))
    buckets = {item_id: tuple(values) for item_id, values in out.items()}
    materialize = _ms(start)
    result = {
        "latest_items": len(ids),
        "rows": len(rows),
        "usable_rows": sum(map(len, buckets.values())),
        "sqlite_first_ms": first,
        "sqlite_warm_ms": warm,
        "sqlite_and_tuples_ms": tuples,
        "additional_buckets_ms": materialize,
    }
    if fingerprint is not None:
        result["buckets_sha256"] = fingerprint(buckets)
    return result


def _cockpit(cfg: Config, now: int) -> dict:
    from ge_advisor.web import render_cache
    from ge_advisor.web.app import create_app

    # Call just the production worker's computation. Starting the app lifespan would
    # initialize storage and start the render worker, making this a race with its cache.
    app = create_app(
        cfg, run_ingest=False, clock=lambda: now, render_policy=render_cache.PRODUCTION
    )
    compute = app.state.render_cache.compute
    query = {"budget": str(BANKROLL), "slots": str(SLOTS)}
    parts = render_cache.DEFAULT_PAGE
    # A different second warms the hourly caches without hitting the same-second screen.
    dict(compute(query, parts, now - 60))
    start = time.perf_counter()
    result = dict(compute(query, parts, now))
    elapsed = _ms(start)
    if not result.keys() >= set(parts):
        raise ValueError("Incomplete default cockpit computation")
    return {"parts": parts, "elapsed_ms": elapsed}


def benchmark(path: Path, *, now: int | None = None, repeat: int = 1, profile: bool = True) -> dict:
    if repeat < 1:
        raise ValueError("repeat must be positive")
    with TemporaryDirectory(prefix="ge-baseline-") as directory:
        cfg, digest, latest = _prepare(path, Path(directory))
        if now is None:
            now = latest
        if now < cfg.model_epoch:
            raise ValueError("Decision time is before MODEL_EPOCH")
        # No overlapping workloads. A fresh process avoids relying on private Python
        # cache names and keeps the all-latest probe out of the screen memory profile.
        with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
            samples = [
                {
                    "session": pool.apply(_screen, (cfg, now, "session", profile)),
                    "overnight": pool.apply(_screen, (cfg, now, "overnight", profile)),
                    "hourly": pool.apply(_hourly, (cfg, now)),
                    "cockpit": pool.apply(_cockpit, (cfg, now)),
                }
                for _ in range(repeat)
            ]
    return {
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "machine": platform.machine(),
        "snapshot_sha256": digest,
        "latest_fetched_at": latest,
        "decision_at": now,
        "model_epoch": cfg.model_epoch,
        "account": "empty",
        "bankroll_gp": BANKROLL,
        "slots": SLOTS,
        "screen_profiler": "cProfile" if profile else None,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("snapshot", type=Path, help="checkpointed market.db")
    parser.add_argument("--now", type=int, help="UTC Unix seconds (default: max latest.fetched_at)")
    parser.add_argument("--repeat", type=int, default=1, help="number of independent samples")
    parser.add_argument("--no-profile", action="store_true", help="time screens without cProfile")
    args = parser.parse_args()
    try:
        report = benchmark(
            args.snapshot, now=args.now, repeat=args.repeat, profile=not args.no_profile
        )
    except (OSError, sqlite3.Error, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
