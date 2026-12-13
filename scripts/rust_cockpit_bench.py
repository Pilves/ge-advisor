"""Time the six default dashboard parts in both implementations on an offline snapshot.

    scripts/cargo-docker build --release --locked -p ge-advisor
    scripts/cargo-docker build --release --locked -p ge-web --features benchmark \
        --example cockpit_timing
    uv run python scripts/rust_cockpit_bench.py /path/to/market.db > report.json

Each sample gets a fresh process. Cold means empty application caches, not a
flushed OS page cache. Warm repeats the production computation after the
same now-60 warmup as rust_baseline.py. Timing includes database reads and
offer decisions, excluding HTTP, template rendering and serializing the result.
Check part order, plan, counts and expiry before reporting timings.

Measure loopback latency separately through the release CLI with a frozen
clock and ingest disabled. Request the same what-if plan with a persistent
connection. The first request primes that plan. Subsequent requests include
the full HTML response from the warmed dashboard cache, with no compression.
No market data or user accounts are accessed beyond the supplied snapshot's
temporary copy and a newly created disposable empty account.
"""

import argparse
import hashlib
import json
import multiprocessing
import re
import statistics
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from ge_advisor.config import Config
from ge_advisor.web import render_cache
from ge_advisor.web.app import create_app

if __package__:
    from .rust_baseline import BANKROLL, SLOTS, _prepare
    from .rust_http_parity import BINARY, _rust, _writes
    from .rust_score_parity import _python_only
else:
    from rust_baseline import BANKROLL, SLOTS, _prepare
    from rust_http_parity import BINARY, _rust, _writes
    from rust_score_parity import _python_only

EXAMPLE = BINARY.parent / "examples/cockpit_timing"
PARTS = render_cache.DEFAULT_PAGE


def _reference(cfg: Config, now: int, warm: bool) -> dict:
    _python_only()
    app = create_app(
        cfg, run_ingest=False, clock=lambda: now, render_policy=render_cache.PRODUCTION
    )
    compute = app.state.render_cache.compute
    query = {"budget": str(BANKROLL), "slots": str(SLOTS)}
    if warm:
        dict(compute(query, PARTS, now - 60))
    start = time.perf_counter_ns()
    result = dict(compute(query, PARTS, now))
    elapsed = time.perf_counter_ns() - start
    _python_only()
    buy, _ = result["buy"]
    meta = buy["meta"]
    if meta.get("cached") or meta.get("stale") or not meta["considered"] or not buy["rows"]:
        raise ValueError("Need a fresh, uncached screen with a funded plan")
    expires = result.pop(render_cache.EXPIRES)
    if tuple(result) != PARTS:
        raise ValueError("Incomplete default dashboard")
    return {
        "elapsed_ns": elapsed,
        "parts": list(result),
        "expires": expires,
        "considered": meta["considered"],
        "passed": meta["passed"],
        "quotes": [[r[k] for k in ("item_id", "bid", "ask", "qty")] for r in buy["rows"]],
    }


def _native(executable: Path, cfg: Config, now: int, warm: bool) -> dict:
    args = dict(market=str(cfg.db_path), now=now, budget=BANKROLL, slots=SLOTS, warm=warm)
    result = subprocess.run(
        [str(executable.resolve())],
        input=json.dumps(args),
        text=True,
        stdout=subprocess.PIPE,
        cwd=cfg.db_path.parent,
        env={"HOME": str(cfg.db_path.parent)},
        check=True,
    )
    return json.loads(result.stdout)


def _http(cfg: Config, now: int, server: Path, count: int, quotes: list) -> dict:
    url = f"/flip?budget={BANKROLL}&slots={SLOTS}"
    before = _writes(cfg)
    times = []
    digest = None
    with _rust(cfg, server, now) as client:
        for _ in range(count + 1):
            start = time.perf_counter_ns()
            response = client.get(
                url, headers={"Accept": "text/html", "Accept-Encoding": "identity"}
            )
            times.append((time.perf_counter_ns() - start) / 1e6)
            response.raise_for_status()
            ids = re.findall(r'<tbody id="plan-(\d+)"', response.text)
            if ids != [str(row[0]) for row in quotes]:
                raise ValueError("The rendered plan differs from the computed one")
            current = hashlib.sha256(response.content).hexdigest()
            if digest is not None and digest != current:
                raise ValueError("Dashboard response changed despite the frozen inputs")
            digest = current
    if before != _writes(cfg):
        raise ValueError("A what-if page wrote advice to the example account")
    return {
        "first_request_ms": round(times[0], 3),
        "warm_samples_ms": [round(t, 3) for t in times[1:]],
        "warm_median_ms": round(statistics.median(times[1:]), 3),
        "html_bytes": len(response.content),
        "html_sha256": digest,
    }


def benchmark(
    snapshot: Path,
    *,
    example: Path = EXAMPLE,
    server: Path = BINARY,
    repeat: int = 3,
    requests: int = 10,
) -> dict:
    _python_only()
    if repeat < 1 or requests < 0:
        raise ValueError("Use a positive repeat count and a nonnegative request count")
    if not example.is_file() or (requests and not server.is_file()):
        raise ValueError("Build the release cockpit_timing example and ge-advisor first")
    with TemporaryDirectory(prefix="ge-cockpit-") as directory:
        cfg, digest, now = _prepare(snapshot, Path(directory))
        if now - 60 < cfg.model_epoch:
            raise ValueError("Warmup before MODEL_EPOCH")
        inputs = {}
        timings = {}
        # The production compute has process-local caches. Never overlap the
        # two implementations, and alternate the measured order between runs.
        with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
            for label, warm in (("cold", False), ("warm", True)):
                samples = {"python": [], "rust": []}
                for i in range(repeat):
                    for engine in list(samples) if i % 2 == 0 else list(reversed(samples)):
                        if engine == "python":
                            result = pool.apply(_reference, (cfg, now, warm))
                        else:
                            result = _native(example, cfg, now, warm)
                        samples[engine].append(result.pop("elapsed_ns") / 1e6)
                        if inputs and result != inputs:
                            fields = [
                                k
                                for k in inputs.keys() | result.keys()
                                if inputs.get(k) != result.get(k)
                            ]
                            raise ValueError(
                                f"{engine} {label} dashboard differs on {sorted(fields)}"
                            )
                        inputs = result
                timings[label] = {
                    engine: {
                        "median_ms": round(statistics.median(values), 3),
                        "samples_ms": [round(t, 3) for t in values],
                    }
                    for engine, values in samples.items()
                }
        quotes = inputs.pop("quotes")
        return {
            "snapshot_sha256": digest,
            "decision_at": now,
            "account": "empty",
            "bankroll_gp": BANKROLL,
            "slots": SLOTS,
            **inputs,
            "plan_rows": len(quotes),
            "plan_quotes_sha256": hashlib.sha256(json.dumps(quotes).encode()).hexdigest(),
            "compute": timings,
            "rust_http": _http(cfg, now, server, requests, quotes) if requests else None,
        }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("snapshot", type=Path, help="checkpointed market.db")
    parser.add_argument("--example", type=Path, default=EXAMPLE)
    parser.add_argument("--server", type=Path, default=BINARY)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--requests", type=int, default=10, help="warm requests (0 skips HTTP)")
    print(json.dumps(benchmark(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
