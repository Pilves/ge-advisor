"""Fit the registered October warm, inventory-marked and historical frequency controls."""

import argparse
import errno
import hashlib
import json
import tempfile
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from ge_advisor import db, settings
from ge_advisor.engine.tax import net_proceeds
from ml import native_candidates as native
from ml import native_menu_learning as learning
from ml import native_pick_replay as replay
from ml.ranker_refit import Ranker, features
from ml.ranker_refit_build import encode
from ml.replay_session_engine import run as replay_engine
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

HOUR = replay.HOUR
PROTOCOL = Path(__file__).resolve().parents[1] / "research/r35/october-wallet-protocol.md"
PROTOCOL_SHA = "730f705aad7908786a3e407184a8ba1af2de58f333b542abe0aabe198dd7c3b1"
SESSION_PARAMS_SHA = "cf6c50d481749ece81bf2bc6b059dba3e0a4261957200d0d82e302da9f9d1d2d"
STATIC_CATALOGUE_SHA = "42cd64a8130cb5bf27a73b2a4b1c383fb8ffde774473b4236beb872426dd75e9"
PHASE = "october-development"
DAY = int(datetime(2026, 10, 18, tzinfo=UTC).timestamp())
FIRST = DAY - 7 * 24 * HOUR
CUTOFF = DAY - 2 * HOUR


def data_bytes(value):
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def check_market(market, cutoff):
    """Check actual training DB bounds and receipt convention, in addition to its byte digest."""
    with open_snapshot(market, market_only=True) as conn:
        if conn.execute("PRAGMA application_id").fetchone()[0] != db.MARKET_ID:
            raise ValueError("Training requires a public market-only database")
        if conn.execute("SELECT 1 FROM latest LIMIT 1").fetchone():
            raise ValueError("October screens require an empty latest-tick table")
        for period, lag in (("1h", 4200), ("5m", 315)):
            if (
                conn.execute(
                    "SELECT 1 FROM fetch_log WHERE endpoint=? AND "
                    "(fetched_at != ts+? OR fetched_at>=?) LIMIT 1",
                    (period, lag, cutoff),
                ).fetchone()
                or conn.execute(
                    f"SELECT 1 FROM bucket_{period} WHERE ts>=? LIMIT 1", (cutoff - lag,)
                ).fetchone()
            ):
                raise ValueError(f"Invalid physical {period} training bounds or modeled receipt")


def clock_support(market, first, day):
    cutoff = day - 2 * HOUR
    clocks = list(range(first, cutoff - 2 * HOUR, HOUR))
    tape = replay.ExecutionTape(market, {first: []})
    known = tape.known(cutoff)
    good = []
    for t in clocks:
        trail = range(t - 3900, t - 300, 300)
        future = range(t, t + 2 * HOUR, 300)
        if all(u in known and known[u] < t for u in trail) and all(u in known for u in future):
            good.append(t)
    return good, known, len(clocks)


def screen(market, scratch, clocks):
    menus = {}

    def collect(clock, ranked, params, ctx):
        if (ctx.bankroll, ctx.liquid, ctx.slots) != (2_500_000, 2_500_000, 1):
            raise ValueError("Unexpected context for the original single-slot training planner")
        tickets = native.alternatives(clock, ranked, params, ctx, None)
        if tickets:
            menus[clock["ts"]] = tickets

    rows = replay_engine(
        clocks, market, [market], scratch, on_screen=collect, include_market_catalogue=False
    )
    if [r["ts"] for r in rows] != clocks or any(r.get("latest_rows") != 0 for r in rows):
        raise ValueError("Historical screens lack the static catalogue or contain latest ticks")
    return menus, dict(Counter(r["status"] for r in rows))


def residual_mark(order, bars, known, exempt):
    """Return the residual loss and selected mark receipt. Terminal sales are already booked."""
    t, i, bid, units = (order[k] for k in ("ts", "item_id", "bid", "inventory"))
    if units < 0 or order["bought"] != order["sold_at_ask"] + order["liquidated"] + units:
        raise ValueError("Ticket residual does not reconcile to purchases and both sale legs")
    if not units:
        return 0, None
    end = t + 2 * HOUR
    for u in range(end - 300, t - 1, -300):
        received = known.get(u)
        if received is None or received >= end:
            continue
        bar = bars.get((i, u))
        if bar and bar.low and bar.low.price > 0 and bar.low.volume > 0:
            net = net_proceeds(int(bar.low.price), i in exempt)
            return units * (bid - min(bid, net)), received
    return units * bid, None


def label_menus(market, menus, known, cutoff):
    """Settle exactly once using the original matcher, one issue's public tape at a time."""
    labels = {}
    amounts = Counter()
    last_mark = None
    receipts = []
    row_hash = hashlib.sha256()
    for t, menu in sorted(menus.items()):
        tape = replay.ExecutionTape(market, {t: menu})
        rows, status = tape.outcomes(t, menu, replay.SCENARIOS[0], known, cutoff)
        expected = max(known[u] for u in range(t, t + 2 * HOUR, 300))
        if status != "scored" or t + 2 * HOUR >= cutoff or expected >= cutoff:
            raise ValueError("Incomplete or late training execution")
        receipts.append([t, max(known[u] for u in range(t - 3900, t - 300, 300)), expected])
        for quote, order in zip(menu, rows, strict=True):
            if any(quote[k] != order[k] for k in quote) or order["label_available_at"] != expected:
                raise ValueError("Execution changed issued terms or label receipt")
            if features(quote) != learning.design(order):
                raise ValueError("Portable and original ten-feature vectors disagree")
            loss, when = residual_mark(order, tape.bars, known, tape.exempt)
            if (
                order["net_cash_flow_gp"] + order["inventory"] * order["bid"]
                != order["realized_matched_gp"]
            ):
                raise ValueError("Cash and remaining units do not reconcile to the warm label")
            order["write_down_gp"] = loss
            amounts["residual_tickets"] += int(order["inventory"] > 0)
            amounts["residual_units"] += order["inventory"]
            amounts["residual_cost_gp"] += order["inventory"] * order["bid"]
            amounts["written_down_tickets"] += int(loss > 0)
            amounts["write_down_gp"] += loss
            if order["inventory"] and when is None:
                amounts["missing_price_tickets"] += 1
                amounts["missing_price_units"] += order["inventory"]
                amounts["missing_price_cost_gp"] += loss
            if when is not None:
                last_mark = max(last_mark or 0, when)
            row_hash.update(
                data_bytes(
                    [
                        t,
                        quote,
                        order["realized_matched_gp"],
                        loss,
                        order["occupied_minutes"],
                        len(menu),
                        expected,
                        when,
                    ]
                )
            )
        labels[t] = rows
    return labels, {
        "amounts": {
            k: amounts[k]
            for k in (
                "residual_tickets",
                "residual_units",
                "residual_cost_gp",
                "written_down_tickets",
                "write_down_gp",
                "missing_price_tickets",
                "missing_price_units",
                "missing_price_cost_gp",
            )
        },
        "latest_mark_receipt": last_mark,
        "per_menu_issue_queue_and_label_receipts": receipts,
        "ordered_training_rows_sha256": row_hash.hexdigest(),
    }


class FittingTape:
    """Expose the same ordered native tickets and eligibility to both original fits."""

    def __init__(self, labels, cutoff, marked):
        self.labels = labels
        self.cutoff = cutoff
        self.marked = marked

    def known(self, cutoff):
        if self.cutoff != cutoff:
            raise ValueError("Wrong label cutoff")
        return cutoff

    def outcomes(self, t, menu, scenario, arrived, cutoff):
        rows = self.labels[t]
        if cutoff != self.cutoff or arrived != cutoff or scenario != replay.SCENARIOS[0]:
            raise ValueError("Wrong training scenario")
        if len(rows) != len(menu):
            raise ValueError("Ticket count changed between fits")
        if self.marked:
            rows = [
                dict(o, realized_matched_gp=o["realized_matched_gp"] - o["write_down_gp"])
                for o in rows
            ]
        return rows, "scored"


def fit_pair(menus, labels, day, *, preflight):
    assets, reports = {}, {}
    vectors = [features(r) for _, menu in sorted(menus.items()) for r in menu]
    for name in ("warm", "marked"):
        tape = FittingTape(labels, day - 2 * HOUR, name == "marked")
        est, audit = learning.fit(tape, menus, day)
        if audit["tickets"] != len(vectors) or audit["menus"] != len(menus):
            raise ValueError("Original fit did not use the complete common ordered cohort")
        if not preflight and (len(audit["training_dates"]) < 4 or est is None):
            raise ValueError(f"Insufficient October fit support: {audit}")
        parity = None
        if est is not None:
            weights = encode(est)
            scored = Ranker(weights, {}).predict(vectors)
            if not np.array_equal(scored, est.predict(vectors)):
                raise ValueError("Portable predictions differ from the original sklearn fit")
            parity = {"rows": len(vectors), "maximum_absolute_error": 0.0}
            assets[name + ".json"] = data_bytes(weights)
        reports[name] = {
            "training": audit,
            "score_parity": parity,
            "hyperparameters": est.get_params() if est else None,
        }
    if reports["warm"]["training"] != reports["marked"]["training"]:
        raise ValueError("Marked target changed cohort eligibility")
    return assets, reports


def training_source(directory, preflight):
    source_file = directory / "manifest.json"
    source = json.loads(source_file.read_bytes())
    day, first = (1791504000, 1791360000) if preflight else (DAY, FIRST)
    cutoff = day - 2 * HOUR
    expected = {
        "version": "october-wallet-source-v1",
        "phase": "train",
        "protocol_sha256": PROTOCOL_SHA,
        "static_source_sha256": STATIC_CATALOGUE_SHA,
        "timing": "modeled",
        "latest_rows": 0,
        "fit_day": day,
        "first_train_issue": first,
        "last_train_issue": day - 5 * HOUR,
        "cutoff_exclusive": cutoff,
    }
    if digest(PROTOCOL) != PROTOCOL_SHA or any(source.get(k) != v for k, v in expected.items()):
        raise ValueError("Training phase, dates, source timing or protocol identity disagrees")
    market = directory / "market.db"
    if digest(market) != source["market_sha256"]:
        raise ValueError("Training market digest disagrees")
    if digest(directory / "real_receipts.jsonl") != source["receipt_bytes_sha256"]:
        raise ValueError("Source receipt digest disagrees")
    check_market(market, cutoff)
    return market, source, digest(source_file)


def frequency(market, day):
    # Original 4h embargo, past-only hourly membership, complete 3% drop labels and 20-pair prior.
    n, pooled, rates = replay.past_drop_rates(market, [day])[day]
    if (
        not n
        or pooled is None
        or not (0 <= pooled <= 1)
        or not all(0 <= x <= 1 for x in rates.values())
    ):
        raise ValueError("No valid dated hourly frequency control")
    return data_bytes({"pooled": pooled, "rates": {str(k): v for k, v in rates.items()}}), {
        "labels": n,
        "items": len(rates),
        "pooled": pooled,
        "cutoff_exclusive": day - 4 * HOUR,
        "shrinkage_examples": 20,
    }


def publish(output, files):
    """Rename one complete immutable directory; verify and reuse an identical prior asset set."""
    output.parent.mkdir(parents=True, exist_ok=True)

    def compare():
        comparison = [k for k in files if k not in ("manifest.json", "preflight.json")]
        report = "manifest.json" if comparison else "preflight.json"
        previous = json.loads((output / report).read_bytes())
        # Wall-clock durations can differ between identical runs.
        current = json.loads(files[report])
        if (
            {**previous, "stage_seconds": current["stage_seconds"]} != current
            or any((output / k).read_bytes() != files[k] for k in comparison)
            or set(p.name for p in output.iterdir()) != set(files)
        ):
            raise ValueError("Output already exists with different provenance or weights")
        return previous

    if output.exists():
        return compare()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".october-fit-") as tmp:
        staged = Path(tmp) / "complete"
        staged.mkdir()
        for k, data in files.items():
            (staged / k).write_bytes(data)
        try:
            staged.rename(output)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            return compare()
    return json.loads(files["manifest.json" if "manifest.json" in files else "preflight.json"])


def run(train_dir, output, *, preflight=False):
    train_dir, output = train_dir.resolve(), output.resolve()
    if output == train_dir or output.is_relative_to(train_dir) or train_dir.is_relative_to(output):
        raise ValueError("Source and fit output must be separate directories")
    timings = {}
    begin = monotonic()

    def stage(name):
        nonlocal begin
        now = monotonic()
        timings[name] = round(now - begin, 3)
        begin = now
        print(f"{name}: {timings[name]:.3f}s", flush=True)

    if hash_bytes(data_bytes(asdict(settings.load_params("session")))) != SESSION_PARAMS_SHA:
        raise ValueError("Neutral session planner parameters differ from registration")
    market, source, source_sha = training_source(train_dir, preflight)
    day, first, cutoff = (source[k] for k in ("fit_day", "first_train_issue", "cutoff_exclusive"))
    stage("verify_training_source")
    clocks, known, scheduled = clock_support(market, first, day)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="october-planner-", dir=output.parent) as tmp:
        menus, statuses = screen(market, Path(tmp), clocks)
    stage("native_menus")
    labels, marks = label_menus(market, menus, known, cutoff)
    stage("settle_and_mark")
    with threadpool_limits(limits=1):
        assets, fits = fit_pair(menus, labels, day, preflight=preflight)
    stage("fit_and_check_trees")
    rates, freq_report = frequency(market, day)
    stage("original_drop_frequency")
    assets["frequency.json"] = rates
    report = {
        "phase": "training-preflight" if preflight else PHASE,
        "day": day,
        "cutoff": cutoff,
        "first_issue": first,
        "last_possible_issue": day - 5 * HOUR,
        "protocol_sha256": PROTOCOL_SHA,
        "train_market_sha256": source["market_sha256"],
        "train_manifest_sha256": source_sha,
        "catalogue_sha256": source["catalogue_sha256"],
        "real_receipts_sha256": source["receipt_bytes_sha256"],
        "publication_lag": {"5m": 315, "1h": 4200},
        "scheduled_clocks": scheduled,
        "complete_queue_and_outcome_clocks": len(clocks),
        "screen_status": statuses,
        "session_params_sha256": SESSION_PARAMS_SHA,
        "fits": fits,
        "labels": marks,
        "frequency": freq_report,
        "stage_seconds": timings,
        "sha256": {} if preflight else {k: hash_bytes(v) for k, v in assets.items()},
    }
    if preflight:
        return publish(output, {"preflight.json": data_bytes(report)})
    return publish(output, {**assets, "manifest.json": data_bytes(report)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Use only the registered training engineering dates; publish diagnostics only",
    )
    args = parser.parse_args()
    run(args.train_dir, args.output, preflight=args.preflight)


if __name__ == "__main__":
    main()
