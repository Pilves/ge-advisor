"""Test whether an item's historical hour-of-day pattern predicts buyer-initiated volume share."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ge_advisor.engine.shadow import HOUR, HOUR_KNOWN_S
from ml.day_low_reversal import Tape
from ml.day_low_study import MARKET_SHA
from ml.price_ranges import availability, universe

DAY = 24 * HOUR
START = int(datetime(2026, 11, 17, tzinfo=UTC).timestamp())
STOP = START + 3 * DAY


def predictions(tape, issue, *, observed_before=None):
    cutoff = issue if observed_before is None else min(issue, observed_before)
    past = availability(tape.ts, tape.received_at, tape.counts, cutoff)
    past &= tape.ts + HOUR_KNOWN_S < cutoff
    recent = past & (tape.ts >= issue - 28 * DAY)
    members = universe(tape.item_ids, tape.prices_and_volumes, tape.ts, past, issue)
    if not members or not recent.any():
        return [], np.array([]), np.array([]), len(members)
    rows = np.flatnonzero(recent)
    _, sell, _, buy = tape.prices_and_volumes
    ix = np.ix_(rows, members)
    sell, buy = sell[ix], buy[ix]
    ok = (sell > 0) & (buy > 0)
    observed = np.divide(buy, buy + sell, out=np.zeros_like(buy), where=ok)
    same_hour = tape.ts[rows] % DAY == (issue + 4 * HOUR) % DAY
    n, same_n = ok.sum(0), ok[same_hour].sum(0)
    supported = (n >= 72) & (same_n >= 3)
    baseline = observed.sum(0)[supported] / n[supported]
    clock_estimate = (observed[same_hour].sum(0)[supported] + 7 * baseline) / (
        same_n[supported] + 7
    )
    return np.asarray(members)[supported], baseline, clock_estimate, len(members)


def evaluate(market):
    tape = Tape.read(market, end=STOP)
    if tape.sha256 != MARKET_SHA:
        raise ValueError("Expected the registered November 19 public market checkpoint")
    seen = int(tape.received_at.max()) + 1
    valid = availability(tape.ts, tape.received_at, tape.counts, seen)
    _, sell, _, buy = tape.prices_and_volumes
    dates = defaultdict(Counter)
    for t in range(START, STOP, HOUR):
        counters = dates[datetime.fromtimestamp(t, UTC).date().isoformat()]
        members, base, estimate, liquid = predictions(tape, t)
        counters.update(clocks=1, liquid=liquid, supported=len(members))
        target = t + 4 * HOUR
        pos = int(np.searchsorted(tape.ts, target))
        if pos >= len(valid) or tape.ts[pos] != target or not valid[pos]:
            counters["unknown_window_clocks"] += 1
            counters["unknown_window_rows"] += len(members)
            continue
        if not len(members):
            continue
        seller_units, buyer_units = sell[pos, members], buy[pos, members]
        known = (seller_units > 0) & (buyer_units > 0)
        actual = buyer_units[known] / (buyer_units[known] + seller_units[known])
        counters.update(
            scored=int(known.sum()),
            missing_item=int((~known).sum()),
            scored_clocks=int(known.any()),
            baseline_error_sum=float(np.abs(actual - base[known]).sum()),
            hour_error_sum=float(np.abs(actual - estimate[known]).sum()),
        )

    def report(counts):
        n = counts["scored"]
        return dict(
            counts,
            baseline_mae=counts["baseline_error_sum"] / n if n else None,
            hour_mae=counts["hour_error_sum"] / n if n else None,
        )

    pooled = sum(dates.values(), Counter())
    return {
        "source_sha256": tape.sha256,
        "all": report(pooled),
        "dates": {k: report(v) for k, v in dates.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("market", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(evaluate(args.market), indent=2, allow_nan=False) + "\n")
