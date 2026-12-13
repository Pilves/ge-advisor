"""Summarize earlier placements without retaining private identifiers or per-order records."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean

from ml.checkin_observed.history import HOURS, RATES, Observations
from ml.roundtrip.market import Market, digest
from ml.snapshots import open_snapshot

PREFIX = "merchant-checkin-orders-"


def percent(ratio):
    return round(ratio * 100, 4)


def observation(inputs):
    out = {}
    n = len(inputs)
    requested = sum(x.terms.requested for x in inputs)
    for k, f in (
        ("lower", lambda e: e.lower),
        ("recorded_upper", lambda e: e.upper),
        ("standing_upper", lambda e: e.interval(True)[1]),
    ):
        out[k] = percent(mean(f(x.terms) / x.terms.requested for x in inputs))
        out["unit_" + k] = percent(sum(f(x.terms) for x in inputs) / requested)
    return dict(
        n=n,
        items=len({r.item for r in inputs}),
        cancelled=sum(r.terms.cancelled for r in inputs),
        partial_clock=sum(r.terms.lower != r.terms.upper for r in inputs),
        complete=sum(r.terms.lower == r.terms.requested for r in inputs),
        zero=sum(r.terms.upper == 0 for r in inputs),
        available=sum(r.full.valid for r in inputs),
        expected=sum(r.full.expected for r in inputs),
        exact_sensitive=sum(r.exact_sensitive for r in inputs),
        **out,
    )


def compare(inputs, rate, expanded):
    low = high = 0
    misses, measured, predicted = [], [], []
    for row in inputs:
        flow = row.edges if expanded else row.full
        qty = row.terms.requested
        n = flow.estimate(rate, qty, row.limit)
        a, b = row.terms.interval(True)
        low += int(n < a)
        high += int(n > b)
        misses.append(max(0, a - n, n - b) / qty)
        measured.append(max(0, a - n, n - row.terms.upper) / qty)
        predicted.append(n)
    return dict(
        better=rate.better,
        equal=rate.equal,
        edges=expanded,
        mean_fraction=percent(
            mean(n / x.terms.requested for n, x in zip(predicted, inputs, strict=True))
        ),
        unit_fraction=percent(sum(predicted) / sum(x.terms.requested for x in inputs)),
        below=low,
        above=high,
        inside=len(inputs) - low - high,
        standing_error=percent(mean(misses)),
        recorded_error=percent(mean(measured)),
    )


def split(samples, h, buy):
    current = [s for s in samples if s.hours == h]
    cheap = [s for s in current if s.offer < 50]
    groups = {
        "cheap": cheap,
        "other": [s for s in current if s.offer >= 50],
        "sensitive": [s for s in cheap if s.exact_sensitive],
        "later": [s for s in cheap if not s.earlier],
        "earlier": [s for s in cheap if s.earlier],
        "timely": [s for s in cheap if s.full.valid == s.full.expected],
    }
    if buy:
        groups.update(
            larger=[x for x in current if x.terms.requested > x.limit],
            cheap_larger=[x for x in cheap if x.terms.requested > x.limit],
        )
    return groups


def reports(conn, market):
    reader = Observations(conn, market)
    summary = []
    comparisons = []
    too_small = []
    for side in ("buy", "sell"):
        samples = reader.rows(side)
        for h in HOURS:
            for group, rows in split(samples, h, side == "buy").items():
                label = dict(side=side, hours=h, group=group)
                if len(rows) < 5 or len({r.item for r in rows}) < 2:
                    too_small.append(dict(**label, n=len(rows)))
                    continue
                summary.append(dict(**label, **observation(rows)))
                for rate in RATES:
                    for wide in (False, True):
                        comparisons.append(dict(**label, **compare(rows, rate, wide)))
    return summary, comparisons, dict(inclusion=reader.reasons, omitted=too_small)


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tape", "market", "account", "protocol", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    market = Market(args.tape)
    with open_snapshot(args.market, args.account) as conn:
        observations, estimates, support = reports(conn, market)
    results = {"history.csv": csv_bytes(observations), "checks.csv": csv_bytes(estimates)}
    audit = dict(
        market=digest(args.tape / "manifest.json"),
        protocol=digest(args.protocol),
        source={x.name: digest(x) for x in sorted(Path(__file__).parent.glob("*.py"))},
        files={k: hashlib.sha256(data).hexdigest() for k, data in results.items()},
        **support,
    )
    results["audit.json"] = (
        json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    for name, data in results.items():
        path = args.out / (PREFIX + name)
        if args.check:
            if path.read_bytes() != data:
                raise ValueError("Changed inputs or report", name)
        else:
            with path.open("xb") as file:
                file.write(data)
    print(
        "Cohorts",
        len(observations),
        "comparisons",
        len(estimates),
        "exclusions",
        len(support["omitted"]),
    )


if __name__ == "__main__":
    main()
