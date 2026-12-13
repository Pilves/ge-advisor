"""Use the same historical orders and cancellations to compare response curves."""

import argparse
import csv
import io
from pathlib import Path
from statistics import mean

from ml.checkin_fraction import audit, settlement
from ml.checkin_observed.history import RATES, Observations
from ml.checkin_observed.report import percent
from ml.roundtrip.market import HOUR, STEP, Market
from ml.snapshots import open_snapshot


def aligned(conn, market, side):
    from ml.checkin_observed.history import END, RELIABLE, START
    from ml.owner_quantity_labels import bounded_offers

    samples = Observations(conn, market)
    ledger = [v for v in samples.rows(side) if v.hours == 12]
    eligible = []
    buy = side == "buy"
    for oid, row in bounded_offers(conn, side=side, horizon_seconds=12 * HOUR):
        t = row["placed_ms"]
        i = row["item_id"]
        if not (
            START <= t < END
            and i not in (13190, 13192)
            and oid not in samples.unknown
            and row["reason"] in RELIABLE
            and row["horizon_elapsed"]
            and row["price"] > 0
            and row["total"] > 0
            and i in market.index
        ):
            continue
        limits = samples.limits(max(k for k in market.catalogues if k * 1000 < t))
        if i not in limits:
            continue
        family = samples.groups.get(i, (i,))
        if buy and (
            samples.overlap(family, oid, t) or any(limits.get(k) != limits[i] for k in family)
        ):
            continue
        eligible.append((t, row))
    if len(ledger) != len(eligible):
        raise ValueError("Historical cohort differs")
    for record, (t, row) in zip(ledger, eligible, strict=True):
        if (row["price"], row["item_id"], row["total"], row["lower"], row["upper"]) != (
            record.offer,
            record.item,
            record.terms.requested,
            record.terms.lower,
            record.terms.upper,
        ):
            raise ValueError("Unmatched order")
        if record.offer < 50:
            yield record, t // 1000 // STEP * STEP


def estimates(conn, market, original):
    controls = {}
    with original.open(newline="") as stream:
        for x in csv.DictReader(stream):
            if x["hours"] == "12" and x["group"] == "cheap" and x["edges"] == "False":
                controls[x["side"], int(x["better"]), int(x["equal"])] = x
    rows = []
    for side in ("buy", "sell"):
        buy = side == "buy"
        eligible = list(aligned(conn, market, side))
        dataset = [
            (o, t, settlement.prints(market, t, t + 12 * HOUR, o.item, o.offer, buy))
            for o, t in eligible
        ]
        for name in ("original", "gradual", "cautious", "whole"):
            for rate in RATES:
                values = []
                for order, t, path in dataset:
                    size = order.terms.requested
                    low, high = order.terms.interval(True)
                    setting = (name, 1, rate.better, rate.equal)
                    n = min(size, settlement.supply(path, order.limit, setting))
                    split = []
                    for position, qty, delta in path:
                        if position:
                            a, b = audit.coefficients(name, buy, delta)
                            split.append((t + position * STEP, a * qty, b * qty))
                    if n != min(size, audit.volume(split, order.limit, rate.better, rate.equal)):
                        raise ValueError("Alternative volume calculation differs")
                    values.append((n / size, n < low, n > high, max(0, low - n, n - high) / size))
                frac, below, above, error = zip(*values, strict=True)
                result = dict(
                    side=side,
                    treatment=name,
                    better=rate.better,
                    equal=rate.equal,
                    n=len(eligible),
                    mean_fraction=percent(mean(frac)),
                    below=sum(below),
                    above=sum(above),
                    standing_error=percent(mean(error)),
                )
                if name == "original":
                    previous = controls.pop((side, rate.better, rate.equal))
                    if any(
                        float(previous[k]) != result[k]
                        for k in ("mean_fraction", "below", "above", "standing_error")
                    ):
                        raise ValueError("Archived execution comparison differs")
                rows.append(result)
    if controls:
        raise ValueError("Missing controls")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tape", "market", "account", "original", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with open_snapshot(args.market, args.account) as conn:
        rows = estimates(conn, Market(args.tape), args.original)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = stream.getvalue().encode()
    if args.check:
        if data != args.out.read_bytes():
            raise ValueError("Aggregate report changed")
    else:
        with args.out.open("xb") as file:
            file.write(data)
    print("Aggregates", len(rows), "Historical checks", len(rows) // 4)


if __name__ == "__main__":
    main()
