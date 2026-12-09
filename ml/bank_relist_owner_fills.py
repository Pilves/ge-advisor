"""Compare assumed public-volume fills with observed owner relists at the same posted price."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from ml.bank_relist_observations import matched_relist_episodes, observed_offers
from ml.bank_relist_training import FIT_AT, STEP, whole_bars
from ml.bank_reprice_paired import SHARES, sell_units
from ml.owner_quantity_labels import offers
from ml.potion_patience_labels import _receipts
from ml.ranker_refit_build import write_json
from ml.selloff_execution import _records
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot


def grade(rows):
    results = {}
    for share in SHARES:
        errors = []
        bounds = []
        inside = 0
        for qty, lower, upper, predictions in rows:
            p = predictions[share]
            inside += lower <= p <= upper
            bounds.append(((p - upper) / qty, (p - lower) / qty))
            if lower == upper:
                errors.append((p - lower) / qty)
        results[share] = dict(
            supported=len(rows),
            exact=len(errors),
            exact_empty=sum(lo == hi == 0 for _, lo, hi, _ in rows),
            exact_full=sum(qty == lo == hi for qty, lo, hi, _ in rows),
            exact_partial=sum(0 < lo == hi < qty for qty, lo, hi, _ in rows),
            within_observed_interval=inside,
            exact_mean_signed_fraction_error=fmean(errors) if errors else None,
            exact_mean_absolute_fraction_error=fmean(map(abs, errors)) if errors else None,
            all_mean_signed_fraction_error_bounds=(
                [fmean(lo for lo, _ in bounds), fmean(hi for _, hi in bounds)] if bounds else None
            ),
        )
    return results


def compare(db):
    episodes, _ = matched_relist_episodes(observed_offers(db))
    labels = defaultdict(list)
    for label in offers(db, horizon_seconds=STEP):
        labels[label["placed_ms"] // 1000, label["item_id"], label["total"], label["price"]].append(
            label
        )
    last = db.execute("SELECT MAX(fetched_at) FROM fetch_log WHERE endpoint='5m'").fetchone()[0]
    receipts = _receipts(db, last + 1)
    rows = []
    counts = Counter()
    for old, new, _ in episodes:
        ts, item, qty, ask = (new[k] for k in ("placed_ts", "item_id", "total", "price"))
        if ts < FIT_AT or ts - old["cleared_ts"] < STEP:
            continue
        counts["matched_later_relists"] += 1
        matches = labels[ts, item, qty, ask]
        if len(matches) != 1:
            counts["unmatched_or_ambiguous_label"] += 1
            continue
        r = matches[0]
        if not r["horizon_elapsed"] or r["reason"] not in ("resolved", "execution_time_unknown"):
            counts["excluded_" + (r["reason"] if r["horizon_elapsed"] else "immature")] += 1
            continue
        if r["cancelled_in_time"] and r["lower"] < qty:
            counts["owner_cancelled_before_deadline"] += 1
            continue
        grid = whole_bars(ts, ts + STEP)
        if ts + STEP > last or any(t not in receipts for t in grid):
            counts["missing_or_immature_market_receipts"] += 1
            continue
        tape = _records(db, [item], grid.start, grid.stop)
        bars = [bar.high for t in grid if (bar := tape.get((item, t))) and bar.high]
        predictions = {share: sell_units(qty, ask, share, bars) for share in SHARES}
        rows.append((qty, r["lower"], r["upper"], predictions))
    counts["compared"] = len(rows)
    if counts["matched_later_relists"] != sum(
        v for k, v in counts.items() if k != "matched_later_relists"
    ):
        raise ValueError("Eligibility counts do not reconcile")
    return dict(coverage=counts, volume_share_pct=grade(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("market", "account", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if len({p.resolve() for p in (args.market, args.account, args.out)}) != 3:
        parser.error("Supply three distinct paths")
    with open_snapshot(args.market, args.account) as db:
        stats = compare(db)
    write_json(
        args.out,
        dict(**stats, market_sha256=digest(args.market), account_sha256=digest(args.account)),
    )


if __name__ == "__main__":
    main()
