"""Aggregate ranking evidence on matched historical placements without exporting trades."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ml.merchant import model as merchant
from ml.merchant_groups import groups, model
from ml.ranker_refit_build import write_json
from ml.resale import model as resale
from ml.roundtrip import observed, selection
from ml.roundtrip.market import DAY, Market, digest, midnight


def summarize(target, ranks):
    """Rank the same attempted orders and count overlap in the leading quarter."""
    if len(target) == 0:
        return {}
    if "native" not in ranks or any(
        x.shape != target.shape or not np.isfinite(x).all() for x in ranks.values()
    ):
        raise ValueError("One finite score per resolved bid is required")
    top = (len(target) + 3) // 4
    indices = {tag: set(np.argsort(-values, kind="stable")[:top]) for tag, values in ranks.items()}
    result = {}
    for tag, values in ranks.items():
        stats = observed.by_score(values, target)
        stats["shared_with_native"] = len(indices[tag] & indices["native"])
        result[tag] = stats
    return result


def compare(market, base, fitted, records, start, stop, choice):
    masks = {"base": 0, "selected": choice, "all": groups.ALL}
    if (
        start < max(base["fit"]["cutoff"], market.meta["reconstruct_before"])
        or start >= stop
        or records.order_id.duplicated().any()
        or not set(masks.values()) <= set(fitted)
    ):
        raise ValueError("Check model dates, selected groups and unique bids")
    prior = (
        records.loc[records.placed_observed & (records.ts >= start) & (records.ts + 3 * DAY < stop)]
        .sort_values(["ts", "order_id"])
        .reset_index(drop=True)
    )
    terms = prior[["ts", "item_id", "bid", "qty"]]
    frame, quoted, exact = observed.match(market, terms)
    stats = dict(eligible=len(terms), quoted=quoted, exact_bid=exact, matched=len(frame))
    if frame.empty:
        return {**stats, "resolved": 0}
    qty = terms.loc[frame.index, "qty"].to_numpy(dtype=np.int64)
    orders, design = merchant.inputs(market, frame, np.arange(len(qty)), qty)
    data = model.matrix(base, orders, design)
    scores = model.scores(
        fitted, data, qty * orders.unit_profit.to_numpy(), qty * orders.bid.to_numpy()
    )
    ranks = {"native": selection.native_ranks(orders, qty, np.iinfo(np.int64).max)}
    for label, mask in masks.items():
        ranks[label] = scores[groups.key(mask)].to_numpy()
        converted = model.as_estimator(base, fitted[mask])
        full = resale.estimates(converted, orders, design, qty)["repriced"]
        if not np.array_equal(full.score.to_numpy(), ranks[label]):
            raise ValueError("Planner and replay predictions differ")
    if "pool" in scores:
        ranks["pool"] = scores.pool.to_numpy()

    # Realized outcomes are only joined after reconstructing the score vectors.
    cases = prior.loc[frame.index].reset_index(drop=True)
    known = (
        cases.label72_valid
        & cases.label72_gp.notna()
        & cases.label72_known_ts.lt(stop).fillna(False)
    ).astype(bool)
    if not cases.label72_horizon_ts[known].eq(cases.ts[known] + 3 * DAY).all():
        raise ValueError("Expected three-day outcomes")
    realized = cases.label72_gp[known].to_numpy(dtype=np.int64)
    return {
        **stats,
        "resolved": len(realized),
        "items": int(cases.item_id[known].nunique()),
        "actual_gp": int(realized.sum()),
        "wins": int((realized > 0).sum()),
        "scores": summarize(realized, {k: v[known.to_numpy()] for k, v in ranks.items()}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--start", required=True, type=midnight)
    parser.add_argument("--stop", required=True, type=midnight)
    parser.add_argument("--selected", required=True, type=int, choices=groups.MASKS)
    parser.add_argument("--pool", action="store_true", help="requires all 32 refits")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON result")
    masks = list(groups.MASKS) if args.pool else sorted({0, args.selected, groups.ALL})
    base, fitted, checks = model.load(args.reference, args.models, masks)
    market = Market(args.market)
    report = compare(
        market, base, fitted, pd.read_parquet(args.records), args.start, args.stop, args.selected
    )
    write_json(
        args.out,
        dict(
            models=checks,
            start=args.start,
            stop=args.stop,
            market=digest(args.market / "manifest.json"),
            selected=args.selected,
            results=report,
        ),
    )


if __name__ == "__main__":
    main()
