"""Prediction errors on later, fixed-size tickets and ranking of matched owner attempts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.merchant import model as merchant
from ml.merchant_groups import model, placements
from ml.merchant_training import REFERENCE, replay
from ml.ranker_refit_build import write_json
from ml.resale import labels
from ml.resale import model as resale
from ml.roundtrip import fit, managed, observed, selection
from ml.roundtrip.market import DAY, STEP, Market, digest, midnight
from ml.roundtrip.outcomes import HORIZON
from ml.roundtrip.quotes import FIELDS, path_for, read_day


def owner(market, records, base, models, start, stop):
    """Keep 72-hour P&L out of every forecast. Output aggregates only."""
    if records.order_id.duplicated().any() or start >= stop:
        raise ValueError("Use distinct observed attempts in a positive period")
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
    predictions = replay.scores(
        models, data, qty * orders.unit_profit.to_numpy(), qty * orders.bid.to_numpy()
    )
    control = resale.estimates(base, orders, design, qty)["repriced"]
    if not np.array_equal(control.score, predictions[REFERENCE]):
        raise ValueError("Ranker reference differs")
    predictions["native"] = selection.native_ranks(orders, qty, np.iinfo(np.int64).max)
    cases = prior.loc[frame.index].reset_index(drop=True)
    known = (
        cases.label72_valid
        & cases.label72_gp.notna()
        & cases.label72_known_ts.lt(stop).fillna(False)
    ).astype(bool)
    if not cases.label72_horizon_ts[known].eq(cases.ts[known] + 3 * DAY).all():
        raise ValueError("Incorrect observation horizon")
    realized = cases.label72_gp[known].to_numpy(dtype=np.int64)
    return {
        **stats,
        "resolved": len(realized),
        "items": int(cases.item_id[known].nunique()),
        "actual_gp": int(realized.sum()),
        "wins": int((realized > 0).sum()),
        "scores": placements.summarize(
            realized, {k: v[known].to_numpy() for k, v in predictions.items()}
        ),
    }


def labelled(market, quotes, start, stop, base):
    """Make deterministic proposals before settling two-hour orders in isolation."""
    factory = managed.wrapper(market, stop)
    designs, outcomes = [], []
    for day in range(start, stop, DAY):
        source = path_for(quotes, day)
        frame = read_day(source, day, STEP)
        frame = frame.loc[frame.ts % HORIZON == 30].reset_index(drop=True)
        if frame.empty:
            continue
        examples = fit.examples(market, frame, stop, execution="queue")
        if examples is None:
            continue
        terms = examples.loc[:, ["ts", "item_id", "qty", "available"]]
        offered = frame.merge(terms, on=["ts", "item_id"], how="inner", validate="one_to_one")
        ordered = offered.sort_values(["ts", "item_id"]).reset_index(drop=True)
        if not ordered[list(terms)].equals(terms.reset_index(drop=True)):
            raise ValueError("Ticket reconstruction failed")
        qty = ordered.qty.to_numpy(dtype=np.int64)
        # Leave receipt times and outcome fields completely outside the feature builder.
        orders, design = merchant.inputs(market, ordered[list(FIELDS)], np.arange(len(qty)), qty)
        designs.append(model.matrix(base, orders, design))
        observed_terms = labels.measure(market, factory, ordered, stop)
        if not observed_terms[list(terms)].equals(ordered[list(terms)]):
            raise ValueError("Features and outcomes refer to different orders")
        outcomes.append(observed_terms)
        print(source.name, len(observed_terms), flush=True)
    return pd.concat(designs, ignore_index=True), pd.concat(outcomes, ignore_index=True)


def errors(data, target, candidates):
    """RMSE per head and GP error on the identical, capped training objective."""
    if len(data) != len(target) or not len(target):
        raise ValueError("Need one outcome per order")
    spread = (target.unit_profit * target.qty).to_numpy()
    costs = (target.bid * target.qty).to_numpy()
    truth = spread * target.gain.to_numpy() - costs * target.damage.to_numpy()
    x = data[list(resale.FIELDS)].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite predictive inputs")
    result = {}
    for label, candidate in candidates.items():
        predictions = {k: resale.project(candidate["heads"][k], x, k) for k in resale.BOUNDS}
        estimated = spread * predictions["gain"] - costs * predictions["damage"]
        err = estimated - truth
        result[label] = dict(
            mae_gp=float(np.mean(np.abs(err))),
            bias_gp=float(np.mean(err)),
            rmse_gp=float(np.sqrt(np.mean(err**2))),
            **{
                k: float(np.sqrt(np.mean((v - target[k].to_numpy()) ** 2)))
                for k, v in predictions.items()
            },
        )
    return {
        "orders": len(target),
        "menus": int(target.ts.nunique()),
        "items": int(target.item_id.nunique()),
        "average_gp": float(np.mean(truth)),
        "first_issue": int(target.ts.min()),
        "last_receipt": int(target.available.max()),
        "errors": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True)
    parser.add_argument("--out", type=Path, required=True)
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--quotes", type=Path)
    kind.add_argument("--records", type=Path)
    args = parser.parse_args()
    base, models, checks, _ = replay.load(args.reference, args.models)
    market = Market(args.market)
    archive = digest(args.market / "manifest.json")
    if (
        args.out.exists()
        or not max(base["fit"]["cutoff"], market.meta["reconstruct_before"])
        <= args.start
        < args.stop
        <= market.stop
    ):
        parser.error("Use a new output and a period with observed releases after training")
    if args.records:
        report = owner(market, pd.read_parquet(args.records), base, models, args.start, args.stop)
    else:
        if json.loads((args.quotes / "quotes.json").read_bytes()) != {
            "market": archive,
            "stride": STEP,
        }:
            raise ValueError("Unmatched five-minute quote panel")
        data, target = labelled(market, args.quotes, args.start, args.stop, base)
        report = errors(data, target, models)
    write_json(
        args.out,
        dict(market=archive, models=checks, start=args.start, stop=args.stop, results=report),
    )


if __name__ == "__main__":
    main()
