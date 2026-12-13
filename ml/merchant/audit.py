"""Public probability diagnostics and a separate comparison on actual owner placements."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.merchant import compare, forward
from ml.ranker_refit_build import write_json
from ml.roundtrip import observed, outcomes, reliability, selection
from ml.roundtrip.market import DAY, STEP, Market, digest, midnight
from ml.roundtrip.quotes import FIELDS, path_for, read_day


def actual(market, models, records, start, stop):
    """Apply each score to the same terms actually attempted, never to unseen outcomes."""
    if start < max(models[0]["fit"]["cutoff"], market.meta["reconstruct_before"]) or start >= stop:
        raise ValueError("Use recorded receipts after the cutoff")
    if records.order_id.duplicated().any():
        raise ValueError("Duplicate owner bids")
    prior = (
        records.loc[records.placed_observed & (records.ts >= start) & (records.ts + 3 * DAY < stop)]
        .sort_values(["ts", "order_id"])
        .reset_index(drop=True)
    )
    terms = prior[["ts", "item_id", "bid", "qty"]]
    frame, quoted, exact = observed.match(market, terms)
    stats = {"eligible": len(terms), "quoted": quoted, "exact_bid": exact, "matched": len(frame)}
    if frame.empty:
        return {**stats, "resolved": 0}
    qty = terms.loc[frame.index, "qty"].to_numpy(dtype=np.int64)
    predictions = compare.forecasts(market, models, frame, np.arange(len(frame)), qty)
    if models[1] is None:
        # The earlier owner sample predates the personal ceiling. The unadjusted
        # estimates and native ranks are still available at each placement time.
        original = predictions["priority"]
        ranks = {
            "native": original.rule,
            "public_priority": original.priority,
            "public": original.rate,
            "charts": predictions["charts"].priority,
            "memory": predictions["memory"].priority,
            "combined_market": predictions["combined"].priority,
            "combined_plain": predictions["combined"].rate,
        }
    else:
        menu = compare.scores(predictions)
        ranks = {k: menu["rule" if k == "native" else k] for k in compare.policies(models[2])}
    cases = prior.loc[frame.index].reset_index(drop=True)
    known = (
        cases.label72_valid
        & cases.label72_gp.notna()
        & cases.label72_known_ts.lt(stop).fillna(False)
    ).astype(bool)
    stats.update(resolved=int(known.sum()), items=int(cases.item_id[known].nunique()))
    if not known.any():
        return stats
    if not cases.label72_horizon_ts[known].eq(cases.ts[known] + 3 * DAY).all():
        raise ValueError("Incompatible owner outcome time")
    realized = cases.label72_gp[known].to_numpy(dtype=np.int64)
    stats.update(actual_gp=int(realized.sum()), wins=int((realized > 0).sum()))
    result = {}
    baseline = "public_priority" if models[1] is None else "priority"
    k = (len(realized) + 3) // 4
    first = set(np.argsort(-ranks[baseline][known].to_numpy(), kind="stable")[:k])
    for arm, scores in ranks.items():
        rank = scores[known].to_numpy()
        chosen = set(np.argsort(-rank, kind="stable")[:k])
        result[arm] = observed.by_score(rank, realized)
        result[arm]["common_with_reference"] = len(first & chosen)
    return {**stats, "scores": result}


def brier(probability, target):
    """Average squared error over the two scenarios, including fractional event rates."""
    return float((probability**2 + (1 - 2 * probability) * target).mean())


def audit(market, models, orders, stop):
    """Use exactly the same selected orders and supported paths for every predictor."""
    if orders.empty:
        return {"proposed": 0}
    original, _, refits = models
    qty = orders.qty.to_numpy(dtype=np.int64)
    forecast = compare.forecasts(market, (original, None, refits), orders, np.arange(len(qty)), qty)
    truth = outcomes.label(market, orders, qty, stop, execution="queue")
    result = {"proposed": len(orders), "supported": len(truth), "estimates": {}}
    if truth.empty:
        return result
    for name, predicted in forecast.items():
        d = pd.concat([predicted.loc[truth.index], truth.add_prefix("true_")], axis=1)
        result["estimates"][name] = {
            **reliability.totals(d),
            "brier": {
                "purchase": brier(d.p_buy, d.true_arrive),
                "sale": brier(d.p_sale, d.true_sales),
                "stock": brier(d.p_pending, d.true_pending),
                "cleared": brier(d.p_closed, d.true_arrive - d.true_pending),
            },
        }
    return result


def selection_audit(tape, quotes, actions, start, stop):
    market = Market(tape)
    models, hashes = forward.bundled()
    signature = digest(tape / "manifest.json")
    boards = {"public_priority": [], "combined_market": []}
    if (
        not max(models[0]["fit"]["cutoff"], market.meta["reconstruct_before"])
        <= start
        < stop
        <= market.stop
    ):
        raise ValueError("Use recorded receipts after training")
    for day in range(start, stop, DAY):
        source, table = path_for(quotes, day), path_for(actions, day)
        if json.loads(table.with_suffix(".json").read_bytes()) != {
            "market": signature,
            "models": hashes,
            "capital": forward.CAPITAL,
            "slots": forward.SLOTS,
            "quotes": digest(source),
            "scores": digest(table),
        }:
            raise ValueError("Wrong scores for this selection audit")
        frame = read_day(source, day, STEP)
        scored = pd.read_parquet(table)
        eligible = scored.loc[(scored.ts % 1800 == 30) & (scored.ts + outcomes.HORIZON < stop)]
        for arm, parts in boards.items():
            samples = []
            for _, menu in eligible.groupby("ts"):
                picks = selection.choices(menu, forward.CAPITAL, forward.SLOTS, set(), {}, arm)
                if picks:
                    samples.append(menu.iloc[[j for j, _ in picks]])
            if samples:
                terms = pd.concat(samples)[["ts", "item_id", "qty", "bid", "ask"]]
                picked = terms.merge(
                    frame, how="left", validate="one_to_one", on=["ts", "item_id", "bid", "ask"]
                )
                if picked.buy_limit.isna().any():
                    raise ValueError("Unmatched terms")
                parts.append(picked[[*FIELDS, "qty"]])
    result = {
        "models": hashes,
        "market": signature,
        "start": start,
        "stop": stop,
        "boards": {
            name: audit(market, models, pd.concat(parts, ignore_index=True), stop)
            if parts
            else {"proposed": 0}
            for name, parts in boards.items()
        },
    }
    if "resale" in models[2] and boards["public_priority"]:
        from ml.resale import audit as resale_audit
        from ml.roundtrip.grade import SESSION

        fixed = pd.concat(boards["public_priority"], ignore_index=True)
        initial = fixed.loc[fixed.ts % SESSION == 30].reset_index(drop=True)
        result["managed_forecast"] = resale_audit.assess(market, models, initial)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON result")
    report = selection_audit(args.market, args.quotes, args.actions, args.start, args.stop)
    if args.records:
        report["owner"] = actual(
            Market(args.market),
            forward.bundled()[0],
            pd.read_parquet(args.records),
            args.start,
            args.stop,
        )
    write_json(args.out, report)


if __name__ == "__main__":
    main()
