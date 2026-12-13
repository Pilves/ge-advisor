"""Public-path reliability at an executable initial allocation for each clock.

The half-hour windows overlap. Use them to audit predictions on selected orders.
Only the continuous wallet simulator can measure a trading strategy's total P&L.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.ranker_refit_build import write_json
from ml.roundtrip import outcomes, selection
from ml.roundtrip.market import DAY, Market, digest, midnight
from ml.roundtrip.quotes import path_for


def totals(d):
    if d.empty:
        return {"orders": 0}

    def pair(estimate, actual):
        return {"predicted": float(estimate), "observed": float(actual)}

    actual_gp = d.qty * (d.unit_profit * d.true_sold - d.bid * d.true_loss)
    result = {
        "orders": len(d),
        "clocks": int(d.ts.nunique()),
        "sold_fraction": pair(d.sold.mean(), d.true_sold.mean()),
        "held_fraction": pair(d.held.mean(), d.true_held.mean()),
        "minutes": pair(d.hours.mean() * 60, d.true_hours.mean() * 60),
        "gp_per_order": pair(d.gp.mean(), actual_gp.mean()),
        "gp_per_occupied_hour": pair(
            d.gp.sum() / d.hours.sum(), actual_gp.sum() / d.true_hours.sum()
        ),
    }
    if "p_buy" in d:
        result.update(
            purchase=pair(d.p_buy.mean(), d.true_arrive.mean()),
            sale=pair(d.p_sale.mean(), d.true_sales.mean()),
            stock_left=pair(d.p_pending.mean(), d.true_pending.mean()),
            bought_and_cleared=pair(d.p_closed.mean(), (d.true_arrive - d.true_pending).mean()),
        )
    return result


def assess(market, actions, settings, execution, start, stop):
    if settings.get("owner_model"):
        raise ValueError("Compare the public model with its own execution assumptions")
    capital, slots = settings["capital"], settings["slots"]
    all_picks = []
    for day in range(start, stop, DAY):
        d = pd.read_parquet(path_for(actions, day))
        d = d.loc[(d.ts % 1800 == 30) & (d.ts + outcomes.HORIZON < stop)]
        for _, menu in d.groupby("ts"):
            picks = selection.choices(menu, capital, slots, set(), {}, "priority")
            if picks:
                all_picks.append(menu.iloc[[j for j, _ in picks]])
    if not all_picks:
        return {"proposed": 0, "supported": 0}
    offers = pd.concat(all_picks, ignore_index=True)
    truth = outcomes.label(market, offers, offers.qty, stop, execution=execution)
    # Choose orders first. Censor entire paths with gaps only after that choice.
    scored = pd.concat([offers.loc[truth.index], truth.add_prefix("true_")], axis=1)
    result = {
        "proposed": len(offers),
        "supported": len(truth),
        "all": totals(scored),
        "at_most_one_share": totals(scored.loc[scored.cost <= capital // slots]),
        "over_one_share": totals(scored.loc[scored.cost > capital // slots]),
    }
    if "p_buy" in scored:
        result["purchase_bands"] = [
            {
                "lower": i / 5,
                **totals(scored.loc[(scored.p_buy * 5).astype(int).clip(upper=4) == i]),
            }
            for i in range(5)
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--actions", required=True, type=Path)
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads((args.actions / "scores.json").read_bytes())
    model = json.loads(args.model.read_bytes())
    market = Market(args.market)
    if (
        settings["model"] != digest(args.model)
        or settings["market"] != digest(args.market / "manifest.json")
        or not max(model["fit"]["cutoff"], market.meta["reconstruct_before"])
        <= args.start
        < args.stop
        <= market.stop
    ):
        parser.error("Use matching scores from recorded times after the fit cutoff")
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("Choose a fresh JSON destination")
    for day in range(args.start, args.stop, DAY):
        path = path_for(args.actions, day)
        saved = json.loads(path.with_suffix(".json").read_bytes())
        if saved.get("scores") != digest(path) or not settings.items() <= saved.items():
            parser.error("Mismatched daily scores")
    result = assess(
        market, args.actions, settings, model["fit"]["execution"], args.start, args.stop
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.out, {**settings, "start": args.start, "stop": args.stop, "reliability": result}
    )


if __name__ == "__main__":
    main()
