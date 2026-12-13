"""Compare the minimum and average score with each individual training length."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.merchant import model as merchant
from ml.merchant import replay
from ml.merchant_agreement import LENGTHS, POLICIES, REFERENCE
from ml.merchant_groups import model, placements
from ml.merchant_groups.replay import CAPITAL, SLOTS, quote_day, simulate
from ml.merchant_training import replay as training
from ml.ranker_refit_build import write_json
from ml.resale import model as resale
from ml.roundtrip import grade, managed, observed, selection
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest
from ml.roundtrip.quotes import Screen


def load(reference, folder):
    base, models, checks, samples = training.load(reference, folder)
    return base, {k: models[k] for k in LENGTHS}, checks, samples[0]


def combine(rates):
    """Combine the final GP per charged slot-hour for each order, in place order."""
    if tuple(rates) != LENGTHS or not np.isfinite(rates.to_numpy(dtype=float)).all():
        raise ValueError("Expected finite scores at all four training lengths")
    values = rates.to_numpy(dtype=float)
    return rates.assign(minimum=values.min(axis=1), mean=values.mean(axis=1))


def table(market, frame, base, models):
    actions, data = model.candidates(market, frame, base, CAPITAL, SLOTS)
    if actions.empty:
        return actions
    spread = (actions.qty * actions.unit_profit).to_numpy()
    rates = training.scores(models, data, spread, actions.cost.to_numpy())
    return pd.concat([actions, combine(rates)], axis=1)


def owner(market, records, base, models, start, stop):
    """Only rank bids the player tried, retaining the original three-day embargo."""
    if records.order_id.duplicated().any() or start >= stop:
        raise ValueError("Expected distinct placements")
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
    scores = combine(
        training.scores(
            models, data, qty * orders.unit_profit.to_numpy(), qty * orders.bid.to_numpy()
        )
    )
    reference = resale.estimates(base, orders, design, qty)["repriced"]
    if not np.array_equal(scores[REFERENCE], reference.score):
        raise ValueError("Reference score differs")
    scores["native"] = selection.native_ranks(orders, qty, np.iinfo(np.int64).max)
    cases = prior.loc[frame.index].reset_index(drop=True)
    known = (
        cases.label72_valid
        & cases.label72_gp.notna()
        & cases.label72_known_ts.lt(stop).fillna(False)
    ).astype(bool)
    if not cases.label72_horizon_ts[known].eq(cases.ts[known] + 3 * DAY).all():
        raise ValueError("Unexpected placement horizon")
    realized = cases.label72_gp[known].to_numpy(dtype=np.int64)
    return {
        **stats,
        "resolved": len(realized),
        "items": int(cases.item_id[known].nunique()),
        "actual_gp": int(realized.sum()),
        "wins": int((realized > 0).sum()),
        "scores": placements.summarize(
            realized, {k: v[known].to_numpy() for k, v in scores.items()}
        ),
    }


def run(tape, quotes, records, start, stop, base, models, checks, sample, scales):
    market = Market(tape)
    signature = digest(tape / "manifest.json")
    if (
        not max(base["fit"]["cutoff"], market.meta["reconstruct_before"])
        <= start
        < stop
        <= market.stop
        or tuple(models) != LENGTHS
        or models[REFERENCE]["heads"] != base["heads"]["repriced"]
    ):
        raise ValueError("Use the full training history and later prices only")
    audit = dict(market=signature, models=checks, sample=sample, start=start, stop=stop)
    if records:
        return {
            **audit,
            "results": owner(market, pd.read_parquet(records), base, models, start, stop),
        }
    if quotes and json.loads((quotes / "quotes.json").read_bytes()) != {
        "market": signature,
        "stride": STEP,
    }:
        raise ValueError("Mismatched panels")
    if (
        start % grade.SESSION
        or stop % grade.SESSION
        or not (market.five.seen >= stop).any()
        or not scales
        or len(set(scales)) != len(scales)
    ):
        raise ValueError("Use complete three-hour starts and distinct fill assumptions")
    factory = managed.wrapper(market, stop)
    screen = Screen(market)
    panels, sessions = {}, []
    for day in range(start // DAY * DAY, stop, DAY):
        starts = range(max(day, start), min(day + DAY, stop), grade.SESSION)
        frame, panels[day] = quote_day(market, screen, quotes, day, starts, base)
        actions = table(market, frame, base, models)
        menus, offers = replay.group(frame, actions, POLICIES)
        for t in starts:
            paths = simulate(market, factory, menus, offers, t, POLICIES, scales)
            end = t + grade.SESSION
            sessions.append(
                dict(
                    start=t,
                    stop=end,
                    results=paths,
                    quotes=int(frame.ts.between(t, t + HOUR - 1).sum()),
                    actions=int(actions.ts.between(t, t + HOUR - 1).sum()),
                    on_time_bars=sum(
                        int(0 < market.five.seen[market.five.index(u)] < u + STEP + 30)
                        for u in range(t, end, STEP)
                    ),
                )
            )
            print(t, sessions[-1]["actions"], flush=True)
    return dict(
        **audit, panels=panels, capital=CAPITAL, slots=SLOTS, scales=scales, sessions=sessions
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("market", "reference", "models", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--start", type=instant, required=True)
    parser.add_argument("--stop", type=instant, required=True)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--quotes", type=Path)
    task.add_argument("--records", type=Path)
    parser.add_argument("--scales", nargs="+", choices=("g0b", "0.5", "1.0"), default=["g0b"])
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON result")
    fitted = load(args.reference, args.models)
    data = run(args.market, args.quotes, args.records, args.start, args.stop, *fitted, args.scales)
    write_json(args.out, data)
