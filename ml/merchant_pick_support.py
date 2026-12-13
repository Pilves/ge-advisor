"""Reproduce the error diagnostics for orders the 100M GP planner could offer."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.merchant_groups.report import PERIODS
from ml.merchant_training import ROUNDS, diagnostics, key, replay
from ml.merchant_training.replay import CAPITAL, SLOTS
from ml.ranker_refit_build import write_json
from ml.resale import model
from ml.roundtrip import selection
from ml.roundtrip.market import DAY, STEP, Market, digest, midnight
from ml.roundtrip.outcomes import HORIZON
from ml.roundtrip.quotes import path_for, read_day

KEYS = ["ts", "item_id", "bid", "ask", "qty"]
LIMIT = 2 * (CAPITAL // SLOTS)


def match(orders, choices):
    """Keep the original observations, including orders missing from the ladder."""
    matched = orders[KEYS].merge(
        choices[KEYS].assign(offered=True), how="left", on=KEYS, validate="one_to_one"
    )
    pd.testing.assert_frame_equal(
        orders[KEYS].reset_index(drop=True), matched[KEYS], check_exact=True
    )
    exact = matched.offered.notna().to_numpy()
    if not exact.any() or (orders.bid[exact] * orders.qty[exact] > LIMIT).any():
        raise ValueError("Invalid choice set or no common support")
    return exact


def choices(quotes, start, stop):
    for day in range(start, stop, DAY):
        frame = read_day(path_for(quotes, day), day, STEP)
        menu = frame.loc[frame.ts % HORIZON == 30]
        raw, idx, qty = selection.sizes(menu, CAPITAL, SLOTS)
        yield raw.iloc[idx][KEYS[:-1]].assign(qty=qty)


def stats(error):
    ae = np.abs(error)
    if not len(ae) or not np.isfinite(ae).all():
        raise ValueError("Missing or nonfinite errors")
    k = int(np.ceil(len(ae) / 100))
    biggest = np.sort(ae)[-k:]
    total = (ae**2).sum()
    return dict(
        n=len(ae),
        mae_gp=float(ae.mean()),
        bias_gp=float(error.mean()),
        rmse_gp=float(np.sqrt((ae**2).mean())),
        median=float(np.median(ae)),
        p95=float(np.quantile(ae, 0.95)),
        p99=float(np.quantile(ae, 0.99)),
        maximum=float(ae.max()),
        tail_size=k,
        tail_mean=float(biggest.mean()),
        tail_mse_share=float((biggest**2).sum() / total) if total else 0.0,
    )


def compare(data, orders, offered, models):
    x = data[list(model.FIELDS)].to_numpy(dtype=float)
    if len(orders) != len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid prediction inputs")
    spread = (orders.unit_profit * orders.qty).to_numpy()
    stake = (orders.bid * orders.qty).to_numpy()
    truth = spread * orders.gain.to_numpy() - stake * orders.damage.to_numpy()
    exact = match(orders, offered)
    result = {}
    for n in ROUNDS:
        name = key(0, n)
        heads = models[name]["heads"]
        pred = spread * model.project(heads["gain"], x, "gain")
        pred -= stake * model.project(heads["damage"], x, "damage")
        error = pred - truth
        result[name] = dict(
            capped=stats(error),
            actual_mark=stats(pred - orders.uncapped.to_numpy()),
            exact=stats(error[exact]),
            max25=stats(error[stake <= LIMIT]),
        )
    return result


def run(tape, quotes, reference, folder, period):
    base, models, checks, _ = replay.load(reference, folder)
    market = Market(tape)
    start, stop = map(midnight, PERIODS[period])
    signature = digest(tape / "manifest.json")
    if (
        json.loads((quotes / "quotes.json").read_bytes()) != {"market": signature, "stride": STEP}
        or not max(market.meta["reconstruct_before"], base["fit"]["cutoff"])
        <= start
        < stop
        <= market.stop
    ):
        raise ValueError("Use the full historical evaluation panels")
    data, orders = diagnostics.labelled(market, quotes, start, stop, base)
    offered = pd.concat(choices(quotes, start, stop), ignore_index=True)
    return dict(
        period=period,
        start=start,
        stop=stop,
        models=checks,
        market=signature,
        results=compare(data, orders, offered, models),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("market", "quotes", "reference", "models", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--period", choices=tuple(PERIODS), required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    write_json(args.out, run(args.market, args.quotes, args.reference, args.models, args.period))
