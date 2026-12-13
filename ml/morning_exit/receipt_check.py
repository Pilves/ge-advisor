"""Recompute the matched morning comparison with no purchases in the last five minutes."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ge_advisor.engine.tax import unit_profit
from ml.morning_exit import pricing, replay
from ml.morning_exit.clock import BUY, DAY, DECIDE, PRIMARY, START, STEP
from ml.morning_exit.tape import night
from ml.overnight import grade, model
from ml.roundtrip.market import Grid, Market, digest
from ml.roundtrip.wallet import EXEMPT

POLICIES = ("planned", "fixed_best", "learned")


def earlier(market, at):
    """Suppress only the 03:55 purchase bar on a private copy of the receipt clock."""
    grid = market.five
    last = grid.index(at) + BUY - 1
    if at % DAY != START or last < BUY - 1 or last >= len(grid.seen):
        raise ValueError("Missing end of the overnight purchase window")
    stamps = grid.seen.copy()
    stamps[last] = 0
    return SimpleNamespace(index=market.index, five=Grid(grid.start, grid.step, grid.bars, stamps))


def settled(market, at, board, units, prices):
    """Keep the original sale volume, reaction time and closing mark in both cases."""
    capital, rate = PRIMARY
    values = {}
    asks = (board.ask, prices.default_ask.where(prices.listed, board.ask), prices.ask)
    for name, ask in zip(POLICIES, asks, strict=True):
        orders = board.assign(ask=ask)
        orders["unit_profit"] = [
            unit_profit(b, a, i in EXEMPT)
            for b, a, i in zip(orders.bid, ask, orders.item_id, strict=True)
        ]
        path = replay.different_sales(market, at, orders, units, rate).set_axis(orders.index)
        values[name] = grade.summary(orders, path, capital)
    return values


def compare(market, at, evening, weights, recorded):
    capital, rate = PRIMARY
    frame, scored, _ = replay.issue(market, at, evening)
    public = night(market, at, frame.item_id.unique())
    if (public.starts >= at + DECIDE - STEP).any() or (public.receipts >= at + DECIDE).any():
        raise ValueError("The closing five-minute interval is not a public input")
    short = earlier(market, at)
    checks = []
    for arm in replay.ARMS:
        orders = model.pick(scored.loc[scored.capital == capital], arm)
        full = replay.purchases(market, at, orders, rate)
        fewer = replay.purchases(short, at, orders, rate)
        if (fewer > full).any():
            raise ValueError("Removing the last five minutes increased a filled quantity")
        original = pricing.quote(weights, orders, full, public, frame, EXEMPT)
        changed = pricing.quote(weights, orders, fewer, public, frame, EXEMPT)
        baseline = settled(market, at, orders, full, original)
        test = settled(market, at, orders, fewer, changed)
        for label, account in baseline.items():
            prior = recorded[at, arm, label]
            if any(prior[k] != v for k, v in account.items()):
                raise ValueError("Unmodified board differs from the original replay")
            if np.array_equal(full, fewer) and test[label] != account:
                raise ValueError("The same quantities led to a different result")
        if not original.ask[full == fewer].equals(changed.ask[full == fewer]):
            raise ValueError("A position with an identical purchase changed its ask")
        checks.append(
            dict(
                at=at,
                board=arm,
                orders=len(orders),
                different=int((full != fewer).sum()),
                lost_fills=int(((fewer == 0) & (full > 0)).sum()),
                changed_asks=int(((fewer > 0) & (changed.ask != original.ask)).sum()),
                lower_spend=int(((full - fewer) * orders.bid).sum()),
                primary={k: v["gp"] for k, v in baseline.items()},
                shortened={k: v["gp"] for k, v in test.items()},
            )
        )
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "replay", "evening", "model", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prior = json.loads(args.replay.read_bytes())
    if (
        args.out.exists()
        or prior["control"] != digest(args.evening)
        or prior["weights"]["primary"] != digest(args.model)
        or prior["archive"] != digest(args.archive / "manifest.json")
    ):
        parser.error("Use the original inputs and a fresh output")
    market = Market(args.archive)
    evening = json.loads(args.evening.read_bytes())
    fitted = json.loads(args.model.read_bytes())
    capital, rate = PRIMARY
    recorded = {
        (row["at"], row["board"], row["policy"]): row
        for row in prior["nights"]
        if row["capital"] == capital and row["participation"] == row["sale_participation"] == rate
    }
    records = []
    for at in range(prior["start"] + START, prior["stop"], DAY):
        records.extend(compare(market, at, evening, fitted, recorded))
        print(at, len(records), flush=True)
    with args.out.open("x") as stream:
        json.dump(
            dict(replay=digest(args.replay), checks=records),
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
