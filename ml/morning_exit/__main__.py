"""List filled positions at the return time using an offline price snapshot and filled counts."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ge_advisor import quality
from ge_advisor.engine.tax import unit_profit
from ml.morning_exit import pricing
from ml.morning_exit.clock import DAY, DECIDE, HISTORY_DAYS, START, STEP
from ml.morning_exit.tape import night
from ml.overnight import model
from ml.overnight.__main__ import DEFAULT as EVENING
from ml.overnight.__main__ import Evening
from ml.overnight.menu import CAPITALS, menu
from ml.roundtrip.market import BAR, Grid, Market, _collect, _populate, digest, midnight
from ml.roundtrip.wallet import EXEMPT

DEFAULT = EVENING.with_name("morning-exit-20261202.json")
ARMS = ("ml_rank", "native", "joint")
FIELDS = ("item_id", "bid", "qty", "bought")


def counts(stream, offers):
    """Match the exact evening orders. Missing rows do not imply zero purchases."""
    reader = csv.reader(stream)
    if tuple(next(reader, ())) != FIELDS:
        raise ValueError(f"Expected CSV header {','.join(FIELDS)}")
    found = {}
    for row in reader:
        if len(row) != len(FIELDS) or not all(v.isascii() and v.isdecimal() for v in row):
            raise ValueError("Fill rows must contain four nonnegative integers")
        item, bid, qty, bought = map(int, row)
        key = item, bid, qty
        if key in found or bought > qty:
            raise ValueError("Duplicate offer or more units bought than requested")
        found[key] = bought
    keys = list(offers[list(FIELDS[:3])].itertuples(index=False, name=None))
    if len(found) != len(keys) or set(found) != set(keys):
        raise ValueError("Fills must match every issued item, bid and quantity exactly once")
    return [found[key] for key in keys]


def morning_prices(source, at, item_ids):
    """Read only the evening menu's columns and five-minute receipts before the decision."""
    end = at + DECIDE
    seconds = HISTORY_DAYS * DAY + DECIDE
    _, logs = _collect([source], end - seconds - 2 * quality.TRAILING_N * STEP, end)
    index = {int(i): j for j, i in enumerate(sorted(set(item_ids)))}
    five = Grid.recent(source, "5m", index, logs["5m"], end, seconds, defer=True)
    visible = (five.start + STEP * np.flatnonzero(five.seen)).tolist()
    five.bars = np.zeros((len(five.seen), len(index)), dtype=BAR)
    _populate("5m", [source], index, logs["5m"], visible, five.start, five.bars, subset=True)
    return night(SimpleNamespace(index=index, five=five), at, index)


def issue(market, at, fitted):
    """Rebuild the whole evening screen, including the other budgets for market features."""
    if at < market.meta["reconstruct_before"]:
        raise ValueError("This evening requires recorded publication times")
    frame, past = menu(market, at)
    if max(past["catalogue"], past["latest"]) >= at:
        raise ValueError("The evening catalogue and prices must precede the bids")
    return frame, model.score(fitted, frame), past


def listings(orders, quotes, names):
    """Omit any price suggestion for a bid that bought nothing."""
    result = []
    for row in quotes.itertuples():
        order = orders.loc[row.Index]
        buy = int(order.bid)
        plan = dict(
            item_id=int(row.item_id),
            name=names[row.item_id],
            bid=buy,
            qty=int(order.qty),
            bought=int(row.bought),
            planned_ask=int(row.planned_ask),
            listed=bool(row.listed),
            ask=None,
        )
        if row.listed:
            ask = int(row.ask)
            edge = unit_profit(buy, ask, row.item_id in EXEMPT)
            plan.update(
                ask=ask,
                level=row.level,
                unit_profit=edge,
                if_all_sold=edge * int(row.bought),
                fixed_ask=int(row.default_ask),
                switched=bool(row.switched),
            )
        result.append(plan)
    return result


def recommend(source, at, capital, arm, evening, weights, stream):
    market = Evening(source, as_of=at) if source.is_file() else Market(source)
    frame, scored, past = issue(market, at, evening)
    offers = model.pick(scored.loc[scored.capital == capital], arm)
    if offers.empty:
        raise ValueError("There were no orders on this board")
    bought = counts(stream, offers)
    items = frame.item_id.unique()
    visible = morning_prices(source, at, items) if source.is_file() else night(market, at, items)
    if visible.marks is not None or not (visible.receipts < at + DECIDE).all():
        raise ValueError("Expected strictly earlier market prices")
    result = pricing.quote(weights, offers, bought, visible, frame, EXEMPT)
    names = {i: name for i, name, _, _ in market.catalogue(at)[1]}
    return dict(
        paper_only=True,
        at=at,
        decision=at + DECIDE,
        first_sale=at + DECIDE + STEP,
        capital=capital,
        board=arm,
        evening=past,
        latest_public_receipt=int(visible.receipts.max(initial=0)),
        visible_overnight_bars=int((visible.starts >= at).sum()),
        rule=weights["decision"],
        orders=listings(offers, result, names),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--evening", type=midnight, required=True, help="UTC date YYYY-MM-DD")
    parser.add_argument("--capital", type=int, choices=CAPITALS, default=100_000_000)
    parser.add_argument("--board", choices=ARMS, default=ARMS[0])
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--evening-model", type=Path, default=EVENING)
    parser.add_argument("--fills", type=Path, required=True, help="CSV with " + ",".join(FIELDS))
    args = parser.parse_args()
    try:
        with args.fills.open(newline="") as stream:
            result = recommend(
                args.snapshot,
                args.evening + START,
                args.capital,
                args.board,
                json.loads(args.evening_model.read_bytes()),
                json.loads(args.model.read_bytes()),
                stream,
            )
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    result.update(model=digest(args.model), evening_model=digest(args.evening_model))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
