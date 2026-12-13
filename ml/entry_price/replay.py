"""Fund and manage the original and neighboring bid choices on identical clocks."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ml import merchant_stress
from ml.entry_price import model
from ml.ranker_refit_build import write_json
from ml.roundtrip import grade, managed
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest
from ml.roundtrip.quotes import FIELDS, Screen, path_for, read_day

CAPITAL, SLOTS = 100_000_000, 8


def fund(factory, scales, delay=30):
    def one(scale):
        if delay == 30:
            return factory(CAPITAL, SLOTS, scale)
        if factory.func is not managed.Managed or factory.args:
            raise ValueError("Unexpected management adapter")
        return merchant_stress.Delayed(CAPITAL, SLOTS, scale, delay=delay, **factory.keywords)

    return {(scale, key): one(scale) for scale in scales for key in model.ARMS}


def choices(frame, actions):
    """A quote can have multiple prices for the same size, never two identical offers."""
    if not actions.empty and (
        actions.duplicated(["ts", "item_id", "qty", "bid"]).any()
        or not actions.ts.isin(frame.ts).all()
        or not np.isfinite(actions[list(model.ARMS)].to_numpy(dtype=float)).all()
        or not actions.unit_profit.gt(0).all()
        or not actions.change.isin([-1, 0, 1]).all()
        or not actions.cost.eq(actions.bid * actions.qty).all()
        or not actions.qty.between(2, actions.buy_limit).all()
    ):
        raise ValueError("Invalid bid ladder")
    return dict(iter(actions.groupby("ts", sort=False)))


def prices_by_time(frame):
    if frame.duplicated(["ts", "item_id"]).any():
        raise ValueError("Duplicate reference bids")
    return {(r.ts, r.item_id): r.bid for r in frame[["ts", "item_id", "bid"]].itertuples()}


def shifted(wallet, outcome, prices, rule):
    """Count initially changed bids independently of any later revision."""
    orders = [*wallet.account.open.values(), *wallet.account.closed]
    counts = Counter(t.bid - prices[t.ts, t.item_id] for t in orders)
    if (
        set(counts) - {-1, 0, 1}
        or sum(counts.values()) != outcome["bids"]
        or sum(outcome["by_item"].values()) != outcome["gp"]
        or (rule in ("original", "higher") and counts[-1])
        or (rule in ("original", "lower") and counts[1])
    ):
        raise ValueError("Initial price attribution disagrees with the account")
    return {
        "lower": counts[-1],
        "unchanged": counts[0],
        "higher": counts[1],
        "filled_lower": sum(t.bought > 0 and t.bid < prices[t.ts, t.item_id] for t in orders),
        "filled_higher": sum(t.bought > 0 and t.bid > prices[t.ts, t.item_id] for t in orders),
    }


def session(market, factory, offers, prices, t, scales, delay=30):
    books = fund(factory, scales, delay)
    end = t + grade.SESSION
    grade._run(books, market, {}, offers, t, end, end, {})
    results = {}
    for (mode, key), book in books.items():
        state = book.equity(market, end + 30)
        value = grade.single_session(book, market, t, end)
        value["by_item"] = state["by_item"]
        value["changes"] = shifted(book, value, prices, key)
        results.setdefault(mode, {})[key] = value
    return results


def carry_forward(market, books, history, prices, seen, offers, begin, end, stop):
    """Preserve cash, positions and purchase limits across day boundaries."""
    grade._run(books, market, {}, offers, begin, end, stop, {})
    for key, book in books.items():
        state = book.equity(market, end + 30)
        history[key].append({**state, "drawdown": book.drawdown})
        for order in [*book.account.closed, *book.account.open.values()]:
            if order.ts >= begin:
                identity = (order.ts, order.item_id)
                seen[identity] = prices[identity]


def run(tape, quotes, start, stop, fitted, scales, continuous, delays):
    market = Market(tape)
    archive = digest(tape / "manifest.json")
    if (
        start % grade.SESSION
        or stop % grade.SESSION
        or not max(market.meta["reconstruct_before"], fitted[0]["fit"]["cutoff"])
        <= start
        < stop
        <= market.stop
        or not (market.five.seen >= stop).any()
        or not scales
        or len(set(scales)) != len(scales)
        or (continuous and (start % DAY or stop % DAY))
        or len(set(delays)) != len(delays)
        or any(d not in (153, 221) for d in delays)
        or (delays and "g0b" not in scales)
    ):
        raise ValueError("Check scales, placement delays and complete periods following training")
    if quotes and json.loads((quotes / "quotes.json").read_bytes()) != {
        "market": archive,
        "stride": STEP,
    }:
        raise ValueError("Use full dated menus from this archive")
    factory = managed.wrapper(market, stop)
    screen = Screen(market)
    books = fund(factory, scales) if continuous else {}
    history = {key: [] for key in books}
    sessions, sources, daily, seen = [], {}, {}, {}
    for day in range(start // DAY * DAY, stop, DAY):
        begin, end = max(day, start), min(day + DAY, stop)
        starts = range(begin, end, grade.SESSION)
        if quotes:
            path = path_for(quotes, day)
            sources[path.name] = digest(path)
            whole = read_day(path, day, STEP)
            frame = whole.loc[(whole.ts >= begin) & (whole.ts < end)].reset_index(drop=True)
            if not continuous:
                frame = frame.loc[frame.ts % grade.SESSION < HOUR].reset_index(drop=True)
        else:
            width = grade.SESSION if continuous else HOUR
            rows = (
                r for t in starts for ts in range(t + 30, t + width, STEP) for r in screen.rows(ts)
            )
            frame = pd.DataFrame.from_records(rows, columns=FIELDS)
        prices = prices_by_time(frame)
        tables = [
            model.options(market, piece, *fitted, CAPITAL, SLOTS)
            for _, piece in frame.groupby(frame.ts // (2 * HOUR), sort=False)
        ]
        proposals = [p for p in tables if not p.empty]
        actions = (
            pd.concat(proposals, ignore_index=True) if proposals else pd.DataFrame(columns=["ts"])
        )
        offers = choices(frame, actions)
        for t in starts:
            opening = {t + 30: offers[t + 30]} if t + 30 in offers else {}
            row = {
                "start": t,
                "stop": t + grade.SESSION,
                "quotes": int(frame.ts.between(t, t + HOUR - 1).sum()),
                "orders": int(actions.ts.between(t, t + HOUR - 1).sum()),
                "on_time_bars": sum(
                    int(0 < market.five.seen[market.five.index(u)] < u + STEP + 30)
                    for u in range(t, t + grade.SESSION, STEP)
                ),
                "sessions": session(market, factory, offers, prices, t, scales),
                "opening": session(market, factory, opening, prices, t, scales),
            }
            for delay in delays:
                row[str(delay)] = session(market, factory, offers, prices, t, ["g0b"], delay)
            sessions.append(row)
            print(t, row["quotes"], row["orders"], flush=True)
        if continuous:
            carry_forward(market, books, history, prices, seen, offers, begin, end, stop)
    for (scale, key), wallet in books.items():
        value = wallet.result(history[scale, key])
        value["changes"] = shifted(wallet, value, seen, key)
        daily.setdefault(scale, {})[key] = value
    return dict(
        start=start,
        stop=stop,
        market=archive,
        panels=sources,
        scales=scales,
        delays=delays,
        capital=CAPITAL,
        slots=SLOTS,
        sessions=sessions,
        continuous=daily,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--quotes", type=Path)
    parser.add_argument("--start", type=instant, required=True)
    parser.add_argument("--stop", type=instant, required=True)
    parser.add_argument("--scales", nargs="+", choices=("g0b", "0.5", "1.0"), default=["g0b"])
    parser.add_argument("--delays", nargs="+", type=int, choices=(153, 221), default=[])
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON result")
    fits = model.load(args.weights, args.reference)
    results = run(
        args.market,
        args.quotes,
        args.start,
        args.stop,
        fits,
        args.scales,
        args.continuous,
        args.delays,
    )
    results["models"] = dict(weights=digest(args.weights), reference=digest(args.reference))
    write_json(args.out, results)


if __name__ == "__main__":
    main()
