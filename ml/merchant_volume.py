"""Measure sensitivity to purchases and sales on unchanged, funded decisions."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

from ml.entry_price import model as prices
from ml.entry_price import replay as price_replay
from ml.merchant import compare, forward, replay
from ml.merchant_groups import groups, model
from ml.merchant_groups.replay import CAPITAL, SLOTS, quote_day
from ml.ranker_refit_build import write_json
from ml.roundtrip import grade, managed, quotes
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest

# These scale the calibrated allocation, after waiting for the queue ahead.
SHARES = {
    "fitted": (1.0, 1.0),
    "half": (0.5, 0.5),
    "quarter": (0.25, 0.25),
    "tenth": (0.1, 0.1),
    "buy_quarter": (0.25, 1.0),
    "sell_quarter": (1.0, 0.25),
    "through": (1.0, 1.0),
}


def attenuate(table, factor):
    if not 0 < factor <= 1 or not isinstance(table, dict):
        raise ValueError("Use a calibrated table and a positive share up to one")
    scales = [[v * factor for v in row] for row in table["scales"]]
    return {**table, "scales": scales}


def eligible(side, price, buy, posted, start):
    """Require the whole interval at the current terms and a strict price crossing."""
    if side is None or price is None or posted is None or posted > start or side.volume <= 0:
        return False
    return side.price < price if buy else side.price > price


def crossing(settle, ticket, bar, start):
    # The unmodified manager must still see time pass, even on an ineligible bar.
    buy = not ticket.buy_done
    price, at = (ticket.buy_price, ticket.buy_at) if buy else (ticket.price, ticket.list_at)
    side = (bar.low if buy else bar.high) if bar is not None else None
    return settle(ticket, bar if eligible(side, price, buy, at, start) else None, start)


def account(factory, setting):
    if setting not in SHARES:
        raise ValueError("Unknown volume setting")
    book = factory(CAPITAL, SLOTS, "g0b")
    manager = book.account
    buy, sell = SHARES[setting]
    if buy != 1.0:
        manager.buy_scale = attenuate(manager.buy_scale, buy)
    if sell != 1.0:
        manager.sell_scale = attenuate(manager.sell_scale, sell)
    if setting == "through":
        # A local instance override never touches another account or the source module.
        manager._bar = partial(crossing, manager._bar)
    return book


def match(a, b, column):
    keys = list(compare.KEYS)
    pd.testing.assert_frame_equal(
        a[keys].reset_index(drop=True), b[keys].reset_index(drop=True), check_exact=True
    )
    np.testing.assert_allclose(a.repriced, b[column], atol=1e-10, rtol=5e-14)


def boards(market, frame, actions, base, fitted, responses, arms):
    """Score common terms once. Keep changed bids out of the unchanged price menu."""
    wanted = tuple(k for k in arms if k in prices.ARMS[1:])
    regular = tuple(k for k in arms if k not in wanted)
    added = tuple(k for k in regular if k != "native" and k not in actions)
    if len(set(arms)) != len(arms) or not arms:
        raise ValueError("Expected distinct policy names")
    if actions.empty:
        if not model.candidates(market, frame, base, CAPITAL, SLOTS)[0].empty:
            raise ValueError("Missing supported orders")
        return [(arms, dict(iter(frame.groupby("ts", sort=False))), {})]
    if added:
        scores = model.action_table(market, frame, base, fitted, CAPITAL, SLOTS)
        match(actions, scores, groups.key(groups.ALL))
        actions = actions.copy()
        actions[list(added)] = scores[list(added)].to_numpy()
    menus, offered = replay.group(frame, actions, regular)
    tables = [(regular, menus, offered)]
    if wanted:
        variants = [
            prices.options(market, rows, responses, base, CAPITAL, SLOTS)
            for _, rows in frame.groupby(frame.ts // (2 * HOUR), sort=False)
        ]
        options = pd.concat([v for v in variants if len(v)], ignore_index=True)
        match(actions, options.loc[options.change.eq(0)], "original")
        tables.append((wanted, menus, price_replay.choices(frame, options)))
    return tables


def simulate(factory, market, start, tables):
    end = start + grade.SESSION
    totals = {key: {} for key in SHARES}
    for arms, menus, scores in tables:
        books = {(k, a): account(factory, k) for k in SHARES for a in arms}
        grade._run(books, market, menus, scores, start, end, end, {})
        for (setting, policy), book in books.items():
            state = book.equity(market, end + 30)
            outcome = grade.single_session(book, market, start, end)
            if (
                policy in totals[setting]
                or sum(state["by_item"].values()) != outcome["gp"]
                or outcome["cash"] + outcome["escrow"] + outcome["marked"]
                != CAPITAL + outcome["gp"]
                or outcome["realized"] + outcome["marked"] - outcome["basis"] != outcome["gp"]
            ):
                raise ValueError("Duplicate or unbalanced account")
            totals[setting][policy] = {**outcome, "by_item": state["by_item"]}
    return {"start": start, "stop": end, "results": totals}


def historical(root, scores, day, archive, reference, frame):
    panel = quotes.path_for(root, day)
    path = scores / panel.name
    meta = json.loads(path.with_suffix(".json").read_bytes())
    pins = meta["models"]
    if pins["resale"] != reference or meta != dict(
        models=pins,
        market=archive,
        capital=CAPITAL,
        slots=SLOTS,
        scores=digest(path),
        quotes=digest(panel),
    ):
        raise ValueError("Historical scores and market do not match")
    actions = pd.read_parquet(path)
    return actions.loc[actions.ts.isin(frame.ts)].reset_index(drop=True), pins, meta["scores"]


def run(tape, panel_root, scores, reference, folder, bids, start, stop, only=None):
    """Use either historical score panels or the frozen forward fits on dated quotes."""
    archive = digest(tape / "manifest.json")
    market = Market(tape)
    if (
        start % grade.SESSION
        or stop % grade.SESSION
        or not market.meta["reconstruct_before"] <= start < stop <= market.stop
        or not (market.five.seen >= stop).any()
        or bool(panel_root) != bool(scores)
        or (
            panel_root
            and json.loads((panel_root / "quotes.json").read_bytes())
            != {"market": archive, "stride": STEP}
        )
    ):
        raise ValueError("Use complete three-hour periods with the matching quote panels")
    base, fitted, checks = model.load(reference, folder, groups.MASKS)
    responses, _ = prices.load(bids, reference)
    selector = quotes.Screen(market)
    factory = managed.wrapper(market, stop)
    if not panel_root:
        models, pins = forward.bundled()
        if pins["resale"] != digest(reference):
            raise ValueError("The forward reference changed")
    covered = []
    sessions = []
    fixed = None
    for day in range(start // DAY * DAY, stop, DAY):
        starts = range(max(day, start), min(day + DAY, stop), grade.SESSION)
        frame, source = quote_day(market, selector, panel_root, day, starts, base)
        if panel_root:
            actions, pins, score_hash = historical(
                panel_root, scores, day, archive, checks["reference"], frame
            )
        else:
            actions = compare.day_scores(market, models, frame, [CAPITAL], SLOTS)[CAPITAL]
            score_hash = None
        if fixed is not None and fixed != pins:
            raise ValueError("Inconsistent policies")
        fixed = pins
        covered.append(dict(day=day, quotes=source, scores=score_hash))
        all_arms = (
            *compare.policies(pins),
            *(groups.key(m) for m in groups.MASKS if m != groups.ALL),
            "pool",
            *prices.ARMS[1:],
        )
        arms = tuple(only) if only else all_arms
        if not set(arms) <= set(all_arms):
            raise ValueError("Unknown policy")
        tables = boards(market, frame, actions, base, fitted, responses, arms)
        for t in starts:
            trial = simulate(factory, market, t, tables)
            sessions.append(trial)
            print(t, len(arms), len(SHARES), flush=True)
    return dict(
        market=archive,
        sources=covered,
        scores=fixed,
        models=checks,
        bids=digest(bids),
        capital=CAPITAL,
        slots=SLOTS,
        settings=SHARES,
        start=start,
        stop=stop,
        sessions=sessions,
    )


def earlier_pick(daily):
    """Maximize the worst of seven medians on six earlier days. Native stays eligible."""
    if set(daily) != set(SHARES):
        raise ValueError("Supply all execution settings")
    keys = set(daily["fitted"])
    if "native" not in keys or any(set(table) != keys for table in daily.values()):
        raise ValueError("Expected matched policies and native")
    summaries = {}
    for key in sorted(keys):
        medians = {}
        for setting, table in daily.items():
            a, b = table[key], table["native"]
            if len(a) != 6 or len(b) != 6 or any(type(v) is not int for v in (*a, *b)):
                raise ValueError("Use integer GP on six complete days")
            medians[setting] = median(x - y for x, y in zip(a, b, strict=True))
        summaries[key] = dict(
            medians=medians, worst=min(medians.values()), calibrated=sum(daily["fitted"][key])
        )
    winner = min(keys, key=lambda k: (-summaries[k]["worst"], -summaries[k]["calibrated"], k))
    return winner, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    for name in ("reference", "models", "bids", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("quotes", "scores"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--start", type=instant, required=True)
    parser.add_argument("--stop", type=instant, required=True)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON result")
    value = run(
        args.market,
        args.quotes,
        args.scores,
        args.reference,
        args.models,
        args.bids,
        args.start,
        args.stop,
        args.only,
    )
    write_json(args.out, value)


if __name__ == "__main__":
    main()
