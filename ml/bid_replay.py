"""Compare three bid management rules with the same merchant rankings and initial cash."""

import argparse
import json
from collections import Counter
from copy import copy
from pathlib import Path

import pandas as pd

from ml import bid_support
from ml.merchant import compare, forward, replay
from ml.roundtrip import grade
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest
from ml.roundtrip.quotes import FIELDS, Screen, path_for, read_day
from ml.selloff_trial import seal

ARMS = (
    "native",
    "priority",
    "public_priority",
    "public",
    "memory",
    "combined",
    "resting",
    "repriced",
)
SLOTS = 8


def operations(account):
    trades = [*account.closed, *account.open.values()]
    filled = [t for t in trades if t.bought]
    pnl = [t.proceeds - t.spent for t in account.closed if t.bought]
    if any(not 0 <= t.sold <= t.bought <= t.qty for t in trades) or sum(
        t.held_cost for t in filled
    ) != sum(v["cost_gp"] for v in account.holdings().values()):
        raise ValueError("Offer history does not reconcile with held inventory")
    return dict(
        bids=len(trades),
        filled_bids=len(filled),
        raised=sum(t.raises > 0 for t in trades),
        raised_units=sum(t.raised_bought for t in trades),
        vetoes=account.refused,
        partial_vetoes=account.partial_refused,
        bought_gp=sum(t.spent for t in trades),
        losing_trades=sum(p < 0 for p in pnl),
        winning_trades=sum(p > 0 for p in pnl),
        closed_trades=len(pnl),
        worst_closed_gp=min([0, *pnl]),
    )


def snapshot(books, market, start, stop):
    scores = {}
    for (policy, arm), w in books.items():
        ops = operations(w.account)
        by_item = w.equity(market, stop + 30)["by_item"]
        # Managed.result totals all prior tickets on each call. Keep per-snapshot
        # counters independent, including when a wallet continues into the next day.
        view = copy(w)
        view.count = Counter()
        outcome = grade.single_session(view, market, start, stop)
        if (
            sum(by_item.values()) != outcome["gp"]
            or any(ops[k] != outcome[k] for k in ("bids", "filled_bids", "bought_gp", "raised"))
            or (policy == "standard" and ops["vetoes"])
            or (policy == "decline" and ops["raised"])
        ):
            raise ValueError("Inconsistent managed history")
        scores.setdefault(arm, {})[policy] = dict(
            outcome=outcome, operations=ops, by_item={str(k): v for k, v in by_item.items()}
        )
    return dict(start=start, stop=stop, results=scores)


def cached(quotes, actions, at, signature, assets, capital):
    source, table = path_for(quotes, at), path_for(actions, at)
    stamp = json.loads(table.with_suffix(".json").read_bytes())
    if stamp != dict(
        models=assets,
        market=signature,
        quotes=digest(source),
        capital=capital,
        slots=SLOTS,
        scores=digest(table),
    ):
        raise ValueError("Mismatched action cache")
    return replay.group(read_day(source, at, STEP), pd.read_parquet(table), ARMS)


def run(archive, start, stop, capital, mode, quotes=None, actions=None, *, extra=None):
    """Build fresh rankings for a short window, or reuse dated full-day score files."""
    market = Market(archive)
    signature = digest(archive / "manifest.json")
    if (
        start % HOUR
        or stop <= start
        or (stop - start) % grade.SESSION
        or start < market.meta["reconstruct_before"]
        or stop > market.stop
        or int(market.five.seen.max()) < stop
    ):
        raise ValueError("Use full three-hour sessions with complete follow-up")
    if (quotes is None) != (actions is None):
        raise ValueError("Use both quotes and scored actions or neither")
    if actions is None:
        models, assets = forward.bundled()
        if start < max(models[0]["fit"]["cutoff"], models[1]["cutoff"]):
            raise ValueError("The bundled fit must precede the experiment")
        screen = Screen(market)
    else:
        if start % DAY or stop % DAY:
            raise ValueError("Cached actions require complete UTC days")
        assets = json.loads(path_for(actions, start).with_suffix(".json").read_bytes())["models"]

    factories = {p: bid_support.factory(market, stop, p) for p in bid_support.POLICIES}

    if extra is not None:
        additions = extra(market, start, stop)
        if set(additions) & set(factories):
            raise ValueError("An extension would replace an existing policy")
        factories.update(additions)

    def fresh():
        return {(p, k): f(capital, SLOTS, mode) for p, f in factories.items() for k in ARMS}

    wallets = fresh()
    sessions = []
    progress = []
    for at in range(start, stop, DAY):
        end = min(at + DAY, stop)
        if actions is not None:
            menus, scored = cached(quotes, actions, at, signature, assets, capital)
        else:
            rows = (
                row
                for t in range(at + 30, min(end, stop - 2 * HOUR), STEP)
                for row in screen.rows(t)
            )
            frame = pd.DataFrame.from_records(rows, columns=FIELDS)
            table = compare.day_scores(market, models, frame, [capital], SLOTS)[capital]
            menus, scored = replay.group(frame, table, ARMS)
        grade._run(wallets, market, menus, scored, at, end, stop, {})
        progress.append(snapshot(wallets, market, start, end))
        for t in range(at, end, grade.SESSION):
            finish = t + grade.SESSION
            books = fresh()
            grade._run(books, market, menus, scored, t, finish, finish, {})
            sessions.append(snapshot(books, market, t, finish))
        print(at, end, flush=True)
    return dict(
        start=start,
        stop=stop,
        capital=capital,
        mode=mode,
        assets=assets,
        market=signature,
        continuous=progress,
        sessions=sessions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=instant, required=True)
    parser.add_argument("--stop", type=instant, required=True)
    parser.add_argument("--quotes", type=Path)
    parser.add_argument("--actions", type=Path)
    parser.add_argument("--capital", type=int, default=100_000_000)
    parser.add_argument("--mode", choices=("g0b", "0.5", "1.0"), default="g0b")
    args = parser.parse_args()
    result = run(
        args.archive, args.start, args.stop, args.capital, args.mode, args.quotes, args.actions
    )
    seal(args.out, result)


if __name__ == "__main__":
    main()
