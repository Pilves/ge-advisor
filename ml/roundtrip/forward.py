"""Replay fresh, nonoverlapping three-hour paper sessions from dated market receipts.

Only the first hour admits new positions. Each account starts empty and fully
funded. The closing mark uses only receipts preceding the last decision.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.ranker_refit_build import write_json
from ml.roundtrip import grade, managed, score
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import HOUR, STEP, Market, digest
from ml.roundtrip.quotes import FIELDS, Screen
from ml.roundtrip.wallet import Wallet

ARMS = ("native", "frequency", "rule", "public", "public_priority", "rate", "priority")


def session(market, screen, model, fills, start, capital, slots, factory):
    """Apply the same score and custody functions used by the continuous wallet."""
    end = start + grade.SESSION
    clocks = range(start + 30, start + HOUR, STEP)
    quotes = pd.DataFrame.from_records(
        (row for ts in clocks for row in screen.rows(ts)), columns=FIELDS
    )
    menus = dict(iter(quotes.groupby("ts", sort=False)))
    choices = {}
    if menus:
        for batch in score.batches(market, quotes, model, capital, slots, fills=fills):
            choices.update(iter(batch.groupby("ts", sort=False)))
    accounts = {
        (setting, arm): wallet(capital, slots, setting)
        for setting, wallet in factory.items()
        for arm in ARMS
    }
    frequency = {int(k): p for k, p in model["frequency"].items()}
    grade._run(accounts, market, menus, choices, start, end, end, frequency)
    result = {}
    for (setting, arm), account in accounts.items():
        result.setdefault(str(setting), {})[arm] = grade.single_session(account, market, start, end)
    grid = market.five
    times = list(range(start, end, STEP))
    receipts = [grid.seen[grid.index(u)] for u in times]
    return {
        "start": start,
        "end": end,
        "decision_clocks": len(clocks),
        "nonempty_menus": len(menus),
        "eligible_quotes": len(quotes),
        "on_time_bars": sum(
            int(0 < t < u + STEP + 30) for u, t in zip(times, receipts, strict=True)
        ),
        "intervals": len(receipts),
        "results": result,
    }


def run(market, model, fills, start, stop, capital, slots):
    if (
        start % HOUR
        or stop <= start
        or (stop - start) % grade.SESSION
        or start < max(market.meta["reconstruct_before"], model["fit"]["cutoff"], fills["cutoff"])
        or stop > market.stop
        or not (market.five.seen >= stop).any()
    ):
        raise ValueError("Use full three-hour sessions with earlier models and complete follow-up")
    factory = {"g0b": managed.wrapper(market, stop), 10: Wallet}
    screen = Screen(market)
    sessions = []
    for t in range(start, stop, grade.SESSION):
        result = session(market, screen, model, fills, t, capital, slots, factory)
        sessions.append(result)
        print(
            t,
            result["on_time_bars"],
            result["nonempty_menus"],
            {k: v["gp"] for k, v in result["results"]["g0b"].items()},
            flush=True,
        )
    return sessions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fill-model", type=Path, required=True)
    parser.add_argument("--start", type=instant, required=True)
    parser.add_argument("--stop", type=instant, required=True)
    parser.add_argument("--capital", type=int, default=100_000_000)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("Choose a fresh JSON destination")
    sessions = run(
        Market(args.market),
        json.loads(args.model.read_bytes()),
        json.loads(args.fill_model.read_bytes()),
        args.start,
        args.stop,
        args.capital,
        args.slots,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.out,
        {
            "market": digest(args.market / "manifest.json"),
            "model": digest(args.model),
            "owner_model": digest(args.fill_model),
            "capital": args.capital,
            "slots": args.slots,
            "sessions": sessions,
        },
    )


if __name__ == "__main__":
    main()
