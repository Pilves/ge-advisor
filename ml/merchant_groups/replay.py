"""Fund and manage the decisions caused by each subset on identical session clocks."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.merchant import replay
from ml.merchant_groups import groups, model
from ml.ranker_refit_build import write_json
from ml.roundtrip import grade, managed
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest
from ml.roundtrip.quotes import FIELDS, Screen, path_for, read_day

CAPITAL, SLOTS = 100_000_000, 8


def simulate(market, factory, menus, scores, start, arms, scales):
    end = start + grade.SESSION
    accounts = {(mode, arm): factory(CAPITAL, SLOTS, mode) for mode in scales for arm in arms}
    grade._run(accounts, market, menus, scores, start, end, end, {})
    result = {}
    for (mode, arm), book in accounts.items():
        state = book.equity(market, end + 30)
        current = grade.single_session(book, market, start, end)
        if current["gp"] != sum(state["by_item"].values()):
            raise ValueError("Portfolio GP and item contributions do not match")
        result.setdefault(mode, {})[arm] = {**current, "by_item": state["by_item"]}
    return result


def quote_day(market, screen, quotes, day, starts, base):
    times = [t for start in starts for t in range(start + 30, start + HOUR, STEP)]
    if not times or times[0] < max(base["fit"]["cutoff"], market.meta["reconstruct_before"]):
        raise ValueError("Expected dated test sessions after training")
    if quotes:
        path = path_for(quotes, day)
        frame = read_day(path, day, STEP)
        return frame.loc[frame.ts.isin(times)].reset_index(drop=True), digest(path)
    rows = (r for ts in times for r in screen.rows(ts))
    return pd.DataFrame.from_records(rows, columns=FIELDS), None


def run(tape, quotes, start, stop, base, fitted, checks, scales):
    market = Market(tape)
    signature = digest(tape / "manifest.json")
    if quotes and json.loads((quotes / "quotes.json").read_bytes()) != {
        "market": signature,
        "stride": STEP,
    }:
        raise ValueError("Use full dated menus from this archive")
    if (
        start % grade.SESSION
        or stop % grade.SESSION
        or not max(market.meta["reconstruct_before"], base["fit"]["cutoff"])
        <= start
        < stop
        <= market.stop
        or not (market.five.seen >= stop).any()
        or not scales
        or len(set(scales)) != len(scales)
    ):
        raise ValueError("Use distinct scales and complete sessions after the fit cutoff")
    factory = managed.wrapper(market, stop)
    screen = Screen(market)
    arms = tuple(groups.key(m) for m in sorted(fitted))
    if set(fitted) == set(groups.MASKS):
        arms += ("pool",)
    manifests = {}
    sessions = []
    for day in range(start // DAY * DAY, stop, DAY):
        starts = range(max(day, start), min(day + DAY, stop), grade.SESSION)
        frame, source = quote_day(market, screen, quotes, day, starts, base)
        manifests[day] = source
        actions = model.action_table(market, frame, base, fitted, CAPITAL, SLOTS)
        menus, offers = replay.group(frame, actions, arms)
        for t in starts:
            end = t + grade.SESSION
            results = simulate(market, factory, menus, offers, t, arms, scales)
            record = dict(
                start=t,
                stop=end,
                results=results,
                quotes=int(frame.ts.between(t, t + HOUR - 1).sum()),
                actions=int(actions.ts.between(t, t + HOUR - 1).sum()),
                on_time_bars=sum(
                    int(0 < market.five.seen[market.five.index(u)] < u + STEP + 30)
                    for u in range(t, end, STEP)
                ),
            )
            sessions.append(record)
            print(t, record["quotes"], record["actions"], len(arms), flush=True)
    return dict(
        market=signature,
        panels=manifests,
        models=checks,
        start=start,
        stop=stop,
        capital=CAPITAL,
        slots=SLOTS,
        scales=scales,
        sessions=sessions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--masks", nargs="+", type=int, default=list(groups.MASKS))
    parser.add_argument("--quotes", type=Path)
    parser.add_argument("--start", type=instant, required=True)
    parser.add_argument("--stop", type=instant, required=True)
    parser.add_argument("--scales", nargs="+", choices=("g0b", "0.5", "1.0"), default=["g0b"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON result")
    fits = model.load(args.reference, args.models, args.masks)
    record = run(args.market, args.quotes, args.start, args.stop, *fits, args.scales)
    write_json(args.out, record)


if __name__ == "__main__":
    main()
