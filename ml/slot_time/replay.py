"""Reconcile time-aware entries with hourly and native rankings in funded sessions."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.merchant import compare, replay
from ml.ranker_refit_build import write_json
from ml.roundtrip import grade, managed, selection
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest
from ml.roundtrip.quotes import FIELDS, Screen, path_for, read_day
from ml.slot_time import model

ARMS = ("native", "priority", "public", *model.POLICIES)
SLOTS = 8


def score(market, frame, models, capital):
    estimator, base, queue, fills = models
    actions = model.proposals(market, frame, estimator, base, capital, SLOTS)
    if actions.empty:
        return pd.DataFrame(columns=["ts"])
    control = selection.options(market, frame, queue, capital, SLOTS, fills=fills)
    cols = list(compare.KEYS)
    if not actions[cols].equals(control[cols]):
        raise ValueError("Mismatched control terms")
    actions[["priority", "public"]] = control[["priority", "public"]]
    return actions


def menus_for_start(frame, actions, start, capital, opening):
    quotes, offered = replay.group(frame, actions, ("native",))
    if opening:
        quotes = {t: q for t, q in quotes.items() if t == start + 30}
    ranked = {}
    for ts, menu in offered.items():
        if ts not in quotes:
            continue
        elapsed = ts - start - 30
        if not 0 <= elapsed < HOUR or elapsed % STEP:
            raise ValueError("Action outside the entry hour")
        choices = 1 if opening else (HOUR - elapsed) // STEP
        ranked[ts] = model.rank(menu, capital, SLOTS, choices)
    return quotes, ranked


def run_session(market, factory, frame, actions, start, capital, scales, opening):
    end = start + grade.SESSION
    quotes, offered = menus_for_start(frame, actions, start, capital, opening)
    books = {(s, k): factory(capital, SLOTS, s) for s in scales for k in ARMS}
    grade._run(books, market, quotes, offered, start, end, end, {})
    outcomes = {}
    for (mode, key), wallet in books.items():
        state = wallet.equity(market, end + 30)
        current = grade.single_session(wallet, market, start, end)
        if current["gp"] != sum(state["by_item"].values()):
            raise ValueError("Attribution and wealth differ")
        outcomes.setdefault(mode, {})[key] = {**current, "by_item": state["by_item"]}
    if opening:
        for comparison in outcomes.values():
            if not comparison["profit"] == comparison["mean"] == comparison["release"]:
                raise ValueError("One decision must reduce to GP only")
    return outcomes


def run(tape, quotes, models, start, stop, capital, scales):
    market = Market(tape)
    estimator, base, queue, fills = models
    if (
        not scales
        or len(set(scales)) != len(scales)
        or capital <= 0
        or start % grade.SESSION
        or stop % grade.SESSION
        or start >= stop
        or start
        < max(estimator["fit"]["cutoff"], market.meta["reconstruct_before"], fills["cutoff"])
        or base["sources"] != queue["sources"]
        or queue["fit"]["cutoff"] != estimator["fit"]["cutoff"]
        or stop > market.stop
        or not (market.five.seen >= stop).any()
    ):
        raise ValueError("Use funded three-hour starts with separate earlier models and follow-up")
    signature = digest(tape / "manifest.json")
    if quotes and json.loads((quotes / "quotes.json").read_bytes()) != {
        "market": signature,
        "stride": STEP,
    }:
        raise ValueError("Use five-minute quote panels from this market")
    screen = Screen(market)
    factory = managed.wrapper(market, stop)
    sessions = []
    sources = {}
    for day in range(start // DAY * DAY, stop, DAY):
        starts = range(max(day, start), min(day + DAY, stop), grade.SESSION)
        if quotes:
            path = path_for(quotes, day)
            sources[path.name] = digest(path)
            whole = read_day(path, day, STEP)
        for t in starts:
            if quotes:
                frame = whole.loc[(whole.ts >= t) & (whole.ts < t + HOUR)].reset_index(drop=True)
            else:
                rows = (r for u in range(t + 30, t + HOUR, STEP) for r in screen.rows(u))
                frame = pd.DataFrame.from_records(rows, columns=FIELDS)
            actions = score(market, frame, models, capital)
            common = market, factory, frame, actions, t, capital, scales
            row = {
                "start": t,
                "stop": t + grade.SESSION,
                "quotes": len(frame),
                "orders": len(actions),
                "on_time_bars": sum(
                    int(0 < market.five.seen[market.five.index(u)] < u + STEP + 30)
                    for u in range(t, t + grade.SESSION, STEP)
                ),
                "sessions": run_session(*common, False),
                "opening": run_session(*common, True),
            }
            print(
                t,
                len(actions),
                {k: v["gp"] for k, v in row["sessions"][scales[0]].items()},
                flush=True,
            )
            sessions.append(row)
    return dict(
        market=signature,
        panels=sources,
        capital=capital,
        slots=SLOTS,
        start=start,
        stop=stop,
        scales=scales,
        sessions=sessions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--owner", type=Path, required=True)
    parser.add_argument("--quotes", type=Path)
    parser.add_argument("--start", type=instant, required=True)
    parser.add_argument("--stop", type=instant, required=True)
    parser.add_argument("--capital", type=int, default=100_000_000)
    parser.add_argument("--scales", nargs="+", choices=("g0b", "0.5", "1.0"), default=["g0b"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a new JSON result file")
    models = (
        *model.load(args.weights, args.reference),
        json.loads(args.queue.read_bytes()),
        json.loads(args.owner.read_bytes()),
    )
    paths = ("weights", "reference", "queue", "owner")
    hashes = {name: digest(getattr(args, name)) for name in paths}
    record = run(args.market, args.quotes, models, args.start, args.stop, args.capital, args.scales)
    write_json(args.out, {**record, "models": hashes})


if __name__ == "__main__":
    main()
