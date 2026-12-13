"""Fresh paper sessions or a single pre-issued board, graded on later Wiki receipts."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from ml.merchant import compare, registry, replay
from ml.roundtrip import advise, grade, managed, selection
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import HOUR, STEP, Market, digest
from ml.roundtrip.outcomes import HORIZON
from ml.roundtrip.quotes import FIELDS, STALE, Screen
from ml.selloff_trial import seal
from ml.snapshots import open_snapshot

CAPITAL, SLOTS = 100_000_000, 8


def bundled():
    models, hashes = compare.read_models(
        advise.ASSETS / "roundtrip-20261202.json",
        advise.ASSETS / "roundtrip-fills-20261202.json",
        registry.ROOT,
        updates=registry.ROOT / "recent.json",
        resale=registry.ROOT / "resale.json" if registry.RESALE else None,
    )
    if hashes != {
        **registry.PINS,
        "recent": registry.RECENT,
        **({"resale": registry.RESALE} if registry.RESALE else {}),
        "reference": advise.PINS["roundtrip-20261202.json"],
        "owner": advise.PINS["roundtrip-fills-20261202.json"],
    }:
        raise ValueError("Unexpected paper weights")
    return models, hashes


def sessions(market, models, start, stop):
    """Three hours per account. Place new orders only during the first hour."""
    if (
        start % HOUR
        or stop <= start
        or (stop - start) % grade.SESSION
        or start
        < max(models[0]["fit"]["cutoff"], models[1]["cutoff"], market.meta["reconstruct_before"])
        or stop > market.stop
        or not (market.five.seen >= stop).any()
    ):
        raise ValueError("Use full session windows with earlier models and complete follow-up")
    policies = compare.policies(models[2])
    screen = Screen(market)
    results = []
    for t in range(start, stop, grade.SESSION):
        end = t + grade.SESSION
        rows = (r for u in range(t + 30, t + HOUR, STEP) for r in screen.rows(u))
        frame = pd.DataFrame.from_records(rows, columns=FIELDS)
        table = compare.day_scores(market, models, frame, [CAPITAL], SLOTS)[CAPITAL]
        menus, offered = replay.group(frame, table, policies)
        books = replay.accounts(market, end, CAPITAL, SLOTS, ["g0b", "10"], policies)
        grade._run(books, market, menus, offered, t, end, end, {})
        arms = {}
        for (setting, policy), wallet in books.items():
            arms.setdefault(setting, {})[policy] = grade.single_session(wallet, market, t, end)
        record = {
            "start": t,
            "end": end,
            "nonempty_menus": len(menus),
            "eligible_quotes": len(frame),
            "on_time_bars": sum(
                int(0 < market.five.seen[market.five.index(u)] < u + STEP + 30)
                for u in range(t, end, STEP)
            ),
            "results": arms,
        }
        results.append(record)
        print(t, {k: v["gp"] for k, v in arms["g0b"].items()}, flush=True)
    return results


def board(market, models, at):
    """Select all baselines and challengers before the first eligible interval."""
    positions = market.five.known(at, 6 * HOUR)
    if not len(positions) or at - market.five.start - int(positions[-1]) * STEP > STALE:
        raise ValueError("Market is too stale for this issue")
    frame = pd.DataFrame.from_records(Screen(market).rows(at), columns=FIELDS)
    table = compare.day_scores(market, models, frame, [CAPITAL], SLOTS)[CAPITAL]
    baseline = selection.baseline(frame, CAPITAL, SLOTS, set(), {})
    picks = {"native": [asdict(o) for o in baseline]}
    for policy in compare.policies(models[2])[1:]:
        orders = selection.choose(table, CAPITAL, SLOTS, set(), {}, policy)
        picks[policy] = [asdict(o) for o in orders]
    return picks


def issue(source, at, out):
    now = int(time.time())
    if at <= now or at % STEP:
        raise ValueError("A board requires a future five-minute boundary")
    with open_snapshot(source, market_only=True) as db:
        last = db.execute("SELECT max(fetched_at) FROM fetch_log").fetchone()[0]
        catalogue = db.execute("SELECT max(updated_at) FROM items").fetchone()[0]
    if not last or not catalogue or max(last, catalogue) > now:
        raise ValueError("Use a dated checkpoint before issue")
    models, hashes = bundled()
    record = {
        "at": at,
        "inputs_through": max(last, catalogue),
        "snapshot": digest(source),
        "models": hashes,
        "capital": CAPITAL,
        "slots": SLOTS,
        "picks": board(Market(source, as_of=at), models, at),
        "generated_at": int(time.time()),
    }
    seal(out, record, deadline=at, clock=time.time)


def settle(market, record):
    """Hold only the issued board for two hours, with the original manager."""
    at = record["at"]
    end = at + HORIZON
    _, hashes = bundled()
    if (
        at % STEP
        or not record["inputs_through"] <= record["generated_at"] < at
        or record["snapshot"] not in market.meta["sources"]
        or record["models"] != hashes
        or record["capital"] != CAPITAL
        or record["slots"] != SLOTS
        or set(record["picks"]) != set(compare.policies(hashes))
        or market.meta["reconstruct_before"] > at
        or market.stop < end
        or not (market.five.seen >= end).any()
    ):
        raise ValueError("Missing or incompatible original forecast or follow-up")
    factory = managed.wrapper(market, end)
    results = {}
    for key, picks in record["picks"].items():
        account = factory(CAPITAL, SLOTS, "g0b")
        orders = [selection.Offer(**s) for s in picks]
        if any(o.family != selection.family(o.item_id) for o in orders):
            raise ValueError("Inconsistent buy-limit family")
        account.place(at, orders)
        for t in range(at + STEP, end + STEP, STEP):
            account.advance(market, t + 30)
            account.equity(market, t + 30)
        results[key] = grade.single_session(account, market, at, end)
    return {"start": at, "end": end, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    test = commands.add_parser("sessions")
    test.add_argument("--start", type=instant, required=True)
    test.add_argument("--stop", type=instant, required=True)
    new = commands.add_parser("issue")
    new.add_argument("--at", type=instant, required=True)
    mark = commands.add_parser("settle")
    mark.add_argument("--receipt", type=Path, required=True)
    mark.add_argument("--sha256", required=True)
    for p in (new, test, mark):
        p.add_argument("source", type=Path)
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("Choose a fresh JSON result")
    if args.command == "issue":
        issue(args.source, args.at, args.out)
    else:
        market = Market(args.source)
        result = {
            "market": digest(args.source / "manifest.json"),
            "capital": CAPITAL,
            "slots": SLOTS,
        }
        if args.command == "sessions":
            models, hashes = bundled()
            result.update(models=hashes, sessions=sessions(market, models, args.start, args.stop))
        else:
            if digest(args.receipt) != args.sha256:
                parser.error("Forecast differs from the pre-issue hash")
            result.update(
                receipt=args.sha256, **settle(market, json.loads(args.receipt.read_bytes()))
            )
        seal(args.out, result)
    print(digest(args.out))


if __name__ == "__main__":
    main()
