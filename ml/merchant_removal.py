"""Reallocate money and slots after excluding one item from every historical entry menu."""

import argparse
import json
from pathlib import Path

from ml.merchant import replay as boards
from ml.merchant_agreement import POLICIES, REFERENCE, replay
from ml.merchant_groups.replay import quote_day, simulate
from ml.merchant_groups.report import PERIODS
from ml.ranker_refit_build import write_json
from ml.roundtrip import grade, managed
from ml.roundtrip.market import DAY, HOUR, Market, digest, midnight
from ml.roundtrip.quotes import Screen


def remove(actions, item):
    """Keep the original ordering and every score on all other candidate quantities."""
    if type(item) is not int or item <= 0:
        raise ValueError("Expected a positive item number")
    if actions.empty:
        return actions
    return actions.loc[actions.item_id != item].reset_index(drop=True)


def recorded(accounts):
    """Use the same item keys in the in-memory simulation and the original JSON receipt."""
    out = {}
    for label, book in accounts.items():
        items = {str(k): v for k, v in book["by_item"].items()}
        if len(items) != len(book["by_item"]):
            raise ValueError("Duplicate item identifiers")
        out[label] = dict(book, by_item=items)
    return out


def compare(original, replacement, item):
    if str(item) in replacement["by_item"]:
        raise ValueError("Excluded item remained in the account")
    for book in (original, replacement):
        if (
            sum(book["by_item"].values()) != book["gp"]
            or book["gp"] != book["realized"] + book["marked"] - book["basis"]
            or book["gp"] != book["cash"] + book["escrow"] + book["marked"] - 100_000_000
            or not 0 <= book["marked"] <= book["basis"]
        ):
            raise ValueError("Account totals do not reconcile")
    amount = original["by_item"].get(str(item), 0)
    remainder = original["gp"] - amount
    return dict(
        gp=original["gp"],
        contribution=amount,
        other_gp=remainder,
        reallocated_gp=replacement["gp"],
        replacement_effect=replacement["gp"] - remainder,
        occupied_s=replacement["occupied_s"],
        basis=replacement["basis"],
        bids=replacement["bids"],
        bought_gp=replacement["bought_gp"],
        changed=int(original != replacement),
    )


def aggregate(records):
    table = {}
    for name in POLICIES:
        rows = [s["results"][name] for s in records]
        totals = {k: sum(row[k] for row in rows) for k in rows[0]}
        deltas = [
            s["results"][name]["reallocated_gp"] - s["results"][REFERENCE]["reallocated_gp"]
            for s in records
        ]
        totals.update(
            gap=sum(deltas),
            wins=sum(d > 0 for d in deltas),
            ties=deltas.count(0),
            losing_starts=sum(row["reallocated_gp"] < 0 for row in rows),
        )
        table[name] = totals
    return table


def run(tape, quotes, reference, models, trial, period, item):
    base, fitted, checks, sample = replay.load(reference, models)
    saved = json.loads(trial.read_bytes())
    start, stop = map(midnight, PERIODS[period])
    market = Market(tape)
    if (
        saved["models"] != checks
        or saved["sample"] != sample
        or saved["market"] != digest(tape / "manifest.json")
        or (saved["start"], saved["stop"]) != (start, stop)
        or [s["start"] for s in saved["sessions"]] != list(range(start, stop, grade.SESSION))
        or (saved["capital"], saved["slots"]) != (100_000_000, 8)
    ):
        raise ValueError("Use the original six-policy historical comparison")
    factory = managed.wrapper(market, stop)
    screen = Screen(market)
    records = []
    for day in range(start, stop, DAY):
        starts = range(day, day + DAY, grade.SESSION)
        frame, source = quote_day(market, screen, quotes, day, starts, base)
        if saved["panels"][str(day)] != source:
            raise ValueError("Quote panel changed")
        actions = replay.table(market, frame, base, fitted)
        kept = remove(actions, item)
        all_menus = boards.group(frame, actions, POLICIES)
        fewer = boards.group(frame, kept, POLICIES)
        for t in starts:
            expected = saved["sessions"][len(records)]
            original = recorded(simulate(market, factory, *all_menus, t, POLICIES, ("g0b",))["g0b"])
            if original != expected["results"]["g0b"]:
                raise ValueError("Unmodified session differs from its original outcome")
            changed = recorded(simulate(market, factory, *fewer, t, POLICIES, ("g0b",))["g0b"])
            removed = int(((actions.item_id == item) & actions.ts.between(t, t + HOUR - 1)).sum())
            if not removed and original != changed:
                raise ValueError("Account changed with identical entry choices")
            result = {k: compare(original[k], changed[k], item) for k in POLICIES}
            records.append(dict(start=t, removed=removed, results=result))
        print(day, len(records), flush=True)
    return dict(
        item=item,
        period=period,
        market=saved["market"],
        control=digest(trial),
        source=digest(Path(__file__)),
        accounts=len(records) * len(POLICIES),
        totals=aggregate(records),
        sessions=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("tape", "quotes", "reference", "models", "trial", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--period", choices=tuple(PERIODS), required=True)
    parser.add_argument("--item", type=int, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON result")
    result = run(
        args.tape, args.quotes, args.reference, args.models, args.trial, args.period, args.item
    )
    write_json(args.out, result)
