"""Run rule-only and trained rankings inside identical active-session wallets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.merchant import replay
from ml.merchant_rules import POLICIES, SLOTS, compare, formula
from ml.ranker_refit_build import write_json
from ml.roundtrip import grade, managed
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest, midnight
from ml.roundtrip.quotes import FIELDS, Screen, path_for, read_day
from ml.roundtrip.wallet import Wallet

MODES = ("g0b", "0.5", "1.0", "10")
COLUMNS = tuple(p for p in POLICIES if p != "frequency")
DATES = {"early": ("2026-11-26", "2026-12-02"), "final": ("2026-12-02", "2026-12-12")}
FIELDS_COUNTED = ("bids", "raised", "bought_gp", "filled_bids")


def read(path):
    return json.loads(path.read_bytes())


def factory(market, stop, capital, modes):
    if not modes or not set(modes) <= set(MODES) or len(modes) != len(set(modes)):
        raise ValueError("Check simulation modes")
    manager = managed.wrapper(market, stop) if "g0b" in modes or set(modes) != {"10"} else None

    def empty():
        return {
            (mode, arm): Wallet(capital, SLOTS, 10)
            if mode == "10"
            else manager(capital, SLOTS, mode)
            for mode in modes
            for arm in POLICIES
        }

    return empty


def windows(start, stop):
    if (stop - start) % grade.SESSION or start >= stop or start % grade.SESSION:
        raise ValueError("Expected complete aligned sessions")
    return range(start, stop, grade.SESSION)


def short(books, market, menus, offers, at, frequency):
    end = at + grade.SESSION
    grade._run(books, market, menus, offers, at, end, end, frequency)
    out = {}
    for key, book in books.items():
        state = book.equity(market, end + 30)
        row = grade.single_session(book, market, at, end)
        if sum(state["by_item"].values()) != row["gp"] or row["bids"] < row["filled_bids"]:
            raise ValueError("Check final holdings or bid counts")
        out[key] = {**row, "by_item": state["by_item"]}
    return out


def session_stats(records):
    row = grade._session_summary(records, SLOTS)
    for k in ("gp", "realized", "occupied_s", "basis", "cash", "drawdown", *FIELDS_COUNTED):
        row["session_" + k] = [s.get(k, 0) for s in records]
    row["worst_gp"] = min(row["session_gp"])
    row["drawdown"] = max(row["session_drawdown"])
    for k in FIELDS_COUNTED:
        row[k] = sum(row["session_" + k])
    return row


def results(history, market, stop, continuous=None):
    rows = {}
    for (mode, policy), records in history.items():
        if continuous is None:
            row = session_stats(records)
            occupied = (
                np.array(row["session_occupied_s"]).reshape(-1, DAY // grade.SESSION).sum(axis=1)
            )
        else:
            book = continuous[mode, policy]
            row = book.result(records)
            row["closing_sale"] = grade.closing_sale(market, book, stop)
            occupied = np.diff([0, *(s["occupied_s"] for s in records)])
        row["daily_occupied_s"] = occupied.tolist()
        if (
            row["gp"] != sum(row["daily_gp"])
            or row["gp"] != sum(row["by_item"].values())
            or sum(occupied) != row["occupied_s"]
            or (occupied < 0).any()
            or (occupied > SLOTS * DAY).any()
            or row["bids"] < row["filled_bids"]
            or (row["occupied_s"] and not row["bids"])
        ):
            raise ValueError("Invalid cash, inventory, counts or occupancy reconciliation")
        rows.setdefault(mode, {})[policy] = row
    for group in rows.values():
        for row in group.values():
            for policy in ("native", "repriced", "public"):
                row["vs_" + policy] = replay.paired(row, group[policy])
        for row in group.values():
            del row["by_item"]
    return rows


def load_day(market, day, proof, quotes, original, cache):
    source, old, target = (path_for(folder, day) for folder in (quotes, original, cache))
    reference = old.with_suffix(".json")
    meta = read(reference)
    if (
        any(meta["models"][k] != v for k, v in proof["models"].items())
        or meta["market"] != proof["market"]
        or meta["quotes"] != digest(source)
        or meta["scores"] != digest(old)
        or meta["capital"] != proof["capital"]
        or meta["slots"] != SLOTS
    ):
        raise ValueError("Expected the original score panel for the same orders")
    frame = read_day(source, day, STEP)
    marker = target.with_suffix(".json")
    if not marker.exists():
        actions = formula.ranked(market, frame, proof["capital"])
        tmp = target.with_suffix(".partial")
        actions.to_parquet(tmp, index=False)
        tmp.replace(target)
    actions = pd.read_parquet(target)
    receipt = dict(
        source=digest(reference),
        algorithm=digest(Path(formula.__file__)),
        scores=digest(target),
        rows=len(actions),
    )
    if marker.exists() and read(marker) != receipt:
        raise ValueError("Stale formula scores")
    controls = pd.read_parquet(old, columns=[*formula.TERMS, "rule", "public", "repriced"])
    compare.attach(actions, controls)
    if not marker.exists():
        write_json(marker, receipt)
    return replay.group(frame, actions, COLUMNS), receipt


def verify(trials, controls, proof, records):
    matched = set()
    for path in controls:
        old = read(path)
        if (
            any(old[k] != proof[k] for k in ("capital", "start", "stop", "market", "slots"))
            or any(old["models"][k] != v for k, v in proof["models"].items())
            or old["scores"] != {k: v["source"] for k, v in records.items()}
        ):
            raise ValueError("Different execution inputs")
        label = "sessions" if old["sessions"] else "continuous"
        for mode, group in old["results"].items():
            if mode not in trials[label]:
                continue
            for policy in compare.CONTROLS:
                check = (label, mode, policy)
                ours = trials[label][mode][policy]
                for k, v in group[policy].items():
                    if not k.startswith("vs_") and ours[k] != v:
                        raise ValueError(f"{check} differs in {k}")
                if check in matched:
                    raise ValueError("Duplicate comparison")
                matched.add(check)
    if matched != {(k, m, p) for k, v in trials.items() for m in v for p in compare.CONTROLS}:
        raise ValueError("A published control is missing")
    return len(matched)


def historical(args):
    start, stop = map(midnight, DATES[args.phase])
    market = Market(args.tape)
    modes = MODES if args.capital == 100_000_000 else ("g0b",)
    proof = dict(
        start=start,
        stop=stop,
        slots=SLOTS,
        capital=args.capital,
        market=digest(args.tape / "manifest.json"),
        models=dict(reference=digest(args.public), resale=digest(args.repriced)),
    )
    frequency = compare.frequency(read(args.public))
    make = factory(market, stop, args.capital, modes)
    continuous = make()
    daily = {k: [] for k in continuous}
    short_runs = {k: [] for k in continuous}
    args.cache.mkdir(parents=True, exist_ok=True)
    records = {}
    for day in range(start, stop, DAY):
        (menus, offers), proof_day = load_day(
            market, day, proof, args.quotes, args.original, args.cache
        )
        end = day + DAY
        name = path_for(args.cache, day).with_suffix(".json").name
        records[name] = proof_day
        for at in windows(day, end):
            for key, row in short(make(), market, menus, offers, at, frequency).items():
                short_runs[key].append(row)
        grade._run(continuous, market, menus, offers, day, end, stop, frequency)
        for key, book in continuous.items():
            daily[key].append(book.equity(market, end + 30))
        print(name, proof_day["rows"], flush=True)
        del menus, offers
    trials = dict(
        sessions=results(short_runs, market, stop),
        continuous=results(daily, market, stop, continuous),
    )
    checked = verify(trials, args.controls, proof, records)
    write_json(args.out, dict(**proof, records=records, results=trials, checked=checked))
    print("Matching published controls", checked, flush=True)


def prospective(tape, start, stop, public, repriced, capital, quotes=None):
    """Issue only one hour of opportunities for each fresh three-hour test."""
    market = Market(tape)
    if start < market.start or stop > market.stop:
        raise ValueError("Missing complete market window")
    make = factory(market, stop, capital, ("g0b", "10"))
    model, other = read(public), read(repriced)
    frequency = compare.frequency(model)
    reader = Screen(market)
    all_rows = []
    for at in windows(start, stop):
        if quotes is None:
            frame = pd.DataFrame.from_records(
                [r for t in range(at + 30, at + HOUR, STEP) for r in reader.rows(t)], columns=FIELDS
            )
        else:
            frame = quotes.loc[(quotes.ts >= at) & (quotes.ts < at + HOUR)].reset_index(drop=True)
        actions = compare.direct(market, frame, capital, model, other)
        menus, offers = replay.group(frame, actions, COLUMNS)
        for (mode, policy), row in short(make(), market, menus, offers, at, frequency).items():
            all_rows.append(
                dict(
                    at=at, mode=mode, policy=policy, quotes=len(frame), actions=len(actions), **row
                )
            )
        print(at, len(frame), len(actions), flush=True)
    return dict(
        start=start,
        stop=stop,
        capital=capital,
        slots=SLOTS,
        market=digest(tape / "manifest.json"),
        models=dict(reference=digest(public), resale=digest(repriced)),
        rows=all_rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=DATES)
    for k in ("tape", "quotes", "public", "repriced", "original", "cache", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument(
        "--capital", required=True, type=int, choices=(14_000_000, 100_000_000, 250_000_000)
    )
    parser.add_argument("--controls", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose an unused output path")
    historical(args)


if __name__ == "__main__":
    main()
