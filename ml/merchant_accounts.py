"""Carry capital, existing stock and item limits across dates when testing training lengths."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.merchant import replay
from ml.merchant_agreement import POLICIES, REFERENCE
from ml.merchant_agreement import replay as agreement
from ml.merchant_groups import model
from ml.merchant_groups.report import PERIODS, SCALES
from ml.merchant_training import replay as training
from ml.ranker_refit_build import write_json
from ml.roundtrip import grade, managed
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest, midnight
from ml.roundtrip.quotes import path_for, read_day

SLOTS = 8
TERMS = ("ts", "item_id", "family", "buy_limit", "bid", "ask", "unit_profit", "qty", "cost")
CAPITALS = {"early": (100_000_000,), "final": (100_000_000, 14_000_000, 250_000_000)}


def verify_actions(actions, original):
    """Compare every term to the stored resale panel before letting an account choose."""
    if actions.empty or original.empty:
        raise ValueError("This comparison needs full active dates")
    pd.testing.assert_frame_equal(
        actions[list(TERMS)], original[list(TERMS)], check_exact=True, check_dtype=False
    )
    a = actions[REFERENCE].to_numpy(dtype=float)
    b = original["repriced"].to_numpy(dtype=float)
    if not np.allclose(a, b, atol=1e-8, rtol=1e-12):
        raise ValueError("The original resale scores changed")
    return float(np.max(np.abs(a - b)))


def daily_scores(market, frame, base, models, capital):
    """Only the account's original stake limit changes with starting capital."""
    parts = []
    for _, piece in frame.groupby(frame.ts // (2 * HOUR), sort=True):
        actions, data = model.candidates(market, piece, base, capital, SLOTS)
        if actions.empty:
            continue
        spread = (actions.qty * actions.unit_profit).to_numpy()
        rates = training.scores(models, data, spread, actions.cost.to_numpy())
        parts.append(pd.concat([actions, agreement.combine(rates)], axis=1))
    if not parts:
        raise ValueError("Missing daily orders")
    return pd.concat(parts, ignore_index=True)


def load_day(market, day, proof, quotes, original, cache, base, models):
    source, old, target = (path_for(folder, day) for folder in (quotes, original, cache))
    meta = json.loads(old.with_suffix(".json").read_bytes())
    if (
        meta["models"]["resale"] != proof["models"]["reference"]
        or meta["market"] != proof["market"]
        or meta["quotes"] != digest(source)
        or meta["scores"] != digest(old)
        or meta["capital"] != proof["capital"]
        or meta["slots"] != SLOTS
    ):
        raise ValueError("Use the original scored menus at the same bankroll")
    inputs = {**proof, "reference": digest(old.with_suffix(".json"))}
    frame = read_day(source, day, STEP)
    marker = target.with_suffix(".json")
    if not marker.exists():
        actions = daily_scores(market, frame, base, models, proof["capital"])
        tmp = target.with_suffix(".partial")
        actions.to_parquet(tmp, index=False)
        tmp.replace(target)
    actions = pd.read_parquet(target)
    differences = verify_actions(actions, pd.read_parquet(old, columns=[*TERMS, "repriced"]))
    recorded = dict(
        inputs=inputs, scores=digest(target), actions=len(actions), maximum_difference=differences
    )
    if marker.exists():
        if json.loads(marker.read_bytes()) != recorded:
            raise ValueError("Different inputs for a saved comparison")
    else:
        write_json(marker, recorded)
    return replay.group(frame, actions, POLICIES), recorded


def roll(books, history, market, menus, offers, start, end, stop, sessions):
    grade._run(books, market, menus, offers, start, end, stop, {})
    for key, book in books.items():
        state = book.equity(market, end + 30)
        if state["gp"] != sum(state["by_item"].values()):
            raise ValueError("Unreconciled wallet")
        history[key].append({**state, "drawdown": book.drawdown})
        if sessions:
            # Managed.result counts both closed and outstanding offers exactly once.
            # A continuous book is finalized only after its last day.
            finished = book.result([state])
            for name in ("bids", "raised", "bought_gp", "filled_bids"):
                history[key][-1][name] = finished[name]


def results(books, history, market, stop, sessions):
    table = {}
    for key, records in history.items():
        mode, policy = key
        if sessions:
            row = grade._session_summary(records, SLOTS)
            row["session_gp"] = [s["gp"] for s in records]
            row["session_realized"] = [s["realized"] for s in records]
            row["session_occupied_s"] = [s["occupied_s"] for s in records]
            row["daily_occupied_s"] = (
                np.array(row["session_occupied_s"])
                .reshape(-1, DAY // grade.SESSION)
                .sum(axis=1)
                .tolist()
            )
            row["worst_gp"] = min(row["session_gp"])
            row["drawdown"] = max(s["drawdown"] for s in records)
            for field in ("bids", "raised", "bought_gp", "filled_bids"):
                row["session_" + field] = [s[field] for s in records]
                row[field] = sum(row["session_" + field])
        else:
            book = books[key]
            row = book.result(records)
            row["daily_occupied_s"] = np.diff([0, *(s["occupied_s"] for s in records)]).tolist()
            row["closing_sale"] = grade.closing_sale(market, book, stop)
        if (
            sum(row["daily_occupied_s"]) != row["occupied_s"]
            or any(t < 0 or t > SLOTS * DAY for t in row["daily_occupied_s"])
            or row["filled_bids"] > row["bids"]
            or row["raised"] > row["bids"]
            or (row["occupied_s"] > 0 and not row["bids"])
            or bool(row["filled_bids"]) != bool(row["bought_gp"])
        ):
            raise ValueError("Check finalized bid counts and occupied time")
        if sum(row["by_item"].values()) != row["gp"] or sum(row["daily_gp"]) != row["gp"]:
            raise ValueError("Terminal cash and attribution disagree")
        table.setdefault(mode, {})[policy] = row
    for group in table.values():
        for row in group.values():
            row["vs_reference"] = replay.paired(row, group[REFERENCE])
        for row in group.values():
            del row["by_item"]
    return table


def original_accounts(trials, controls, proof, records):
    """Require every published base metric for both schedules and all three scales."""
    matched = set()
    for path in controls:
        old = json.loads(path.read_bytes())
        if (
            any(old[k] != proof[k] for k in ("capital", "start", "stop", "market", "slots"))
            or old["models"]["resale"] != proof["models"]["reference"]
            or old["scores"] != {day: r["inputs"]["reference"] for day, r in records.items()}
        ):
            raise ValueError("Different account or execution input")
        label = "sessions" if old["sessions"] else "continuous"
        for mode, group in old["results"].items():
            if mode not in SCALES:
                continue
            row = trials[label][mode][REFERENCE]
            same = {k: v for k, v in group["repriced"].items() if not k.startswith("vs_")}
            if (label, mode) in matched or any(row[k] != v for k, v in same.items()):
                raise ValueError(f"Original result changed in {label} at {mode}")
            matched.add((label, mode))
    if matched != {(label, mode) for label in trials for mode in SCALES}:
        raise ValueError("Incomplete coverage of the controls")
    return len(matched)


def run(args):
    start, stop = map(midnight, PERIODS[args.period])
    market = Market(args.tape)
    base, models, checks, sample = agreement.load(args.reference, args.models)
    if (
        args.capital not in CAPITALS[args.period]
        or max(market.meta["reconstruct_before"], base["fit"]["cutoff"]) > start
        or stop > market.stop
        or not (market.five.seen >= stop).any()
    ):
        raise ValueError("Use a supported bankroll and complete test after training")
    proof = dict(
        market=digest(args.tape / "manifest.json"),
        start=start,
        stop=stop,
        capital=args.capital,
        slots=SLOTS,
        models=checks,
        sample=sample,
        code=digest(Path(__file__)),
    )
    args.cache.mkdir(exist_ok=True, parents=True)
    factory = managed.wrapper(market, stop)

    def empty():
        return {(m, k): factory(args.capital, SLOTS, m) for m in SCALES for k in POLICIES}

    continuous = empty()
    long = {k: [] for k in continuous}
    short = {k: [] for k in continuous}
    records = {}
    for day in range(start, stop, DAY):
        pair, meta = load_day(
            market, day, proof, args.quotes, args.original, args.cache, base, models
        )
        key = path_for(args.original, day).with_suffix(".json").name
        records[key] = meta
        print(key, meta["actions"], meta["maximum_difference"], flush=True)
        roll(continuous, long, market, *pair, day, day + DAY, stop, False)
        for t in range(day, day + DAY, grade.SESSION):
            end = t + grade.SESSION
            roll(empty(), short, market, *pair, t, end, end, True)
    trials = {
        "continuous": results(continuous, long, market, stop, False),
        "sessions": results({}, short, market, stop, True),
    }
    count = original_accounts(trials, args.controls, proof, records)
    return dict(
        **proof,
        controls_matched=count,
        controls=[digest(p) for p in args.controls],
        panels=records,
        results=trials,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=tuple(PERIODS))
    for name in ("tape", "quotes", "reference", "models", "original", "cache", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--capital", type=int, required=True)
    parser.add_argument("--controls", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Provide a new JSON result")
    write_json(args.out, run(args))
