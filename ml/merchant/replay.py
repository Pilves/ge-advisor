"""Reconcile each strategy against the same starting wallet and clock.

The paper account, repricing rules, custody, settlement and closing marks come from
the frozen study. Only the ranking columns of its input menus have changed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.merchant.compare import ARMS, policies
from ml.ranker_refit_build import write_json
from ml.roundtrip import grade, managed
from ml.roundtrip.market import DAY, STEP, Market, digest, midnight
from ml.roundtrip.quotes import path_for, read_day
from ml.roundtrip.wallet import Wallet


def accounts(market, stop, capital, slots, settings, arms=ARMS):
    if not settings or len(set(settings)) != len(settings) or len(set(arms)) != len(arms):
        raise ValueError("Choose distinct settings and arms")
    result = {}
    for mode in settings:
        if mode in ("g0b", "0.5", "1.0"):
            factory, scale = managed.wrapper(market, stop), mode
        else:
            factory, scale = Wallet, int(mode)
        for arm in arms:
            result[str(mode), arm] = factory(capital, slots, scale)
    return result


def group(frame, actions, arms=ARMS):
    """No pooling across issue times when an order is actually chosen."""
    if not actions.empty:
        required = list(set(arms) - {"native"})
        if (
            actions.duplicated(["ts", "item_id", "qty"]).any()
            or not actions.ts.isin(frame.ts).all()
            or not np.isfinite(actions[required].to_numpy(dtype=float)).all()
            or not (actions.cost == actions.bid * actions.qty).all()
            or not actions.qty.between(2, actions.buy_limit).all()
        ):
            raise ValueError("Invalid action table")
    return dict(iter(frame.groupby("ts", sort=False))), dict(
        iter(actions.groupby("ts", sort=False))
    )


def paired(first, other):
    delta = grade.contrast(first, other)
    if "session_gp" in first:
        a, b = np.array(first["session_gp"]), np.array(other["session_gp"])
        diff = a - b
        delta.update(
            session_wins=int((diff > 0).sum()),
            ties=int((diff == 0).sum()),
            median_session_delta=float(np.median(diff)),
            without_best_session_gp=int(diff.sum() - max(0, diff.max())),
        )
    return delta


def summary(books, history, market, stop, slots, sessions):
    results = {}
    for key, wallet in books.items():
        mode, arm = key
        records = history[key]
        if sessions:
            record = grade._session_summary(records, slots)
            record["session_gp"] = [s["gp"] for s in records]
            record["session_realized"] = [s["realized"] for s in records]
            record["worst_gp"] = min(record["session_gp"])
        else:
            record = wallet.result(records)
            record["closing_sale"] = grade.closing_sale(market, wallet, stop)
        if (
            sum(record["daily_gp"]) != record["gp"]
            or sum(record["by_item"].values()) != record["gp"]
        ):
            raise ValueError("Terminal cash and attribution disagree")
        results.setdefault(mode, {})[arm] = record
    for arms in results.values():
        for arm, rec in arms.items():
            for control in (
                "priority",
                "native",
                "public_priority",
                "public",
                "combined_market",
                "resting",
                "memory",
                "memory_market",
            ):
                if control != arm and control in arms:
                    rec["vs_" + control] = paired(rec, arms[control])
        for rec in arms.values():
            del rec["by_item"]
    return results


def run(tape, quotes, actions, start, stop, capital, slots, settings, *, sessions):
    """A continuous account or independent three-hour accounts with one entry hour."""
    market = Market(tape)
    signature = digest(tape / "manifest.json")
    if (
        start < market.meta["reconstruct_before"]
        or start % DAY
        or stop % DAY
        or stop <= start
        or stop > market.stop
        or not (market.five.seen >= stop).any()
    ):
        raise ValueError("Use full dated days with sufficient follow-up")
    assets = json.loads(path_for(actions, start).with_suffix(".json").read_bytes())["models"]
    arms = policies(assets)
    books = accounts(market, stop, capital, slots, settings, arms)
    history = {key: [] for key in books}
    manifests = {}
    for day in range(start, stop, DAY):
        source, table = path_for(quotes, day), path_for(actions, day)
        path = table.with_suffix(".json")
        meta = json.loads(path.read_bytes())
        manifests[path.name] = digest(path)
        if meta != {
            "models": assets,
            "capital": capital,
            "slots": slots,
            "market": signature,
            "quotes": digest(source),
            "scores": digest(table),
        }:
            raise ValueError("Unmatched score file")
        menus, offered = group(read_day(source, day, STEP), pd.read_parquet(table), arms)
        width = grade.SESSION if sessions else DAY
        for t in range(day, day + DAY, width):
            if sessions:
                books = accounts(market, stop, capital, slots, settings, arms)
            end = t + width
            grade._run(books, market, menus, offered, t, end, end if sessions else stop, {})
            for key, wallet in books.items():
                state = wallet.equity(market, end + 30)
                history[key].append({**state, "drawdown": wallet.drawdown})
        print(source.name, flush=True)
    return {
        "models": assets,
        "market": signature,
        "scores": manifests,
        "start": start,
        "stop": stop,
        "capital": capital,
        "slots": slots,
        "sessions": sessions,
        "results": summary(books, history, market, stop, slots, sessions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True)
    parser.add_argument("--capital", type=int, required=True)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--settings", nargs="+", default=["g0b", "10"])
    parser.add_argument("--sessions", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON result")
    report = run(
        args.market,
        args.quotes,
        args.actions,
        args.start,
        args.stop,
        args.capital,
        args.slots,
        args.settings,
        sessions=args.sessions,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)


if __name__ == "__main__":
    main()
