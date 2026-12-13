"""Use the same reference engine for four combinations of older and newer information."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.merchant import memory, replay
from ml.merchant_groups import model
from ml.merchant_groups.replay import CAPITAL, SLOTS, quote_day, simulate
from ml.merchant_refresh import POLICIES
from ml.merchant_refresh.fit import SCHEMA
from ml.ranker_refit_build import write_json
from ml.resale import model as resale
from ml.roundtrip import grade, managed
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest
from ml.roundtrip.quotes import Screen


def load(reference, refreshed):
    base = json.loads(reference.read_bytes())
    later = json.loads(refreshed.read_bytes())
    checks = {"reference": digest(reference), "newer": digest(refreshed)}
    resale.validate(base)
    if later.get("schema") == resale.SCHEMA:
        # A published later control is the second historical refit.
        resale.validate(later)
        if (
            later["sources"]["market"] != base["sources"]["market"]
            or not base["sources"]["panels"].items() < later["sources"]["panels"].items()
        ):
            raise ValueError("The later model must extend the earlier panel set")
        later = {**later, "heads": later["heads"]["repriced"]}
    elif (
        later.get("schema") != SCHEMA
        or later["provenance"]["reference"] != checks["reference"]
        or later["fit"]["previous"] != base["fit"]["cutoff"]
        or later["fit"]["new"] != later["fit"]["orders"] - base["fit"]["orders"]
    ):
        raise ValueError("Unexpected update or wrong reference")
    meta = later["fit"]
    if (
        later["features"] != base["features"]
        or not later["memory"]
        or meta["scales"] != base["fit"]["scales"]
        or meta["horizon"] != base["fit"]["horizon"]
        or meta["orders"] <= base["fit"]["orders"]
        or not base["fit"]["cutoff"] <= meta["last_issue"] < meta["last_receipt"] < meta["cutoff"]
        or meta["last_issue"] + meta["horizon"] >= meta["cutoff"]
    ):
        raise ValueError("The additional training period must have ended")
    for head in (later["heads"], base["heads"]["repriced"]):
        if set(head) != set(resale.BOUNDS) or any(len(h["trees"]) != 110 for h in head.values()):
            raise ValueError("Both fits must use 110 rounds on all four targets")
    return base, later, checks


def estimator(base, later, variant):
    """Adapt only the repriced ranking branch. Enforce the newer cutoff on every arm."""
    if variant not in POLICIES:
        raise ValueError("Unknown combination of trees and item history")
    trees = later["heads"] if variant in ("trees", "both") else base["heads"]["repriced"]
    table = later["memory"] if variant in ("table", "both") else base["memory"]
    return {
        **base,
        "variant": "repriced",
        "fit": later["fit"],
        "memory": table,
        "heads": {**base["heads"], "repriced": trees},
    }


def scores(base, later, actions, design):
    if (actions.ts < later["fit"]["cutoff"]).any():
        raise ValueError("The comparison cannot precede the new cutoff")
    if not actions.index.equals(design.index) or tuple(design) != resale.FIELDS:
        raise ValueError("Misaligned features")
    spread = actions.qty.to_numpy() * actions.unit_profit.to_numpy()
    costs = actions.cost.to_numpy()
    updated = design.copy()
    updated[list(memory.FIELDS)] = memory.lookup(later["memory"], actions.item_id).to_numpy()
    result = {}
    for name in POLICIES:
        candidate = estimator(base, later, name)
        fields = updated if name in ("table", "both") else design
        head = {"features": candidate["features"], "heads": candidate["heads"]["repriced"]}
        gp, hours, pending = model.terms(head, fields, spread, costs)
        result[name] = gp / (hours + 0.25 * pending)
    result = pd.DataFrame(result, index=actions.index)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Nonfinite ranking")
    return result


def run(tape, quotes, start, stop, base, later, checks, scales):
    market = Market(tape)
    signature = digest(tape / "manifest.json")
    if quotes and json.loads((quotes / "quotes.json").read_bytes()) != {
        "market": signature,
        "stride": STEP,
    }:
        raise ValueError("Unmatched price panel")
    if (
        start % grade.SESSION
        or stop % grade.SESSION
        or not max(market.meta["reconstruct_before"], later["fit"]["cutoff"])
        <= start
        < stop
        <= market.stop
        or not (market.five.seen >= stop).any()
        or not scales
        or len(set(scales)) != len(scales)
    ):
        raise ValueError("Use full three-hour sessions after both fits")
    factory = managed.wrapper(market, stop)
    screen = Screen(market)
    manifests, sessions = {}, []
    for day in range(start // DAY * DAY, stop, DAY):
        starts = range(max(day, start), min(day + DAY, stop), grade.SESSION)
        frame, source = quote_day(market, screen, quotes, day, starts, base)
        manifests[day] = source
        actions, data = model.candidates(market, frame, base, CAPITAL, SLOTS)
        if not actions.empty:
            values = scores(base, later, actions, data)
            actions = pd.concat([actions, values], axis=1)
        menus, offers = replay.group(frame, actions, POLICIES)
        for t in starts:
            result = simulate(market, factory, menus, offers, t, POLICIES, scales)
            sessions.append(
                dict(
                    start=t,
                    stop=t + grade.SESSION,
                    results=result,
                    quotes=int(frame.ts.between(t, t + HOUR - 1).sum()),
                    actions=int(actions.ts.between(t, t + HOUR - 1).sum()),
                    on_time_bars=sum(
                        int(0 < market.five.seen[market.five.index(u)] < u + STEP + 30)
                        for u in range(t, t + grade.SESSION, STEP)
                    ),
                )
            )
            print(t, sessions[-1]["actions"], flush=True)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--newer", type=Path, required=True)
    parser.add_argument("--quotes", type=Path)
    parser.add_argument("--start", type=instant, required=True)
    parser.add_argument("--stop", type=instant, required=True)
    parser.add_argument("--scales", nargs="+", choices=("g0b", "0.5", "1.0"), default=["g0b"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    fits = load(args.reference, args.newer)
    result = run(args.market, args.quotes, args.start, args.stop, *fits, args.scales)
    write_json(args.out, result)
