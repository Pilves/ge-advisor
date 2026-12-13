"""Fit-length comparison on the original repricing menus and independent cash ledgers."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.merchant import replay
from ml.merchant_groups import model
from ml.merchant_groups.replay import CAPITAL, SLOTS, quote_day, simulate
from ml.merchant_training import POLICIES, REFERENCE, ROUNDS, WINDOWS, key
from ml.ranker_refit_build import write_json
from ml.resale import model as resale
from ml.roundtrip import grade, managed
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest
from ml.roundtrip.quotes import Screen


def prefix(heads, n):
    if n not in ROUNDS or set(heads) != set(resale.BOUNDS):
        raise ValueError("Wrong iteration or incomplete set of predictions")
    if any(len(h["trees"]) != max(ROUNDS) for h in heads.values()):
        raise ValueError("Incomplete fitted path")
    return {name: {**h, "trees": h["trees"][:n]} for name, h in heads.items()}


def load(reference, folder):
    base = json.loads(reference.read_bytes())
    resale.validate(base)
    checks = {"reference": digest(reference)}
    models, samples = {}, {}
    training = None
    for window in WINDOWS:
        path = folder / f"window_{window}.json"
        checks[path.name] = digest(path)
        obj = json.loads(path.read_bytes())
        meta = obj["training"]
        if training is None:
            training = meta
        if (
            training != meta
            or meta["reference"] != checks["reference"]
            or meta["cutoff"] != base["fit"]["cutoff"]
            or meta["orders"] != base["fit"]["orders"]
            or obj["schema"] != "repriced-training-v1"
            or obj["window"] != window
            or obj["features"] != list(resale.FIELDS)
            or obj["last_issue"] != base["fit"]["last_issue"]
            or obj["last_receipt"] != base["fit"]["last_receipt"]
            or not base["fit"]["first_issue"] <= obj["first"] <= obj["last_issue"]
            or obj["dates"] != (window or len(base["sources"]["panels"]))
            or not 0 < obj["rows"] <= meta["orders"]
            or (window == 0 and obj["rows"] != meta["orders"])
        ):
            raise ValueError("Mismatched reference or dated sample")
        samples[window] = {k: obj[k] for k in ("first", "dates", "rows", "last_receipt")}
        for n in ROUNDS:
            models[key(window, n)] = dict(features=obj["features"], heads=prefix(obj["heads"], n))
    if models[REFERENCE]["heads"] != base["heads"]["repriced"]:
        raise ValueError("The 110-round reference was not reproduced")
    return base, models, checks, samples


def scores(models, data, spread, costs):
    """Keep the original conversion to net GP per charged slot-hour."""
    result = {}
    for label, candidate in models.items():
        gp, hours, pending = model.terms(candidate, data, spread, costs)
        result[label] = gp / (hours + 0.25 * pending)
    return pd.DataFrame(result)


def choose(sessions):
    """One earlier choice, determined before running the later comparison."""
    if not sessions:
        raise ValueError("No development starts")
    totals = {}
    for window in WINDOWS:
        for n in ROUNDS:
            label = key(window, n)
            data = [s["results"]["g0b"][label] for s in sessions]
            totals[label] = dict(
                gp=sum(row["gp"] for row in data),
                basis=sum(row["basis"] for row in data),
                rounds=n,
                window=window,
            )

    def rank(label):
        v = totals[label]
        return (-v["gp"], v["basis"], v["rounds"], -(v["window"] or float("inf")))

    return {"selected": min(totals, key=rank), "totals": totals}


def run(tape, quotes, start, stop, base, models, checks, samples, scales):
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
        or not max(market.meta["reconstruct_before"], base["fit"]["cutoff"])
        <= start
        < stop
        <= market.stop
        or not (market.five.seen >= stop).any()
        or not scales
        or len(set(scales)) != len(scales)
        or tuple(models) != POLICIES
    ):
        raise ValueError("Use full sessions after training and sixteen combinations")
    factory = managed.wrapper(market, stop)
    screen = Screen(market)
    manifests = {}
    sessions = []
    for day in range(start // DAY * DAY, stop, DAY):
        starts = range(max(day, start), min(day + DAY, stop), grade.SESSION)
        frame, source = quote_day(market, screen, quotes, day, starts, base)
        manifests[day] = source
        actions, data = model.candidates(market, frame, base, CAPITAL, SLOTS)
        if not actions.empty:
            spread = actions.qty.to_numpy() * actions.unit_profit.to_numpy()
            values = scores(models, data, spread, actions.cost.to_numpy())
            if not np.isfinite(values.to_numpy()).all():
                raise ValueError("Nonfinite prediction")
            actions = pd.concat([actions, values], axis=1)
        menus, offers = replay.group(frame, actions, POLICIES)
        for t in starts:
            result = simulate(market, factory, menus, offers, t, POLICIES, scales)
            record = dict(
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
            sessions.append(record)
            print(t, record["quotes"], record["actions"], len(models), flush=True)
    return dict(
        market=signature,
        panels=manifests,
        models=checks,
        samples=samples,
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
    parser.add_argument("--quotes", type=Path)
    parser.add_argument("--start", type=instant, required=True)
    parser.add_argument("--stop", type=instant, required=True)
    parser.add_argument("--scales", nargs="+", choices=("g0b", "0.5", "1.0"), default=["g0b"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON result")
    fits = load(args.reference, args.models)
    record = run(args.market, args.quotes, args.start, args.stop, *fits, args.scales)
    write_json(args.out, record)


if __name__ == "__main__":
    main()
