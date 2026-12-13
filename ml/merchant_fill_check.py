"""Stress-test low bids while keeping the fitted selection and sales rules fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.entry_price import model, replay
from ml.entry_price.replay import CAPITAL, SLOTS
from ml.merchant import compare
from ml.ranker_refit_build import write_json
from ml.roundtrip import grade, managed, quotes
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest, midnight

CONTROLS = ("priority", "public", "charts", "memory", "combined", "resting")
ARMS = ("native", *CONTROLS, *model.ARMS)
LENGTHS = {"fitted": 0.5, "short": 0.25, "none": 0.0}


def wallet(factory, setting):
    """Change one value on a new account. No change to source files or shared tables."""
    book = factory(CAPITAL, SLOTS, "g0b")
    baseline = book.account.buy_scale
    if baseline["bands"][0] != 1000 or baseline["tails"][0] != LENGTHS["fitted"]:
        raise ValueError("Unexpected low-price purchase assumptions")
    if setting not in LENGTHS:
        raise ValueError("Unknown purchase sensitivity setting")
    if setting != "fitted":
        changed = [LENGTHS[setting], *baseline["tails"][1:]]
        book.account.buy_scale = {**baseline, "tails": changed}
    return book


def align(offers, original):
    """The original policies can only select unchanged prices on their existing sizes."""
    regular = offers.change.eq(0)
    keys = list(compare.KEYS)
    pd.testing.assert_frame_equal(
        offers.loc[regular, keys].reset_index(drop=True),
        original[keys].reset_index(drop=True),
        check_exact=True,
    )
    np.testing.assert_allclose(
        offers.loc[regular, "original"], original.repriced, atol=1e-10, rtol=5e-14
    )
    joined = offers.copy()
    joined[list(CONTROLS)] = 0.0
    joined.loc[regular, list(CONTROLS)] = original[list(CONTROLS)].to_numpy()
    return joined


def day_menus(market, fits, frame, earlier):
    """Form all five bid policies, then share the ordinary bids with control models."""
    price = replay.prices_by_time(frame)
    parts = [
        model.options(market, part, *fits, CAPITAL, SLOTS)
        for _, part in frame.groupby(frame.ts // (2 * HOUR), sort=False)
    ]
    if earlier.empty:
        raise ValueError("Expected historical decisions")
    offered = align(pd.concat([p for p in parts if len(p)], ignore_index=True), earlier)
    return dict(iter(frame.groupby("ts", sort=False))), replay.choices(frame, offered), price


def simulate(factory, market, start, menus, offers, prices):
    end = start + grade.SESSION
    accounts = {(setting, key): wallet(factory, setting) for setting in LENGTHS for key in ARMS}
    grade._run(accounts, market, menus, offers, start, end, end, {})
    result = {}
    for (setting, policy), account in accounts.items():
        state = account.equity(market, end + 30)
        value = grade.single_session(account, market, start, end)
        value["by_item"] = state["by_item"]
        value["changes"] = replay.shifted(account, value, prices, policy)
        if policy not in model.ARMS and value["changes"]["unchanged"] != value["bids"]:
            raise ValueError("Control picked a different initial price")
        result.setdefault(setting, {})[policy] = value
    return dict(start=start, stop=end, results=result)


def run(tape, panel_root, scores, weights, reference, start, stop):
    market = Market(tape)
    archive = digest(tape / "manifest.json")
    fits = model.load(weights, reference)
    ref = digest(reference)
    if (
        not (
            max(fits[0]["fit"]["cutoff"], market.meta["reconstruct_before"])
            <= start
            < stop
            <= market.stop
        )
        or not (market.five.seen >= stop).any()
    ):
        raise ValueError("Use full sessions with support following the fit cutoff")
    factory = managed.wrapper(market, stop)
    trials, sources = [], {}
    models = None
    for day in range(start, stop, DAY):
        panel = quotes.path_for(panel_root, day)
        path = scores / panel.name
        meta = json.loads(path.with_suffix(".json").read_bytes())
        if models is None:
            models = meta["models"]
        if models["resale"] != ref or meta != dict(
            models=models,
            market=archive,
            capital=CAPITAL,
            slots=SLOTS,
            scores=digest(path),
            quotes=digest(panel),
        ):
            raise ValueError("Incompatible reference, scores or market")
        sources[panel.name] = {k: meta[k] for k in ("scores", "quotes")}
        frame = quotes.read_day(panel, day, STEP)
        frame = frame.loc[frame.ts % grade.SESSION < HOUR].reset_index(drop=True)
        actions = pd.read_parquet(path)
        actions = actions.loc[actions.ts % grade.SESSION < HOUR].reset_index(drop=True)
        menus = day_menus(market, fits, frame, actions)
        for t in range(day, day + DAY, grade.SESSION):
            trials.append(simulate(factory, market, t, *menus))
        print(panel.name, len(trials), flush=True)
    return dict(
        archive=archive,
        sources=sources,
        models={**models, "bids": digest(weights)},
        start=start,
        stop=stop,
        capital=CAPITAL,
        slots=SLOTS,
        lengths=LENGTHS,
        sessions=trials,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON report path")
    data = run(
        args.market, args.quotes, args.scores, args.weights, args.reference, args.start, args.stop
    )
    write_json(args.out, data)


if __name__ == "__main__":
    main()
