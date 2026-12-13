"""Rebuild historical ranks after physically removing every later market observation."""

import argparse
import json
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor.settings import load_params
from ml.merchant import compare, forward, recent
from ml.roundtrip import quotes
from ml.roundtrip.market import DAY, HOUR, STEP, Grid, Market, digest, midnight

CAPITAL, SLOTS = 100_000_000, 8


def as_known(grid, at, window, columns):
    """Make an independent array ending at the last closed bucket, excluding late receipts."""
    right = grid.index(at)
    left = right - window // grid.step
    if left < 0 or right > len(grid.seen) or window % grid.step:
        raise ValueError("Insufficient preceding market history")
    seen = np.array(grid.seen[left:right], copy=True)
    visible = (seen > 0) & (seen < at)
    values = np.take(grid.bars[left:right], columns, axis=1)
    values[~visible] = 0
    return Grid(grid.start + left * grid.step, grid.step, values, np.where(visible, seen, 0))


def pretrade(market, at):
    """Keep only the dated catalogue and the input ranges a single decision can access."""
    stamp, entries = market.catalogue(at)
    if stamp >= at or at < market.meta["reconstruct_before"]:
        raise ValueError("Only dated catalogues can be checked")
    cut = copy(market)
    cut._catalogues({stamp: entries})
    indices = [market.index[i] for i in cut.ids]
    history = int(load_params("session").baseline_days * DAY)
    cut.five = as_known(market.five, at, 6 * HOUR, indices)
    cut.hour = as_known(market.hour, at, history, indices)
    cut.start, cut.stop = cut.hour.start, at
    cut.meta = dict(start=cut.start, stop=at, reconstruct_before=0)
    return cut


def paired(expected, computed, policies):
    """Fail on any change in terms, ranking, or score beyond floating point noise."""
    if expected.empty and computed.empty:
        return 0.0
    pd.testing.assert_frame_equal(
        expected.drop(columns=policies), computed.drop(columns=policies), check_exact=True
    )
    a, b = expected[policies], computed[policies]
    pd.testing.assert_frame_equal(a.rank(), b.rank(), check_exact=True)
    if not np.isfinite(a.to_numpy()).all():
        raise ValueError("Nonfinite archived scores")
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=5e-14)
    return float(np.abs(a.to_numpy() - b.to_numpy()).max())


def run(tape, panels, scores, start, stop):
    market = Market(tape)
    models, pins = forward.bundled()
    base, owner, others = models
    clock = digest(tape / "manifest.json")
    if clock != base["sources"]["market"] or not (
        base["fit"]["cutoff"] <= start < stop <= market.stop
    ):
        raise ValueError("Use the dated December test archive")
    policies = list(compare.policies(others)[1:])
    report = dict(archive=clock, models=pins, scored_columns=policies, days={})
    for day in range(start, stop, DAY):
        panel = quotes.path_for(panels, day)
        saved = scores / panel.name
        meta = json.loads(saved.with_suffix(".json").read_bytes())
        if meta != dict(
            market=clock,
            capital=CAPITAL,
            slots=SLOTS,
            models=pins,
            quotes=digest(panel),
            scores=digest(saved),
        ):
            raise ValueError(f"Unmatched source or weights on {panel.name}")
        raw = quotes.read_day(panel, day, STEP)
        history = pd.read_parquet(saved)
        table = recent.select(others["recent"], day)
        only_today = {**others["recent"], "panels": {}, "windows": {str(day): table}, "last": day}
        subset = base, owner, {**others, "recent": only_today}
        total = dict(clocks=0, empty=0, quotes=0, orders=0, max_error=0.0)
        for t in range(day, day + DAY, 3 * HOUR):
            for at in range(t + 30, t + HOUR, STEP):
                market_now = pretrade(market, at)
                actual = pd.DataFrame.from_records(
                    quotes.Screen(market_now).rows(at), columns=quotes.FIELDS
                )
                expected = raw.loc[raw.ts == at].reset_index(drop=True)
                if len(actual) or len(expected):
                    # A nullable statistic such as median hourly volume may infer as
                    # integral on one menu and floating point over the full day.
                    # Require exact numerical equality and integer order terms.
                    for name in quotes.FIELDS[:7]:
                        if actual[name].dtype.kind != "i" or expected[name].dtype.kind != "i":
                            raise ValueError(f"Noninteger quote term {name}")
                    pd.testing.assert_frame_equal(
                        actual, expected, check_exact=True, check_dtype=False
                    )
                original = history.loc[history.ts == at].reset_index(drop=True)
                ranks = (
                    {}
                    if actual.empty
                    else compare.shared(market_now, subset, actual, [CAPITAL], SLOTS)
                )
                difference = paired(original, ranks.get(CAPITAL, pd.DataFrame()), policies)
                total["max_error"] = max(total["max_error"], difference)
                total["clocks"] += 1
                total["empty"] += int(actual.empty)
                total["quotes"] += len(actual)
                total["orders"] += len(original)
        if total["orders"] != int((history.ts % (3 * HOUR) < HOUR).sum()):
            raise ValueError("Missed decisions in the archived accounts")
        report["days"][panel.stem] = {
            **total,
            "sources": {k: meta[k] for k in ("quotes", "scores")},
        }
        print(panel.stem, total, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--start", type=midnight, default=midnight("2026-12-02"))
    parser.add_argument("--stop", type=midnight, default=midnight("2026-12-12"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new report path")
    report = run(args.market, args.quotes, args.scores, args.start, args.stop)
    with args.out.open("x") as handle:
        json.dump(report, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
