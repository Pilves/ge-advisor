"""Aggregate ten-minute execution checks at actual bid and listing terms.

These are descriptive comparisons conditioned on the owner's submitted orders,
including the observed lifetime of each offer. They do not train a predictor.
"""

import argparse
from pathlib import Path

import pandas as pd

from ml.merchant_volume import SHARES, eligible
from ml.ranker_refit_build import write_json
from ml.roundtrip import managed, owner
from ml.roundtrip.market import STEP, Market, digest, midnight
from ml.selloff_execution import Side
from ml.snapshots import open_snapshot

STEP_MS = STEP * 1000


def overlap(side, bar_ms, start_ms, end_ms):
    if side is None or end_ms <= start_ms:
        return None
    occupied = min(end_ms, bar_ms + STEP_MS) - max(start_ms, bar_ms)
    if occupied <= 0:
        return None
    return Side(side.price, int(side.volume) * occupied // STEP_MS)


def windows(snapshot, account):
    with open_snapshot(snapshot, account) as db:
        records = db.execute(
            "SELECT o.offer_id,p.t_ms,o.ended_ts,o.cleared_ts FROM event_offers o "
            "JOIN ge_bridge_events p ON p.event_id=o.offer_id "
            "WHERE o.placed_ts IS NOT NULL AND o.opening=0"
        )
        result = {}
        for key, start_ms, ended, cleared in records:
            # End timestamps have second precision. Allow the last second of activity.
            horizon = start_ms + 1000 * owner.HORIZON
            stop = min([horizon, *((v + 1) * 1000 for v in (ended, cleared) if v is not None)])
            if stop < start_ms or key in result:
                raise ValueError("Check offer event order and uniqueness")
            result[key] = (start_ms, stop)
    return result


def simulated(live, bars, tables, row, active, buy):
    start, end = active
    if start // 1000 != row.ts or not start <= end <= start + owner.HORIZON * 1000:
        raise ValueError("Unexpected offer clock")
    history = bars.history(row.item_id, row.ts)
    table = tables["g0b.json"]["buy" if buy else "sell"]
    position = live.position(row.price, history, buy)
    scale, smooth = live.scale_at(table, row.price, position)
    large = row.price < 1000 and not smooth
    tail = live.tail_at(table, row.price)
    queue = live._queue(row.price, history, buy)[0] if large else 0
    queues = dict.fromkeys(SHARES, queue)
    filled = dict.fromkeys(SHARES, False)
    for bar_ms in range(start // STEP_MS * STEP_MS, end, STEP_MS):
        bar = bars.get(row.item_id, bar_ms // 1000)
        if bar is None:
            continue
        side = overlap(bar.low if buy else bar.high, bar_ms, start, end)
        if side is None or side.volume <= 0:
            continue
        for key, shares in SHARES.items():
            if key == "through" and not eligible(side, row.price, buy, start, bar_ms):
                continue
            factor = shares[0 if buy else 1]
            units, queues[key] = live.take(
                row.price, side, buy, large, scale * factor, queues[key], tail
            )
            filled[key] |= bool(units > 0)
    return filled


def count(records):
    """Show both possible limits when the ten-minute outcome is unknown."""
    if not records:
        return {"attempts": 0}
    total = len(records)
    yes = sum(label == 1 for label, _ in records)
    no = sum(label == 0 for label, _ in records)
    unknown = total - yes - no
    output = {}
    for setting in SHARES:
        fills = sum(int(pred[setting]) for _, pred in records)
        correct_yes = sum(int(pred[setting]) for label, pred in records if label == 1)
        false_yes = sum(int(pred[setting]) for label, pred in records if label == 0)
        output[setting] = dict(
            predicted=fills,
            predicted_resolved=correct_yes + false_yes,
            observed_and_predicted=correct_yes,
            missed=yes - correct_yes,
            false_positive=false_yes,
            predicted_unknown=fills - correct_yes - false_yes,
            excess_min=fills - yes - unknown,
            excess_max=fills - yes,
        )
    return dict(attempts=total, yes=yes, no=no, unknown=unknown, models=output)


def evaluate(tape, snapshot, account, start, stop, *, frozen):
    market = Market(tape)
    if not market.meta["reconstruct_before"] <= start < stop <= market.stop:
        raise ValueError("Use a dated observations period")
    factory = managed.wrapper(market, stop)
    times = windows(snapshot, account)
    data = {}
    for side in owner.SIDES:
        raw = owner.extract(market, snapshot, account, side, start, stop, frozen=frozen)
        if raw is None:
            data[side] = {"attempts": 0}
            continue
        frame, _, supported = raw
        observations = []
        full_window = []
        for r in frame.loc[supported].itertuples(index=False):
            label = None if pd.isna(r.label) else int(r.label)
            if label not in (0, 1, None):
                raise ValueError("Unknown placement outcome")
            begin, end = times[r.offer_id]
            prediction = simulated(
                **{k: factory.keywords[k] for k in ("live", "bars", "tables")},
                row=r,
                active=(begin, end),
                buy=side == "buy",
            )
            if (
                prediction["half"] > prediction["fitted"]
                or prediction["quarter"] > prediction["half"]
                or prediction["tenth"] > prediction["quarter"]
            ):
                raise ValueError("A smaller scale increased first units on fixed terms")
            if end == begin + owner.HORIZON * 1000:
                full_window.append((label, prediction))
            observations.append((label, prediction))
        data[side] = dict(**count(observations), active_for_ten_minutes=count(full_window))
    return dict(start=start, stop=stop, market=digest(tape / "manifest.json"), sides=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--account", type=Path, required=True)
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True)
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON result")
    value = evaluate(
        args.market, args.snapshot, args.account, args.start, args.stop, frozen=args.frozen
    )
    write_json(args.out, value)


if __name__ == "__main__":
    main()
