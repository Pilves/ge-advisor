"""Paired test of changing only the ask on archived engine and item-frequency tickets."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd

from ge_advisor import reference_data
from ge_advisor.engine.tax import net_proceeds
from ml.hourly_regime_economics import date, limits, paired, stats
from ml.hourly_regime_execution import replay_hourly
from ml.selloff_data import BUCKET_S
from ml.selloff_execution import Bar, _market, offers


def quotes(forecasts):
    columns = ["ts", "item_id", "exit_h", "q25_high"]
    frame = pd.read_parquet(forecasts, columns=columns)
    if frame.duplicated(columns[:3]).any():
        raise ValueError("A clock, item and horizon must have at most one forecast")
    result = {}
    for ts, item_id, hours, ask in frame.itertuples(index=False, name=None):
        if ts % 3600 or hours not in (2, 6):
            raise ValueError("Expected whole-hour two- and six-hour forecasts")
        if pd.notna(ask):
            if not math.isfinite(ask):
                raise ValueError("Expected a finite ask prediction")
            result[ts, item_id, hours] = max(1, math.floor(ask))
    return result


def compare_order(order, new_ask, exempt, history, future, touch):
    """Every counterfactual preserves the entire bid leg, including its zero or partial fill."""
    bid, ask, qty = (order[k] for k in ("bid", "ask", "qty"))

    def simulate(price):
        return (
            order
            | {"ask": price}
            | replay_hourly(bid, price, qty, exempt, history, future, touch, 30)
        )

    current = simulate(ask)
    revised = current if new_ask is None or new_ask == ask else simulate(new_ask)
    if (current["bought"], current["first_buy_minute"]) != (
        revised["bought"],
        revised["first_buy_minute"],
    ):
        raise AssertionError("Changing only an ask affected buy-side fills")
    return {"original": current, "overlay": revised, "forecast_available": new_ask is not None}


def summarize(samples, hours, exemptions):
    original = [r["original"] for r in samples]
    overlay = [r["overlay"] for r in samples]
    return {
        "common_clocks": len(samples),
        "forecast_available": sum(r["forecast_available"] for r in samples),
        "fallback": sum(not r["forecast_available"] for r in samples),
        "repriced_up": sum(r["overlay"]["ask"] > r["original"]["ask"] for r in samples),
        "repriced_down": sum(r["overlay"]["ask"] < r["original"]["ask"] for r in samples),
        "new_ask_below_break_even": sum(
            r["overlay"]["ask"] != r["original"]["ask"]
            and net_proceeds(r["overlay"]["ask"], r["overlay"]["item_id"] in exemptions)
            < r["original"]["bid"]
            for r in samples
        ),
        "original": stats(original, hours),
        "overlay": stats(overlay, hours),
        "paired": paired(samples, "overlay", "original", hours),
    }


def run(*, market, extension, owner, catalogues, picks, engine_picks, forecasts, out):
    with picks.open() as fp:
        frequency = {}
        for row in csv.DictReader(fp):
            ts = int(row["ts"])
            if ts % 3600 or row["item_watch"] not in ("1", "True", "true"):
                continue
            if ts in frequency:
                raise ValueError("Multiple item-frequency watches at one hour")
            frequency[ts] = (int(row["item_id"]), float(row["reference_gp"]))
    if not frequency:
        raise ValueError("Expected at least one whole-hour frequency watch")
    engine = {r["ts"]: r for r in json.loads(engine_picks.read_text())}
    ticks = sorted(frequency)
    ids = {i for i, _ in frequency.values()}
    ids.update(engine[t]["item_id"] for t in ticks if engine.get(t, {}).get("status") == "order")
    historical_limits = limits(ids, market, catalogues, owner)
    _, arrivals, tape, _ = _market(
        market, extension, sorted(ids), ticks[0] - 13 * BUCKET_S, ticks[-1] + 6 * 3600
    )
    q25 = quotes(forecasts)
    exemptions = reference_data.load_tax_exempt()
    result = {"scheduled_whole_hours": len(ticks), "scenarios": {}}
    records = []
    for hours, touch in [(2, 0.5), (2, 1), (6, 0.5), (6, 1)]:
        rows = {"engine": {}, "item": {}}
        exclusions = Counter()
        for ts in ticks:
            times = range(ts, ts + hours * 3600, BUCKET_S)
            if times[-1] > max(arrivals):
                exclusions["exit_not_elapsed"] += 1
                continue
            if engine.get(ts, {}).get("status") != "order":
                exclusions["no_supported_engine_order"] += 1
                continue
            item, reference = frequency[ts]
            limit = max(
                ((when, n) for when, n in historical_limits[item] if when < ts),
                default=(0, None),
            )[1]
            bid, ask, qty = offers(reference, limit)
            if qty is None or qty == 0:
                exclusions["no_sized_frequency_ticket"] += 1
                continue
            tickets = {
                "engine": {k: engine[ts][k] for k in ("status", "item_id", "bid", "ask", "qty")},
                "item": dict(status="order", item_id=item, bid=bid, ask=ask, qty=qty),
            }
            for label, order in tickets.items():
                item_id = order["item_id"]
                history = [
                    tape.get((item_id, t), Bar()) if arrivals.get(t, ts) < ts else Bar()
                    for t in range(ts - 13 * BUCKET_S, ts - BUCKET_S, BUCKET_S)
                ]
                future = [tape.get((item_id, t)) if t in arrivals else None for t in times]
                row = compare_order(
                    order,
                    q25.get((ts, item_id, hours)),
                    item_id in exemptions,
                    history,
                    future,
                    touch,
                )
                rows[label][ts] = row
                records.append({"ts": ts, "policy": label, "hours": hours, "touch": touch, **row})
        cell = {"exclusions": dict(exclusions)}
        for label, observations in rows.items():
            cell[label] = summarize(list(observations.values()), hours, exemptions)
            cell[label]["by_day"] = {
                day: summarize(
                    [r for t, r in observations.items() if date(t) == day], hours, exemptions
                )
                for day in sorted({date(t) for t in observations})
            }
        result["scenarios"][f"{hours}h-touch-{touch:g}"] = cell
    out.mkdir(exist_ok=True, parents=True)
    (out / "ask-results.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "ask-orders.json").write_text(json.dumps(records) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("market", "owner", "picks", "engine-picks", "forecasts", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--extension", type=Path, help="Dated post-issue Wiki market extension")
    parser.add_argument("--catalogue", dest="catalogues", action="append", type=Path, default=[])
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
