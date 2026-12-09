"""Compare the frozen public ask-quantity forecast with actual owner fills, day by day."""

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

from ge_advisor import fill_record
from ge_advisor.engine import features, fill, max_order
from ge_advisor.engine.model import Bucket, Params
from ge_advisor.screener import LOOKBACK_5M_S
from ml import frozen_ask as ask
from ml.owner_quantity_labels import offers
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot
from ml.stack_completion_study import ACCOUNT_SHA, MARKET_SHA

FROM = 1794960000
TO = FROM + 2 * 86400
PARAMS = Params()


def hand(conn, ts, item, price, qty, horizon):
    """Native already-owned sale leg at the actual ask, using only previously received data."""
    ticks = sorted(
        t
        for t in ask.usable_clocks(conn, "5m", ts - 300, receipt_before=ts)
        if ts - LOOKBACK_5M_S <= t
    )[-PARAMS.k_recent :]
    if not ticks:
        return None, None
    rows = [
        Bucket(*r)
        for r in conn.execute(
            "SELECT ts,avg_high,high_vol,avg_low,low_vol FROM bucket_5m "
            "WHERE item_id=? AND ts BETWEEN ? AND ? ORDER BY ts",
            (item, ticks[0], ticks[-1]),
        )
        if r[0] in ticks
    ]
    touch = fill.touch_volume(rows, price, price)[1]
    hours = horizon / 3600
    pace = min(qty, qty * hours / fill_record.pace_h(qty, touch, len(ticks)))
    known = frozenset(
        t
        for t in ask.usable_clocks(conn, "1h", ts - 3600, receipt_before=ts)
        if t >= ts - int(PARAMS.baseline_days * 86400)
    )
    if not known:
        return None, pace
    base = [
        Bucket(*r)
        for r in conn.execute(
            "SELECT ts,avg_high,high_vol,avg_low,low_vol FROM bucket_1h "
            "WHERE item_id=? AND ts BETWEEN ? AND ? ORDER BY ts",
            (item, min(known), max(known)),
        )
        if r[0] in known
    ]
    if not base:
        return None, pace
    known = frozenset(t for t in known if base[0].ts <= t)
    w = features.tod_profile(
        base,
        ask.CFG.display_tz,
        flat=(ts - base[0].ts) / 86400 < PARAMS.min_history_days,
        available=known,
    )
    ratio = fill.tod_ratio(ticks, ts, hours, w, ask.CFG.display_tz)
    usual = features.median_hourly_side_volumes(base, known)[1]
    expected = usual * 24 * fill.future_weight(ts, hours, w, ask.CFG.display_tz)
    scale = fill.flow_blend(
        sum(b.high_vol for b in rows) * ratio, expected, PARAMS.trailing_flow_weight
    )
    # The stock is already available: the native min(B,E_sell) has B = original posted stock.
    return max_order.ALPHA * min(qty, touch * scale * ratio), pace


def metrics(rows, arm):
    if not rows:
        return None
    units = sum(r["total"] for r in rows)
    diffs = [r[arm] - r["lower"] for r in rows]
    return {
        "mae_fraction": fmean(abs(d) / r["total"] for d, r in zip(diffs, rows, strict=True)),
        "signed_fraction_bias": fmean(d / r["total"] for d, r in zip(diffs, rows, strict=True)),
        "weighted_mae": sum(map(abs, diffs)) / units,
        "weighted_bias": sum(diffs) / units,
        "posted_units": units,
        "predicted_units": sum(r[arm] for r in rows),
        "observed_units": sum(r["lower"] for r in rows),
    }


def cohort(rows):
    resolved = [r for r in rows if r["lower"] == r["upper"]]
    paired = {}
    for arm in ("native", "pace"):
        differences = []
        for r in rows:
            # Absolute-loss difference is monotone between the two predictions.
            ends = [
                (abs(r["model"] - r[k]) - abs(r[arm] - r[k])) / r["total"]
                for k in ("lower", "upper")
            ]
            differences.append((min(ends), max(ends)))
        paired[arm] = (
            [fmean(x[0] for x in differences), fmean(x[1] for x in differences)]
            if differences
            else None
        )
    return {
        "orders": len(rows),
        "resolved": len(resolved),
        "censored": len(rows) - len(resolved),
        "resolved_zero": sum(r["lower"] == 0 for r in resolved),
        "resolved_partial": sum(0 < r["lower"] < r["total"] for r in resolved),
        "resolved_full": sum(r["lower"] == r["total"] for r in resolved),
        "cancelled_by_horizon": sum(bool(r["cancelled_in_time"]) for r in rows),
        "observed_unit_bounds": [sum(r[k] for r in rows) for k in ("lower", "upper")],
        "accuracy_resolved": {arm: metrics(resolved, arm) for arm in ("model", "native", "pace")},
        "paired_fraction_mae_bounds": paired,
    }


def run(market, owner, asset):
    if (digest(market), digest(owner), digest(asset)) != (MARKET_SHA, ACCOUNT_SHA, ask.ASSET_SHA):
        raise ValueError(
            "Expected the registered immutable historical sources and frozen public fit"
        )
    model = ask.FrozenAsk.load(asset)
    with open_snapshot(market, owner) as conn:
        train_owner = dict(
            conn.execute(
                "SELECT ifnull(date(placed_ts,'unixepoch'),'undated'),count(*) FROM event_offers "
                "WHERE side='sell' GROUP BY 1 ORDER BY 1"
            )
        )
        horizons = {}
        for horizon in (5400, 3300):
            windows = {t: [] for t in (FROM, FROM + 86400)}
            for r in offers(conn, horizon_seconds=horizon):
                ts = r["placed_ms"] // 1000
                if not FROM <= ts < TO:
                    continue
                terms = ts, r["item_id"], r["price"], r["total"], horizon
                estimate = native = pace = None
                if r["placement_time_known"]:
                    estimate = model.predict(conn, *terms, allow_retrospective=True)
                    native, pace = hand(conn, *terms)
                windows[ts // 86400 * 86400].append(
                    {
                        **r,
                        "model": estimate,
                        "native": native,
                        "pace": pace,
                    }
                )
            days = {}
            for day, rows in windows.items():
                available = [r for r in rows if r["native"] is not None and r["pace"] is not None]
                both = [r for r in available if r["model"] is not None]
                paired = cohort(both)
                fallback = cohort(
                    [
                        {**r, "model": r["model"] if r["model"] is not None else r["native"]}
                        for r in available
                    ]
                )
                n = len(available)
                missing = len(rows) - n
                lower, upper = fallback["paired_fraction_mae_bounds"]["native"]
                days[datetime.fromtimestamp(day, UTC).date().isoformat()] = {
                    "all_placements": len(rows),
                    "placements_known": sum(r["placement_time_known"] for r in rows),
                    "model_supported": sum(r["model"] is not None for r in rows),
                    "native_supported": n,
                    "resolution_all": dict(Counter(r["reason"] for r in rows)),
                    "paired": paired,
                    "with_native_fallback": fallback,
                    "all_placements_bounds_if_identical_fallback": [
                        lower * n / len(rows),
                        upper * n / len(rows),
                    ],
                    "all_placements_bounds_if_unobserved_decisions_unrestricted": [
                        (lower * n - missing) / len(rows),
                        (upper * n + missing) / len(rows),
                    ],
                    "passes": bool(
                        paired["resolved"] >= 20
                        and paired["accuracy_resolved"]["model"]["mae_fraction"]
                        < paired["accuracy_resolved"]["native"]["mae_fraction"]
                        and paired["paired_fraction_mae_bounds"]["native"][1] < 0
                    ),
                }
            horizons[horizon] = days
    return {
        "asset_sha256": ask.ASSET_SHA,
        "market_sha256": MARKET_SHA,
        "owner_sha256": ACCOUNT_SHA,
        "owner_sell_placement_dates": train_owner,
        "horizons_seconds": horizons,
        "primary_90m_passes_both_dates": all(v["passes"] for v in horizons[5400].values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("market", "owner", "asset"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.market, args.owner, args.asset), indent=2))
