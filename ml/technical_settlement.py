"""Grade sealed hourly watches and orders from an immutable official-market checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor.engine.shadow import FIVE_KNOWN_S, HOUR_KNOWN_S
from ml import hourly_regime as hourly
from ml import technical_signals as model
from ml.hourly_regime_economics import TARGET_ALIGNED_SCENARIOS
from ml.hourly_regime_execution import replay_hourly
from ml.price_ranges import availability
from ml.selloff_data import BUCKET_S
from ml.selloff_execution import offers
from ml.selloff_order_results import _capital_bounds
from ml.selloff_order_trial import VERSION, _restore, _tape
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

ARMS = (*model.POLICIES, "identity", "identity_ta")
WATCHES = [a + "_watch" for a in ARMS]


def sealed_rows(record):
    issue = record["issue"]
    cutoff = record["input_receipts_before"]
    if not (
        type(issue) is int
        and issue > hourly.EPOCH
        and issue % hourly.HOUR == 0
        and record["model"] == "hourly-technical-signals-v1"
        and cutoff <= record["generated_at"] <= record["issued_at"] < issue
    ):
        raise ValueError("Expected a technical forecast sealed before the issue hour")
    rows = pd.DataFrame(record["rows"])
    required = {"ts", "item_id", "reference_gp", *WATCHES, *ARMS}
    if rows.empty or not required.issubset(rows) or rows.item_id.duplicated().any():
        raise ValueError("Expected one sealed row per candidate")
    if (
        not rows.ts.eq(issue).all()
        or not (np.isfinite(rows.reference_gp) & (rows.reference_gp >= 100)).all()
    ):
        raise ValueError("Invalid sealed issue or reference")
    if (
        not all(pd.api.types.is_bool_dtype(rows[w]) for w in WATCHES)
        or not rows[WATCHES].sum().eq(1).all()
    ):
        raise ValueError("Each model must have one sealed watch")
    if not all(rows[a].between(0, 1).all() for a in ARMS):
        raise ValueError("Invalid sealed probability")
    chosen = rows.loc[rows[WATCHES].any(axis=1)].set_index("item_id")
    orders = record["orders"]
    ids = [o["item_id"] for o in orders]
    if len(ids) != len(chosen) or set(ids) != set(chosen.index):
        raise ValueError("Sealed tickets differ from the union of model watches")
    for order in orders:
        selected = chosen.loc[order["item_id"]]
        if (
            order["order_version"] != VERSION
            or order["order_ts"] != issue
            or order["order_as_of"] != cutoff
            or order["reference_gp"] != selected.reference_gp
            or any(order[w] != selected[w] for w in WATCHES)
            or len(order["history"]) != 12
            or (order["bid"], order["ask"], order["qty"])
            != offers(order["reference_gp"], order["buy_limit"])
            or (
                order["buy_limit"] is not None
                and not (
                    order["limit_updated_at"] is not None and order["limit_updated_at"] < cutoff
                )
            )
        ):
            raise ValueError("Order terms or watch flags differ from the sealed choice")
    return rows


def checkpoint_time(db):
    """Latest successful official bar receipt. An empty response still establishes elapsed time."""
    return db.execute(
        "SELECT MAX(fetched_at) FROM fetch_log WHERE ts>=? AND http_status=200 AND n_items>=0 "
        "AND ((endpoint='1h' AND fetched_at>=ts+?) OR (endpoint='5m' AND fetched_at>=ts+?))",
        (hourly.EPOCH, hourly.HOUR, BUCKET_S),
    ).fetchone()[0]


def grade_warning(db, issue, rows, received):
    end = issue + 2 * hourly.HOUR
    maturity = end + HOUR_KNOWN_S
    window = {"matures_at": maturity, "valid_market_buckets": None, "status": "pending"}
    if received is None or received < maturity:
        rows[model.LABELS] = np.nan
        return window, None
    receipts = db.execute(
        "SELECT ts,fetched_at,n_items FROM fetch_log WHERE endpoint='1h' AND http_status=200 "
        "AND ts BETWEEN ? AND ? ORDER BY ts",
        (hourly.EPOCH, end),
    ).fetchall()
    # Use the same immutable read as the bucket prices and include its last observed receipt.
    clock = np.asarray(receipts, dtype=np.int64).reshape(-1, 3).T
    funded = set(clock[0][availability(*clock, received + 1)])
    start = issue - hourly.HOUR
    hours = range(start, end + 1, hourly.HOUR)
    valid = funded.intersection(hours)
    observations = np.full((4, len(rows)), np.nan)
    index = {item: pos for pos, item in enumerate(rows.item_id)}
    for ts, item, price in db.execute(
        "SELECT ts,item_id,avg_low FROM bucket_1h WHERE ts BETWEEN ? AND ? "
        "AND avg_low>0 AND low_vol>0",
        (start, end),
    ):
        if ts in valid and item in index:
            observations[(ts - start) // hourly.HOUR, index[item]] = price
    rows["label"], rows["hit_lower"], rows["hit_upper"] = hourly.drop_outcomes(
        rows.reference_gp.to_numpy(), observations
    )
    window.update(
        status="settled" if valid else "no_market_window", valid_market_buckets=len(valid)
    )
    return window, hourly.metrics(rows, ARMS)


def settle_tickets(db, issue, orders, received):
    valid, bars = set(), {}
    two_hour_maturity = issue + 2 * hourly.HOUR + FIVE_KNOWN_S - BUCKET_S
    if received is not None and received >= two_hour_maturity:
        valid, bars = _tape(
            db,
            [o["item_id"] for o in orders],
            issue,
            issue + 6 * hourly.HOUR - BUCKET_S,
            received + 1,
        )
    trades = []
    for bid_h, exit_h, touch in TARGET_ALIGNED_SCENARIOS:
        end = issue + exit_h * hourly.HOUR
        maturity = end + FIVE_KNOWN_S - BUCKET_S
        elapsed = received is not None and received >= maturity
        times = range(issue, end, BUCKET_S)
        n_bars = len(valid.intersection(times)) if elapsed else None
        for order in orders:
            trade = {key: value for key, value in order.items() if key != "history"}
            trade.update(
                bid_h=bid_h,
                exit_h=exit_h,
                touch=touch,
                matures_at=maturity,
                valid_market_buckets=n_bars,
                item_price_buckets=None,
                status="pending",
            )
            trades.append(trade)
            if not elapsed:
                continue
            future = [bars.get((order["item_id"], t)) if t in valid else None for t in times]
            item_bars = sum(
                b is not None and (b.low is not None or b.high is not None) for b in future
            )
            trade["item_price_buckets"] = item_bars
            qty = order["qty"]
            if qty and item_bars:
                result = replay_hourly(
                    order["bid"],
                    order["ask"],
                    qty,
                    order["tax_exempt"],
                    _restore(order["history"]),
                    future,
                    touch,
                    int(60 * bid_h),
                )
                trade.update(result, status="simulated")
                continue
            lower, upper = _capital_bounds(order)
            amount = 0 if lower == 0 else None
            trade.update(
                bought=amount,
                sold_at_ask=amount,
                liquidated=amount,
                inventory=amount,
                realized_matched_gp=amount,
                net_cash_flow_gp=amount,
                occupied_minutes=amount,
                uncertain_active_buckets=None,
                first_buy_minute=None,
                first_sale_minute=None,
                strict_pnl_gp=lower if lower == upper else None,
                pnl_lower_gp=lower,
                pnl_upper_gp=upper,
            )
            if qty is None:
                trade["status"] = "unsized"
            elif qty == 0:
                trade["status"] = "abstained"
            else:
                trade["status"] = "no_item_prints" if n_bars else "no_market_window"
    return trades


def settle(market, forecast):
    raw = forecast.read_bytes()
    record = json.loads(raw)
    rows = sealed_rows(record)
    issue = record["issue"]
    with open_snapshot(market, market_only=True) as db:
        received = checkpoint_time(db)
        window, warning = grade_warning(db, issue, rows, received)
        trades = settle_tickets(db, issue, record["orders"], received)
    return {
        "issue": issue,
        "issued_at": record["issued_at"],
        "forecast_sha256": hashlib.sha256(raw).hexdigest(),
        "outcome_market_sha256": digest(market),
        "last_market_receipt": received,
        "warning_window": window,
        "warning": warning,
        "watches": json.loads(
            rows.loc[
                rows[WATCHES].any(axis=1), ["item_id", "reference_gp", *WATCHES, *model.LABELS]
            ].to_json(orient="records")
        ),
        "paper_trades": trades,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path, help="Later checkpointed market copy")
    parser.add_argument(
        "forecast", type=Path, help="File written before issue by technical_forecast --seal"
    )
    args = parser.parse_args()
    print(json.dumps(settle(args.market, args.forecast), allow_nan=False))
