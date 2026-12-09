"""Seal counterfactual orders and grade their matured exits from public market snapshots."""

import math
import time

from ge_advisor import quality, reference_data
from ge_advisor.config import Config
from ge_advisor.engine.shadow import FIVE_KNOWN_S
from ge_advisor.engine.tax import net_proceeds
from ml.selloff_data import BUCKET_S, HORIZON_S, MODEL_EPOCH, _fetches
from ml.selloff_execution import CAPITAL, Bar, Side, _records, offers, replay
from ml.snapshots import open_snapshot

VERSION = "onset-v1-execution-v1"


def _tape(conn, ids, first, last, as_of):
    """Apply the public feed's minimum publication delay, actual vintage and quality checks."""
    fetched = _fetches(conn, first - 2 * quality.TRAILING_N * BUCKET_S, last)
    counts = [
        (ts, n) for ts, (when, n) in fetched.items() if when < as_of and ts + FIVE_KNOWN_S <= as_of
    ]
    suspect = quality.flag_suspects(counts, Config().suspect_share)
    valid = {ts for ts, _ in counts if ts not in suspect and ts >= first}
    bars = _records(conn, ids, first, last)
    return valid, bars


def _serial(bar):
    return [[s.price, s.volume] if s is not None else None for s in (bar.low, bar.high)]


def _restore(history):
    return [Bar(*(Side(*s) if s is not None else None for s in bar)) for bar in history]


def _ids(ts, picks):
    if ts < MODEL_EPOCH or ts % HORIZON_S:
        raise ValueError("Expected a post-epoch UTC half-hour")
    ids = [int(p["item_id"]) for p in picks]
    if len(set(ids)) != len(ids):
        raise ValueError("Expected one row per unique watch item")
    return ids


def snapshot_orders(market, ts, picks, *, now=None):
    """Return the input rows with executable terms, tax and 12 trailing bars, all JSON-safe.

    A history bar holds [instant-sell side, instant-buy side]. A side is [mean, volume] or null.
    A missing or later catalogue vintage leaves qty null. No account history is assumed.
    """
    picks = list(picks)
    ids = _ids(ts, picks)
    if not picks:
        return []
    as_of = min(ts, int(time.time()) if now is None else now)
    end = ts - 2 * BUCKET_S
    start = end - 11 * BUCKET_S
    exemptions = reference_data.load_tax_exempt()
    with open_snapshot(market, market_only=True) as conn:
        valid, bars = _tape(conn, ids, start, end, as_of)
        marks = ",".join("?" for _ in ids)
        catalogue = {
            i: (limit, updated)
            for i, limit, updated in conn.execute(
                f"SELECT item_id,buy_limit,updated_at FROM items WHERE item_id IN ({marks})", ids
            )
        }
    orders = []
    for p in picks:
        item = int(p["item_id"])
        reference = p["reference_gp"]
        if not math.isfinite(reference) or reference < 100:
            raise ValueError("Expected a sealed, eligible positive reference of at least 100 GP")
        limit, updated = catalogue.get(item, (None, None))
        known_limit = (
            limit if updated is not None and updated < as_of and limit and limit > 0 else None
        )
        bid, ask, qty = offers(reference, known_limit)
        orders.append(
            {
                **p,
                "order_version": VERSION,
                "order_ts": ts,
                "order_as_of": as_of,
                "bid": bid,
                "ask": ask,
                "qty": qty,
                "buy_limit": known_limit,
                "limit_updated_at": updated if updated is not None and updated < as_of else None,
                "tax_exempt": item in exemptions,
                "history": [
                    _serial(bars.get((item, t), Bar()) if t in valid else Bar())
                    for t in range(start, end + 1, BUCKET_S)
                ],
            }
        )
    return orders


def settle_orders(market, record, *, now=None):
    """One paper estimate per unique item, mature 2/6-hour exit and R19 touch scale."""
    ts, orders = record["ts"], record["orders"]
    ids = _ids(ts, orders)
    as_of = int(time.time()) if now is None else now
    horizons = [h for h in (2, 6) if ts + h * 3600 + FIVE_KNOWN_S - BUCKET_S <= as_of]
    if not horizons or not orders:
        return []
    with open_snapshot(market, market_only=True) as conn:
        valid, bars = _tape(conn, ids, ts, ts + max(horizons) * 3600 - BUCKET_S, as_of)
    results = []
    for order in orders:
        if (
            order["order_version"] != VERSION
            or order["order_ts"] != ts
            or order["order_as_of"] > ts
        ):
            raise ValueError("Expected terms sealed for the frozen execution protocol")
        item, qty, bid, ask = order["item_id"], order["qty"], order["bid"], order["ask"]
        history = _restore(order["history"])
        metadata = {k: v for k, v in order.items() if k != "history"}
        for hours in horizons:
            times = range(ts, ts + hours * 3600, BUCKET_S)
            future = [bars.get((item, t)) if t in valid else None for t in times]
            for scale in (0.5, 1):
                if qty is not None:
                    result = replay(bid, ask, qty, order["tax_exempt"], history, future, scale)
                else:
                    # No limit was observable when the choice was sealed. Cash alone caps the size.
                    max_qty = CAPITAL // bid
                    result = {
                        "bought": None,
                        "sold_at_ask": None,
                        "liquidated": None,
                        "inventory": None,
                        "realized_matched_gp": None,
                        "net_cash_flow_gp": None,
                        "first_buy_minute": None,
                        "first_sale_minute": None,
                        "uncertain_active_buckets": None,
                        "strict_pnl_gp": None,
                        "pnl_lower_gp": -max_qty * bid,
                        "pnl_upper_gp": max_qty
                        * max(0, net_proceeds(ask, order["tax_exempt"]) - bid),
                    }
                results.append(
                    {
                        **metadata,
                        "ts": ts,
                        "hours": hours,
                        "touch": scale,
                        "status": "unsized" if qty is None else "simulated",
                        "valid_market_buckets": sum(t in valid for t in times),
                        "assigned_slot_hours": hours,
                        "assigned_gp_hours": CAPITAL * hours,
                        **result,
                    }
                )
    return results
