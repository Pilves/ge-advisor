"""Offline single-slot execution replay of the frozen November 19 onset-v1 paper watches."""

import argparse
import json
import math
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from statistics import median

import pandas as pd

from ge_advisor import quality, reference_data
from ge_advisor.config import Config
from ge_advisor.engine.fill import touch_capture
from ge_advisor.engine.tax import net_proceeds
from ml.selloff_data import BUCKET_S, HORIZON_S
from ml.selloff_onset import onset_forecasts, onset_labels
from ml.snapshots import open_snapshot

CUTOFF = 1795046400
CAPITAL = 2_500_000
LAST_PICK = CUTOFF + 35 * HORIZON_S


@dataclass(frozen=True)
class Side:
    price: float
    volume: int


@dataclass(frozen=True)
class Bar:
    low: Side | None = None
    high: Side | None = None


def _side(price, volume):
    return Side(price, volume) if price and price > 0 and volume and volume > 0 else None


def offers(reference, limit):
    reference = Decimal(str(reference))
    ask, bid = int(reference), int(reference * Decimal("0.97"))
    if bid <= 0:
        raise ValueError("Expected a positive executable bid")
    size = None if limit is None else min(CAPITAL // bid, limit)
    return bid, ask, size


def _grid_volume(price, side, buy):
    """R19 two-adjacent-integer-ticks approximation for a large-tick item."""
    if side is None:
        return 0.0
    lo = math.floor(side.price)
    frac = side.price - lo
    if buy:
        share = 1 if price > lo else 1 - frac if price == lo else 0
    else:
        share = 1 if price <= lo else frac if price == lo + 1 else 0
    return share * side.volume


def _queue(price, history, buy):
    """Two flow minutes ahead of a joined tick; a missing side weakens identifiability."""
    sides = [bar.low if buy else bar.high for bar in history]
    prevailing = [s.price for s in (sides[-1:] if buy else sides[-3:]) if s]
    if not prevailing:
        return 0.0, False
    prevailing_tick = round(median(prevailing))
    joined = price <= prevailing_tick if buy else price >= prevailing_tick
    if not joined:
        return 0.0, buy or all(sides[-3:])
    return 2 * sum(_grid_volume(price, s, buy) for s in sides) / 60, all(sides)


def _take(price, side, buy, large_tick, scale, queue):
    if side is None:
        return 0, queue
    if large_tick:
        gross = _grid_volume(price, side, buy)
        return math.floor(scale * 0.5 * max(0, gross - queue)), max(0, queue - gross)
    offset = price - side.price if buy else side.price - price
    position_bp = offset * 10000 / price
    # The deployed curve's 1% tail is not evidence of trades arbitrarily far away.
    share = touch_capture(position_bp) if position_bp >= -100 else 0
    return math.floor(side.volume * share * scale), 0


def replay(bid, ask, quantity, exempt, history, future, scale):
    """future[0] starts at issue; None bars are gaps. Each leg uses a distinct bucket."""
    if len(history) != 12 or len(future) not in (24, 72) or scale not in (0.5, 1):
        raise ValueError("Expected 12 prior bars, 2/6 hours of future and an R19 touch scale")
    if quantity is None or quantity < 0:
        raise ValueError("Replay requires a known nonnegative order size")
    large_tick = bid < 1000
    buy_queue, buy_history_known = _queue(bid, history, True) if large_tick else (0, True)
    sell_queue, sell_history_known = _queue(ask, history, False) if large_tick else (0, True)
    bought = sold = dumped = proceeds = gaps = 0
    first_buy = first_sale = None
    sell_start = 7  # cancel at 30 min, then one whole reaction bar
    for i, bar in enumerate(future):
        if i == 0:
            continue  # leave the placement bucket entirely unused
        if i <= 5 and bought < quantity:
            side = bar.low if bar else None
            gaps += int(side is None or not buy_history_known)
            n, buy_queue = _take(bid, side, True, large_tick, scale, buy_queue)
            fill = min(quantity - bought, n)
            if fill and first_buy is None:
                first_buy = i * 5
            bought += fill
            if bought == quantity:
                sell_start = i + 2
        elif i >= sell_start and bought > sold:
            terminal = i == len(future) - 1
            if terminal:
                side = bar.low if bar else None
                gaps += int(side is None)
                if side:
                    dumped = min(bought - sold, math.floor(scale * 0.5 * side.volume))
                    price = min(ask, math.floor(side.price))
                    proceeds += dumped * net_proceeds(price, exempt)
                    if dumped and first_sale is None:
                        first_sale = i * 5
            else:
                side = bar.high if bar else None
                gaps += int(side is None or not sell_history_known)
                n, sell_queue = _take(ask, side, False, large_tick, scale, sell_queue)
                fill = min(bought - sold, n)
                proceeds += fill * net_proceeds(ask, exempt)
                if fill and first_sale is None:
                    first_sale = i * 5
                sold += fill
    inventory = bought - sold - dumped
    net_ask = net_proceeds(ask, exempt)
    cash = proceeds - bought * bid
    floor_gp, ceiling_gp = cash, cash + inventory * net_ask
    if gaps:
        floor_gp, ceiling_gp = -quantity * bid, quantity * max(0, net_ask - bid)
    return {
        "bought": bought,
        "sold_at_ask": sold,
        "liquidated": dumped,
        "inventory": inventory,
        "realized_matched_gp": cash + inventory * bid,
        "net_cash_flow_gp": cash,
        "first_buy_minute": first_buy,
        "first_sale_minute": first_sale,
        "uncertain_active_buckets": gaps,
        "strict_pnl_gp": floor_gp if floor_gp == ceiling_gp else None,
        "pnl_lower_gp": floor_gp,
        "pnl_upper_gp": ceiling_gp,
    }


def _records(conn, ids, first, last):
    marks = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"SELECT item_id,ts,avg_low,low_vol,avg_high,high_vol FROM bucket_5m "
        f"WHERE ts BETWEEN ? AND ? AND item_id IN ({marks})",
        (first, last, *ids),
    )
    return {
        (item, ts): Bar(_side(low, lv), _side(high, hv)) for item, ts, low, lv, high, hv in rows
    }


def _fetch_log(conn, first, last):
    rows = conn.execute(
        "SELECT ts, fetched_at, n_items FROM fetch_log WHERE endpoint='5m' "
        "AND ts BETWEEN ? AND ? AND http_status=200 AND n_items>0 AND fetched_at>=ts+? "
        "ORDER BY ts",
        (first, last, BUCKET_S),
    )
    return {ts: (when, n) for ts, when, n in rows}


def _market(market_path, extension, ids, first, last):
    warmup = first - 2 * quality.TRAILING_N * BUCKET_S
    with open_snapshot(market_path, market_only=True) as conn:
        original = _fetch_log(conn, warmup, last)
        data = _records(conn, ids, first, last)
        catalogue = {
            item: (limit, updated)
            for item, limit, updated in conn.execute(
                "SELECT item_id,buy_limit,updated_at FROM items"
            )
        }
    original_last = max(original, default=warmup - BUCKET_S)
    fetches = original.copy()
    if extension and original_last < last:
        with open_snapshot(extension, market_only=True) as conn:
            start = original_last + BUCKET_S
            fetches.update(_fetch_log(conn, start, last))
            data.update(_records(conn, ids, start, last))
    suspects = quality.flag_suspects(
        [(t, row[1]) for t, row in sorted(fetches.items())], Config().suspect_share
    )
    arrivals = {t: row[0] for t, row in fetches.items() if t not in suspects}
    return catalogue, arrivals, data, original_last


def _picks(frame):
    candidates = frame[frame.ts.between(CUTOFF, LAST_PICK)].copy()
    scored = onset_forecasts(frame, candidates, CUTOFF)
    if scored is None or scored.ts.nunique() != 36:
        raise ValueError("Need all 36 original half-hour candidate sets and their training data")
    scored = scored[scored.onset_watch | scored.onset_baseline_watch]
    candidates["onset"] = onset_labels(candidates)
    return scored.merge(
        candidates[["ts", "item_id", "onset"]], on=["ts", "item_id"], validate="one_to_one"
    )


def study(frame_path, market_path, extension=None):
    picks = _picks(pd.read_parquet(frame_path))
    ids = list(map(int, picks.item_id.unique()))
    exempt = reference_data.load_tax_exempt()
    first = CUTOFF - 13 * BUCKET_S
    last = LAST_PICK + 6 * 3600 - BUCKET_S
    catalogue, arrivals, tape, original_last = _market(market_path, extension, ids, first, last)
    last_usable = max(arrivals)
    rows = []
    for p in picks.itertuples():
        item, ts = int(p.item_id), int(p.ts)
        limit, updated = catalogue.get(item, (None, None))
        bid, ask, qty = offers(p.reference_gp, limit)
        if qty is None:
            raise ValueError(f"Missing item {item} limit; cannot size this frozen cohort")
        history = [
            tape.get((item, t), Bar()) if arrivals.get(t, ts) < ts else Bar()
            for t in range(ts - 13 * BUCKET_S, ts - BUCKET_S, BUCKET_S)
        ]
        for hours in (2, 6):
            end = ts + hours * 3600
            future = [
                tape.get((item, t)) if t in arrivals else None for t in range(ts, end, BUCKET_S)
            ]
            for scale in (0.5, 1):
                trade = replay(bid, ask, qty, item in exempt, history, future, scale)
                for selected, method in [
                    (p.onset_watch, "model"),
                    (p.onset_baseline_watch, "baseline"),
                ]:
                    if selected:
                        rows.append(
                            {
                                "ts": ts,
                                "item_id": item,
                                "method": method,
                                "onset": None if pd.isna(p.onset) else bool(p.onset),
                                "hours": hours,
                                "touch": scale,
                                "horizon_matured": last_usable >= end - BUCKET_S,
                                "limit_updated_after_issue": updated > ts,
                                "bid": bid,
                                "ask": ask,
                                "qty": qty,
                                "tax_exempt": item in exempt,
                                **trade,
                            }
                        )
    return {
        "interpretation": (
            "Independent overlapping 2.5M GP/free-limit opportunities. Proxy fills assume zero "
            "participation on missing sides. Realized matched GP values only sold units. Cash "
            "flow deducts all bought inventory at cost. Strict bounds cover unknown active "
            "buckets and unsold inventory at [0, net posted ask], conditional on simulated "
            "execution, snapshot catalogue and available allowance. Actual fills are unknown."
        ),
        "version": "onset-v1-execution-v1",
        "training_cutoff": CUTOFF,
        "frozen_last_decision": LAST_PICK,
        "capital_per_slot_gp": CAPITAL,
        "primary_last_5m": original_last,
        "outcomes_last_usable_5m": last_usable,
        "summary": summarize(rows),
        "orders": rows,
    }


def _summary(group, hours):
    n = len(group)
    inventory = [r for r in group if r["inventory"] > 0]
    by_onset = {}
    for name, value in (("confirmed", True), ("negative", False), ("unknown", None)):
        picks = [r for r in group if r["onset"] is value]
        by_onset[name] = {
            "opportunities": len(picks),
            "orders_with_proxy_buys": sum(r["bought"] > 0 for r in picks),
            "orders_with_proxy_sales": sum(r["sold_at_ask"] + r["liquidated"] > 0 for r in picks),
            "proxy_realized_matched_gp": sum(r["realized_matched_gp"] for r in picks),
        }
    bounds = [sum(r[k] for r in group) for k in ("pnl_lower_gp", "pnl_upper_gp")]
    realized = sum(r["realized_matched_gp"] for r in group)
    return {
        "opportunities": n,
        "distinct_items": len({r["item_id"] for r in group}),
        "by_original_onset_label": by_onset,
        "catalogue_updated_after_issue": sum(r["limit_updated_after_issue"] for r in group),
        "zero_size": sum(r["qty"] == 0 for r in group),
        "hypothetical_slot_hours": n * hours,
        "hypothetical_gp_hours": n * hours * CAPITAL,
        "orders_with_proxy_buys": sum(r["bought"] > 0 for r in group),
        "orders_with_proxy_sales": sum(r["sold_at_ask"] + r["liquidated"] > 0 for r in group),
        "orders_with_residual_inventory": len(inventory),
        "orders_with_uncertain_active_buckets": sum(
            r["uncertain_active_buckets"] > 0 for r in group
        ),
        "proxy_realized_matched_gp": realized,
        "proxy_realized_matched_gp_per_assigned_slot_hour": realized / (n * hours) if n else None,
        "proxy_residual_inventory_at_cost_gp": sum(r["inventory"] * r["bid"] for r in group),
        "proxy_net_cash_flow_gp": sum(r["net_cash_flow_gp"] for r in group),
        "strict_complete_orders": sum(r["strict_pnl_gp"] is not None for r in group),
        "strict_total_pnl_bounds_gp": bounds,
        "strict_pnl_per_assigned_slot_hour_bounds_gp": [b / (n * hours) for b in bounds]
        if n
        else None,
    }


def _paired(model, baseline):
    pairs = {r["ts"]: r for r in baseline}
    if set(pairs) != {r["ts"] for r in model} or len(model) != len(baseline):
        raise ValueError("Need simultaneous comparator decisions")
    same = complete = lower = upper = cash_delta = matched_delta = 0
    for m in model:
        b = pairs[m["ts"]]
        cash_delta += m["net_cash_flow_gp"] - b["net_cash_flow_gp"]
        matched_delta += m["realized_matched_gp"] - b["realized_matched_gp"]
        if m["item_id"] == b["item_id"]:
            same += 1
            complete += 1
        else:
            complete += m["strict_pnl_gp"] is not None and b["strict_pnl_gp"] is not None
            lower += m["pnl_lower_gp"] - b["pnl_upper_gp"]
            upper += m["pnl_upper_gp"] - b["pnl_lower_gp"]
    n = len(model)
    return {
        "paired_clocks": n,
        "identical_item": same,
        "identified_gp_differences": complete,
        "proxy_net_cash_flow_delta_gp": cash_delta,
        "proxy_realized_matched_delta_gp": matched_delta,
        "strict_mean_delta_per_offered_slot_gp_bounds": [lower / n, upper / n] if n else None,
    }


def summarize(rows):
    six_hour_clocks = {r["ts"] for r in rows if r["hours"] == 6 and r["horizon_matured"]}
    summary = []
    for hours in (2, 6):
        for scale in (0.5, 1):
            coverages = ["all", "horizon_matured"]
            if hours == 2:
                coverages.append("same_clocks_as_matured_6h")
            for coverage in coverages:
                cohort = [
                    r
                    for r in rows
                    if r["hours"] == hours
                    and r["touch"] == scale
                    and (coverage == "all" or r["horizon_matured"])
                    and (coverage != "same_clocks_as_matured_6h" or r["ts"] in six_hour_clocks)
                ]
                model = [r for r in cohort if r["method"] == "model"]
                base = [r for r in cohort if r["method"] == "baseline"]
                summary.append(
                    {
                        "hours": hours,
                        "touch": scale,
                        "coverage": coverage,
                        "model": _summary(model, hours),
                        "baseline": _summary(base, hours),
                        "paired": _paired(model, base),
                    }
                )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path, help="frozen November 19 candidate parquet")
    parser.add_argument("market_db", type=Path, help="original closed market checkpoint")
    parser.add_argument("--exit-extension", type=Path, help="later checkpoint for new outcome bars")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = study(args.frame, args.market_db, args.exit_extension)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
