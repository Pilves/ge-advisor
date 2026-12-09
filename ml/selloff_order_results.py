"""Matched prospective paper GP per matured scheduled opportunity, across two watch policies."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from ge_advisor.engine.shadow import FIVE_KNOWN_S
from ge_advisor.engine.tax import net_proceeds
from ml.selloff_data import BUCKET_S, HORIZON_S
from ml.selloff_execution import CAPITAL, offers
from ml.selloff_order_trial import VERSION

SCENARIOS = [(hours, touch) for hours in (2, 6) for touch in (0.5, 1)]


def _mature(ts, hours, now):
    return ts + hours * 3600 + FIVE_KNOWN_S - BUCKET_S <= now


def _check_terms(order, ts, issued):
    if order["order_version"] != VERSION or not ts - 300 <= order["order_as_of"] <= issued:
        raise ValueError(f"Invalid order version or issue chronology at {ts}")
    bid, ask, qty = offers(order["reference_gp"], order["buy_limit"])
    if (bid, ask, qty) != (order["bid"], order["ask"], order["qty"]):
        raise ValueError(f"Order terms differ from the sealed sizing rule at {ts}")
    if type(order["tax_exempt"]) is not bool or (qty is not None and qty < 0):
        raise ValueError(f"Invalid quantity or tax flag at {ts}")
    limit = order["buy_limit"]
    if limit is not None and (
        limit <= 0
        or order["limit_updated_at"] is None
        or order["limit_updated_at"] >= order["order_as_of"]
    ):
        raise ValueError(f"Unobservable sealed buy limit at {ts}")


def _capital_bounds(order):
    bid, ask, qty = order["bid"], order["ask"], order["qty"]
    # Unsized orders could have used anything up to the cash cap. No price
    # above the sealed ask is credited to either sales or inventory.
    cap = CAPITAL // bid if qty is None else qty
    return -cap * bid, cap * max(0, net_proceeds(ask, order["tax_exempt"]) - bid)


def _read_clock(root, spec, ts, now, flags):
    path = root / "forecasts" / f"{ts}.json"
    if not path.exists():
        return "missed", [], {}
    forecast = json.loads(path.read_bytes())
    issued = forecast["issued_at"]
    if (
        forecast["as_of"] != ts
        or forecast["revision"] != spec["revision"]
        or not ts - 300 <= issued < ts
    ):
        raise ValueError(f"Forecast revision or issue chronology differs at {ts}")
    orders = forecast["rows"]
    if not orders:
        if forecast["eligible_count"] != 0:
            raise ValueError(f"Eligible clock missing orders at {ts}")
        return "no_scoreable", [], {}
    by_id = {r["item_id"]: r for r in orders}
    if len(by_id) != len(orders) or any(
        any(type(r[flag]) is not bool for r in orders) or sum(r[flag] for r in orders) != 1
        for flag in flags
    ):
        raise ValueError(f"Need unique items and exactly one choice per policy at {ts}")
    picks = [next(r for r in orders if r[flag]) for flag in flags]
    for order in picks:
        _check_terms(order, ts, issued)
    path = root / "execution" / f"{ts}.json"
    settlements = {}
    if path.exists():
        packet = json.loads(path.read_bytes())
        when = packet["graded_at"]
        if packet["as_of"] != ts:
            raise ValueError(f"Execution timestamp differs at {ts}")
        if when <= now:
            scenarios = [(h, s) for h, s in SCENARIOS if _mature(ts, h, when)]
            for row in packet["rows"]:
                key = row["item_id"], row["hours"], row["touch"]
                order = by_id.get(row["item_id"])
                if (
                    key in settlements
                    or order is None
                    or key[1:] not in scenarios
                    or row["ts"] != ts
                ):
                    raise ValueError(f"Duplicate, unexpected, or premature execution row at {ts}")
                if any(k not in row or row[k] != v for k, v in order.items() if k != "history"):
                    raise ValueError(f"Execution row differs from sealed order at {ts}")
                settlements[key] = row
            if len(settlements) != len(orders) * len(scenarios):
                raise ValueError(f"Missing execution rows from the matured batch at {ts}")
    return "issued", picks, settlements


def _arm_slot(order, row, ts, stats):
    """Update one arm and return lower/upper, matched proxy and cash proxy."""
    cap_lower, cap_upper = _capital_bounds(order)
    qty, bid = order["qty"], order["bid"]
    stats["unsized" if qty is None else "sized"] += 1
    if row is None:
        stats["awaiting_settlement"] += 1
        lower, upper = cap_lower, cap_upper
    else:
        stats["settled"] += 1
        lower, upper = row["pnl_lower_gp"], row["pnl_upper_gp"]
        if not cap_lower <= lower <= upper <= cap_upper or row["strict_pnl_gp"] != (
            lower if lower == upper else None
        ):
            raise ValueError(f"Invalid execution GP interval at {ts}")
    matched = cash = 0 if cap_lower == 0 else None
    if row is not None and qty is None:
        if (
            row["status"] != "unsized"
            or any(
                row[k] is not None
                for k in ("inventory", "bought", "realized_matched_gp", "net_cash_flow_gp")
            )
            or (lower, upper) != (cap_lower, cap_upper)
        ):
            raise ValueError(f"Unknown order size has assigned execution at {ts}")
    if row is not None and qty is not None:
        bought, sold, liquidated, inv = (
            row[k] for k in ("bought", "sold_at_ask", "liquidated", "inventory")
        )
        matched, cash = row["realized_matched_gp"], row["net_cash_flow_gp"]
        if (
            row["status"] != "simulated"
            or min(bought, sold, liquidated, inv) < 0
            or bought != sold + liquidated + inv
            or bought > qty
            or cash + inv * bid != matched
        ):
            raise ValueError(f"Invalid settled inventory or cash reconciliation at {ts}")
        stats["settled_sized"] += 1
        stats["sized_with_fills"] += bought > 0
        stats["sized_with_locked_inventory"] += inv > 0
        stats["sized_with_uncertain_active_bars"] += row["uncertain_active_buckets"] > 0
        stats["proxy_locked_inventory_cost_gp_on_settled_sized"] += inv * bid
        stats["proxy_matched_gp_on_settled_sized"] += matched
        stats["proxy_cash_gp_on_settled_sized"] += cash
    stats["unavailable_proxy_clocks"] += matched is None
    stats["lower_gp"] += lower
    stats["upper_gp"] += upper
    return lower, upper, matched, cash


def _result(clocks, now, hours, touch, flags):
    arms = [Counter(), Counter()]
    paired = Counter()
    counts = {"missed": 0, "no_scoreable": 0, "issued": 0}
    for ts, status, picks, settled in clocks:
        if not _mature(ts, hours, now):
            continue
        counts[status] += 1
        if not picks:
            continue  # No sealed paper order took a position at this clock.
        a, b = [
            _arm_slot(pick, settled.get((pick["item_id"], hours, touch)), ts, arm)
            for pick, arm in zip(picks, arms, strict=True)
        ]
        if picks[0]["item_id"] == picks[1]["item_id"]:
            paired["shared"] += 1
            continue  # The same order and scenario cancel, even before settlement.
        paired["lower_gp"] += a[0] - b[1]
        paired["upper_gp"] += a[1] - b[0]
        if a[2] is None or b[2] is None:
            paired["unavailable_proxy_clocks"] += 1
        else:
            paired["proxy_matched_delta_gp_on_settled_sized"] += a[2] - b[2]
            paired["proxy_cash_delta_gp_on_settled_sized"] += a[3] - b[3]
    n = sum(counts.values())
    names = [
        "sized",
        "unsized",
        "settled",
        "awaiting_settlement",
        "settled_sized",
        "sized_with_fills",
        "sized_with_locked_inventory",
        "sized_with_uncertain_active_bars",
        "proxy_locked_inventory_cost_gp_on_settled_sized",
        "proxy_matched_gp_on_settled_sized",
        "proxy_cash_gp_on_settled_sized",
        "unavailable_proxy_clocks",
    ]
    metrics = {
        flag: {name: arm[name] for name in names} for flag, arm in zip(flags, arms, strict=True)
    }
    metrics["paired_delta"] = {
        k: paired[k]
        for k in (
            "shared",
            "unavailable_proxy_clocks",
            "proxy_matched_delta_gp_on_settled_sized",
            "proxy_cash_delta_gp_on_settled_sized",
        )
    }
    for label, stats, key in (
        (flags[0], arms[0], "proxy_matched_gp_on_settled_sized"),
        (flags[1], arms[1], "proxy_matched_gp_on_settled_sized"),
        ("paired_delta", paired, "proxy_matched_delta_gp_on_settled_sized"),
    ):
        metrics[label]["conditional_total_gp_bounds"] = [stats["lower_gp"], stats["upper_gp"]]
        metrics[label]["conditional_gp_per_scheduled_opportunity_bounds"] = (
            [stats["lower_gp"] / n, stats["upper_gp"] / n] if n else None
        )
        metrics[label]["proxy_matched_gp_per_scheduled_opportunity"] = (
            stats[key] / n if n and not stats["unavailable_proxy_clocks"] else None
        )
    return {"hours": hours, "touch": touch, "matured_scheduled": n, **counts, **metrics}


def results(root, candidate="onset_watch", baseline="onset_baseline_watch", *, now=None):
    root = Path(root)
    spec = json.loads((root / "trial.json").read_bytes())
    policies = [*spec["primary_policies"], spec["secondary_policy"]]
    flags = (candidate, baseline)
    if candidate == baseline or any(f not in policies for f in flags):
        raise ValueError("Choose two distinct policies from the sealed manifest")
    now = int(time.time()) if now is None else now
    scheduled = range(spec["start"], min(spec["end"], now + 1), HORIZON_S)
    clocks = [(ts, *_read_clock(root, spec, ts, now, flags)) for ts in scheduled]
    return {
        "as_of": now,
        "scheduled": len(scheduled),
        "candidate": candidate,
        "baseline": baseline,
        "capital_per_opportunity_gp": CAPITAL,
        "interpretation": (
            "Independent overlapping paper opportunities assume the per-order buy allowance and "
            "the named queue/touch model. The denominator includes every matured scheduled clock. "
            "A missed or empty issuance has zero position. Bounds value residual inventory "
            "between zero and net posted ask. Locked GP is inventory at cost on settled sized "
            "orders only. Matched proxy GP covers sold units and depends on simulated fills."
        ),
        "scenarios": [_result(clocks, now, h, s, flags) for h, s in SCENARIOS],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--candidate", default="onset_watch")
    parser.add_argument("--baseline", default="onset_baseline_watch")
    args = parser.parse_args()
    print(json.dumps(results(args.trial, args.candidate, args.baseline), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
