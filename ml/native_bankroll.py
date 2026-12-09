"""Fund the frozen 45 native-pick comparisons in chronological order on one account per policy."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from ml.native_pick_replay import (
    ARMS,
    DAY,
    FORWARD_START,
    SCENARIOS,
    ExecutionTape,
    comparison,
    load_menus,
    utc_date,
)
from ml.selloff_execution import CAPITAL
from ml.selloff_trial import digest

FROZEN_CHOICES = "76c8f79a95827aba39d5b6eefaf8d81eef04688f843ece02a2882f908c8d9e2d"
COUNTS = ("issued", "accepted", "missed", "busy", "cash", "limit", "uncertain", "occupied_minutes")


def optional_int(v):
    if v is None or not math.isfinite(v):
        return None
    if v != int(v):
        raise ValueError("Expected an integer item, group or limit")
    return int(v)


def fund(orders, capital=CAPITAL, *, max_reserved_minutes=120):
    """Release first at equal timestamps. Each policy carries its own cash, stock and allowances."""
    times = [o["ts"] for o in orders]
    if len(times) != len(set(times)):
        raise ValueError("Only one order may be issued at each clock")
    events = []
    for o in orders:
        if not 0 < o["occupied_minutes"] <= max_reserved_minutes or min(o["bid"], o["qty"]) <= 0:
            raise ValueError("Invalid fixed order terms or occupied time")
        events.extend([(o["ts"], 1, o), (o["ts"] + 60 * o["occupied_minutes"], 0, o)])

    cash, active = capital, None
    days, stock, debits = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    ledger = []
    for ts, issue, o in sorted(events, key=lambda event: event[:2]):
        item, qty, bid = o["item_id"], o["qty"], o["bid"]
        reserve = qty * bid
        day = days[utc_date(o["ts"])]
        group = optional_int(o.get("buy_limit_group"))
        key = ("item", item) if group is None else ("group", group)
        if issue:
            day["issued"] += 1
            debits[key] = [(expiry, n) for expiry, n in debits[key] if expiry > ts]
            limit = optional_int(o.get("buy_limit"))
            remaining = limit - sum(n for _, n in debits[key]) if limit is not None else None
            if active is not None:
                action = "busy"
            elif reserve > cash:
                action = "cash"
            elif remaining is None or qty > remaining:
                action = "limit"
            else:
                action = "accepted"
                active = o
                cash -= reserve
                day["occupied_minutes"] += o["occupied_minutes"]
            day[action] += 1
            ledger.append(
                {
                    "ts": ts,
                    "event": action,
                    "item_id": item,
                    "bid": bid,
                    "qty": qty,
                    "cash_after": cash,
                    "ticket_cost": reserve,
                    "allowance_key": key,
                    "allowance_remaining": remaining,
                }
            )
        elif active is o:
            bought, sold, dumped, units = (
                o[k] for k in ("bought", "sold_at_ask", "liquidated", "inventory")
            )
            net = o["net_cash_flow_gp"]
            proceeds = bought * bid + net
            if (
                min(bought, sold, dumped, units, proceeds) < 0
                or bought > qty
                or sold + dumped + units != bought
                or net + units * bid != o["realized_matched_gp"]
            ):
                raise ValueError("Simulated trade fails unit or cash conservation")
            cash_before = cash
            cash += reserve + net
            # Unspent reserved GP plus after-tax sale proceeds go back to liquid cash.
            if cash != cash_before + (qty - bought) * bid + proceeds or cash < 0:
                raise ValueError("Cash release fails reconciliation")
            expires = min(ts, o["ts"] + 30 * 60) + 4 * 3600
            if bought:
                debits[key].append((expires, bought))
            if units:
                stock[item].update(units=units, cost_gp=units * bid)
            day.update(
                missed=int(bought == 0),
                uncertain=int(o["uncertain_active_buckets"] > 0),
                cash_change_gp=net,
                gain_at_cost_gp=o["realized_matched_gp"],
            )
            ledger.append(
                {
                    "ts": ts,
                    "issue": o["ts"],
                    "event": "released",
                    "item_id": item,
                    "reserved_gp": reserve,
                    "purchased_units": bought,
                    "sold_at_ask": sold,
                    "liquidated": dumped,
                    "retained_units": units,
                    "retained_cost_gp": units * bid,
                    "proceeds_gp": proceeds,
                    "net_cash_flow_gp": net,
                    "cash_before": cash_before,
                    "cash_after": cash,
                    "allowance_expires": expires if bought else None,
                }
            )
            active = None

    def summary(counts):
        return {k: counts[k] for k in (*COUNTS, "cash_change_gp", "gain_at_cost_gp")}

    total = Counter()
    for d in days.values():
        total.update(d)
    inventory_cost = sum(s["cost_gp"] for s in stock.values())
    if (
        cash != capital + total["cash_change_gp"]
        or cash + inventory_cost != capital + total["gain_at_cost_gp"]
        or active is not None
    ):
        raise ValueError("Account does not reconcile after the final release")
    minutes = total["occupied_minutes"]
    return {
        **summary(total),
        "starting_cash_gp": capital,
        "ending_cash_gp": cash,
        "inventory_at_cost_gp": inventory_cost,
        "inventory": dict(stock),
        "gp_per_occupied_hour_at_cost": 60 * total["gain_at_cost_gp"] / minutes
        if minutes
        else None,
        "gp_per_occupied_hour_at_zero": 60 * total["cash_change_gp"] / minutes if minutes else None,
        "days_by_issue": {d: summary(v) for d, v in days.items()},
        "ledger": ledger,
    }


def checked_clocks(report, picks_sha, forward):
    primary = report["scenarios"]["bid30m-exit2h-touch0.5"]
    clocks = primary["clock_ids"]
    if not clocks or clocks != sorted(set(clocks)) or len(clocks) != primary["common_clocks"]:
        raise ValueError("Expected unique, chronological common primary clocks")
    if forward:
        dates = {utc_date(FORWARD_START + day * DAY) for day in range(7)}
        if (
            report.get("choices_sha256") != picks_sha
            or "decision" not in report
            or set(primary["days"]) != dates
            or any(utc_date(t) not in dates for t in clocks)
        ):
            raise ValueError(
                "Expected the frozen November 20–26 forward replay and its original picks"
            )
    elif picks_sha != FROZEN_CHOICES or len(clocks) != 45 or max(clocks) >= FORWARD_START:
        raise ValueError("Expected the 45 registered development clocks and original choices")
    return primary, clocks


def run(market, candidates, clocks, evaluation, *, forward=False):
    choices_bytes = (evaluation / "choices.json").read_bytes()
    picks_sha = hashlib.sha256(choices_bytes).hexdigest()
    choices = json.loads(choices_bytes)
    primary_report = json.loads((evaluation / "economics.json").read_text())
    manifest, menus = load_menus(candidates, clocks)
    if (
        primary_report["source_sha256"] != digest(market)
        or primary_report["clocks_sha256"] != manifest["manifest_sha256"]
        or primary_report["candidates_sha256"] != manifest["candidates_sha256"]
    ):
        raise ValueError("Input market, clocks or candidates differ from the primary report")
    primary, clocks = checked_clocks(primary_report, picks_sha, forward)
    tape = ExecutionTape(market, {t: menus[t] for t in clocks})
    known = tape.known(tape.latest + 1)
    samples = []
    for t in clocks:
        picks = choices[str(t)]
        ids = {picks[arm] for arm in ARMS}
        selected = [r for r in menus[t] if r["item_id"] in ids]
        results, status = tape.outcomes(t, selected, SCENARIOS[0], known, tape.latest + 1)
        by_id = {r["item_id"]: r for r in results}
        if status != "scored" or by_id.keys() != ids:
            raise ValueError("A frozen choice was missing or could not settle")
        samples.append({arm: by_id[picks[arm]] for arm in ARMS})
    if any(primary[k] != v for k, v in comparison(samples, 2).items()):
        raise ValueError("Independent ticket outcomes differ from the registered primary report")
    return {
        "cohort": "forward_2026-11-20_to_2026-11-26" if forward else "retrospective_development",
        "common_clocks": len(clocks),
        "choices_sha256": picks_sha,
        "economics_sha256": digest(evaluation / "economics.json"),
        "market_sha256": primary_report["source_sha256"],
        "candidates_sha256": manifest["candidates_sha256"],
        "clocks_sha256": manifest["manifest_sha256"],
        "arms": {arm: fund([s[arm] for s in samples]) for arm in ARMS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("market", "candidates", "clocks", "evaluation", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--forward", action="store_true", help="Use the registered Nov 20–26 forward artifacts"
    )
    args = parser.parse_args()
    report = run(args.market, args.candidates, args.clocks, args.evaluation, forward=args.forward)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
