"""The Flip cockpit: one page of sections in the owner's order (sell & offers, buy now with volume
flips and more ideas, overnight, bank items), each also served alone at /flip/section/<name> so
the page can refresh one section in place without moving the reader."""

import itertools
import json
import math
import sqlite3
import statistics
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from functools import cached_property
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from jinja2 import pass_context
from markupsafe import Markup, escape
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from ge_advisor import (
    bank_alerts,
    bid_test,
    bridge_views,
    conversion_alerts,
    db,
    fill_record,
    freshness,
    fu_snapshot,
    ge_bridge,
    ge_events,
    holding_watch,
    ignore_list,
    ingest,
    lead,
    membership,
    ml_live,
    offer_ledger,
    reference_data,
    screener,
    settings,
    shadow_scores,
    shown_sells,
)
from ge_advisor.config import Config
from ge_advisor.engine import (
    day_range,
    end_of_session,
    filters,
    idle_slots,
    indicators,
    max_order,
    ml_slot,
    overnight,
    overnight_rule,
    overnight_signals,
    placement,
    score,
    start_of_day,
)
from ge_advisor.engine.features import BUCKET_5M, BUCKETS_PER_HOUR, HOUR
from ge_advisor.engine.model import OVERNIGHT_DEFAULTS, Candidate
from ge_advisor.engine.positions import RECENT_S
from ge_advisor.engine.tax import break_even_ask, net_proceeds
from ge_advisor.engine.verdict import held_call
from ge_advisor.pulse import Pulse
from ge_advisor.web import last_trades, public_stream, render_cache, trade_log

IDEA_ROWS = 30
NEXT_UP_ROWS = 3  # Buy now rows while every slot is taken
DIP_ROWS = 3
DAYLOW_ROWS = 5
SECTIONS = ("strip", "sell", "daylow", "buy", "overnight", "bank", "night", "morning")
WAIT_S = 2.0  # how long a section's ?wait=1 request waits for a newer result before "no change"
# Sections whose earlier result is corrected for what is certain now (sold stock, kept items).
GUARDED = frozenset({"sell", "buy", "daylow", "bank", "overnight", "night", "morning"})
# The order the render cache computes a query's parts in: the cheap ones first, so they are
# current soonest after new data. "page" is the full page's extras (title count, buy limits).
PART_ORDER = ("strip", "sell", "page", "daylow", "bank", "buy", "overnight", "night", "morning")
BANK_FLOOR_FRACTION = 0.001  # bank rows worth less than this share of the bankroll stay hidden
FLAG_UNSTABLE = "spread not persistent"
# Engine flags as short chips: (prefix, label, risk). A None label keeps the flag off the row; the
# "?" popover explains it instead.
FLAG_CHIPS = (
    (FLAG_UNSTABLE, "margin comes and goes", True),
    (filters.FLAG_SELLERS, "more sellers", True),
    (filters.FLAG_EDGE_UNDER_MOVE, "thin margin", True),
    ("market moved", "price moved", True),
    ("buy limit unknown", "buy limit unknown", True),
    ("weekly update window", "game update", True),
    ("spread spike", "unusual margin", True),
    ("volume spike", "unusual volume", True),
    ("price anomaly", "unusual price", True),
    ("hourly baseline", "patchy history", True),
    ("missing clock-hour", "some hours missing", False),
    ("in-sample", "estimate", False),
    ("trailing backtest", None, False),
)
HISTORY_REASONS = (
    "short history",
    "hourly baseline",
    "too few baseline returns",
    "too few paired",
    "too few comparable",
    "too few usable exit",
    "too few recent market updates",
)


def flag_chip(flag: str) -> dict | None:
    if flag.startswith(indicators.TAG_PREFIXES):  # "cheap vs (4): <why>"
        return {"label": flag.split(":", 1)[0], "risk": False}
    for prefix, label, risk in FLAG_CHIPS:
        if flag.startswith(prefix):
            return {"label": label, "risk": risk} if label else None
    return {"label": flag, "risk": True}


# Market conditions many rows can share at once: a chip only while fewer than half the rows of a
# table carry it, so it tells rows apart. The Why panel lists the flag either way.
SHARED_FLAGS = (FLAG_UNSTABLE, filters.FLAG_SELLERS, filters.FLAG_EDGE_UNDER_MOVE)


def row_tags(rows: list[dict]) -> bool:
    """Set each row's `tags`: the flags worth a chip because they tell rows apart. The weekly
    update window covers every row alike, so it leaves the rows (the panel says it once); a
    SHARED_FLAGS flag stays only while fewer than half of these rows have it. Returns whether any
    row was in the update window."""
    shared = {p: sum(any(f.startswith(p) for f in r["flags"]) for r in rows) for p in SHARED_FLAGS}
    update = False
    for r in rows:
        tags = []
        for f in r["flags"]:
            if f.startswith(filters.FLAG_UPDATE_WINDOW):
                update = True
                continue
            prefix = next((p for p in SHARED_FLAGS if f.startswith(p)), None)
            if prefix is None or 2 * shared[prefix] < len(rows):
                tags.append(f)
        r["tags"] = tuple(tags)
    return update


def next_up_budget(liquid: int, ge: dict | None, slots: int) -> dict:
    """With every slot taken, what one next-up offer is sized at: the free cash, or the gp of the
    smallest open offer (price x quantity) when the free cash is less, i.e. one slot's worth as
    the slots are used now. Offers are read from the GE Bridge snapshot, fresh or last seen."""
    sizes = (
        [
            s["price"] * s["qty"]
            for s in ge["slots"]
            if s["seen"] and s["state"] != "EMPTY" and s["slot"] < slots
        ]
        if ge and ge["ge_loaded"]
        else []
    )
    smallest = min((gp for gp in sizes if gp > 0), default=0)
    free = max(0, liquid)
    if free >= smallest:
        return {"amount": free, "source": "free"}
    return {"amount": smallest, "source": "offer"}


def _slot_rank(entry: dict, market_stale: bool) -> tuple[int, bool]:
    """(urgency, needs the owner) for one slot: collect first, then moves and cancels, quiet
    offers, and the ones going fine."""
    estimate = (entry["probable_fill"] or {}).get("estimate")
    verdict = entry["verdict"]
    if verdict in ("buy_complete", "sell_complete"):
        return 0, True
    if estimate == "likely_filled":
        return 0, True
    if estimate == "partly":
        return 1, True
    if market_stale:
        return 5, False
    if entry["action"] in ("reprice", "cancel"):  # behind, hold or cut moves, no margin, dead
        return 2, True
    if verdict == "no_trades":
        return 4, False
    return (5 if verdict in ("filling", "at_market", "hold") else 6), False


def _held_rank(row: dict, market_stale: bool) -> tuple[int, bool]:
    if row["cost_status"] == "unknown":
        return 7, False  # carried, cost never seen: maybe not stock to sell at all
    if market_stale:
        return 3, row["break_even"] is not None
    if row["verdict"] == "no_trades":
        return 4, False
    return (2 if row["verdict"] == "cut" else 1), True


def action_rows(board: list[dict], held: dict, market_stale: bool) -> list[dict]:
    """GE slots and items to sell as one list, most urgent first. Each row keeps its source
    dict's keys plus kind ("slot" / "held"), key (a stable DOM id), rank and needs (counted in
    the page title)."""
    rows = []
    for entry in board:
        rank, needs = _slot_rank(entry, market_stale)
        rows.append(
            entry | {"kind": "slot", "key": f"slot-{entry['slot']}", "rank": rank, "needs": needs}
        )
    for row in held.get("rows", []) if held else []:
        if trade_log.waiting_banked(row):  # off the GE for now: listed under the table instead
            continue
        rank, needs = _held_rank(row, market_stale)
        rows.append(
            row
            | {
                "kind": "held",
                "key": f"held-{row['item_id']}",
                "rank": rank,
                "needs": needs,
                "to_list": row["qty"],
            }
        )
    rows.sort(key=lambda r: (r["rank"], r.get("slot", 99), r["name"].casefold()))
    return rows


def _sells(row: dict) -> bool:
    """Carried stock, an open sell, or confirmed units left in a finished offer's box."""
    if row["kind"] == "held":
        return True
    if row.get("bond_purchase"):
        return False
    if row["verdict"] in ("buy_complete", "sell_complete"):
        return (row["collect_qty"] or 0) > 0
    return row["side"] == "sell"


def _sell_call(panel, slot, row, price, qty, action, **record) -> list[dict]:
    """One shown sell call for shown_sells.record, or none without a price and quantity to type.
    Only whole gp and units are recorded (the table's columns are STRICT INTEGER)."""
    if any(type(v) is not int or v <= 0 for v in (price, qty)):
        return []
    record = {k: v for k, v in record.items() if v is not None}
    return [
        {
            "panel": panel,
            "slot": slot,
            "item_id": row["item_id"],
            "price": price,
            "qty": qty,
            "verdict": row.get("verdict"),
            "action": action,
            "record": record,
        }
    ]


def sell_calls(actions: list[dict], market_stale: bool, inventory_stale: bool) -> list[dict]:
    """The sell price and quantity each Sell & offers row tells the owner to type, as
    _flip_sell.html's step shows them (r68 R1): carried stock to list, a bought slot's units to
    list on collection, and each open sell's new or kept price."""
    out = []
    for r in actions:
        paused = market_stale and r["verdict"] not in ("buy_complete", "sell_complete")
        extra = {"break_even": r.get("break_even"), "basis": r.get("basis"), "note": r.get("note")}
        if r["kind"] == "held":
            if inventory_stale:
                continue
            if r["cost_status"] == "unknown":
                price = None if paused else r["market_ask"]
            else:
                price = r["break_even"] if paused else r["suggested_ask"]
            out += _sell_call(
                "sell",
                None,
                r,
                price,
                r["to_list"],
                "list",
                **extra,
                market=r.get("market_ask"),
                cost=r["cost_status"],
                paused=paused,
            )
            continue
        estimate = (r["probable_fill"] or {}).get("estimate")
        if (paused and not estimate) or estimate == "likely_filled":
            continue
        extra |= {"listed": r["price"], "market": r.get("market"), "estimate": estimate}
        if r["side"] == "buy":
            if (
                r["verdict"] == "buy_complete"
                and r["action"] == "list"
                and r["collect_gp"] is not None
            ):
                out += _sell_call(
                    "sell", r["slot"], r, r["action_price"], r["action_qty"], "list", **extra
                )
        elif r["verdict"] not in ("sell_complete", "stale", "no_price") and r["action"] != "cancel":
            if r["action"] == "reprice":
                action = "cut" if r["verdict"] == "cut" else "reprice"
                out += _sell_call(
                    "sell", r["slot"], r, r["action_price"], r["action_qty"], action, **extra
                )
            else:
                out += _sell_call("sell", r["slot"], r, r["price"], r["remaining"], "keep", **extra)
    return out


def checklist_sell_calls(plan: dict, panel: str, inventory_stale: bool) -> list[dict]:
    """The sells the Done for today or Start of day checklist shows (_macros.html hold_steps and
    the collect step): open sells moved or left, carried stock listed or cut, bought units listed
    once collected."""
    out = []
    for e in plan.get("sells", ()):
        extra = {"listed": e["price"], "market": e.get("market"), "break_even": e.get("break_even")}
        if e["action"] == "reprice" and e["action_price"]:
            action = "cut" if e["verdict"] == "cut" else "reprice"
            out += _sell_call(
                panel, e["slot"], e, e["action_price"], e["action_qty"], action, **extra
            )
        elif e["action"] != "cancel":
            out += _sell_call(
                panel, e["slot"], e, e["price"], e["qty"] - e["filled"], "keep", **extra
            )
    if not inventory_stale:
        for h in plan.get("held", ()):
            if h["verb"]:
                action = "cut" if h["verb"] == "Cut" else "list"
                out += _sell_call(
                    panel,
                    None,
                    h,
                    h["price"],
                    h["qty"],
                    action,
                    why=h["why"],
                    deadline=h["deadline"],
                )
    for e in plan.get("collect", ()):
        if e["side"] == "buy" and e["action"] == "list":
            out += _sell_call(
                panel,
                e["slot"],
                e,
                e["action_price"],
                e["action_qty"],
                "list",
                break_even=e.get("break_even"),
                basis=e.get("basis"),
            )
    return out


def bank_sell_calls(bank: dict, market_stale: bool) -> list[dict]:
    """The Bank panel's sells (_flip_bank.html): each banked item above its usual price, at its
    ask; none while prices are stale, when the panel shows no rows."""
    if market_stale:
        return []
    return [
        call
        for r in bank.get("rows", ())
        for call in _sell_call(
            "bank",
            None,
            r,
            r["ask"],
            r["qty"],
            "list",
            usual=r.get("usual"),
            proceeds=r.get("proceeds"),
        )
    ]


def range_chart(series: list[tuple[int, float | None, float | None]], bid: int, ask: int) -> dict:
    """SVG geometry for a 24 h hourly price band with the offer's buy and sell lines (viewBox
    240 x 80). Empty when fewer than two hours have prices."""
    points = [(ts, hi, lo) for ts, hi, lo in series if hi is not None or lo is not None]
    if len(points) < 2:
        return {}
    values = [v for _, hi, lo in points for v in (hi, lo) if v is not None] + [bid, ask]
    low, high = min(values), max(values)
    pad = (high - low) * 0.08 or 1
    low, high = low - pad, high + pad
    width, height, n = 240, 80, len(points)

    def x(i: int) -> float:
        return round(i / (n - 1) * width, 1)

    def y(v: float) -> float:
        return round(height - (v - low) / (high - low) * height, 1)

    top = [f"{x(i)},{y(hi if hi is not None else lo)}" for i, (_, hi, lo) in enumerate(points)]
    bottom = [f"{x(i)},{y(lo if lo is not None else hi)}" for i, (_, hi, lo) in enumerate(points)]
    lows = [lo for _, _, lo in points if lo is not None]
    highs = [hi for _, hi, _ in points if hi is not None]
    buy_y, sell_y = y(bid), y(ask)
    # Keep the two labels apart when the lines are close.
    buy_pct, sell_pct = buy_y / height * 100, sell_y / height * 100
    if abs(buy_pct - sell_pct) < 16:
        buy_pct, sell_pct = max(buy_pct, sell_pct + 16), min(sell_pct, buy_pct - 16)
    return {
        "top": " ".join(top),
        "bottom": " ".join(bottom),
        "band": " ".join(top + bottom[::-1]),
        "buy_y": buy_y,
        "sell_y": sell_y,
        "buy_pct": round(buy_pct, 1),
        "sell_pct": round(sell_pct, 1),
        "low": round(min(lows)) if lows else None,
        "high": round(max(highs)) if highs else None,
    }


def offer_view(c, exempt: frozenset[int]) -> dict:
    """One offer row, the same keys for every profile and source (plan, idea, overnight)."""
    n = c.numbers
    profit = c.unit_profit or 0
    return {
        "item_id": c.item_id,
        "name": c.name,
        "bid": c.bid,
        "ask": c.ask,
        "qty": c.qty,
        "unit_profit": profit,
        "tax": c.ask - c.bid - profit,
        "break_even": break_even_ask(c.bid, c.item_id in exempt),
        "profit_if_filled": n.get("profit_if_filled", c.qty * profit),
        "ep": c.ep,
        "lead": c.ep,  # Flip now rows get lead_view's scaled figure and range in Cockpit.views
        "sold": n.get("expected_sold_units"),
        "cost": c.capital_tied,
        "roi": profit / c.bid if c.bid else 0.0,
        "buy_h": n.get("buy_time_h"),
        "sell_h": n.get("sell_time_h"),
        "vol_buy": n.get("hourly_buy_vol"),
        "vol_sell": n.get("hourly_sell_vol"),
        "limit_remaining": n.get("limit_remaining"),
        "buy_limit": n.get("buy_limit"),
        "bound": n.get("quantity_bound"),
        "slot_cash": n.get("cash_per_slot"),
        "completed": n.get("expected_completed_qty"),
        "unsold": n.get("expected_unsold_qty"),
        "score": n.get("score"),
        "fill_frequency": n.get("fill_frequency"),
        "nights": n.get("nights_used"),
        "flags": c.flags,
        "numbers": n,
        "in_plan": c.selected,
        "bid_arm": n.get("bid_arm"),
        "control_bid": n.get("control_bid"),
        "bid_ref": n.get("bid_ref"),
        "quote_join": n.get("quote_join", 0),
    }


def flip_view(f: dict, exempt: frozenset[int]) -> dict:
    """A volume flip (max_order.volume_flips) in offer_view's keys."""
    return {
        "item_id": f["item_id"],
        "name": f["name"],
        "bid": f["bid"],
        "ask": f["ask"],
        "qty": f["max_buy"],
        "unit_profit": f["unit_profit"],
        "tax": f["ask"] - f["bid"] - f["unit_profit"],
        "break_even": break_even_ask(f["bid"], f["item_id"] in exempt),
        "profit_if_filled": f["quick_profit"],
        "ep": f["ep"],
        "lead": f["ep"],
        "cost": f["cost"],
        "roi": f["roi"],
        "buy_h": f["buy_time_h"],
        "sell_h": f["sell_time_h"],
        "vol_buy": f["hourly_buy_vol"],
        "vol_sell": f["hourly_sell_vol"],
        "limit_remaining": f["limit_remaining"],
        "buy_limit": f["buy_limit"],
        "bound": f["quantity_bound"],
        "flags": f["flags"],
        "in_plan": f["in_plan"],
        "bid_arm": f.get("bid_arm"),
        "control_bid": f.get("control_bid"),
        "bid_ref": f.get("bid_ref"),
        "quote_join": f.get("quote_join", 0),
    }


def dip_view(
    row: dict, cash: int, exempt: frozenset[int], *, horizon_cap: int | None = None
) -> dict:
    """A screener.dip_rows entry as one row, bought up to the buy limit left or `cash`. The day's
    range comes with it: what listing 1 gp under the day's high would keep after tax."""
    d = row["dip"]
    left = max(0, row["buy_limit"] - row["limit_used"])
    cap = left if horizon_cap is None else horizon_cap
    bound = "buy limit"
    if horizon_cap is not None:
        # Only enlarge a dip into later buy windows if the existing sell-volume test
        # supports the extra units. The same test below still screens the original lot.
        sellable = int(
            d.at_ask_units * (overnight_signals.SELL_CAPTURE / overnight_signals.SELL_SHARE)
        )
        if cap > max(left, sellable):
            cap, bound = max(left, sellable), "sell volume"
    qty = min(cap, cash // d.bid)
    unit = net_proceeds(d.ask, row["item_id"] in exempt) - d.bid
    high = (
        None
        if d.day_high is None
        else net_proceeds(d.day_high - 1, row["item_id"] in exempt) - d.bid
    )
    return {
        "item_id": row["item_id"],
        "name": row["name"],
        "bid": d.bid,
        "ask": d.ask,
        "qty": qty,
        "bound": bound if qty == cap else "cash share",
        "unit_profit": unit,
        "profit_if_filled": qty * unit,
        "cost": d.bid * qty,
        "depth": d.depth,
        "far_under_week": d.far_under_week,
        "under_week": d.under_week,
        "record": d.dips,
        "recovered": d.recovered,
        "at_ask_units": d.at_ask_units,
        "day_low": d.day_low,
        "day_high": d.day_high,
        "high_unit": high,
        "high_gp": None if high is None else qty * high,
        "limit_remaining": left,
        "buy_limit": row["buy_limit"],
        "key": ("group", row["buy_limit_group"])
        if row["buy_limit_group"] is not None
        else ("item", row["item_id"]),
    }


def hold_view(row: dict, call, exempt: frozenset[int]) -> dict:
    """A held item (trade_log.holdings_view row) with its sell-or-hold call, or verdict None
    when the item has too few recent trades to call."""
    qty = row["qty"]
    cost = row.get("avg_cost")
    view = {
        "item_id": row["item_id"],
        "name": row["name"],
        "qty": qty,
        "avg_cost": cost,
        "verdict": None,
        "ask": None,
        "value": 0,
        "vs_cost": None,
    }
    if call is None:
        return view
    proceeds = net_proceeds(call.ask, row["item_id"] in exempt)
    return view | {
        "verdict": call.verdict,
        "ask": call.ask,
        "going": call.going,
        "usual": call.usual,
        "depth": call.depth,
        "value": qty * proceeds,
        "vs_cost": None if cost is None else qty * (proceeds - cost),
    }


def lead_view(session_profit: float, tier: object, info: dict) -> dict:
    """A Flip now row's lead (lead.py): the session profit scaled by its band's kept share, and
    the range around the unscaled figure, all in integer gp."""
    raw = round(session_profit)
    kept = info["kept"][lead.band_index(tier)]
    low, high = lead.lead_range(raw, info["range"])
    return {"lead": lead.shown(raw, kept), "lead_raw": raw, "kept": kept, "lead_lo": low,
            "lead_hi": high, "range_own": info["range_own"]}  # fmt: skip


def fill_view(n: dict, qty: int, record: dict) -> dict | None:
    """The fill column of a Flip now row from its engine numbers: per leg, how the owner's offers
    at a similar market pace filled (fill_record.leg), or the curve's time labelled as an
    estimate while his record is too short (`estimate_h`). A bid the curve credits with almost
    none of the last hour's instant-sells is a dip bid: `dip` carries his record of such bids,
    or the curve's expected units bought this session when he has placed none. None for rows
    without touch-curve numbers (Overnight)."""
    k = n.get("K") or 0
    if n.get("touch_buy") is None or n.get("touch_sell") is None or not k:
        return None
    out = {}
    for side, units, hours in (
        ("buy", n["touch_buy"], n.get("buy_time_h")),
        ("sell", n["touch_sell"], n.get("sell_time_h")),
    ):
        own = fill_record.leg(record, side, fill_record.pace_h(qty, units, k))
        out[side] = own if own is not None else {"estimate_h": hours}
    instant_sells = (n.get("hourly_buy_vol") or 0) * k / BUCKETS_PER_HOUR
    dip = fill_record.is_dip(n["touch_buy"], instant_sells)
    out["dip"] = (
        (record["buy"]["dip"] | {"expected_bought": n.get("expected_bought_qty")}) if dip else None
    )
    return out


def empty_reason(c: "Cockpit") -> dict | None:
    """Why the plan has no offers, naming the real cause; None when it has some."""
    meta, budget = c.screen_meta, c.budget
    if meta.get("stale"):
        return {"code": "stale", "age_s": c.market["age_s"]}
    if meta.get("newest_ts") is None:
        return {"code": "no_market"}
    if budget["source"] == "live" and not c.ge["cash_known"]:
        return {"code": "no_cash"}
    if c.plan_rows or c.next_up_rows:
        return None
    if budget["slots"] <= 0:
        return {"code": "no_slots", "kept": budget["reserved_slots"]}
    if budget["amount"] <= 0:
        return {"code": "no_budget"}
    passed = [x for x in c.candidates if x.passed]
    failures = sorted(meta.get("failures", {}).items(), key=lambda row: (-row[1], row[0]))
    if not passed:
        history = bool(failures) and all(r.startswith(HISTORY_REASONS) for r, _ in failures)
        return {
            "code": "history" if history else "filtered",
            "failures": failures[:4],
            "considered": meta.get("considered"),
        }
    if all(x.qty <= 0 for x in passed):
        return {"code": "slot_cash", "slot_cash": meta.get("plan_slot_cash")}
    return {"code": "no_profit", "passed": len(passed)}


def night_hold_row(row: dict, night: dict | None, until: int) -> dict:
    """One held item for the end-of-session checklist: the intraday call (holdings_view `row`)
    and the overnight call (hold_view `night`, or None) as one step with one price. The list
    price always comes from the view (its suggested ask, or its market ask when the cost is
    unknown), so the checklist and Sell & offers never disagree on it. The overnight call adds
    one thing: an item in a dip lists at its usual (24 h median) price when that is higher,
    until `until` (R8: that beat listing at the market). The intraday hold limit wins (cut).
    """
    qty = row["qty"]
    intraday = row.get("verdict")
    price = (
        row.get("suggested_ask") if row.get("suggested_ask") is not None else row.get("market_ask")
    )
    verb, why, deadline = None, None, None
    if price is not None:
        verb, why = "List at", "the going price"
        if intraday == "cut":
            verb, why = "Cut", row.get("note") or "held past your limit"
        elif night is not None and night.get("verdict") == "hold" and night["ask"] > price:
            price, deadline = night["ask"], until
            why = f"{-night['depth'] * 100:.1f}% under its 24 h price"
        elif intraday == "hold":
            why, deadline = "break-even: market under your cost", until
    return {
        "item_id": row["item_id"],
        "name": row["name"],
        "qty": qty,
        "verb": verb if qty > 0 else None,
        "price": price,
        "why": why,
        "deadline": deadline,
    }


def listing_slots(held, collect, buys) -> int:
    """A single slot lists an item's carried units and the units due back from offers."""
    return len(
        {h["item_id"] for h in held if h["verb"] is not None}
        | {e["item_id"] for e in collect if e["listing_qty"] > 0}
        | {b["item_id"] for b in buys if b["call"].action == "cancel" and b["listing_qty"] > 0}
    )


def checklist_cash(ge: dict | None, ctx, manual_cash: bool) -> int:
    """The coins a checklist (Done for today, Start of day) plans with: a what-if budget as typed;
    with a fresh snapshot the carried coins and the bank's when recently seen; with a stale one
    the coins then, banked ones when ever seen (gp in open offers comes in through the cancels)."""
    if manual_cash or ge is None:
        return max(0, ctx.liquid)
    if ge["fresh"]:
        return (ge["inventory_cash"] if ge["cash_known"] else 0) + (
            ge["bank_cash"] if ge["total_cash_known"] else 0
        )
    bank = ge["bank_cash"] if ge["bank_loaded"] and ge["bank_seen"] else 0
    return ge["inventory_cash"] + bank


def warm_hour_caches(cfg: Config, now: int) -> None:
    """What a page would otherwise compute first in each hour: the dip scan and the overnight
    rule's two weeks of history for the hour's universe (ingest runs this after hourly fetches)."""
    screener.warm_hour_dips(cfg, now)
    conversion_alerts.warm(cfg, now)
    with closing(db.account_connection(cfg)) as conn, conn:
        conn.execute("BEGIN")
        params = settings.load_params("overnight")
        exempt = reference_data.load_tax_exempt()
        ctx, _ = trade_log.plan_context(conn, now, cfg, exempt, params, mode="overnight")
        universe = screener.overnight_universe(conn, now, cfg, ctx.bankroll)
        screener.hour_baselines(conn, universe, now, cfg, params)


def positions(cands, rows) -> dict[int, int]:
    """Each of `rows`' 1-based position among the passed offers of `cands`, a screen's ranked list,
    which lists them in the engine's order (the record of a shown row, DECISIONS 189)."""
    wanted = {r.item_id for r in rows}
    passed = (c for c in cands if c.passed)
    return {c.item_id: i for i, c in enumerate(passed, 1) if c.item_id in wanted}


def uncertain_returns(collect: list[dict], buys: list[dict]) -> bool:
    """A checklist budget counts confirmed returns or their conservative lower bound."""
    return any(e["collect_minimum"] or e["collect_gp"] is None for e in collect) or any(
        b["call"].action == "cancel"
        and b["collected_gp"] is None
        and b["price"] * b["filled"] > b["spent"]
        for b in buys
    )


class Cockpit:
    """What the sections show, computed on first use inside one read transaction."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        now: int,
        cfg: Config,
        query: dict,
        plan: tuple | None = None,
    ):
        self.conn, self.now, self.cfg = conn, now, cfg
        self.query = query  # what-if budget/slots, as given
        self.exempt = reference_data.load_tax_exempt()
        self._plan = plan  # (ctx, budget) to plan Buy now with instead of the account's

    # --- account and budget ---

    @cached_property
    def params(self):
        return settings.load_params("session")

    @cached_property
    def night_params(self):
        return settings.load_params("overnight")

    @cached_property
    def checklist_params(self):
        p = self.night_params
        start = self.query.get("sell_hour")
        if start is None:
            return p
        return replace(p, play_start_h=start, play_end_h=(start + 5) % 24 or 24)

    def _plan_context(self, params, mode: str, board=None):
        gp, n = trade_log.what_if(self.query.get("budget"), self.query.get("slots"), params)
        return trade_log.plan_context(
            self.conn, self.now, self.cfg, self.exempt, params, mode=mode, budget=gp, slots=n,
            board=board,
        )  # fmt: skip

    @cached_property
    def planned(self):
        if self._plan:
            return self._plan
        # Live, Buy now counts the gp and slots of the bids the board calls to cancel.
        board = self.board if self.ge and self.ge["fresh"] else None
        return self._plan_context(self.params, "session", board)

    @property
    def ctx(self):
        return self.planned[0]

    @property
    def budget(self) -> dict:
        return self.planned[1]

    @cached_property
    def ge(self) -> dict | None:
        return ge_bridge.load(self.conn, self.now)

    @cached_property
    def snap(self) -> trade_log.Snapshot:
        return trade_log.Snapshot(self.conn, self.now, self.cfg, self.params, self.exempt)

    @cached_property
    def market(self) -> dict:
        recent, _ = screener.recent_bucket_ts(self.conn, self.now, self.cfg, self.params.k_recent)
        newest = recent[-1] if recent else None
        age = None if newest is None else self.now - newest
        stale = age is None or age > ingest.bucket_stale_after_s("5m", self.cfg)
        return {"newest_ts": newest, "age_s": age, "stale": stale}

    @cached_property
    def flips(self) -> dict:
        return bridge_views.flip_profit(self.conn, now=self.now, tz=self.cfg.display_tz)

    # --- sell & offers ---

    @cached_property
    def board(self) -> list[dict]:
        return trade_log.slot_board(self.snap, self.ge)

    @cached_property
    def watched_ids(self) -> set[int]:
        return holding_watch.watched_ids(self.conn)

    @cached_property
    def ignored(self) -> frozenset[int]:
        """Items the player ignores (ignore_list): out of every buy screen before ranking, so
        the next candidate takes the slot and cash."""
        return ignore_list.ids(self.conn)

    @property
    def ignoring(self) -> dict:
        # Passed only when non-empty: without a list the screens are called exactly as before.
        return {"ignored": self.ignored} if self.ignored else {}

    @cached_property
    def holdings(self) -> dict:
        return trade_log.holdings_view(self.snap, self.ge, self.ctx.bankroll)

    @cached_property
    def actions(self) -> list[dict]:
        rows = action_rows(self.board, self.holdings, self.market["stale"])
        relative = screener.relative_flags(self.conn, self.now, self.cfg)
        ranges = self.day_ranges
        for r in rows:
            if r["kind"] == "held" and self.ge and self.ge["logged_in"] and not self.ge["fresh"]:
                r["needs"] = False
            if r["kind"] == "slot" and r["item_id"] in relative:
                r["relative"] = relative[r["item_id"]]
            if _sells(r) and r["item_id"] in ranges:
                r["day"] = ranges[r["item_id"]]
        return rows

    @cached_property
    def day_ranges(self) -> dict[int, day_range.DayRange]:
        """The day's instant-buy range and the 15-min price (engine/day_range.py) of each item
        held, just bought or listed for sale; none on stale prices. The last day of hourly
        buckets of these few items is one read."""
        if self.market["stale"]:
            return {}
        ids = {r["item_id"] for r in self.holdings.get("rows", [])}
        ids |= {e["item_id"] for e in self.board if _sells(e | {"kind": "slot"})}
        if not ids:
            return {}
        hourly, known = screener.recent_hours(self.conn, ids, self.now, self.cfg)
        out = {}
        for i in ids:
            by_ts = {b.ts: b for b in hourly.get(i, ())}
            rng = day_range.day_range(by_ts, known, self.snap.recent_buckets(i), self.now)
            if rng is not None:
                out[i] = rng
        return out

    @property
    def near_high(self) -> int:
        """Items held, just bought or listed whose instant-buy price is near its day's high."""
        return len({r["item_id"] for r in self.actions if r.get("day") and r["day"].near_high})

    @property
    def action_count(self) -> int:
        return sum(r["needs"] for r in self.actions)

    @cached_property
    def idle(self) -> idle_slots.IdleLine | None:
        """The strip's empty-slot line (engine/idle_slots.py), only from a fresh, logged-in
        snapshot whose slots and coins are known, on fresh prices, while Buy now plans from it.
        How long each slot has been empty comes from the event log: per slot its latest offer
        event, with the latest plugin start, login and logout of the last week."""
        ge, budget = self.ge, self.budget
        if (
            not ge
            or not ge["slots_known"]
            or not ge["cash_known"]
            or budget["source"] != "live"
            or budget["slots"] <= 0
            or self.market["stale"]
        ):
            return None
        total = self.params.slots if self.params.members else min(self.params.slots, 3)
        empty = [s["slot"] for s in ge["slots"] if s["state"] == "EMPTY" and s["slot"] < total]
        if not empty:
            return None
        since_ms = (self.now - 7 * 86400) * 1000
        rows = self.conn.execute(
            "SELECT max(t_ms), type, slot FROM ge_bridge_events WHERE t_ms >= ? "
            "AND type IN ('baseline', 'placed', 'cleared') GROUP BY slot "
            "UNION ALL SELECT max(t_ms), type, NULL FROM ge_bridge_events WHERE t_ms >= ? "
            "AND type IN ('start', 'login', 'logout') GROUP BY type",
            (since_ms, since_ms),
        ).fetchall()
        events = [(t // 1000, kind, slot) for t, kind, slot in sorted(rows, key=lambda r: r[0])]
        durations = idle_slots.empty_for(events, empty, self.now)
        if not any(s >= idle_slots.EMPTY_SLOT_S for s in durations.values()):
            return None  # spares the Buy now screen on a strip refresh
        costs = [c.capital_tied for c in self.plan_rows if c.qty > 0]
        cash = ge["inventory_cash"]
        return idle_slots.idle_line(durations, budget["slots"], cash, min(costs, default=None))

    # --- buy now ---

    @cached_property
    def next_up(self) -> dict | None:
        """Every slot taken (or kept for selling): the budget next-up rows are sized at. None while
        a slot is free. A what-if budget is used as given."""
        if self.budget["slots"] > 0:
            return None
        if self.budget["source"] == "manual":
            return {"amount": max(0, self.ctx.liquid), "source": "what-if"}
        slots = self.params.slots if self.params.members else min(self.params.slots, 3)
        return next_up_budget(self.ctx.liquid, self.ge, slots)

    @cached_property
    def full_screen(self):
        """The screen with the Buy plan for every free slot."""
        ctx = self.ctx
        if self.next_up is not None:
            # No slot to plan: every offer is sized as one slot holding the next-up budget.
            ctx = replace(ctx, liquid=self.next_up["amount"])
        return screener.run_screen(self.conn, self.now, self.cfg, self.params, ctx, **self.ignoring)

    @cached_property
    def model(self) -> ml_live.Model | None:
        """The ranker Codex publishes, which chooses Buy now (DECISIONS 185); None while the
        setting is unset, nothing valid is published or the bid life is set (its inputs were
        fitted on the half-session buy window), and Buy now is the engine's own."""
        if self.params.bid_life_min > 0:
            return None
        return ml_live.current(self.cfg)

    @cached_property
    def screened(self):
        """The screen as Buy now shows it. With a published model and a free slot the plan is
        the model's (engine/ml_slot.plan): its offers replace the engine's plan, every other
        offer stays as screened for one slot. Without either, the engine's own plan."""
        ranked, meta = self.full_screen
        model = self.model
        n = max_order.plan_slots(self.params, replace(self.ctx, slots=meta.get("free_slots") or 0))
        if model is None or self.next_up is not None or meta.get("stale") or n < 1:
            return ranked, meta
        found = ml_slot.plan(model.ranker, ranked, self.params, self.ctx.liquid, n, self.now)
        if found is None:
            return ranked, meta
        planned, plan_meta = found
        # Marked for the record only (ml_live.ALL_KEY); never stored with the row.
        chosen = {
            c.item_id: replace(c, numbers={**c.numbers, "ml_ranked": model.model_id})
            for c in planned
            if c.selected
        }
        rows = [
            chosen.get(c.item_id) or (ml_slot.unselected(c, self.params) if c.selected else c)
            for c in ranked
        ]
        # The screen marked the volume flips of its own plan.
        flips = [f | {"in_plan": f["item_id"] in chosen} for f in meta.get("volume_flips", [])]
        return rows, meta | plan_meta | {"volume_flips": flips}

    @property
    def candidates(self):
        return self.screened[0]

    @property
    def screen_meta(self) -> dict:
        return self.screened[1]

    @cached_property
    def plan_rows(self):
        return [c for c in self.candidates if c.passed and c.selected]

    @property
    def next_up_rows(self):
        """The plan's own ranking, for when a slot frees; open and held items stay excluded."""
        return self.next_up_scored[0]

    @cached_property
    def next_up_scored(self) -> tuple[list, dict[int, float | None]]:
        """The next-up rows and, when the published model chose them, its pool's scores."""
        if self.next_up is None:
            return [], {}
        if self.model is None:
            return max_order.top_offers(self.candidates, NEXT_UP_ROWS), {}
        # With a published model, chosen as it chooses the plan (DECISIONS 185).
        model = self.model.model_id
        rows, scores = ml_slot.next_up(self.model.ranker, self.candidates, NEXT_UP_ROWS, self.now)
        return [replace(c, numbers={**c.numbers, "ml_ranked": model}) for c in rows], scores

    @cached_property
    def test(self) -> dict:
        """The bid placement test's state (bid_test.status)."""
        return bid_test.status(self.conn, self.now, self.params.bid_experiment)

    @cached_property
    def arms(self) -> dict[int, placement.Arm]:
        """This hour's test arm of each item in the plan, the next-up picks or the volume flips
        that is in the test (engine/placement.py); none while the test is off or stopped. Ideas,
        Overnight bids and the day-low strip keep their own bids and are never in it."""
        if not self.test["assigning"]:
            return {}
        ids = {c.item_id for c in self.plan_rows + self.next_up_rows}
        ids |= {f["item_id"] for f in self.screen_meta.get("volume_flips", [])}
        p, out = self.params, {}
        for c in self.candidates:
            if c.item_id in ids and c.bid is not None and c.ask is not None:
                exempt = c.item_id in self.exempt
                passes = placement.quote_passes(
                    c.ask, exempt, p.min_unit_profit, p.min_margin_fraction
                )
                arm = placement.choose(c.item_id, c.bid, c.numbers, self.now, passes)
                if arm is not None:
                    out[c.item_id] = arm
        return out

    def armed(self, cands) -> list:
        """`cands` at their test arm's bid where they have one."""
        return [
            placement.with_arm(c, self.arms[c.item_id], c.item_id in self.exempt)
            if c.item_id in self.arms
            else c
            for c in cands
        ]

    @cached_property
    def volume_flips(self) -> list[dict]:
        """The screen's volume flips, at their test arm's bid where they have one."""
        return [
            placement.flip_with_arm(f, self.arms[f["item_id"]], f["item_id"] in self.exempt)
            if f["item_id"] in self.arms
            else f
            for f in self.screen_meta.get("volume_flips", [])
        ]

    @cached_property
    def test_flips(self) -> list:
        """Volume flips in the test and not in the plan, as candidates at the flip's size, so a
        buy of one links to the row it copied (the plan's own rows are recorded anyway)."""
        cands = {c.item_id: c for c in self.candidates}
        out = []
        for f in self.volume_flips:
            if f.get("bid_arm") is None or f["in_plan"]:
                continue
            sized = max_order.resize(
                cands[f["item_id"]], f["max_buy"], f["quantity_bound"], self.params
            )
            arm = self.arms[f["item_id"]]
            armed = placement.with_arm(sized, arm, f["item_id"] in self.exempt)
            out.append(replace(armed, passed=True))
        return out

    @cached_property
    def ideas(self):
        shown = {c.item_id for c in self.next_up_rows}
        return [
            c for c in self.candidates if c.passed and not c.selected and c.item_id not in shown
        ][:IDEA_ROWS]

    def series(self, item_ids) -> dict[int, list]:
        """Last 24 h of hourly instant-buy (high) and instant-sell (low) prices per item."""
        ids = tuple(item_ids)
        if not ids:
            return {}
        out: dict[int, list] = {i: [] for i in ids}
        marks = ",".join("?" for _ in ids)
        for item_id, ts, high, low in self.conn.execute(
            f"SELECT item_id, ts, avg_high, avg_low FROM bucket_1h WHERE item_id IN ({marks}) "
            "AND ts >= ? AND ts <= ? ORDER BY ts",
            (*ids, self.now - 24 * 3600, self.now),
        ):
            out[item_id].append((ts, high, low))
        return out

    @cached_property
    def fill_record(self) -> dict:
        return fill_record.load(self.conn, self.now, self.cfg)

    @cached_property
    def lead_info(self) -> dict:
        return lead.load(self.conn, self.now, self.cfg, self.params)

    def views(self, cands, charts: bool = False) -> list[dict]:
        rows = [offer_view(c, self.exempt) for c in cands]
        for c, r in zip(cands, rows, strict=True):
            r["fills"] = fill_view(c.numbers, c.qty, self.fill_record)
            tier = c.numbers.get("liquidity_tier")
            if r["fills"] is not None:  # Flip now rows; Overnight leads with profit if filled
                r |= lead_view(c.ep, tier, self.lead_info)
            # A test arm's bid moves the lead; the rows keep the control's order.
            control = c.numbers.get("control_ep")
            if control is not None:
                r["order"] = (
                    lead_view(control, tier, self.lead_info)["lead"]
                    if r["fills"] is not None
                    else control
                )
        if charts:
            series = self.series(r["item_id"] for r in rows)
            for r in rows:
                r["chart"] = range_chart(series.get(r["item_id"], []), r["bid"], r["ask"])
        return rows

    # --- overnight ---

    @cached_property
    def night(self):
        ctx, budget = self._plan_context(self.night_params, "overnight")
        p = self.night_params
        schedule = overnight.execution_schedule(
            self.now, p.horizon_h, p.play_start_h, p.play_end_h, self.cfg.display_tz
        )
        common = {"budget": budget, "schedule": schedule, "until": self.until, "holds": self.holds}
        if budget["source"] == "live" and not (self.ge and self.ge["total_cash_known"]):
            return common | {"rows": [], "meta": {}, "dips": [], "spare": 0, "bank_unknown": True}
        cands, meta = screener.run_screen(
            self.conn, self.now, self.cfg, p, ctx, mode="overnight", **self.ignoring
        )
        rows = [c for c in cands if c.passed and c.selected]
        dips = self.dips(
            p, ctx, {max_order.selection_key(c) for c in rows}, buy_end=schedule.buy_end_at
        )
        return common | {
            "ctx": ctx,
            "rows": rows,
            "order": positions(cands, rows),
            "meta": meta,
            "dips": dips[:DIP_ROWS],
            "dips_total": len(dips),
            "spare": max(0, meta.get("plan_slots", 0) - len(rows)),
            "bank_unknown": False,
        }

    @cached_property
    def exposed(self) -> frozenset[tuple[str, int]]:
        """Selection keys (max_order.selection_key) of items in any GE slot of the latest bridge
        snapshot, fresh or not (offers keep trading while logged out, and the slot board shows
        them), or carried as holdings. screener.dip_rows only blocks what a fresh, logged-in
        snapshot or the manual ledger shows, so the dip rows apply this at render time."""
        ge = self.ge
        items = {s["item_id"] for s in ge["slots"] if s["state"] != "EMPTY"} if ge else set()
        items |= {r["item_id"] for r in bridge_views.holdings(self.conn, ge, self.now)["rows"]}
        groups = {i: g.group_id for g in reference_data.load_buy_limit_groups() for i in g.item_ids}
        return frozenset(("group", groups[i]) if i in groups else ("item", i) for i in items)

    def dips(self, params, ctx, taken=frozenset(), *, buy_end=None) -> list[dict]:
        """Items at a dip with a record of coming back (R8), each sized to one slot's cash or
        the buy limit left, kept only when the position is worth a slot at this bankroll and
        sellable (overnight_signals.worth_showing), best record first, and dips far under last
        week's level after all the others (R20 §5.2); none on stale prices. Items already in a
        slot or held (`exposed`) never show. Ordering by the position's expected profit instead
        picked large positions that did not sell and lost in the replay (R8 s16-s18)."""
        if self.market["stale"]:
            return []
        cash = max_order.slot_cash(params, ctx)
        rows = screener.dip_rows(
            self.conn, self.now, self.cfg, params, ctx.bankroll, day=buy_end is None
        )
        views = []
        for row in rows:
            cap = None
            if buy_end is not None:
                cap = overnight_rule.horizon_limit_qty(
                    row["buy_limit"],
                    row["limit_used"],
                    self.now,
                    buy_end,
                    row.get("limit_reset_at"),
                )
            views.append(dip_view(row, cash, self.exempt, horizon_cap=cap))
        views = [
            v
            for v in views
            if v["qty"] > 0
            and v["key"] not in taken
            and v["key"] not in self.exposed
            and v["item_id"] not in self.ignored
            and overnight_signals.worth_showing(
                v["qty"], v["unit_profit"], v["at_ask_units"], ctx.bankroll
            )
        ]
        views.sort(
            key=lambda v: (
                v["far_under_week"],
                -v["recovered"] / v["record"],
                -v["record"],
                v["depth"],
            )
        )
        return views

    @cached_property
    def daylow(self) -> dict:
        """The main page's "At day low" strip: the same dips, sized for Buy now's cash share."""
        live_full = self.budget["source"] == "live" and self.budget["slots"] == 0
        rows = [] if live_full else self.dips(self.params, self.ctx)
        return {
            "rows": rows[:DAYLOW_ROWS],
            "total": len(rows),
            "until": self.until,
            "floor": round(overnight_signals.PROFIT_SHARE * max(0, self.ctx.bankroll)),
        }

    @cached_property
    def conversions(self) -> dict:
        """Conversions paying unusually well against their own normal (conversion_alerts, R27):
        only while logged in on a fresh snapshot with fresh prices, sized to the coins carried and
        banked and the buy limits left."""
        if not (self.ge and self.ge["fresh"]) or self.market["stale"]:
            return {"rows": [], "hidden": []}
        hidden = settings.hidden_conversions(self.conn)
        rows = conversion_alerts.rows(
            self.conn,
            self.now,
            self.cfg,
            self.ctx.bankroll,
            checklist_cash(self.ge, self.ctx, self.budget["source"] == "manual"),
            hidden,
        )
        if self.ignored:
            # Each conversion is sized on its own, so dropping one frees nothing for another.
            rows = [
                r for r in rows if not any(leg.item_id in self.ignored for leg, *_ in r["buys"])
            ]
        return {
            "rows": rows,
            "hidden": [c for c in reference_data.load_conversions() if c.key in hidden]
            if hidden
            else [],
        }

    def plan_schedule(self, p) -> overnight.ExecutionSchedule:
        return overnight.execution_schedule(
            self.query.get("started", self.now),
            p.overnight_horizon_h,
            p.play_start_h,
            p.play_end_h,
            self.cfg.display_tz,
        )

    @cached_property
    def night_schedule(self) -> overnight.ExecutionSchedule:
        return self.plan_schedule(self.checklist_params)

    @cached_property
    def until(self) -> int:
        """End of the play session after the next one: how long a dip's or a held item's ask is
        given before selling at the going price (R8)."""
        p = self.night_params
        return overnight.execution_schedule(
            self.plan_schedule(p).sell_end_at, 1, p.play_start_h, p.play_end_h, self.cfg.display_tz
        ).sell_end_at

    @cached_property
    def holds(self) -> list[dict]:
        """Sell now or hold, for each held item with units not yet listed (R8)."""
        if self.market["stale"]:
            return []
        rows = self.holdings.get("rows", [])
        if not rows:
            return []
        buckets, known = screener.recent_hours(
            self.conn, [r["item_id"] for r in rows], self.now, self.cfg
        )
        t0 = self.now // 3600 * 3600
        out = []
        for r in rows:
            by_ts = {b.ts: b for b in buckets.get(r["item_id"], ())}
            exempt = r["item_id"] in self.exempt
            call = overnight_signals.held_call(by_ts, known, t0, r.get("avg_cost"), exempt)
            out.append(hold_view(r, call, self.exempt))
        out.sort(
            key=lambda h: (
                h["verdict"] not in ("hold", "break_even"),
                h["verdict"] is None,
                -h["value"],
            )
        )
        return out

    # --- end of session ---

    @cached_property
    def checklist_collect(self) -> list[dict]:
        """Finished offers, reserving slots for returned sell stock the held view can list."""
        collect = [e for e in self.board if e["verdict"] in ("buy_complete", "sell_complete")]
        returned = [
            {"item_id": e["item_id"], "qty": e["collect_qty"]}
            for e in collect
            if e["state"] == "CANCELLED_SELL" and e["collect_qty"] and e["listing_qty"]
        ]
        ge = self.ge
        if not returned or not ge or not ge["inventory_loaded"] or "inventory" not in ge:
            return collect
        # The collection is a proposed step. Keep the observed snapshot and collection cash
        # intact, and price its combined stack exactly as the next inventory view would.
        projected = ge | {"inventory": [*ge["inventory"], *returned]}
        holdings = trade_log.holdings_view(self.snap, projected, self.ctx.bankroll)
        listable = {
            row["item_id"]
            for row in holdings["rows"]
            if row.get("suggested_ask") is not None or row.get("market_ask") is not None
        }
        return [
            e | {"listing_qty": 0}
            if e["state"] == "CANCELLED_SELL"
            and e["collect_qty"] is not None
            and e["item_id"] not in listable
            else e
            for e in collect
        ]

    def cached_checklist_fits(self, plan, buys_key) -> bool:
        """Recheck market-dependent sell actions before serving an older checklist."""
        cancelled = {e["slot"] for e in plan["sells"] if e["action"] == "cancel"}
        if cancelled and not cancelled <= {
            e["slot"] for e in self.board if e["side"] == "sell" and e["action"] == "cancel"
        }:
            return False
        unpriced = (
            plan["leftovers"]
            or any(h["verb"] is None for h in plan["held"])
            or any(
                e["state"] == "CANCELLED_SELL" and e["collect_qty"] and not e["listing_qty"]
                for e in plan["collect"]
            )
        )
        if plan["rows"] and unpriced:
            held = [night_hold_row(row, None, 0) for row in self.holdings["rows"]]
            listing = listing_slots(held, self.checklist_collect, plan[buys_key])
            money = plan["money"]
            return (
                len(plan["rows"]) <= plan["total_slots"] - money.staying - money.leaving - listing
            )
        return True

    def checklist_money(self, ctx, total_slots, held, collect, buys, sells, *, other_buys=0):
        """Apply manual cash and free-slot limits independently after the checklist actions."""
        manual_cash = bool(self.query.get("budget"))
        money = end_of_session.budget(
            checklist_cash(self.ge, ctx, manual_cash),
            [] if manual_cash else [b["call"].frees for b in buys if b["call"].action == "cancel"],
            [] if manual_cash else [e["collect_gp"] or 0 for e in collect],
            total_slots,
            staying=sum(e["action"] != "cancel" for e in sells),
            listing=listing_slots(held, collect, buys),
            leaving=other_buys + sum(b["call"].action == "leave" for b in buys),
        )
        if self.query.get("slots"):
            money = replace(money, slots=min(money.slots, int(self.query["slots"])))
        return money

    def overnight_open_buys(self, buys, params, ctx, schedule, families):
        """Score already-funded buys against the capacity left by other kept family orders."""
        orders = {
            e["slot"]: (e["item_id"], e["qty"] - e["filled"])
            for e in buys
            if not e["bond_purchase"]
        }

        def quote(slots):
            return screener.rule_quotes(
                self.conn, self.now, self.cfg, params, ctx, standing_orders=slots
            )

        quotes = quote(orders)
        dip_bids = screener.hour_dip_bids(self.conn, self.now, self.cfg, ctx.bankroll)
        groups = {}
        decisions = {}
        for e in buys:
            item, slot = e["item_id"], e["slot"]
            if e["bond_purchase"]:
                decisions[slot] = e | {
                    "call": end_of_session.BuyCall("leave", "bond purchase", e["cancel_cash"]),
                    "shared_units": None,
                }
                continue
            linked = self.slot_offers.get((slot, "buy", item, e["price"], e["qty"]))
            same_plan = (
                linked
                and linked["mode"] in ("overnight", "night_dip")
                and linked["status"] == "app"
                and linked["window_end_ts"] == schedule.buy_end_at
                and linked["rec_bid"] == e["price"]
            )
            exact = bool(same_plan and linked.get("rec_qty") == e["qty"])
            # For regular bids keep the original deadline even on a later, smaller review.
            pinned = bool(same_plan and linked["mode"] == "overnight")
            key = ("group", families[item]) if item in families else ("item", item)
            groups.setdefault(key, []).append((e, pinned, exact))

        competing = [
            e["item_id"] for group in groups.values() if len(group) > 1 for e, _, _ in group
        ]
        capacities = {}
        if competing:
            for row in screener.buy_limit_report(self.conn, self.now, include_items=competing):
                if row["limit"] is not None:
                    capacity = overnight_rule.horizon_limit_qty(
                        row["limit"],
                        row["observed_qty"],
                        self.now,
                        schedule.buy_end_at,
                        row["observed_clear_by"],
                    )
                    capacities.update(dict.fromkeys(row["item_ids"], capacity))

        for group in groups.values():
            available = capacities.get(group[0][0]["item_id"]) if len(group) > 1 else None
            # Protect the uniquely identified original ahead of a fuzzy-linked sibling.
            # All remaining orders use their existing GE slot order.
            unique_original = sum(exact for _, _, exact in group) == 1
            if unique_original:
                group.sort(key=lambda entry: not entry[2])
            for e, pinned, exact in group:
                if available is not None:
                    pinned = pinned and unique_original and exact
                slot, item = e["slot"], e["item_id"]
                qty = orders[slot][1]
                units = min(qty, available) if available is not None else qty
                q = quotes.get(slot)
                if 0 < units < qty and not pinned and q is not None:
                    q = quote({slot: (item, units)}).get(slot)
                rule_bid = e["price"] if pinned else q.bid if q is not None and q.passed else None
                if units == 0:
                    call = end_of_session.BuyCall(
                        "cancel", "no buy allowance left this window", e["cancel_cash"]
                    )
                else:
                    call = end_of_session.open_buy_call(
                        e["price"],
                        e["qty"],
                        e["spent"],
                        rule_bid,
                        dip_bids.get(item),
                        filled=e["filled"],
                        collected_gp=e["collected_gp"],
                    )
                if call.action == "leave" and available is not None:
                    available -= units
                decisions[slot] = e | {"call": call, "shared_units": units if units < qty else None}
        return [decisions[e["slot"]] for e in buys]

    @cached_property
    def end_of_session(self) -> dict:
        """The "Done for today" checklist: collect finished offers, leave or cancel open buys,
        hold or sell what is held and listed, then place overnight bids sized to the gp and slots
        free once those steps are done. Recomputed from the bridge state on every request, so it
        follows the owner's moves; with a stale snapshot it plans from the account as last seen.
        """
        schedule = self.night_schedule
        if self.now >= schedule.buy_end_at:
            return {"schedule": schedule, "candidates": []}
        p = replace(self.checklist_params, horizon_h=(schedule.buy_end_at - self.now) / HOUR)
        ctx, plan_budget = self._plan_context(p, "overnight")
        ge, board = self.ge, self.board
        total_slots = p.slots if p.members else min(p.slots, 3)
        finished = ("buy_complete", "sell_complete")
        collect = self.checklist_collect
        active = [e for e in board if e["verdict"] not in finished]
        buys = [e for e in active if e["side"] == "buy"]
        sells = [e for e in active if e["side"] == "sell"]
        families = {
            i: g.group_id for g in reference_data.load_buy_limit_groups() for i in g.item_ids
        }
        open_buys = self.overnight_open_buys(buys, p, ctx, schedule, families)
        nights = {h["item_id"]: h for h in self.holds}
        held = [
            night_hold_row(r, nights.get(r["item_id"]), self.until)
            for r in self.holdings.get("rows", [])
        ]
        # Slots: sells stay listed; buys left overnight keep theirs; each item to list needs one
        # (held stock, collected buys, the filled part of cancelled buys), counted once per item:
        # a buy's filled units may already be carried, and one offer lists them all.
        money = self.checklist_money(ctx, total_slots, held, collect, open_buys, sells)
        plan_ctx = replace(ctx, liquid=money.amount, slots=money.slots)
        # Keyed like the plan's candidates (a shared buy-limit family is one key), so a left buy's
        # item or its family is never placed again, even when a stale screen did not exclude it.
        taken = {
            ("group", families[b["item_id"]])
            if b["item_id"] in families
            else ("item", b["item_id"])
            for b in open_buys
            if b["call"].action == "leave"
        }
        bids, dips, order, stale = [], [], {}, self.market["stale"]
        if money.slots and money.amount and not stale:
            cands, _ = screener.run_screen(
                self.conn, self.now, self.cfg, p, plan_ctx, mode="overnight", **self.ignoring
            )
            # A stale snapshot's open buys are not excluded by the screen: plan again without
            # them, so a buy left overnight never takes a seat from the next best bid.
            free = [c for c in cands if c.passed and max_order.selection_key(c) not in taken]
            ranked, _ = overnight_rule.plan(free, p, plan_ctx, money.slots)
            chosen = [c for c in ranked if c.selected]
            bids = [offer_view(c, self.exempt) | {"candidate": c} for c in chosen]
            taken |= {max_order.selection_key(c) for c in chosen}
            for dip in self.dips(p, plan_ctx, taken, buy_end=schedule.buy_end_at):
                if dip["key"] not in taken:
                    dips.append(dip)
                    taken.add(dip["key"])
            order = positions(ranked, chosen) | {d["item_id"]: i for i, d in enumerate(dips, 1)}
        rows = end_of_session.fit(
            [r | {"kind": "bid"} for r in bids] + [d | {"kind": "dip"} for d in dips],
            money.amount,
            money.slots,
        )
        placed = sum(r["cost"] for r in rows)
        low, high = end_of_session.night_range(
            [r["cost"] for r in rows if r["kind"] == "bid"],
            [r["cost"] for r in rows if r["kind"] == "dip"],
        )
        return {
            "candidates": [r["candidate"] for r in rows if r["kind"] == "bid"],
            "order": order,
            "source": plan_budget["source"],
            "as_of": plan_budget["as_of"],
            "bank_counted": bool(
                ge and (ge["total_cash_known"] if ge["fresh"] else ge["bank_seen"])
            ),
            "collect": collect,
            "budget_minimum": not self.query.get("budget")
            and uncertain_returns(collect, open_buys),
            "open_buys": open_buys,
            "sells": sells,
            "held": held,
            "leftovers": len(self.holdings.get("leftovers", [])),
            "money": money,
            "total_slots": total_slots,
            "rows": rows,
            "placed": placed,
            "idle": money.amount - placed,
            "short_of_rows": len(rows) < money.slots,
            "limit_bound": any(r.get("bound") == "buy limit" for r in rows),
            "stale": stale,
            "range": (low, high),
            "schedule": schedule,
            "until": self.until,
        }

    # --- start of day ---

    @cached_property
    def last_night(self) -> start_of_day.Night | None:
        """The latest logged-out stretch long enough to be a night (engine/start_of_day.py), from
        the event log's logins and logouts of the last week. A fresh snapshot is a login too: its
        login event can arrive a minute after it."""
        events = [
            (t_ms // 1000, kind)
            for t_ms, kind in self.conn.execute(
                "SELECT t_ms, type FROM ge_bridge_events WHERE type IN ('login', 'logout') "
                "AND t_ms >= ? ORDER BY t_ms, event_id",
                ((self.now - 7 * 86400) * 1000,),
            )
        ]
        if self.ge and self.ge["fresh"]:
            events.append((self.ge["saved_at"], "login"))
        return start_of_day.last_night(events, self.now)

    @cached_property
    def slot_offers(self) -> dict[tuple, dict]:
        """The event log's uncleared offers by (slot, side, item, price, quantity), the newest of
        each, with when they were placed (first seen, for offers open when the log began) and
        their link to the recommendation shown (event_offer_links)."""
        rows = self.conn.execute(
            "SELECT o.offer_id, o.slot, o.side, o.item_id, o.price, o.total, "
            "coalesce(o.placed_ts, o.first_ts) AS placed, l.status, l.mode, l.rec_ask, "
            "l.rec_bid, l.rec_qty, e.window_end_ts FROM event_offers o "
            "LEFT JOIN event_offer_links l USING (offer_id) "
            "LEFT JOIN recommendation_exposures e ON e.rec_id=l.rec_id AND e.shown_ts=l.shown_ts "
            "WHERE o.cleared_ts IS NULL ORDER BY o.offer_id"
        )
        return {(r["slot"], r["side"], r["item_id"], r["price"], r["total"]): dict(r) for r in rows}

    def placed_at(self, slot: dict) -> int | None:
        """When the offer in a snapshot slot (or slot board entry) was placed: from the event log,
        else the snapshot tracker's latest possible opening; None when neither knows."""
        side = slot.get("side") or ("buy" if slot["state"] in offer_ledger.BUY_STATES else "sell")
        offer = self.slot_offers.get(
            (slot["slot"], side, slot["item_id"], slot["price"], slot["qty"])
        )
        return offer["placed"] if offer else slot.get("opened_max_ts")

    @cached_property
    def night_bids(self) -> list[dict]:
        """Buy offers that were out over last night: placed before its logout and not finished or
        collected before it (event log), each with `pick` (linked to an overnight pick shown before
        placement), its buy window's end (`window_end`, picks only: as recorded with the pick,
        else from the overnight schedule), the quoted ask, and what it bought from the logout on
        (`night_done`, `night_spent`): fills before the logout were not the night's."""
        night = self.last_night
        if night is None:
            return []
        p = self.night_params
        rows = self.conn.execute(
            """
            SELECT o.offer_id, o.slot, o.item_id, o.price, o.total, o.done, o.spent,
                   l.status, l.mode, l.rec_ask, l.shown_ts,
                   (SELECT e.window_end_ts FROM recommendation_exposures e
                    WHERE e.rec_id = l.rec_id AND e.shown_ts = l.shown_ts) AS window_end_ts,
                   (SELECT coalesce(sum(f.qty), 0) FROM event_fills f
                    WHERE f.offer_id = o.offer_id AND f.ts >= ?) AS night_done,
                   (SELECT coalesce(sum(f.gp), 0) FROM event_fills f
                    WHERE f.offer_id = o.offer_id AND f.ts >= ?) AS night_spent
            FROM event_offers o LEFT JOIN event_offer_links l USING (offer_id)
            WHERE o.side = 'buy' AND coalesce(o.placed_ts, o.first_ts) < ?
              AND (o.ended_ts IS NULL OR o.ended_ts >= ?)
              AND (o.cleared_ts IS NULL OR o.cleared_ts >= ?)
            ORDER BY o.offer_id
            """,
            (night.start,) * 5,
        )
        out = []
        for r in rows:
            pick = r["status"] == "app" and r["mode"] == "overnight"
            end = r["window_end_ts"] if pick else None
            if pick and end is None:
                end = overnight.execution_schedule(
                    r["shown_ts"], p.horizon_h, p.play_start_h, p.play_end_h, self.cfg.display_tz
                ).buy_end_at
            ask = r["rec_ask"] if r["status"] == "app" else None
            out.append(dict(r) | {"pick": pick, "window_end": end, "quoted_ask": ask})
        return out

    def list_price(self, item_id: int, done: int, spent: int, quoted_ask: int | None):
        """Where the `done` units a buy bought for `spent` list: the held/just-bought call
        (verdict.held_call: the quoted ask or the 15-min price, never under break-even), as the
        slot board prices a finished buy. None without a price."""
        if done <= 0 or spent <= 0 or filters.resale_supported(item_id):
            return None
        call = held_call(
            qty=done,
            unit_cost=-(-spent // done),
            now=self.now,
            buckets=self.snap.recent_buckets(item_id),
            stale=not self.snap.recent_ts,
            exempt=item_id in self.exempt,
            held_since=None,
            params=self.params,
            quoted_ask=quoted_ask,
        )
        return call.price if call.action == "list" else None

    @cached_property
    def night_picks_shown(self) -> bool:
        """Overnight picks were shown before last night's logout with their buy window still open
        then (recorded exposures), whether or not any was placed."""
        night = self.last_night
        return night is not None and (
            self.conn.execute(
                "SELECT 1 FROM recommendation_exposures e JOIN screener_recommendations r "
                "USING (rec_id) WHERE r.mode = 'overnight' AND r.record_only IS NULL "
                "AND e.shown_ts < ? AND e.window_end_ts > ? LIMIT 1",
                (night.start, night.start),
            ).fetchone()
            is not None
        )

    @cached_property
    def morning_due(self) -> bool:
        """Whether the strip offers Start of day (start_of_day.due): after a night, buys or
        finished offers placed before it are still in the slots, or its overnight picks were shown
        and nothing has been placed since it ended. A sell still resting from before the night is
        no reason: the day's own calls handle it."""
        night = self.last_night
        if night is None:
            return False
        left = sum(
            1
            for e in self.board
            if (e["side"] == "buy" or e["verdict"] == "sell_complete")
            and e["verdict"] != "personal_buy"
            and (placed := self.placed_at(e)) is not None
            and placed < night.start
        )
        since = (
            night.end is not None
            and self.conn.execute(
                "SELECT 1 FROM event_offers WHERE placed_ts >= ? LIMIT 1", (night.end,)
            ).fetchone()
        )
        return start_of_day.due(night, left, self.night_picks_shown, bool(since))

    def plan_with(self, amount: int, slots: int) -> "Cockpit":
        """A cockpit whose Buy now plans `amount` gp over `slots` slots: the same screen, plan,
        bid placement test arms and rows as the main page, at that budget."""
        ctx, budget = self.planned
        plan = (
            replace(ctx, liquid=amount, slots=slots),
            budget
            | {"amount": amount, "slots": slots, "reserved_slots": 0, "freed": 0, "cancels": 0},
        )
        today = Cockpit(self.conn, self.now, self.cfg, self.query, plan=plan)
        # This request's account, prices and fill record: no need to load them twice.
        for name in ("ge", "market", "params", "fill_record", "lead_info", "test"):
            today.__dict__[name] = getattr(self, name)
        return today

    @cached_property
    def start_of_day(self) -> dict:
        """The "Start of day" checklist: collect finished offers; leave or cancel what last night
        left in the slots; hold or sell what is held and listed; then today's Buy now picks sized
        to the gp and slots free once those steps are done. Recomputed from the bridge state, the
        event log and last night's recorded picks on every request; with a stale snapshot it
        shows the account as last seen."""
        p = self.params
        ctx, plan_budget = self.planned
        board, night = self.board, self.last_night
        total_slots = p.slots if p.members else min(p.slots, 3)
        finished = ("buy_complete", "sell_complete")
        collect = self.checklist_collect
        active = [e for e in board if e["verdict"] not in finished]
        sells = [e for e in active if e["side"] == "sell"]
        by_offer = {b["offer_id"]: b for b in self.night_bids}
        bids, today = [], []
        for e in (e for e in active if e["side"] == "buy"):
            placed = self.placed_at(e)
            if e["bond_purchase"] or night is None or placed is None or placed >= night.start:
                today.append(e)  # outside the overnight flip plan; its escrow and slot stay in use
                continue
            offer = self.slot_offers.get((e["slot"], "buy", e["item_id"], e["price"], e["qty"]))
            bid = by_offer.get(offer["offer_id"]) if offer else None
            end = bid["window_end"] if bid else None
            call = start_of_day.open_bid_call(
                e["price"],
                e["qty"],
                e["spent"],
                end,
                self.now,
                filled=e["filled"],
                collected_gp=e["collected_gp"],
            )
            ask = bid["quoted_ask"] if bid else None
            bids.append(
                e
                | {
                    "call": call,
                    "pick": bool(bid and bid["pick"]),
                    "list_price": self.list_price(e["item_id"], e["filled"], e["spent"], ask),
                }
            )
        held = [night_hold_row(r, None, self.until) for r in self.holdings.get("rows", [])]
        # One slot per item to list, as in Done for today: held stock, collected buys and the
        # bought part of cancelled bids.
        money = self.checklist_money(
            ctx, total_slots, held, collect, bids, sells, other_buys=len(today)
        )
        rows, order, scores, stale = [], {}, None, self.market["stale"]
        if money.slots and money.amount and not stale:
            plan = self.plan_with(money.amount, money.slots)
            picks = plan.armed(plan.plan_rows)
            order = positions(plan.candidates, picks)
            scores = plan.screen_meta.get("ml_scores")
            views = [v | {"candidate": c} for v, c in zip(plan.views(picks), picks, strict=True)]
            rows = end_of_session.fit(views, money.amount, money.slots)
            # The plan's own picks, shown by what each should earn (as Buy now shows them).
            rows.sort(key=lambda r: -(r.get("order", r.get("lead")) or 0))
        result = start_of_day.night_result(
            (
                {
                    "price": b["price"],
                    "qty": b["total"],
                    "done": b["night_done"],
                    "spent": b["night_spent"],
                    "unspent": end_of_session.freed_gp(b["price"], b["total"], b["spent"]),
                    "pick": b["pick"],
                    "exempt": b["item_id"] in self.exempt,
                    "list_price": self.list_price(
                        b["item_id"], b["night_done"], b["night_spent"], b["quoted_ask"]
                    ),
                }
                for b in self.night_bids
            ),
            picks_shown=self.night_picks_shown,
        )
        return {
            "night": night,
            "result": result,
            "candidates": [r["candidate"] for r in rows],
            "order": order,
            "ml_scores": scores,
            "source": plan_budget["source"],
            "as_of": plan_budget["as_of"],
            "collect": collect,
            "budget_minimum": not self.query.get("budget") and uncertain_returns(collect, bids),
            "bids": bids,
            "today": today,
            "sells": sells,
            "held": held,
            "leftovers": len(self.holdings.get("leftovers", [])),
            "money": money,
            "total_slots": total_slots,
            "rows": rows,
            "placed": sum(r["cost"] for r in rows),
            "stale": stale,
            "until": self.until,
        }

    # --- bank ---

    @cached_property
    def bank(self) -> dict:
        snapshot, alerts = bank_alerts.find(self.conn, self.now, self.cfg, self.snap)
        alerts = [a for a in alerts if a["item_id"] not in self.watched_ids]
        floor = round(max(0, self.ctx.bankroll) * BANK_FLOOR_FRACTION)
        shown = [a for a in alerts if a["proceeds"] >= floor]
        return {
            "snapshot": snapshot,
            "rows": shown,
            "hidden": len(alerts) - len(shown),
            "floor": floor,
        }


def buy_quote_deadlines(snap, rows):
    """First second the evidence already received stops supporting each displayed ticket."""
    if not rows:
        return {}
    times = snap.recent_ts
    until = {}
    prices = {}
    if times:
        since = max(times[-1] - 2 * BUCKET_5M, snap.now - RECENT_S - BUCKET_5M)
        usable = [t for t in times if t >= since]
        # A batched lookup over at most three primary-keyed market bars per item.
        query = (
            "SELECT item_id,ts,avg_high FROM bucket_5m "
            "WHERE ts IN (SELECT value FROM json_each(?)) "
            "AND item_id IN (SELECT value FROM json_each(?)) AND high_vol>0 AND avg_high>0"
        )
        items = sorted({r["item_id"] for r in rows})
        for item, t, price in snap.conn.execute(query, (json.dumps(usable), json.dumps(items))):
            prices.setdefault(item, []).append((t + BUCKET_5M + RECENT_S + 1, price))
    for r in rows:
        item, bid, ask = r["item_id"], r["bid"], r["ask"]
        quotes = prices.get(item, [])
        minimum = score.JOIN_MIN_UNIT_PROFIT if r["quote_join"] else snap.params.min_unit_profit
        for check in sorted({snap.now, *(expires for expires, _ in quotes)}):
            remaining = [price for expires, price in quotes if expires > check]
            level = score.supported_exit(
                statistics.median(remaining) if remaining else None, len(remaining), r["quote_join"]
            )
            if level is None or net_proceeds(min(ask, level), item in snap.exempt) - bid < minimum:
                until[(item, bid, ask)] = check
                break
    return until


def expires_at(c: Cockpit) -> int:
    """The first second at which `c`'s time-derived state may differ from its clock's: the next
    5-minute boundary (buy and sell windows, the hour's caches and test arms), prices turning
    stale, the GE Bridge snapshot or its bank count ageing out (or one timed ahead of the clock
    coming due), and the next buy limit release. The render cache serves `c`'s parts until then
    at most."""
    now = c.now
    times = [(now // 300 + 1) * 300]
    if now % 300 == 0:
        # A bar ending exactly fifteen minutes ago still qualifies at this second.
        times.append(now + 1)
    if c.query.get("mode") == "night" and c.night_schedule.buy_end_at > now:
        times.append(c.night_schedule.buy_end_at)
    newest = c.market["newest_ts"]
    if newest is not None and not c.market["stale"]:
        times.append(newest + ingest.bucket_stale_after_s("5m", c.cfg) + 1)
    if ge := c.ge:
        times += [
            t
            for t in (
                ge["saved_at"] - ge_bridge.CLOCK_AHEAD_S,
                ge["checked_at"],
                ge["bank_seen"] or 0,
            )
            if t > now
        ]
        if ge["fresh"]:
            times.append(min(ge["saved_at"], ge["checked_at"]) + ge_bridge.MAX_AGE + 1)
        if ge["bank_cash_known"]:
            times.append(ge["bank_seen"] + ge_bridge.BANK_CASH_MAX_AGE + 1)
    times += [
        r["next_release_at"]
        for r in screener.buy_limit_report(c.conn, now)
        if r["next_release_at"] is not None and r["next_release_at"] > now
    ]
    return max(now + 1, min(times))


def _query(
    budget: str | None, slots: str | None, mode: str | None = None, sell_hour: int | None = None
) -> dict:
    # A checklist mode (end or start of session) rides in the query so every refresh keeps it.
    mode = mode if mode in ("night", "morning") else None
    query = {k: v for k, v in (("budget", budget), ("slots", slots), ("mode", mode)) if v}
    if mode == "night" and sell_hour is not None and sell_hour != OVERNIGHT_DEFAULTS.play_start_h:
        query["sell_hour"] = sell_hour
    return query


def back_qs(query: dict) -> str:
    """The cockpit's query string without the checklist mode."""
    rest = {k: v for k, v in query.items() if k not in ("mode", "started", "sell_hour")}
    return ("?" + urlencode(rest)) if rest else ""


def register(
    app: FastAPI,
    cfg: Config,
    clock,
    templates: Jinja2Templates,
    pulse: Pulse,
    policy: render_cache.Policy | None = None,
) -> None:
    templates.env.filters["flag"] = flag_chip
    zone = ZoneInfo(cfg.display_tz)
    templates.env.filters["day_clock"] = lambda ts: datetime.fromtimestamp(ts, zone).strftime(
        "%a %H:%M"
    )

    templates.env.filters["timeline_clock"] = lambda ts: datetime.fromtimestamp(ts, zone).strftime(
        "%a %H:%M %Z"
    )

    def wait_url(name: str, qs: str) -> str:
        return f"/flip/section/{name}{qs}{'&' if qs else '?'}wait=1"

    # Each render's follow-up is a new element, so a morph inserts it and its load trigger fires
    # even when the same previous result is served again.
    marker_ids = itertools.count(1)

    @pass_context
    def updating_marker(context, name: str) -> Markup:
        """In a section served from an earlier computation while a newer one runs: a hidden
        request for the section that the server answers once the newer result is ready. Nothing
        visible: the strip's Game and Prices clocks are the only freshness signal. Empty
        otherwise."""
        served = (context.get("updating") or {}).get(name)
        if served is None:
            return Markup("")
        url = wait_url(name, context.get("qs") or "")
        return Markup(
            f'<i hidden data-updating="{served.computed_at}" id="upd-{name}-{next(marker_ids)}"'
            f' hx-get="{escape(url)}" hx-trigger="load delay:200ms" hx-target="#{name}"'
            ' hx-swap="morph:outerHTML" hx-ext="morph"></i>'
        )

    templates.env.globals["updating_marker"] = updating_marker
    # Read when a section is served, not when it is computed: a cached result shows current trades.
    templates.env.globals["last_trades"] = last_trades.Reader(cfg)

    def visible_part(name, served, context):
        rows, mode, end, shadow, sells, computed_at = served[name].value[1]
        missing = context.get("withdrawn_buy_quotes") if name == "buy" else None
        if missing:
            rows = [r for r in rows if (r.item_id, r.bid, r.ask) not in missing]
        if sells and not served[name].fresh:
            # A watch or a changed inventory can remove calls from a cached panel.
            # Record the instructions that survived the same checks as its HTML.
            sells = sell_record(context, name)
        return rows, mode, end, shadow, sells, computed_at

    async def record_sent(parts, now: int) -> None:
        # Starlette invokes this after the final ASGI response-body send succeeds. Read the
        # account app's clock here, before worker scheduling or a SQLite writer can delay it.
        recorded_ms = math.ceil(clock() * 1000)
        await run_in_threadpool(record, parts, now, recorded_ms)

    def record(parts, now: int, recorded_ms: int) -> None:
        """Rows the page shows can explain an offer later (forward attribution). The first row
        recorded with a test arm starts the bid placement test's clock; rows recorded for the
        record only (DECISIONS 189) start neither clock. `parts`: each section's recordable rows,
        mode, window end, shadow scores and sell calls (shown_sells, for the record only),
        written in one transaction."""
        sells = [call for p in parts for call in p[4]]
        parts = [p for p in parts if p[0] and (p[2] is None or now < p[2])]
        if not parts and not sells:
            return
        with closing(db.account_connection(cfg)) as rec_conn, rec_conn:
            rec_conn.execute("BEGIN IMMEDIATE")
            inserted = set()
            for rows, mode, window_end_ts, shadow, _, computed_at in parts:
                inserted.update(
                    offer_ledger.persist_recommendations(
                        rec_conn,
                        rows,
                        now=now,
                        mode=mode,
                        window_end_ts=window_end_ts,
                        shadow=shadow,
                        computed_at=computed_at,
                        recorded_at_ms=recorded_ms,
                    )
                )
                before = [r for r in rows if not r.numbers.get("record_only")]
                if any(r.numbers.get("bid_arm") for r in before):
                    bid_test.mark_started(rec_conn, now)
                if any(r.numbers.get("ml_ranked") for r in before):
                    ml_live.mark_all_started(rec_conn, now)
                if len(before) < len(rows):
                    offer_ledger.mark_shown_started(rec_conn, now)
            if sells:
                # In its own savepoint: a failure here never undoes the rows above or the page.
                shown_sells.record_quietly(rec_conn, sells, now)
            if inserted:
                ge_events.reconcile_sampled_buys(
                    rec_conn, inserted, now, recorded_ms, math.ceil(clock() * 1000)
                )

    def section_context(c: Cockpit, name: str) -> dict:
        common = {
            "now": c.now,
            "query": c.query,
            "qs": ("?" + urlencode(c.query)) if c.query else "",
            "budget": c.budget,
            "market": c.market,
            "ge": c.ge,
            "params": c.params,
        }
        if name == "strip":
            return common | {
                "sync": freshness.strip(
                    c.conn, c.now, cfg, pulse, ge=c.ge, newest_5m=c.market["newest_ts"]
                ),
                "ctx": c.ctx,
                "flips": c.flips,
                "slots_total": c.params.slots if c.params.members else min(c.params.slots, 3),
                "morning_due": not c.query.get("mode") and c.morning_due,
                "idle": None if c.query.get("mode") else c.idle,
            }
        if name == "sell":
            return common | {
                "log_gaps": bridge_views.log_gaps(c.conn, c.now),
                "actions": c.actions,
                "action_count": c.action_count,
                "near_high": c.near_high,
                "holdings": c.holdings,
                "fu_sells": [
                    row
                    for row in trade_log.snapshot_sell_advice(c.snap, fu_snapshot.load(c.conn))
                    if row["slot"]["item_id"] not in c.watched_ids
                ],
            }
        if name == "buy":
            common["conversions"] = c.conversions
            reason = empty_reason(c)
            live = not reason or reason["code"] not in ("stale", "no_market")
            picks = c.plan_rows if reason else (c.plan_rows or c.next_up_rows)
            rows = c.views(c.armed(picks), charts=True) if live else []
            # The picks are the plan's; among them the page reads top-down by what each should
            # earn this session (a study found no shown number orders outcomes within a plan),
            # at the control's bid where a row is in the bid placement test.
            rows.sort(key=lambda r: -(r.get("order", r.get("lead")) or 0))
            ideas = c.views(c.ideas) if live else []
            flips = [flip_view(f, c.exempt) for f in c.volume_flips] if live else []
            numbers = {x.item_id: x.numbers for x in c.candidates} if flips else {}
            for f in flips:
                # The flip is sized at its own quantity: its times and units bought, not the plan's.
                n = numbers[f["item_id"]] | {
                    "buy_time_h": f["buy_h"],
                    "sell_time_h": f["sell_h"],
                    "expected_bought_qty": min(
                        f["qty"], max_order.BETA * numbers[f["item_id"]]["E_buy"]
                    ),
                }
                f["fills"] = fill_view(n, f["qty"], c.fill_record)
                if f["fills"] is not None:
                    f |= lead_view(f["ep"], n.get("liquidity_tier"), c.lead_info)
            offers = [*rows, *flips, *ideas]
            deadlines = buy_quote_deadlines(c.snap, offers)
            for r in offers:
                r["exit_until"] = deadlines[(r["item_id"], r["bid"], r["ask"])]
            update_day = [row_tags(group) for group in (rows, flips, ideas)]
            return common | {
                # The selected rows are one portfolio. Each volume flip or idea is an alternative.
                "buy_required_gp": max(
                    sum(r["cost"] for r in rows),
                    max((r["cost"] for r in (*flips, *ideas)), default=0),
                ),
                "ctx": c.ctx,
                "rows": rows,
                "next_up": c.next_up if rows and not c.plan_rows else None,
                "update_day": any(update_day),
                "ideas": ideas,
                "volume_flips": flips,
                "meta": c.screen_meta,
                "reason": reason,
                "test": c.test,
            }
        if name == "overnight":
            night = c.night
            return common | {
                "night": night,
                "night_rows": c.views(night["rows"], charts=True),
                "night_params": c.night_params,
            }
        if name == "daylow":
            return common | {
                "daylow": c.daylow,
                "dip_required_gp": max((r["cost"] for r in c.daylow["rows"]), default=0),
            }
        if name == "bank":
            return common | {"bank": c.bank, "ctx": c.ctx}
        if name == "night":
            return common | {
                "eos": c.end_of_session,
                "sell_hour": c.checklist_params.play_start_h,
                "back_qs": back_qs(c.query),
            }
        if name == "morning":
            return common | {"sod": c.start_of_day, "back_qs": back_qs(c.query)}
        raise HTTPException(404, "unknown section")

    def recordable(c: Cockpit, name: str) -> tuple[list, str, int | None]:
        """Rows to record as shown: none for what-if plans or while prices are stale. First the
        rows recorded before every shown buy row was (DECISIONS 189), exactly as then: while every
        slot is taken the next-up picks in the bid placement test, else the plan (or, without
        one, More ideas), with the volume flips in the test; Overnight's bids; the Done for today
        and Start of day picks. Then every other buy row the section shows, for the record only:
        the other next-up picks, More ideas, volume flips, At day low and the dips Overnight and
        Done for today list. Each carries its record (numbers["shown"], for
        offer_ledger.persist_recommendations)."""
        if c.budget["source"] == "manual" or c.market["stale"]:
            return [], "", None
        if name == "buy":
            return buy_record(c), "session", None
        if name == "daylow":
            rows = c.daylow["rows"]
            return [dip_record(d, "day_low", i) for i, d in enumerate(rows, 1)], "session", None
        if name == "overnight":
            night = c.night
            rows = shown(night["rows"], "overnight", night.get("order", {}))
            rows += [dip_record(d, "overnight_dip", i) for i, d in enumerate(night["dips"], 1)]
            return rows, "overnight", night["schedule"].buy_end_at
        if name == "night":
            eos = c.end_of_session
            order = eos.get("order", {})
            rows = shown(eos["candidates"], "night", order)
            dips = [r for r in eos.get("rows", ()) if r["kind"] == "dip"]
            rows += [dip_record(d, "night_dip", order.get(d["item_id"])) for d in dips]
            if "sell_hour" in c.query:
                for r in rows:
                    r.numbers["shown"]["plan_sell_hour"] = c.query["sell_hour"]
            return rows, "overnight", eos["schedule"].buy_end_at
        if name == "morning":
            # Today's picks are Buy now rows: recorded as the normal page records its plan.
            sod = c.start_of_day
            rows = shown(sod["candidates"], "morning", sod["order"], ml_info(c, sod["ml_scores"]))
            return rows, "session", None
        return [], "", None

    def sell_record(context: dict, name: str) -> list[dict]:
        """Every sell call the section shows, for the record only (r68 R1, shown_sells)."""
        ge = context["ge"]
        if name == "sell" and context.get("sell_verified"):
            ge = context["sell_ge"]
        inventory_stale = bool(ge and ge["logged_in"] and not ge["fresh"])
        if name == "sell":
            return sell_calls(context["actions"], context["market"]["stale"], inventory_stale)
        if name in ("night", "morning"):
            plan = context["eos" if name == "night" else "sod"]
            return checklist_sell_calls(plan, name, inventory_stale)
        if name == "bank":
            return bank_sell_calls(context["bank"], context["market"]["stale"])
        return []

    def shown(rows, panel: str, order: dict[int, int], info=None) -> list:
        """`rows` with their record: the panel, the position in the engine's order and `info`'s
        more (the shown rows themselves never change: every key of numbers is on the page)."""
        return [
            replace(
                r,
                numbers={
                    **r.numbers,
                    "shown": {"panel": panel, "rank": order.get(r.item_id)}
                    | (info(r) if info else {}),
                },
            )
            for r in rows
        ]

    def ml_info(c: Cockpit, scores: dict | None):
        """Per row: the published model's id when it chose the rows (`scores`, its pool's scores
        by item, is set), and its score of the row's family where the pool had it."""
        model = c.model.model_id if scores and c.model else None

        def info(r) -> dict:
            if model is None:
                return {}
            return {"ml_model": model} | (
                {"ml_score": scores[r.item_id]} if r.item_id in scores else {}
            )

        return info

    def dip_record(d: dict, panel: str, rank: int | None) -> Candidate:
        """A dip row (dip_view) as an offer for the record only, at the capture the dip rule
        states (overnight_signals.SELL_CAPTURE)."""
        keep = ("depth", "record", "recovered", "at_ask_units", "day_low", "day_high")
        numbers = {k: d[k] for k in (*keep, "far_under_week", "buy_limit", "limit_remaining")}
        return Candidate(
            item_id=d["item_id"],
            name=d["name"],
            passed=True,
            reasons=(),
            flags=(),
            bid=d["bid"],
            ask=d["ask"],
            unit_profit=d["unit_profit"],
            qty=d["qty"],
            capital_tied=d["cost"],
            numbers=numbers
            | {
                "capture": overnight_signals.SELL_CAPTURE,
                "quantity_bound": d["bound"],
                "record_only": True,
                "shown": {"panel": panel, "rank": rank},
            },
        )

    def buy_record(c: Cockpit) -> list:
        """Buy now's rows to record: those recorded before (recordable), then the rest it shows
        (section_context, _flip_buy.html), each with the free slots and, when the published model
        chose, its id and the score it gave the row's family."""
        scores = c.next_up_scored[1] if c.next_up is not None else c.screen_meta.get("ml_scores")
        ml = ml_info(c, scores)

        def info(r) -> dict:
            return {"slots": c.budget["slots"]} | ml(r)

        reason = empty_reason(c)
        live = not reason or reason["code"] not in ("stale", "no_market")
        picks = c.armed(c.plan_rows if reason else (c.plan_rows or c.next_up_rows)) if live else []
        panel = "plan" if reason or c.plan_rows else "next_up"
        # A volume flip the same as a Buy now row is not listed again (_flip_buy.html).
        listed = {(r.item_id, r.bid, r.ask, r.qty) for r in picks}
        cands = {x.item_id: x for x in c.candidates}
        flips = []
        for f in c.volume_flips if live else ():
            if (f["item_id"], f["bid"], f["ask"], f["max_buy"]) in listed:
                continue
            sized = max_order.resize(
                cands[f["item_id"]], f["max_buy"], f["quantity_bound"], c.params
            )
            if f["item_id"] in c.arms:
                sized = placement.with_arm(sized, c.arms[f["item_id"]], f["item_id"] in c.exempt)
            flips.append(replace(sized, passed=True))
        ideas = c.ideas if live else []
        order = positions(c.candidates, c.candidates)
        if c.next_up is not None:
            tested = [r for r in c.armed(c.next_up_rows) if r.numbers.get("bid_arm")]
            before = shown(tested, "next_up", order, info)
        else:
            before = shown(c.armed(c.plan_rows), "plan", order, info) or shown(
                c.ideas, "idea", order, info
            )
        before += shown(c.test_flips, "volume_flip", order, info)
        recorded = {(r.item_id, r.bid, r.ask, r.qty, r.numbers.get("bid_arm")) for r in before}
        rest = []
        for rows, kind in ((picks, panel), (ideas, "idea"), (flips, "volume_flip")):
            for r in shown(rows, kind, order, info):
                if (r.item_id, r.bid, r.ask, r.qty, r.numbers.get("bid_arm")) not in recorded:
                    rest.append(replace(r, numbers={**r.numbers, "record_only": True}))
        return before + rest

    def compute(query: dict, names: tuple[str, ...], now: int):
        """The render cache's computation: on one connection and read transaction, when the
        result's time-derived state next changes, then each named part (a section's context and
        the rows it would record, or the full page's extras)."""
        with closing(db.account_connection(cfg)) as conn, conn:
            conn.execute("BEGIN")
            c = Cockpit(conn, now, cfg, query)
            if policy is not None:
                yield render_cache.EXPIRES, expires_at(c)
            for name in names:
                if name == "page":
                    yield (
                        name,
                        {
                            "action_count": c.action_count,
                            "buy_limits": screener.buy_limit_report(conn, now),
                            "bankroll": c.ctx.bankroll,
                        },
                    )
                else:
                    context = section_context(c, name)
                    rows, mode, window_end = recordable(c, name)
                    # Shadow features are frozen with these quotes and this read snapshot. The
                    # exposure and experiment clock are written only if a real request shows them.
                    # Rows recorded for the record only get none.
                    before = [r for r in rows if not r.numbers.get("record_only")]
                    shadow = (
                        shadow_scores.score_rows(conn, before, now=now, mode=mode, cfg=cfg)
                        if before
                        else {}
                    )
                    sells = sell_record(context, name)
                    yield name, (context, (rows, mode, window_end, shadow, sells, c.now))

    def game_state(conn: sqlite3.Connection) -> tuple:
        """The account's game state without the times of the save that reported it: a GE Bridge
        save repeating it (every few seconds while logged in) is no reason to recompute every
        section ahead, as the stream tells the page too (public_stream)."""
        game, other = public_stream._bridge_state(conn)
        return ((game and game["payload"]), other), (
            game and (game["saved_at"], game["checked_at"])
        )

    cache = render_cache.RenderCache(compute, clock, policy, PART_ORDER, content=game_state)
    app.state.render_cache = cache

    def verified_sell(conn, previous, now, watched, page):
        """While Sell is recalculated: the previous rows less those whose carried stack or GE
        offer is gone (sold, collected, cancelled, moved into an offer), so a sale leaves at once.
        A row whose item is still there keeps its old numbers until the new result replaces them
        in place. When the snapshot cannot confirm the game (the feed went stale, logged out or
        reloaded the GE, or prices expired) only the player's own Keep for later is applied, and a
        full page load (`page`) waits behind a placeholder instead."""
        latest = ge_bridge.load(conn, now)
        old = previous["ge"]
        market = previous["market"]
        prices_expired = not market["stale"] and now - market[
            "newest_ts"
        ] > ingest.bucket_stale_after_s("5m", cfg)
        confirmed = bool(
            old
            and latest
            and not prices_expired
            and all(
                old[key] == latest[key]
                for key in ("logged_in", "fresh", "ge_loaded", "inventory_known")
            )
        )
        held = (
            bridge_views.holdings(conn, latest, now, include=watched)
            if confirmed or watched
            else {"rows": [], "not_carried": None}
        )
        kept, plans = [], []
        if watched:
            snap = trade_log.Snapshot(
                conn, now, cfg, previous["params"], reference_data.load_tax_exempt()
            )
            kept, plans = trade_log.holding_watch_rows(snap, latest, held)
        before = previous["holdings"]
        # A cached replacement buy remains executable only while its own escrow
        # and the shared allocation of carried coins still cover the shown terms.
        old_slots = {s["slot"]: s for s in old["slots"]} if old else {}
        reserved_for_raises = sum(row.get("raise_cash", 0) for row in previous["actions"])

        def funded(row, slot):
            if row.get("side") != "buy" or row.get("action") != "reprice":
                return True
            return (
                confirmed
                and slot == old_slots.get(row["slot"])
                and (
                    not row.get("raise_cash")
                    or (latest["cash_known"] and latest["inventory_cash"] >= reserved_for_raises)
                )
            )

        if confirmed:
            # The normal noted-item, dismissal and watch rules decide what is still carried,
            # without running the market screener or recalculating price recommendations.
            carried = {r["item_id"] for r in held["rows"] if r["item_id"] not in watched}
            slots = {s["slot"]: s for s in latest["slots"]}
            lives = dict(
                conn.execute(
                    "SELECT slot_index, lifecycle_id FROM offer_lifecycles WHERE state='OPEN'"
                )
            )

            def present(row):
                if row["kind"] == "held":
                    return row["item_id"] in carried
                slot = slots.get(row["slot"])
                return (
                    slot is not None
                    and slot["state"] != "EMPTY"
                    and slot["item_id"] == row["item_id"]
                    and row["lifecycle_id"] == lives.get(row["slot"])
                    and funded(row, slot)
                )

            leftovers = [r for r in before.get("leftovers", []) if r["item_id"] in carried]
            banked = [r for r in before.get("banked", []) if r["item_id"] in carried]
            not_carried = held["not_carried"]
            gone_rows, forgotten = held["gone_rows"], held["forgotten"]
        else:

            def present(row):
                return (
                    not page
                    and funded(row, None)
                    and not (row["kind"] == "held" and row["item_id"] in watched)
                )

            leftovers = [] if page else before.get("leftovers", [])
            banked = [] if page else before.get("banked", [])
            not_carried = None if page else before.get("not_carried")
            gone_rows = [] if page else before.get("gone_rows", [])
            forgotten = before.get("forgotten", [])
        rows = [
            row if row["kind"] == "held" else trade_log.apply_holding_watch(row, watched)
            for row in previous["actions"]
            if present(row)
        ]
        return {
            "sell_verified": confirmed,
            "sell_pending": not confirmed and page,
            # A stack or offer gone, or the player's Keep for later list changed.
            "pending_changed": rows != previous["actions"]
            or leftovers != before.get("leftovers", [])
            or banked != before.get("banked", [])
            or kept != before.get("kept", [])
            or plans != before.get("hold_plans", [])
            or gone_rows != before.get("gone_rows", [])
            or forgotten != before.get("forgotten", []),
            "sell_ge": latest,
            "actions": rows,
            "action_count": sum(r["needs"] for r in rows),
            "near_high": len({r["item_id"] for r in rows if r.get("day") and r["day"].near_high}),
            "holdings": {
                "leftovers": leftovers,
                "banked": banked,
                "not_carried": not_carried,
                "gone_rows": gone_rows,
                "forgotten": forgotten,
                "kept": kept,
                "hold_plans": plans,
            },
            "fu_sells": [r for r in previous["fu_sells"] if r["slot"]["item_id"] not in watched],
        }

    def served_context(served: dict, names, now: int, page: bool = False) -> dict:
        """The sections' contexts merged in page order, with the request's clock for ages: `now`
        and the price age are the request's, everything else the computation's. `updating`
        names the parts served from an earlier computation (updating_marker)."""
        context: dict = {}
        for name in names:
            context |= served[name].value[0]
        newest = context["market"]["newest_ts"]
        context["now"] = now
        context["market"] = context["market"] | {"age_s": None if newest is None else now - newest}
        updating = {name: part for name, part in served.items() if not part.fresh}
        guarded = updating.keys() & GUARDED
        # An older cached checklist can be served while the expired one computes.
        # Its template only shows the review link. Those hidden offers were never shown.
        expired = "eos" in context and now >= context["eos"]["schedule"].buy_end_at
        context["night_expired"] = expired
        changed = expired and "night" in guarded and "money" in context["eos"]
        funding_panels = set(names) & {"buy", "daylow", "sell", "strip"}
        if funding_panels:
            with closing(db.account_connection(cfg)) as conn, conn:
                conn.execute("BEGIN")
                if "strip" in names:
                    bond_plan = membership.load(conn)
                    if bond_plan:
                        today = context["flips"]["today"]
                        first = conn.execute("SELECT min(t_ms) FROM ge_bridge_events").fetchone()[0]
                        start = (
                            max(today["start_ts"], first // 1000) if first else today["start_ts"]
                        )
                        cost = membership.expense(bond_plan, start, now)
                        context["net_today"] = (
                            today["profit_gp"] - cost if cost is not None else None
                        )
                        if now >= bond_plan["due"]:
                            context["renewal_due"] = membership.view(conn, bond_plan, now)
                latest = ge_bridge.load(conn, now)
                explicit = all(
                    v is not None
                    for v in trade_log.what_if(
                        context["query"].get("budget"),
                        context["query"].get("slots"),
                        context["params"],
                    )
                )
                unconfirmed = ge_events.unconfirmed_buys(conn, latest, now)
                pending = not explicit and (
                    unconfirmed.waiting or (unconfirmed.changed and context["budget"]["slots"] == 0)
                )
                # An order and its confirming snapshot can both arrive while an old render is
                # running. That render still predates the purchase, including its buy allowance.
                stale_inputs = {
                    part.value[0]["ge"]["saved_at"]
                    for name, part in updating.items()
                    if name in funding_panels and part.value[0]["ge"]
                }
                if not pending:
                    pending = any(
                        ge_events.buy_changed_since(conn, saved_at, now)
                        for saved_at in stale_inputs
                    )
            if pending:
                context["buy_snapshot_pending"] = True
                context["buy_funding_pending"] = True
                context["daylow_funding_pending"] = True
                if "daylow" in context:
                    context["daylow"] = context["daylow"] | {"rows": [], "total": 0}
                changed = True
        if policy is not None and ("strip" in names or guarded):
            # Collector link changes can arrive without a SQLite commit. Re-read the cheap
            # feed timestamps so ages, late/stale labels and the consequence match this request.
            with closing(db.account_connection(cfg)) as conn, conn:
                conn.execute("BEGIN")
                if "strip" in names:
                    context["sync"] = freshness.strip(
                        conn, now, cfg, pulse, ge=None, newest_5m=None
                    )
                watched = holding_watch.watched_ids(conn) if guarded else set()
                if "sell" in guarded:
                    previous = served["sell"].value[0]
                    context.update(verified_sell(conn, previous, now, watched, page))
                # The shared live budget reads the board and account, without rerunning the
                # market screener. Each day-low row is an alternative, sized to one slot.
                current = None
                for section in guarded & {"buy", "daylow"}:
                    previous = served[section].value[0]
                    if previous["budget"]["source"] != "live" or previous.get("next_up"):
                        continue
                    if current is None:
                        current = Cockpit(conn, now, cfg, previous["query"]).budget
                    if section == "buy":
                        fits = (
                            previous["buy_required_gp"] <= current["amount"]
                            and len(previous["rows"]) <= current["slots"]
                        )
                    else:
                        share = current["amount"] // current["slots"] if current["slots"] else 0
                        fits = previous["dip_required_gp"] <= share
                    if not fits or current["source"] != "live":
                        context[section + "_funding_pending"] = True
                        if section == "daylow":
                            context["daylow"] = previous["daylow"] | {"rows": [], "total": 0}
                        changed = True
                if "buy" in guarded and not context.get("buy_funding_pending"):
                    before = served["buy"].value[0]
                    offers = [*before["rows"], *before["volume_flips"], *before["ideas"]]
                    snap = trade_log.Snapshot(
                        conn, now, cfg, before["params"], reference_data.load_tax_exempt()
                    )
                    deadlines = buy_quote_deadlines(snap, offers)
                    missing = {key for key, until in deadlines.items() if until <= now}
                    if missing or any(
                        deadlines[(r["item_id"], r["bid"], r["ask"])] != r["exit_until"]
                        for r in offers
                    ):
                        for key in ("rows", "ideas", "volume_flips"):
                            context[key] = [
                                r | {"exit_until": deadlines[(r["item_id"], r["bid"], r["ask"])]}
                                for r in before[key]
                                if (r["item_id"], r["bid"], r["ask"]) not in missing
                            ]
                        capital = sum(r["cost"] for r in context["rows"])
                        context["meta"] = before["meta"] | {"plan_capital": capital}
                        alternatives = context["ideas"] + context["volume_flips"]
                        context["buy_required_gp"] = max(
                            capital, max((r["cost"] for r in alternatives), default=0)
                        )
                        context["withdrawn_buy_quotes"] = missing
                        changed = True
                if watched and "bank" in guarded:
                    bank = context["bank"]
                    rows = [r for r in bank["rows"] if r["item_id"] not in watched]
                    changed |= rows != bank["rows"]
                    context["bank"] = bank | {"rows": rows}
                if watched and "overnight" in guarded:
                    night = context["night"]
                    holds = [h for h in night["holds"] if h["item_id"] not in watched]
                    changed |= holds != night["holds"]
                    context["night"] = night | {"holds": holds}
                for section, key, buys in (
                    ("night", "eos", "open_buys"),
                    ("morning", "sod", "bids"),
                ):
                    if section in guarded and not expired:
                        previous = served[section].value[0]["ge"] or {}
                        latest = ge_bridge.load(conn, now) or {}
                        fields = previous.keys() | latest.keys()
                        changed_game = any(
                            previous.get(field) != latest.get(field)
                            for field in fields - {"saved_at", "checked_at", "bank_seen"}
                        )
                        if changed_game or not Cockpit(
                            conn, now, cfg, context["query"]
                        ).cached_checklist_fits(context[key], buys):
                            context[section + "_funding_pending"] = True
                            changed = True
                            continue
                    if watched and section in guarded and "held" in context[key]:
                        plan = context[key]
                        held = [h for h in plan["held"] if h["item_id"] not in watched]
                        collect = [
                            trade_log.apply_holding_watch(r, watched) for r in plan["collect"]
                        ]
                        bids = [trade_log.apply_holding_watch(r, watched) for r in plan[buys]]
                        changed |= (held, collect, bids) != (
                            plan["held"],
                            plan["collect"],
                            plan[buys],
                        )
                        listing = listing_slots(held, collect, bids)
                        money = plan["money"]
                        physical = plan["total_slots"] - money.staying - money.leaving - listing
                        cap = int(context["query"].get("slots") or plan["total_slots"])
                        context[key] = plan | {
                            "held": held,
                            "collect": collect,
                            buys: bids,
                            "money": replace(
                                money,
                                listing=listing,
                                slots=max(0, min(physical, cap)),
                            ),
                        }
        context["updating"] = updating
        context["pending_changed"] = changed or context.get("pending_changed", False)
        return context

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/flip", response_class=HTMLResponse)
    def flip_page(
        request: Request,
        budget: str | None = None,
        slots: str | None = None,
        open: str | None = None,  # noqa: A002 - the query parameter's name
        mode: str | None = None,
        started: int | None = Query(None, ge=0),
        sell_hour: int | None = Query(None, ge=0, le=23),
    ) -> HTMLResponse:
        now = int(clock())
        query = _query(budget, slots, mode, sell_hour)
        checklist = query.get("mode")  # "night", "morning" or None
        night_mode = checklist == "night"
        if night_mode:
            if started is None:
                query["started"] = now
                return RedirectResponse(f"/flip?{urlencode(query)}", status_code=303)
            if started > now:
                raise HTTPException(422, "The eight-hour plan must start at or before now")
            query["started"] = started
        sections = ("strip", checklist) if checklist else ("strip", "sell", "daylow", "buy", "bank")
        served = cache.get(query, (*sections, "page"), now)
        context = (
            served["page"].value
            | served_context(served, sections, now, page=True)
            | {
                "night_mode": night_mode,
                "morning_mode": checklist == "morning",
                "open_overnight": open == "overnight",
                "preload_overnight": policy is not None,
            }
        )
        with closing(db.account_connection(cfg)) as conn:
            context["slot_alerts"] = settings.slot_alerts(conn)
        # The page shows Buy now and At day low (or the checklist) to buy from, and Sell & offers
        # and Bank (or the checklist) to sell from.
        offered = (checklist,) if checklist else ("sell", "buy", "daylow", "bank")
        response = templates.TemplateResponse(request, "flip.html", context)
        response.background = BackgroundTask(
            record_sent,
            [
                visible_part(name, served, context)
                for name in offered
                if not context.get(name + "_funding_pending") and not context["night_expired"]
            ],
            now,
        )
        return response

    def same_site(request: Request) -> None:
        origin = request.headers.get("origin")
        if request.headers.get("sec-fetch-site") == "cross-site" or (
            origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}"
        ):
            raise HTTPException(403, "must be submitted from this site")

    @app.post("/flip/conversions/{action}", include_in_schema=False)
    def conversion_preference(action: str, request: Request, key: str = Form(...)) -> Response:
        same_site(request)
        if action not in ("hide", "show") or key not in {
            c.key for c in reference_data.load_conversions()
        }:
            raise HTTPException(404, "unknown conversion preference")
        with closing(db.account_connection(cfg)) as conn:
            settings.set_conversion_hidden(conn, key, action == "hide")
        if request.headers.get("HX-Request") == "true":
            return Response(status_code=204, headers={"HX-Trigger": "conversion-changed"})
        return RedirectResponse("/flip#buy", status_code=303)

    @app.post("/flip/alerts", status_code=204, include_in_schema=False)
    def slot_alerts_preference(request: Request, on: bool = Form(...)) -> Response:
        """Turn the Flip page's collect and next-pick alerts on or off for this account."""
        same_site(request)
        with closing(db.account_connection(cfg)) as conn:
            settings.set_slot_alerts(conn, on)
        return Response(status_code=204)

    @app.get("/overnight", include_in_schema=False)
    def overnight_page(budget: str | None = None, slots: str | None = None) -> RedirectResponse:
        """Overnight is a section of the cockpit; this opens it there."""
        query = _query(budget, slots) | {"open": "overnight"}
        return RedirectResponse(f"/flip?{urlencode(query)}#overnight", status_code=303)

    @app.get("/flip/preload/overnight", status_code=204)
    def preload_overnight(budget: str | None = None, slots: str | None = None) -> Response:
        """Prepare the same account/query result a later open consumes, without recording a view."""
        cache.preload(_query(budget, slots), ("overnight",), int(clock()))
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    @app.get("/flip/prices", include_in_schema=False)
    def flip_prices(ids: str = "") -> JSONResponse:
        """The last trades (last_trades.read) of the item ids a page shows, for updating its rows
        in place when a newer price poll lands. Market data only, the same for every account."""
        try:
            wanted = last_trades.parse_ids(ids)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        rows = last_trades.read(cfg, wanted)
        return JSONResponse(
            {str(k): v for k, v in rows.items()}, headers={"Cache-Control": "no-store"}
        )

    @app.get("/flip/section/{name}", response_class=HTMLResponse)
    def flip_section(
        request: Request,
        name: str,
        budget: str | None = None,
        slots: str | None = None,
        mode: str | None = None,
        started: int | None = Query(None, ge=0),
        sell_hour: int | None = Query(None, ge=0, le=23),
        wait: str | None = None,
    ) -> HTMLResponse:
        """One section alone, for an in-place refresh (and the overnight section's lazy load).
        `wait` (the follow-up the page sends) waits up to WAIT_S for the newer result.

        While a newer result is being computed the answer is 204 "no change yet", naming the
        request that waits for it (X-Cockpit-Wait): the page keeps what it shows, so a refresh in
        flight never empties, shortens or labels a section. The exception is a change the
        earlier result can be corrected for at once: a carried stack or offer gone from Sell, or
        an item the player keeps for later leaving Sell, Bank, Overnight or a checklist."""
        if name not in SECTIONS:
            raise HTTPException(404, "unknown section")
        now = int(clock())
        query = _query(budget, slots, "night" if name == "night" else mode, sell_hour)
        if query.get("mode") == "night":
            if started is not None and started > now:
                raise HTTPException(422, "The eight-hour plan must start at or before now")
            query["started"] = now if started is None else started
        # A waiting request holds one of the few connections a browser opens to a host: bounded,
        # so a busy worker cannot keep a page's other refreshes (and sold rows' removal) queued.
        served = cache.get(query, (name,), now, wait=WAIT_S if wait else False)
        no_change = Response(
            status_code=204,
            headers={
                "X-Cockpit-Wait": wait_url(name, "?" + urlencode(query) if query else ""),
                "Cache-Control": "no-store",
            },
        )
        if not served[name].fresh and name not in GUARDED and name != "strip":
            return no_change
        context = served_context(served, (name,), now) | {"section_only": True}
        if not served[name].fresh and not context["pending_changed"]:
            return no_change
        response = templates.TemplateResponse(request, f"_flip_{name}.html", context)
        if not context.get(name + "_funding_pending") and not context["night_expired"]:
            response.background = BackgroundTask(
                record_sent, [visible_part(name, served, context)], now
            )
        return response
