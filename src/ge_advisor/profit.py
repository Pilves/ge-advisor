"""Flip results from the exact event ledger: logged-in and slot time, round trips, the equity
curve with unsold stock marked at the instant-sell price, app picks against own picks, and plan
against outcome for app picks.

Pure: no I/O and no clock. bridge_views.profit_report reads the rows and passes `now` in. Times
are unix seconds; money is integer gp (ratios such as hit rate are floats for display only).

A round trip is one buy offer and its units sold (FIFO pieces from event_trips). Pieces of
decanted stock count toward the buy offer the cost came from. Sales with no known buy are not
flip profit and are reported apart.

Stock of a family whose variants convert freely both ways (potion doses: decanting) is one stock
counted in doses: it is marked per dose at the best-priced variant that is really trading
(unit_value), not at its own variant's last print, which can be a single unit.
"""

import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from operator import itemgetter

from ge_advisor.engine import filters
from ge_advisor.engine.tax import net_proceeds

BUCKET_S = 300
# A 5m price older than this does not mark held stock: the stock is left out and counted.
MARK_MAX_AGE_S = 24 * 3600
# A dose variant can mark its family's stock only while it trades on both sides in at least half
# of the 5m buckets of the hour before the mark, so a thin variant's sporadic prints cannot.
FAMILY_WINDOW_S = 3600
FAMILY_TWO_SIDED_SHARE = Fraction(1, 2)


# --- time ---------------------------------------------------------------------------------------


def logged_in(marks: Iterable[tuple[int, str, int | None]], open_end: int) -> list[tuple]:
    """Logged-in intervals from the plugin's (time, 'start' | 'login' | 'logout', time of the
    event before it) marks in log order.

    A start (the plugin starting, possibly while logged in) or a login opens a session and a
    logout closes it. A start or login while a session is open means the client stopped without
    a logout: that session ends at the last event before it. A session still open ends at
    `open_end`."""
    out, start = [], None
    for t, kind, before in marks:
        if kind == "logout":
            if start is not None:
                out.append((start, t))
            start = None
            continue
        if start is not None:
            out.append((start, max(start, before if before is not None else start)))
        start = t
    if start is not None:
        out.append((start, max(start, open_end)))
    return out


def seconds_within(intervals: Iterable[tuple[int, int]], start: int, end: int) -> int:
    """Time the intervals spend inside [start, end] (intervals may overlap: each counts)."""
    return sum(max(0, min(b, end) - max(a, start)) for a, b in intervals)


def per_hour(gp: int, seconds: int) -> int | None:
    return None if seconds <= 0 else round(gp * 3600 / seconds)


# --- round trips --------------------------------------------------------------------------------


def trips(pieces: Iterable[Mapping]) -> dict[int, dict]:
    """Round trips by buy offer from priced pieces (profit_gp known): qty, cost_gp, gross_gp,
    profit_gp, first and last sale, and qty x seconds from the buy's placement (or, without
    one, the purchase) to each sale."""
    out: dict[int, dict] = {}
    for p in pieces:
        if p["buy_offer_id"] is None or p["profit_gp"] is None:
            continue
        trip = out.setdefault(
            p["buy_offer_id"],
            {
                "buy_offer_id": p["buy_offer_id"],
                "item_id": p["item_id"],
                "qty": 0,
                "cost_gp": 0,
                "gross_gp": 0,
                "profit_gp": 0,
                "first_sold_ts": p["sold_ts"],
                "last_sold_ts": p["sold_ts"],
                "held_qty_s": 0,
            },
        )
        trip["qty"] += p["qty"]
        trip["cost_gp"] += p["cost_gp"]
        trip["gross_gp"] += p["gross_gp"]
        trip["profit_gp"] += p["profit_gp"]
        trip["first_sold_ts"] = min(trip["first_sold_ts"], p["sold_ts"])
        trip["last_sold_ts"] = max(trip["last_sold_ts"], p["sold_ts"])
        trip["held_qty_s"] += p["qty"] * (p["sold_ts"] - _bought(p))
    return out


def _bought(piece: Mapping) -> int:
    placed = piece.get("buy_placed_ts")
    return placed if placed is not None else piece["bought_ts"]


def trip_summary(profits: Iterable[int]) -> dict:
    """Hit rate, average win and loss, and profit factor of round-trip profits (a trip at 0 gp
    or below is a loss). Profit factor is None without losses."""
    profits = list(profits)
    wins = [p for p in profits if p > 0]
    losses = [-p for p in profits if p <= 0]
    return {
        "count": len(profits),
        "wins": len(wins),
        "hit_rate": len(wins) / len(profits) if profits else None,
        "avg_win_gp": sum(wins) // len(wins) if wins else None,
        "avg_loss_gp": sum(losses) // len(losses) if losses else None,
        "profit_factor": sum(wins) / sum(losses) if sum(losses) else None,
    }


def recent_trips(by_offer: Mapping[int, dict]) -> list[dict]:
    """Round trips newest sale first, with average buy and sell prices and the unit-weighted
    mean time from placing the buy to the sale."""
    rows = []
    for trip in by_offer.values():
        qty = trip["qty"]
        rows.append(
            trip
            | {
                "buy_price": (2 * trip["cost_gp"] + qty) // (2 * qty),
                "sell_price": (2 * trip["gross_gp"] + qty) // (2 * qty),
                "hold_s": trip["held_qty_s"] // qty,
            }
        )
    rows.sort(key=lambda r: (-r["last_sold_ts"], -r["buy_offer_id"]))
    return rows


def per_item(pieces: Iterable[Mapping], held: Mapping[int, int]) -> list[dict]:
    """Per item over priced pieces: profit, units, round trips, margin on cost, the
    unit-weighted median minutes from placing the buy to the sale, and units still held."""
    items: dict[int, dict] = {}
    waits: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for p in pieces:
        if p["profit_gp"] is None:
            continue
        item = items.setdefault(
            p["item_id"],
            {"item_id": p["item_id"], "profit_gp": 0, "units": 0, "cost_gp": 0, "offers": set()},
        )
        item["profit_gp"] += p["profit_gp"]
        item["units"] += p["qty"]
        item["cost_gp"] += p["cost_gp"]
        if p["buy_offer_id"] is not None:
            item["offers"].add(p["buy_offer_id"])
        waits[p["item_id"]].append(((p["sold_ts"] - _bought(p)) // 60, p["qty"]))
    rows = []
    for item_id, item in items.items():
        rows.append(
            {
                "item_id": item_id,
                "profit_gp": item["profit_gp"],
                "units": item["units"],
                "cost_gp": item["cost_gp"],
                "round_trips": len(item["offers"]),
                "margin": item["profit_gp"] / item["cost_gp"] if item["cost_gp"] else None,
                "median_min": weighted_median(waits[item_id]),
                "held": held.get(item_id, 0),
            }
        )
    rows.sort(key=lambda r: (-r["profit_gp"], r["item_id"]))
    return rows


def weighted_median(values: Iterable[tuple[int, int]]) -> int | None:
    """The lower weighted median of (value, weight) pairs."""
    ordered = sorted(values)
    half = sum(w for _, w in ordered) / 2
    seen = 0
    for value, weight in ordered:
        seen += weight
        if seen >= half:
            return value
    return None


# --- marking and the equity curve ---------------------------------------------------------------


def mark(prices: Sequence[tuple[int, int]], at: int) -> int | None:
    """The price of the newest 5m bucket closed by `at` (bucket start <= at - 300), unless it is
    older than MARK_MAX_AGE_S. `prices`: (bucket start, price), oldest first."""
    i = bisect_right(prices, at - BUCKET_S, key=itemgetter(0))
    if not i or prices[i - 1][0] <= at - BUCKET_S - MARK_MAX_AGE_S:
        return None
    return prices[i - 1][1]


def unit_value(
    item: int,
    at: int,
    marks: Mapping[int, Sequence[tuple[int, int]]],
    exempt: frozenset[int],
    families: Mapping[int, Mapping[int, int]] | None = None,
    two_sided: Mapping[int, Sequence[int]] | None = None,
) -> Fraction | None:
    """What one held unit of `item` fetches at `at` at the instant-sell price after tax.

    Normally its own mark. For an item of a freely and reversibly convertible family
    (`families`: item -> {variant: doses}, the item included), the best after-tax price per dose
    among the variants with a mark that traded on both sides in at least FAMILY_TWO_SIDED_SHARE
    of the 5m buckets of the FAMILY_WINDOW_S before `at` (`two_sided`: per variant, the starts of
    its two-sided buckets, ascending), times the item's doses; its own mark when no variant
    qualifies. A GE-bought bond needs paid conversion before resale, so its known purchase cost
    is retained but its net exit value is unknown."""
    if filters.resale_supported(item):
        return None
    family = (families or {}).get(item)
    if family:
        closed = at - BUCKET_S
        need = FAMILY_TWO_SIDED_SHARE * (FAMILY_WINDOW_S // BUCKET_S)
        best = None
        for variant, doses in family.items():
            sided = (two_sided or {}).get(variant, ())
            hour = bisect_right(sided, closed) - bisect_right(sided, closed - FAMILY_WINDOW_S)
            price = mark(marks.get(variant, ()), at)
            if price is None or hour < need:
                continue
            per_dose = Fraction(net_proceeds(price, variant in exempt), doses)
            best = per_dose if best is None else max(best, per_dose)
        if best is not None:
            return best * family[item]
    own = mark(marks.get(item, ()), at)
    return None if own is None else Fraction(net_proceeds(own, item in exempt))


def unrealised(qty: int, cost_gp: int, price: int, exempt: bool) -> int:
    """Gain or loss if `qty` units costing `cost_gp` sold at `price` each after tax."""
    return qty * net_proceeds(price, exempt) - cost_gp


def equity_curve(
    start: int,
    end: int,
    opening: Mapping[int, tuple[int, int]],
    flows: Iterable[tuple[int, int, int, int]],
    sales: Iterable[tuple[int, int]],
    marks: Mapping[int, Sequence[tuple[int, int]]],
    exempt: frozenset[int],
    families: Mapping[int, Mapping[int, int]] | None = None,
    two_sided: Mapping[int, Sequence[int]] | None = None,
) -> dict:
    """Profit since `start` at `start`, every 5m bucket boundary after it, and `end`.

    `opening`: per item (qty, cost_gp) of known-cost units held before `start`. `flows`: changes
    to them from `start` on, (ts, item_id, qty change, cost change), oldest first. `sales`:
    (sold_ts, profit_gp) of priced pieces sold after `start`. `marks`: per item its instant-sell
    prices.

    "realised" sums sale profits; "marked" adds the change, since `start`, of held stock valued
    at the instant-sell price after tax (mark-to-market, unit_value; `families` and `two_sided`
    as there). Stock without a mark is left out and counted in "unpriced" (items). A sale whose
    proceeds are unknown (not in `sales`) still takes its stock out of `flows`, so it moves
    "marked" by that stock's unrealised value."""
    held = {item: list(position) for item, position in opening.items()}
    flows, sales = list(flows), sorted(sales)

    def value(at: int) -> tuple[int, int]:
        total = missing = 0
        for item, (qty, cost) in held.items():
            if qty <= 0:
                continue
            unit = unit_value(item, at, marks, exempt, families, two_sided)
            if unit is None:
                missing += 1
                continue
            total += math.floor(qty * unit) - cost
        return total, missing

    def apply(at: int) -> None:
        nonlocal f, s, realised
        while f < len(flows) and flows[f][0] <= at:
            _, item, qty, cost = flows[f]
            position = held.setdefault(item, [0, 0])
            position[0] += qty
            position[1] += cost
            f += 1
        while s < len(sales) and sales[s][0] <= at:
            realised += sales[s][1]
            s += 1

    f = s = realised = 0
    apply(start)  # stock that arrived at `start` itself is held at the start
    base, missing = value(start)
    out = {"ts": [start], "realised": [0], "marked": [0], "unpriced": [missing]}
    points = list(range(start // BUCKET_S * BUCKET_S + BUCKET_S, end, BUCKET_S))
    for at in points + ([end] if end > start else []):
        apply(at)
        total, missing = value(at)
        out["ts"].append(at)
        out["realised"].append(realised)
        out["marked"].append(realised + total - base)
        out["unpriced"].append(missing)
    return out


def drawdown(values: Iterable[int]) -> int:
    """Largest fall from a running peak."""
    peak = worst = None
    for v in values:
        peak = v if peak is None or v > peak else peak
        worst = max(worst or 0, peak - v)
    return worst or 0


def since(curve: Mapping, start: int) -> dict:
    """The part of a curve from `start` on, rebased to 0 at the last point at or before it."""
    first = max((i for i, ts in enumerate(curve["ts"]) if ts <= start), default=0)
    out = {key: list(values[first:]) for key, values in curve.items()}
    for key in ("realised", "marked"):
        base = out[key][0] if out[key] else 0
        out[key] = [v - base for v in out[key]]
    return out


# --- unsold stock -------------------------------------------------------------------------------


def unsold(
    lots: Mapping[int, Iterable[tuple[int, int | None]]],
    bid: Mapping[int, int],
    ask: Mapping[int, int],
    exempt: frozenset[int],
    values: Mapping[int, Fraction] | None = None,
) -> dict:
    """Unsold units bought in the log: their cost, and their value after tax at the
    instant-sell price (`bid`, per item; `values`, when given, is what one unit fetches there
    after tax, from unit_value) and at the going ask (`ask`). Units of unknown cost and items
    without a price are left out of the values and counted."""
    out = {
        "units": 0,
        "cost_gp": 0,
        "unknown_cost_units": 0,
        "priced_cost_gp": 0,
        "at_bid_gp": 0,
        "at_ask_gp": 0,
        "priced_ask_cost_gp": 0,
        "unpriced_items": 0,
        "unpriced_bond_units": 0,
    }
    for item, item_lots in lots.items():
        qty = cost = 0
        for lot_qty, lot_cost in item_lots:
            out["units"] += lot_qty
            if lot_cost is None:
                out["unknown_cost_units"] += lot_qty
                continue
            qty += lot_qty
            cost += lot_cost
        if not qty:
            continue
        out["cost_gp"] += cost
        if filters.resale_supported(item):
            out["unpriced_items"] += 1
            out["unpriced_bond_units"] += qty
            continue
        if item in ask:
            out["priced_ask_cost_gp"] += cost
            out["at_ask_gp"] += qty * net_proceeds(ask[item], item in exempt)
        if item not in (bid if values is None else values):
            out["unpriced_items"] += 1
            continue
        out["priced_cost_gp"] += cost
        if values is None:
            out["at_bid_gp"] += qty * net_proceeds(bid[item], item in exempt)
        else:
            out["at_bid_gp"] += math.floor(qty * values[item])
    return out


# --- app picks against own picks, and plan against outcome --------------------------------------


def by_pick(buys: Iterable[Mapping]) -> list[dict]:
    """Buy offers grouped by link status ('app', 'none', 'unknown'): buys, round trips, capital
    (cost of the units sold), realised, return on capital, hit rate, slot time and gp per buy
    slot-hour, and unsold stock now (value at instant-sell after tax less cost; offers whose
    stock has no price are left out and counted in held_unpriced).

    Each buy: status, slot_s, qty_sold, cost_gp (of the units sold), profit_gp, held_gp (None:
    no price for its unsold stock; 0 when none is left)."""
    groups: dict[str, dict] = {}
    profits: dict[str, list[int]] = defaultdict(list)
    for buy in buys:
        g = groups.setdefault(
            buy["status"],
            {
                "status": buy["status"],
                "buys": 0,
                "capital_gp": 0,
                "realised_gp": 0,
                "slot_s": 0,
                "held_gp": 0,
                "held_unpriced": 0,
            },
        )
        g["buys"] += 1
        g["slot_s"] += buy["slot_s"]
        if buy["qty_sold"]:
            g["capital_gp"] += buy["cost_gp"]
            g["realised_gp"] += buy["profit_gp"]
            profits[buy["status"]].append(buy["profit_gp"])
        _add_held(g, buy["held_gp"])
    rows = []
    for status in ("app", "none", "unknown"):
        if status not in groups:
            continue
        g = groups[status]
        summary = trip_summary(profits[status])
        rows.append(
            g
            | {
                "round_trips": summary["count"],
                "hit_rate": summary["hit_rate"],
                "return": g["realised_gp"] / g["capital_gp"] if g["capital_gp"] else None,
                "gp_per_slot_hour": per_hour(g["realised_gp"], g["slot_s"]),
            }
        )
    return rows


def _add_held(row: dict, held_gp: int | None) -> None:
    if held_gp is None:
        row["held_unpriced"] += 1
    else:
        row["held_gp"] += held_gp


def raw_plan_profit(quoted: int, expected_sold: float, ordered: int, recommended: int) -> int:
    """Reproduce the whole-unit row profit, scaled by the fraction of its order placed."""
    full = quoted * math.floor(expected_sold)
    return round(Fraction(full * min(ordered, recommended), recommended))


def plan_outcome(buys: Iterable[Mapping]) -> dict:
    """Where the shown profit of app picks went, per day of placement and in total:

        shown + fill gap + price gap = realised   (exactly, in gp)

    shown = the quoted unit profit (net of tax at the shown ask, less the shown bid) x whole
    expected units sold. When fewer units were ordered, scale by the fraction placed and round
    to gp; fill gap = units sold x quoted unit profit - shown; price gap = realised - units
    sold x quoted unit profit. Stock still held is apart: its value at instant-sell after tax less
    its cost (offers whose stock has no price are left out and counted).

    Each buy: day, total (units ordered), rec_bid, rec_ask, rec_qty, expected_sold_qty, exempt,
    qty_sold, profit_gp, held_gp (None: unpriced)."""
    days: dict[str, dict] = {}
    keys = ("buys", "shown_gp", "fill_gap_gp", "price_gap_gp", "realised_gp", "held_gp")
    for buy in buys:
        quoted = net_proceeds(buy["rec_ask"], buy["exempt"]) - buy["rec_bid"]
        shown = raw_plan_profit(quoted, buy["expected_sold_qty"], buy["total"], buy["rec_qty"])
        at_quote = buy["qty_sold"] * quoted
        row = days.setdefault(
            buy["day"], {"day": buy["day"], **dict.fromkeys(keys, 0), "held_unpriced": 0}
        )
        row["buys"] += 1
        row["shown_gp"] += shown
        row["fill_gap_gp"] += at_quote - shown
        row["price_gap_gp"] += buy["profit_gp"] - at_quote
        row["realised_gp"] += buy["profit_gp"]
        _add_held(row, buy["held_gp"])
    rows = sorted(days.values(), key=lambda r: r["day"])
    total = {"day": None} | {k: sum(r[k] for r in rows) for k in (*keys, "held_unpriced")}
    return {"days": rows, "total": total}
