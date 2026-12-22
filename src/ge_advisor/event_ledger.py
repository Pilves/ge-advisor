"""Exact trades from GE Bridge's event log: offers, fills, FIFO lots and round trips.

Pure: no I/O and no clock. `fold` advances a `State` over events in log order and returns the
derived rows that changed, so folding a log in one go or batch by batch gives the same result,
and a rebuild from the stored events reproduces everything.

Each fill event carries the offer's cumulative `done`/`spent` and the fill's own `qty`/`gp`, so
every fill's gp is exact. Counters that moved without a fill event (a missed line, a plugin
restart, an offer first seen already filling) become a 'gap' fill of the difference, still exact
in gp, timed only by the observations around it. A buy fill opens a lot; a sell fill consumes the
oldest lots that were bought before the sell offer was placed, and sold units without such a lot
have unknown cost. `spent` on a sell is gross: proceeds are taxed with the project's per-unit tax
of the fill's average price. Decanting moves cost between dose variants in proportion to doses, and
its lot moves are recorded so past holdings can be reconstructed.

Offers already open when the log starts are an opening balance: their earlier buys become lots
at the cost their counters state, and their earlier sales are left out (they predate the log).

The owner can also forget units the log never saw leave (sold or used while no reader sent the
events): a 'forget' entry, merged into the log by time, drops them from the lots (see `_forget`).
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from fractions import Fraction

from ge_advisor.engine.filters import resale_supported
from ge_advisor.engine.tax import tax
from ge_advisor.offer_ledger import EXPOSURE_INTERVAL_S, _share, average_price

# Bump when the derivation changes: stored state of another version is rebuilt from the events.
VERSION = 6  # 6: a GE-bought bond's unobserved conversion fee leaves resale profit unknown
# Rules added inside version 6: a state folded without them is folded again from the events, once.
RULES = 1
# A buy counts as placed from a recommendation shown this long before it (R4's window).
LINK_LOOKBACK_S = 30 * 60
# ...at a price within max(2 gp, 0.5% of the shown bid) of it: a buy placed a few gp over the
# shown bid to get filled first is still that pick. (gp, share of the bid)
LINK_TOLERANCE = (2, Fraction(1, 200))
SHADOW_COLUMNS = ("shadow_a8", "shadow_a8_version", "shadow_fill5", "shadow_fill5_version")

SLOT_TYPES = frozenset(
    {"baseline", "placed", "fill", "cancelled", "completed", "collected", "cleared"}
)
_DOSES = re.compile(r"\((\d)\)$")


@dataclass(frozen=True)
class Context:
    """Static inputs: tax-exempt item ids and item names (decants read doses from names)."""

    exempt: frozenset[int]
    names: Mapping[int, str]


@dataclass
class State:
    """Everything the fold needs to continue: open offers by slot and unsold lots by item, oldest
    first, and the pieces of lots forgotten so far ({t, item_id, qty, cost}), which past
    holdings need. Times are the plugin's milliseconds. JSON-serialisable through `to_dict`."""

    next_id: int = 1
    last_event_id: int = 0
    last_t: int = 0
    trading: bool = False
    slots: dict[int, dict] = field(default_factory=dict)
    lots: dict[int, list[dict]] = field(default_factory=dict)
    notes: dict[str, int] = field(default_factory=dict)
    forgotten: list[dict] = field(default_factory=list)
    # Orders closed by another PC's stale memory of their slot, until the slot's next event.
    stale: dict[int, dict] = field(default_factory=dict)
    rules: int = RULES

    def to_dict(self) -> dict:
        data = asdict(self)
        data["slots"] = {str(k): v for k, v in self.slots.items()}
        data["lots"] = {str(k): v for k, v in self.lots.items() if v}
        data["stale"] = {str(k): v for k, v in self.stale.items()}
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "State":
        data = dict(data)
        data["slots"] = {int(k): v for k, v in data["slots"].items()}
        data["lots"] = {int(k): v for k, v in data["lots"].items()}
        data["stale"] = {int(k): v for k, v in data.get("stale", {}).items()}
        data.setdefault("rules", 0)
        return cls(**data)


@dataclass
class Changes:
    """Rows to write: offers by id (latest version), new fills, trip rows and decant lot moves."""

    offers: dict[int, dict] = field(default_factory=dict)
    fills: list[dict] = field(default_factory=list)
    trips: list[dict] = field(default_factory=list)
    decants: list[dict] = field(default_factory=list)


def fold(state: State, events: Iterable[tuple[int, dict]], ctx: Context) -> Changes:
    """Apply (event_id, event) pairs in log order to `state`, in place. A forget entry has no
    event id (None): it is the owner's, not the log's."""
    changes = Changes()
    for event_id, event in events:
        _apply(state, changes, event_id, event, ctx)
        if event_id is not None:
            state.last_event_id = max(state.last_event_id, event_id)
        state.last_t = max(state.last_t, event["t"])
    return changes


def ge_item(item_id: int, names: Mapping[int, str]) -> int | None:
    """The GE item id for an id seen in a decant: itself if it is a known item, else the unnoted
    item when `item_id` is its noted form (noted ids are the item's id + 1 and absent from the
    item list)."""
    if item_id in names:
        return item_id
    if item_id - 1 in names:
        return item_id - 1
    return None


def doses(item_id: int, names: Mapping[int, str]) -> int | None:
    """Doses per unit from a potion name such as "Stamina potion(3)"."""
    match = _DOSES.search(names.get(item_id, ""))
    return int(match[1]) if match else None


def _note(state: State, kind: str) -> None:
    state.notes[kind] = state.notes.get(kind, 0) + 1


def _seconds(ms: int | None) -> int | None:
    return None if ms is None else ms // 1000


def _apply(st: State, ch: Changes, event_id: int, e: dict, ctx: Context) -> None:
    kind = e["type"]
    if kind == "forget":
        _forget(st, e)
        return
    if kind == "decant":
        st.trading = True
        _decant(st, ch, event_id, e, ctx)
        return
    if kind not in SLOT_TYPES:
        return  # start, login, logout: fills carry their own offline bounds
    opening = kind == "baseline" and not st.trading
    if kind != "baseline":
        st.trading = True
    t, slot = e["t"], e["slot"]
    offline = bool(e.get("offline"))
    # A stale clear is undone only by the slot's very next event sighting the same order.
    cleared = st.stale.pop(slot, None)
    if (
        cleared is not None
        and kind == "placed"
        and offline
        and slot not in st.slots
        and _continues(cleared, e)
    ):
        cleared.update(unobserved=False, cleared_t=None)
        st.slots[slot] = cleared
        _note(st, "seen_by_two_pcs")
    offer = st.slots.get(slot)
    # A "placed" found at a login can be the order that another PC has followed.
    if offer is not None and ((kind == "placed" and not offline) or not _continues(offer, e)):
        # The slot moved on without the log showing this offer leave it.
        offer["unobserved"] = True
        _close(st, ch, offer, t)
        if kind == "cleared" and e.get("unobserved"):
            st.stale[slot] = offer
        offer = None
    own_qty = e["qty"] if kind == "fill" else 0
    own_gp = e["gp"] if kind == "fill" else 0
    if offer is None:
        if kind == "cleared":
            _note(st, "cleared_unknown_offer")
            return
        offer = _open(event_id, e, placed=kind == "placed", opening=opening)
        st.slots[slot] = offer
        before_qty, before_gp = e["done"] - own_qty, e["spent"] - own_gp
        if before_qty < 0 or before_gp < 0:
            _note(st, "fill_exceeds_counters")
            own_qty, own_gp = e["done"], e["spent"]
            before_qty = before_gp = 0
        offer["done_before"], offer["spent_before"] = before_qty, before_gp
        if before_qty > 0:
            if opening:
                if offer["side"] == "buy":
                    _fill(st, ch, ctx, offer, event_id, before_qty, before_gp, t, None, "opening")
            else:
                # Fills before this first sighting: at placement if just placed, else unknown.
                low = t if kind == "placed" else None
                _fill(st, ch, ctx, offer, event_id, before_qty, before_gp, t, low, "gap")
        elif before_gp > 0:
            _note(st, "spend_without_fill")
        offer["done"], offer["spent"] = before_qty, before_gp
    gap_qty = e["done"] - offer["done"] - own_qty
    gap_gp = e["spent"] - offer["spent"] - own_gp
    if gap_qty < 0 or gap_gp < 0:
        # The fill's own amounts disagree with the counters; the counters are cumulative truth.
        _note(st, "fill_disagrees_with_counters")
        own_qty, own_gp = e["done"] - offer["done"], e["spent"] - offer["spent"]
        gap_qty = gap_gp = 0
    if gap_qty > 0:
        # A "placed" gets here only as a second sighting of an order: it filled while no PC was
        # watching.
        basis = "offline" if kind == "placed" else "gap"
        _fill(st, ch, ctx, offer, event_id, gap_qty, gap_gp, t, offer["last_t"], basis)
    elif gap_gp > 0:
        _note(st, "spend_without_fill")
    if own_qty > 0:
        low = e.get("since") if offline else None
        if low is not None:
            # Another PC may have seen the order after this one logged out.
            low = max(low, offer.get("seen_t", low))
        _fill(
            st, ch, ctx, offer, event_id, own_qty, own_gp, t, low, "offline" if offline else "exact"
        )
    offer["done"], offer["spent"] = e["done"], e["spent"]
    offer["last_t"] = t
    if not offline:
        offer["seen_t"] = t
    # What a PC finds at its login does not move an end that another PC saw happen.
    if kind in ("completed", "cancelled") and not (offline and offer["ended"]):
        offer["ended"], offer["ended_t"] = kind, t
    if kind == "cleared":
        offer["unobserved"] = offer["unobserved"] or bool(e.get("unobserved"))
        _close(st, ch, offer, t)
        return
    ch.offers[offer["id"]] = _offer_row(offer)


def _continues(offer: dict, e: dict) -> bool:
    """The event describes this offer: same order, counters not decreasing."""
    return (
        offer["side"] == e["side"]
        and offer["item_id"] == e["itemId"]
        and offer["price"] == e["price"]
        and offer["total"] == e["total"]
        and e["done"] >= offer["done"]
        and e["spent"] >= offer["spent"]
    )


def _open(event_id: int, e: dict, *, placed: bool, opening: bool) -> dict:
    return {
        "id": event_id,
        "slot": e["slot"],
        "side": e["side"],
        "item_id": e["itemId"],
        "price": e["price"],
        "total": e["total"],
        "placed_t": e["t"] if placed else None,
        "first_t": e["t"],
        "last_t": e["t"],
        "done": 0,
        "spent": 0,
        "done_before": 0,
        "spent_before": 0,
        "ended": None,
        "ended_t": None,
        "cleared_t": None,
        "unobserved": False,
        "opening": opening,
    }


def _close(st: State, ch: Changes, offer: dict, t: int) -> None:
    offer["cleared_t"] = t
    ch.offers[offer["id"]] = _offer_row(offer)
    del st.slots[offer["slot"]]


def _offer_row(offer: dict) -> dict:
    return {
        "offer_id": offer["id"],
        "slot": offer["slot"],
        "side": offer["side"],
        "item_id": offer["item_id"],
        "price": offer["price"],
        "total": offer["total"],
        "placed_ts": _seconds(offer["placed_t"]),
        "first_ts": _seconds(offer["first_t"]),
        "done": offer["done"],
        "spent": offer["spent"],
        "done_before": offer["done_before"],
        "spent_before": offer["spent_before"],
        "ended": offer["ended"],
        "ended_ts": _seconds(offer["ended_t"]),
        "cleared_ts": _seconds(offer["cleared_t"]),
        "unobserved": int(offer["unobserved"]),
        "opening": int(offer["opening"]),
    }


def _fill(
    st: State,
    ch: Changes,
    ctx: Context,
    offer: dict,
    event_id: int,
    qty: int,
    gp: int,
    t: int,
    low: int | None,
    basis: str,
) -> None:
    fill_id = st.next_id
    st.next_id += 1
    # A buy executes at or below its limit and a sell at or above it; other amounts are not
    # this fill's gp.
    bound = offer["price"] * qty
    known = gp > 0 and (gp <= bound if offer["side"] == "buy" else gp >= bound)
    if not known:
        _note(st, "gp_outside_limit")
    ch.fills.append(
        {
            "fill_id": fill_id,
            "event_id": event_id,
            "offer_id": offer["id"],
            "side": offer["side"],
            "item_id": offer["item_id"],
            "ts": t // 1000,
            "low_ts": _seconds(low),
            "qty": qty,
            "gp": gp,
            "gp_known": int(known),
            "basis": basis,
        }
    )
    # Offers are written before their fills (foreign key).
    ch.offers[offer["id"]] = _offer_row(offer)
    if offer["side"] == "buy":
        st.lots.setdefault(offer["item_id"], []).append(
            {
                "id": fill_id,
                "qty": qty,
                "cost": gp if known else None,
                "t": t,
                "offer": offer["id"],
                "placed": offer["placed_t"] if offer["placed_t"] is not None else offer["first_t"],
            }
        )
    else:
        _sell(st, ch, ctx, offer, fill_id, qty, gp if known else None, t)


def _sell(
    st: State,
    ch: Changes,
    ctx: Context,
    offer: dict,
    fill_id: int,
    qty: int,
    gross: int | None,
    t: int,
) -> None:
    """Consume the oldest lots bought before the sell offer was placed; the rest has no known
    buy. Gross and cost shares use cumulative rounding, so they sum exactly."""
    item_id = offer["item_id"]
    priced_resale = resale_supported(item_id) is None
    unit_tax = None if gross is None else tax(average_price(gross, qty), item_id in ctx.exempt)
    listed = offer["placed_t"] if offer["placed_t"] is not None else offer["first_t"]
    lots = st.lots.get(item_id, [])
    paired = seq = 0
    while paired < qty:
        lot = lots[0] if lots and lots[0]["t"] <= listed else None
        take = qty - paired if lot is None else min(lot["qty"], qty - paired)
        cost = None
        if lot is not None:
            if lot["cost"] is not None:
                cost = _share(lot["cost"], lot["qty"], 0, take)
                lot["cost"] -= cost
            lot["qty"] -= take
            if lot["qty"] == 0:
                lots.pop(0)
        part_gross = None if gross is None else _share(gross, qty, paired, take)
        part_tax = None if unit_tax is None else unit_tax * take
        ch.trips.append(
            {
                "sell_fill_id": fill_id,
                "seq": seq,
                "item_id": item_id,
                "qty": take,
                "lot_id": None if lot is None else lot["id"],
                "buy_offer_id": None if lot is None else lot["offer"],
                "sell_offer_id": offer["id"],
                "cost_gp": cost,
                "gross_gp": part_gross,
                "tax_gp": part_tax,
                "profit_gp": (
                    part_gross - part_tax - cost
                    if priced_resale and cost is not None and part_gross is not None
                    else None
                ),
                "bought_ts": None if lot is None else lot["t"] // 1000,
                "buy_placed_ts": None if lot is None else _seconds(lot["placed"]),
                "sold_ts": t // 1000,
            }
        )
        paired += take
        seq += 1


def _forget(st: State, e: dict) -> None:
    """Drop `qty` units of the item the owner says are gone, as of the entry's time.

    The oldest units back the item's open sell offers (their sales take them), and the newest are
    the ones carried or waiting in a buy slot (bridge_views.holdings), so the units dropped are
    those right after what the open sells still list. They leave like a sale of unknown proceeds:
    no profit or loss, and later sales never pair with them. Units beyond the lots are noted.
    """
    item_id = e["itemId"]
    skip = sum(
        offer["total"] - offer["done"]
        for offer in st.slots.values()
        if offer["side"] == "sell" and offer["item_id"] == item_id and offer["ended"] is None
    )
    left = e["qty"]
    lots = st.lots.get(item_id, [])
    for lot in lots:
        if not left:
            break
        free = lot["qty"] - skip
        skip = max(-free, 0)
        take = min(max(free, 0), left)
        if not take:
            continue
        cost = None
        if lot["cost"] is not None:
            cost = _share(lot["cost"], lot["qty"], 0, take)
            lot["cost"] -= cost
        lot["qty"] -= take
        left -= take
        st.forgotten.append({"t": e["t"], "item_id": item_id, "qty": take, "cost": cost})
    st.lots[item_id] = [lot for lot in lots if lot["qty"]]
    if left:
        _note(st, "forget_beyond_lots")


def _decant(st: State, ch: Changes, event_id: int, e: dict, ctx: Context) -> None:
    """Move the cost of the decanted doses to the decanted potions.

    Inputs consume the oldest lots of each dose variant; units beyond them have unknown cost.
    Outputs take the known-cost doses first, so as many output units as possible keep an exact
    cost; a unit that would mix known and unknown doses gets unknown cost, and so does the
    remainder. Any known doses left over stay in a single mixed lot with a partial basis, so a
    later decant can recover them and selling the mixed unit claims no profit. A decant whose
    ids or doses cannot be read from the item list changes nothing.
    """
    parts = []
    for side in ("from", "to"):
        for entry in e[side]:
            item_id = ge_item(entry["id"], ctx.names)
            per_unit = None if item_id is None else doses(item_id, ctx.names)
            parts.append((side, item_id, per_unit, entry["quantity"]))
    sums = {
        side: sum(n * q for s, _, n, q in parts if s == side and n is not None)
        for side in ("from", "to")
    }
    if any(n is None for _, _, n, _ in parts) or not sums["from"] == sums["to"] == e["doses"]:
        _note(st, "decant_unreadable")
        return
    known_doses = cost = 0
    origin = (None, None)
    moves: list[tuple] = []  # (kind, item_id, lot_id, buy offer, qty, cost_gp)
    for side, item_id, per_unit, quantity in parts:
        if side != "from":
            continue
        lots = st.lots.get(item_id, [])
        left = quantity
        while left and lots:
            lot = lots[0]
            take = min(lot["qty"], left)
            share = None
            if lot["cost"] is not None:
                share = _share(lot["cost"], lot["qty"], 0, take)
                lot["cost"] -= share
                known_doses += take * per_unit
                cost += share
            elif "partial_doses" in lot:
                # A mixed lot always contains exactly one unit.
                known_doses += lot["partial_doses"]
                cost += lot["partial_cost"]
            if (share is not None or "partial_doses" in lot) and origin == (None, None):
                origin = (lot["offer"], lot["placed"])
            moves.append(("consumed", item_id, lot["id"], lot["offer"], take, share))
            lot["qty"] -= take
            left -= take
            if lot["qty"] == 0:
                lots.pop(0)
    # Allocate fully priced units first across all outputs. The remaining known doses
    # (if any) are fewer than one unit of every output that still needs doses.
    outputs = []
    unassigned = known_doses
    for side, item_id, per_unit, quantity in parts:
        if side == "to":
            full = min(quantity, unassigned // per_unit)
            outputs.append((item_id, per_unit, full, quantity - full))
            unassigned -= full * per_unit

    used = 0
    for item_id, per_unit, full, rest in outputs:
        groups = []
        if full:
            share = _share(cost, known_doses, used, full * per_unit)
            groups.append((full, share, {}))
            used += full * per_unit
        if rest and unassigned:
            partial = _share(cost, known_doses, known_doses - unassigned, unassigned)
            groups.append((1, None, {"partial_doses": unassigned, "partial_cost": partial}))
            rest -= 1
            unassigned = 0
        if rest:
            groups.append((rest, None, {}))
        for units, unit_cost, basis in groups:
            st.lots.setdefault(item_id, []).append(
                {
                    "id": st.next_id,
                    "qty": units,
                    "cost": unit_cost,
                    "t": e["t"],
                    "offer": origin[0],
                    "placed": origin[1],
                    **basis,
                }
            )
            moves.append(("created", item_id, st.next_id, origin[0], units, unit_cost))
            st.next_id += 1
    keys = ("kind", "item_id", "lot_id", "buy_offer_id", "qty", "cost_gp")
    for seq, move in enumerate(moves):
        row = dict(zip(keys, move, strict=True))
        ch.decants.append({"event_id": event_id, "seq": seq, **row, "ts": e["t"] // 1000})


def link_buy(
    item_id: int, price: int, placed_ts: int, shown: Iterable[Mapping], covered_from: int | None
) -> dict:
    """What was on screen when a buy was placed: the latest recommendation of the item shown in
    the LINK_LOOKBACK_S before placement at exactly the placed price, else the latest whose bid
    is within LINK_TOLERANCE of it (status 'app', with its quote); else 'none' when exposures
    were recorded over the whole window (from `covered_from` on), else 'unknown'.

    `shown`: exposures as rows with rec_id, mode, shown_ts, item_id, rec_buy_price,
    rec_sell_price, rec_qty, expected_sold_qty, liquidity_tier, bid_arm and bid_ref. Ties go to
    the nearer bid, then the lower rec_id. The bid placement test: the buy counts (bid_test 1)
    when the rows shown at exactly its price carry one arm, which the link takes with its
    reference price. Rows of two arms at that price (the hour turned, the price moved) make it
    ambiguous (bid_test 0), as does a price no test row showed.

    The ML slot (DECISIONS 182): when an ML pick (`ml_model` set) is among those rows (at exactly
    the price, else within the tolerance) and was shown no more than EXPOSURE_INTERVAL_S before
    the latest of them, so both were on screen together, the buy links to the latest such pick
    with its model id and is outside the bid placement test: the test's statistics never include
    a buy the ML card may have explained.
    """

    def served_ms(row: Mapping) -> int:
        # Modern rows carry the server response time. Legacy rows have second precision.
        return row["served_ms"] if "served_ms" in row.keys() else row["shown_ts"] * 1000

    start = placed_ts - LINK_LOOKBACK_S
    matches = [
        row
        for row in shown
        if row["item_id"] == item_id
        and start * 1000 <= served_ms(row) < (placed_ts + 1) * 1000
        and _near(price, row["rec_buy_price"])
    ]
    if not matches:
        return {
            "status": "none" if covered_from is not None and start >= covered_from else "unknown"
        }
    exact = [row for row in matches if row["rec_buy_price"] == price]
    latest = max(served_ms(row) for row in exact or matches)
    ml = [
        row
        for row in exact or matches
        if _ml_model(row) is not None and served_ms(row) >= latest - EXPOSURE_INTERVAL_S * 1000
    ]
    best = min(
        ml or exact or matches,
        key=lambda r: (-served_ms(r), abs(price - r["rec_buy_price"]), r["rec_id"], -r["shown_ts"]),
    )
    armed = sorted(
        (r for r in exact if r["bid_arm"] is not None),
        key=lambda r: (-served_ms(r), r["rec_id"], -r["shown_ts"]),
    )
    if ml:
        arm, ref, test = None, None, None
    elif armed:
        arm, ref = armed[0]["bid_arm"], armed[0]["bid_ref"]
        test = int(len({r["bid_arm"] for r in armed}) == 1)
    else:
        arm, ref = best["bid_arm"], best["bid_ref"]
        test = None if arm is None else 0
    return {
        "status": "app",
        "rec_id": best["rec_id"],
        "mode": best["mode"],
        "shown_ts": best["shown_ts"],
        "rec_bid": best["rec_buy_price"],
        "rec_ask": best["rec_sell_price"],
        "rec_qty": best["rec_qty"],
        "expected_sold_qty": best["expected_sold_qty"],
        **({"forecast_json": best["forecast_json"]} if "forecast_json" in best.keys() else {}),
        "liquidity_tier": best["liquidity_tier"],
        "bid_arm": arm,
        "bid_ref": ref,
        "bid_test": test,
        # The shadow scores shown with the row (DECISIONS 140), when the exposures carry them.
        **{k: best[k] for k in SHADOW_COLUMNS if k in best.keys()},
        **({"ml_model": best["ml_model"]} if "ml_model" in best.keys() else {}),
    }


def _ml_model(row: Mapping) -> str | None:
    return row["ml_model"] if "ml_model" in row.keys() else None


def _near(price: int, bid: int) -> bool:
    """Within LINK_TOLERANCE of the shown bid, exactly."""
    gp, share = LINK_TOLERANCE
    gap = abs(price - bid)
    return gap <= gp or gap <= share * bid
