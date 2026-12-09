"""The Positions page and the htmx endpoints the GE Bridge collector posts to (PLAN §6). Handlers
are sync and open their own connection, like app.py's.

Collector and legacy dismissal writes require the HX-Request header. Personal holding-watch forms
check their submitting origin and support ordinary browser navigation.
"""

import json
import sqlite3
import statistics
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from functools import cached_property

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from ge_advisor import (
    bank_snapshot,
    bridge_views,
    calibration,
    db,
    fu_snapshot,
    ge_bridge,
    ge_events,
    holding_watch,
    offer_ledger,
    quality,
    reference_data,
    screener,
    settings,
)
from ge_advisor.config import Config
from ge_advisor.engine import end_of_session, filters, overnight, placement, positions
from ge_advisor.engine.model import Bucket, Context, Params
from ge_advisor.engine.positions import probable_fill
from ge_advisor.engine.tax import break_even_ask, net_proceeds
from ge_advisor.engine.verdict import (
    RELIST_WINDOW_S,
    SELL_PATIENCE_S,
    Call,
    fund_bid_raise,
    held_call,
    hold_step,
    is_finished,
    last_reach,
    life_ends_at,
    relist_call,
    slot_call,
)
from ge_advisor.ingest import PERIOD_S, bucket_stale_after_s
from ge_advisor.pulse import Pulse
from ge_advisor.web import profit as profit_routes


def require_htmx(request: Request) -> None:
    if request.headers.get("HX-Request") != "true":
        raise HTTPException(403, "trade-log writes are accepted from the app's htmx forms only")


# --- reads ----------------------------------------------------------------------------------


def screen_context(
    conn: sqlite3.Connection,
    now: int,
    cfg: Config,
    *,
    mode: str = "session",
) -> Context:
    """Build the cash context for a screen. Flip now uses carried coins; connected Overnight
    uses carried plus recently observed bank coins. Without GE Bridge, use the example amount so
    pages can label it as an example."""
    observed = ge_bridge.load(conn, now)
    if observed and observed["cash_known"]:
        if mode == "overnight":
            # Overnight sizing can use carried cash plus a recently observed bank balance.
            bankroll = liquid = (
                observed["inventory_cash"] + observed["bank_cash"]
                if observed["total_cash_known"]
                else 0
            )
        else:
            bankroll = liquid = observed["inventory_cash"]
    elif observed:
        bankroll = liquid = 0  # Pause sizing until the connected source is fresh again.
    else:
        bankroll = liquid = settings.DEFAULT_OPENING_LIQUID
    return Context(now=now, bankroll=bankroll, liquid=liquid, display_tz=cfg.display_tz)


def plan_context(
    conn: sqlite3.Connection,
    now: int,
    cfg: Config,
    exempt: frozenset[int],
    params: Params,
    *,
    mode: str = "session",
    budget: int | None = None,
    slots: int | None = None,
    board: Sequence[dict] | None = None,
) -> tuple[Context, dict]:
    """screen_context plus the budget a page plans with, as {source, amount, as_of, slots,
    reserved_slots, freed, cancels}.

    - live: a fresh GE Bridge snapshot. Unknown cash on a fresh snapshot still pauses buys. With
      the slot `board` (slot_board) of a session plan, each buy it calls to cancel adds the gp it
      returns after collections, and its slot if its remaining units need no separate listing
      (`freed`, `cancels`;
      end_of_session.session_budget). With the inventory known, the slots the held items need for
      selling are kept out of the plan (`reserved_slots`, never more than the free slots): one per
      row the cockpit shows, so folded leftovers keep none.
      Carried coins needed for executable bid raises are reserved before sizing new live buys.
    - last_seen: a stale snapshot (logged out). Plans as if the last observed state were live,
      since offers keep trading while logged out: the carried coins (and bank coins when ever
      seen, for Overnight), the slots it shows empty less those its carried items need for
      selling. gp in open offers stays there, also in bids the board calls to cancel: their fills
      since are only estimates, and at login the board judges them afresh.
    - example: no GE Bridge snapshot yet; the labelled example amount.
    - manual: explicit what-if `budget` and/or `slots`.
    Forward recording uses screen_context and never plans from these amounts.
    """
    ctx = screen_context(conn, now, cfg, mode=mode)
    observed = ge_bridge.load(conn, now)
    free = screener.free_slots(conn, params, now)
    as_of = None
    kept = freed = cancels = raise_cash = 0
    if observed is None:
        source = "example"
    elif observed["fresh"]:
        source, as_of = "live", observed["saved_at"]
        listing = frozenset()
        to_collect = []
        if board is not None and mode == "session" and observed["cash_known"]:
            if budget is None and slots is None:
                raise_cash = sum(e.get("raise_cash", 0) for e in board)
                # Replacing a partial buy returns its already-bought units while the new
                # bid keeps the old slot. Count that stock alongside carried items, with
                # the ordinary one-listing-per-item and small-leftover rules.
                to_collect = [
                    {"item_id": e["item_id"], "qty": e["listing_qty"]}
                    for e in board
                    if e["side"] == "buy" and e["action"] == "reprice" and e["listing_qty"] > 0
                ]
            plan = end_of_session.session_budget(
                ctx.liquid - raise_cash,
                free,
                [
                    (e["item_id"], e["cancel_cash"], e["listing_qty"])
                    for e in board
                    if e["side"] == "buy" and e["action"] == "cancel"
                ],
            )
            listing = plan.listing_items
            ctx = replace(ctx, liquid=plan.amount)
            free, freed, cancels = plan.slots, plan.freed, plan.bids
        if observed["inventory_known"] or to_collect:
            # The bankroll the cockpit folds leftovers against while live (its session cash).
            cash = observed["inventory_cash"] if observed["cash_known"] else 0
            snap = Snapshot(conn, now, cfg, params, exempt)
            inventory = observed
            if to_collect:
                carried = observed.get("inventory", []) if observed["inventory_known"] else []
                inventory = observed | {"inventory_loaded": True, "inventory": carried + to_collect}
            kept = min(free, reserved_sell_slots(snap, inventory, cash, listing))
            free -= kept
    else:
        # Banked coins fund Overnight only, exactly as with a fresh snapshot: a session plan
        # must not grow when the feed goes stale.
        bank = (
            observed["bank_cash"]
            if mode == "overnight" and observed["bank_loaded"] and observed["bank_seen"]
            else 0
        )
        amount = observed["inventory_cash"] + bank
        ctx = replace(ctx, bankroll=amount, liquid=amount)
        source, as_of = "last_seen", observed["saved_at"]
        if observed["inventory_loaded"] and "inventory" in observed:
            snap = Snapshot(conn, now, cfg, params, exempt)
            kept = min(free, reserved_sell_slots(snap, observed, observed["inventory_cash"]))
            free -= kept
    if budget is not None:
        ctx = replace(ctx, bankroll=budget, liquid=budget)
    if slots is not None:
        free, kept = slots, 0
    if budget is not None or slots is not None:
        source, as_of, freed, cancels, raise_cash = "manual", now, 0, 0, 0
    ctx = replace(ctx, slots=free)
    return (
        ctx,
        {
            "source": source,
            "amount": ctx.liquid,
            "as_of": as_of,
            "slots": free,
            "reserved_slots": kept,
            "freed": freed,
            "cancels": cancels,
        }
        | ({"raise_cash": raise_cash} if raise_cash else {}),
    )


def what_if(budget: str | None, slots: str | None, params: Params) -> tuple[int | None, int | None]:
    """Validated ?budget=<gp>&slots=<n> overrides; blank values mean no override."""
    gp = n = None
    if budget:
        try:
            gp = settings.parse_gp(budget)
        except ValueError as e:
            raise HTTPException(400, f"budget {e}") from e
    if slots:
        most = params.slots if params.members else min(params.slots, 3)
        try:
            n = int(slots)
        except ValueError:
            n = 0
        if not 1 <= n <= most:
            raise HTTPException(400, f"slots must be a whole number from 1 to {most}")
    return gp, n


def item_name(conn: sqlite3.Connection, item_id: int) -> str | None:
    row = conn.execute("SELECT name FROM items WHERE item_id = ?", (item_id,)).fetchone()
    return None if row is None else row["name"]


@dataclass
class Snapshot:
    """One request's view of the market, so pages share the derived values."""

    conn: sqlite3.Connection
    now: int
    cfg: Config
    params: Params
    exempt: frozenset[int]

    @cached_property
    def holding_watches(self) -> dict[int, dict]:
        return holding_watch.plans(self.conn, self.now, self.cfg)

    @cached_property
    def recent_ts(self) -> tuple[int, ...]:
        timestamps = screener.recent_bucket_ts(self.conn, self.now, self.cfg, self.params.k_recent)[
            0
        ]
        if not timestamps or self.now - timestamps[-1] > bucket_stale_after_s("5m", self.cfg):
            return ()
        return timestamps

    def recent_buckets(self, item_id: int) -> list[Bucket]:
        if not self.recent_ts:
            return []
        rows = self.conn.execute(
            "SELECT ts, avg_high, high_vol, avg_low, low_vol FROM bucket_5m"
            f" WHERE item_id = ? AND ts IN ({','.join('?' * len(self.recent_ts))}) ORDER BY ts",
            (item_id, *self.recent_ts),
        )
        return [Bucket(*r) for r in rows]

    def buckets_since(self, item_id: int, since: int) -> list[Bucket]:
        """The item's closed, non-suspect 5m buckets starting at or after `since`."""
        if not self.recent_ts:
            return []
        suspects = quality.suspect_buckets(
            self.conn, "5m", since, self.now, share=self.cfg.suspect_share
        )
        rows = self.conn.execute(
            "SELECT ts, avg_high, high_vol, avg_low, low_vol FROM bucket_5m"
            " WHERE item_id = ? AND ts >= ? AND ts <= ? ORDER BY ts",
            (item_id, since, self.now - PERIOD_S["5m"]),
        )
        return [Bucket(*r) for r in rows if r[0] not in suspects]

    def latest(self, item_id: int) -> tuple | None:
        if not self.recent_ts:
            return None
        row = self.conn.execute(
            "SELECT high, high_time, low, low_time FROM latest WHERE item_id = ?", (item_id,)
        ).fetchone()
        return None if row is None else tuple(row)


def snapshot_sell_advice(snap: Snapshot, fu: dict | None) -> list[dict]:
    """Price recently observed buys without treating an offer snapshot as inventory."""
    if not fu or snap.now - fu["saved_at"] > 300 or snap.now - fu["checked_at"] > 300:
        return []
    result = []
    for slot in fu["slots"]:
        if slot["state"] not in {"BUYING", "BOUGHT", "CANCELLED_BUY"}:
            continue
        if slot["filled"] <= 0 or slot["price"] <= 0:
            continue
        advice = positions.advise_position(
            qty=slot["filled"],
            avg_cost=slot["price"],
            held_since=snap.now,
            now=snap.now,
            buckets=snap.recent_buckets(slot["item_id"]),
            params=snap.params,
            exempt=slot["item_id"] in snap.exempt,
        )
        result.append({"slot": slot, "advice": advice})
    return result


def _ceil_div(total: int, qty: int) -> int:
    return -(-total // qty)


# Held rows worth less than 1 / LEFTOVER_DIVISOR of the bankroll, at market and at known cost, fold
# into one summary line on the cockpit: 0.1%, the share it already uses to hide small bank items.
# Compared in integer gp, so the boundary is exact.
LEFTOVER_DIVISOR = 1000


def holding_watch_rows(
    snap: Snapshot, ge: dict | None, held: dict
) -> tuple[list[dict], list[dict]]:
    """Attach ownership to watch preferences. A price change for an unlocated item stays quiet."""
    watches = snap.holding_watches
    if not watches:
        return [], []
    carried = {row["item_id"]: row for row in held["rows"] if row["item_id"] in watches}
    bank = bank_snapshot.load(snap.conn) if watches.keys() - carried.keys() else None
    banked = {}
    if bank and 0 <= snap.now - bank["saved_at"] <= 3600:
        banked = {
            item["item_id"]: item["qty"]
            for item in bank["items"]
            if item["item_id"] in watches and item["item_id"] not in carried
        }
        # A later sale may have come out of this bank snapshot. A new visit can confirm the stack.
        if banked:
            sold = snap.conn.execute(
                "SELECT item_id FROM event_fills WHERE side='sell' AND ts>=? UNION "
                "SELECT l.item_id FROM offer_fill_events f "
                "JOIN offer_lifecycles l USING(lifecycle_id) "
                "WHERE l.side='SELL' AND f.interval_high_ts>=?",
                (bank["saved_at"], bank["saved_at"]),
            )
            for (item_id,) in sold:
                banked.pop(item_id, None)
            if ge and ge["saved_at"] >= bank["saved_at"]:
                for slot in ge["slots"]:
                    if slot["state"] in offer_ledger.SELL_STATES:
                        banked.pop(slot["item_id"], None)
    # Banked units take the newest unsold buys not backing a listing, as carried ones do.
    lots = (
        bridge_views.split_listed(bridge_views.open_lots(snap.conn), ge["slots"] if ge else [])
        if banked
        else {}
    )
    plans, kept = [], []
    for item_id, watch in watches.items():
        row = carried.get(item_id)
        location = "inventory" if row else "bank" if item_id in banked else None
        qty = row["qty"] if row else banked.get(item_id)
        observed = (ge and ge.get("inventory_known")) if row else location == "bank"
        if row:
            cost_gp, cost_qty = row["cost_gp"], row["cost_qty"]
        else:
            matched, _ = bridge_views.take(lots.get(item_id, ([], [], 0))[1], qty or 0, newest=True)
            known = [lot for lot in matched if lot.cost_gp is not None]
            cost_gp, cost_qty = sum(lot.cost_gp for lot in known), sum(lot.qty for lot in known)
        plan = watch | {
            "location": location,
            "qty": qty,
            "review": bool(observed and watch["review"]),
            # As on Sell & offers' own rows: what recovers the known cost, and the 15-min price.
            "break_even": (
                break_even_ask(_ceil_div(cost_gp, cost_qty), item_id in snap.exempt)
                if location and cost_qty and not filters.resale_supported(item_id)
                else None
            ),
            "market_15m": (
                positions.market_ask(snap.recent_buckets(item_id), snap.now) if location else None
            ),
        }
        plans.append(plan)
        if row:
            kept.append(row | plan)
    plans.sort(key=lambda p: (not p["review"], p["name"].casefold()))
    return kept, plans


def holdings_view(snap: Snapshot, ge: dict | None, bankroll: int | None = None) -> dict:
    """bridge_views.holdings with sell advice for each row.

    Every row gets market_ask and verdict ("list", "hold", "cut", "no_trades" or "stale") from
    verdict.held_call. Rows with a known cost for some units also get break_even and
    suggested_ask for those units' average cost (rounded up, so break-even recovers it), and
    expected_profit_gp for them at the suggested ask; their age (oldest matched buy) feeds the
    cut rule. Adds avg_cost, age_s, reasons, note and flags (codes: "partial_cost",
    "unknown_cost", "possibly_sold", "in_buy_slot"). With a `bankroll`, rows worth less than
    1 / LEFTOVER_DIVISOR of it both at market and at known cost move to `leftovers` (else empty).
    With Params.bank_relist, apply_banked marks the rows kept off the GE and `banked` lists those
    still waiting.
    """
    watches = snap.holding_watches
    held = bridge_views.holdings(snap.conn, ge, snap.now, include=frozenset(watches))
    held["kept"], held["hold_plans"] = holding_watch_rows(snap, ge, held)
    held["rows"] = [row for row in held["rows"] if row["item_id"] not in watches]
    for row in held["rows"]:
        item_id = row["item_id"]
        exempt = item_id in snap.exempt
        market_args = dict(
            now=snap.now,
            buckets=snap.recent_buckets(item_id),
            stale=not snap.recent_ts,
            exempt=exempt,
            held_since=row["bought_ts"],
            params=snap.params,
        )
        market = held_call(qty=row["qty"], unit_cost=None, **market_args)
        row.update(
            avg_cost=None,
            break_even=None,
            suggested_ask=None,
            verdict=market.verdict,
            expected_profit_gp=None,
            reasons=market.reasons,
            note=None,
            basis=market.basis,
            market_ask=market.price,
            market_15m=positions.market_ask(market_args["buckets"], snap.now),
            age_s=None if row["bought_ts"] is None else snap.now - row["bought_ts"],
        )
        if row["cost_qty"]:
            row["avg_cost"] = _ceil_div(row["cost_gp"], row["cost_qty"])
            costed = held_call(
                qty=row["cost_qty"],
                unit_cost=row["avg_cost"],
                quoted_ask=_quoted_ask(snap.conn, item_id, row["buy_offer_ids"]),
                **market_args,
            )
            row.update(
                break_even=costed.break_even,
                suggested_ask=costed.price,
                verdict=costed.verdict,
                reasons=costed.reasons,
                note=costed.note,
                basis=costed.basis,
            )
            if costed.price is not None:
                row["expected_profit_gp"] = (
                    row["cost_qty"] * net_proceeds(costed.price, exempt) - row["cost_gp"]
                )
        row["flags"] = [
            flag
            for flag, on in (
                ("partial_cost", row["cost_status"] == "partial"),
                ("unknown_cost", row["cost_status"] == "unknown"),
                ("possibly_sold", row["possibly_sold"]),
                ("in_buy_slot", row["in_buy_slot_qty"] > 0),
            )
            if on
        ]
    held["leftovers"] = []
    if bankroll and bankroll > 0:
        # Both bounds under the floor, so no profit or loss that matters is folded away.
        rows, held["rows"] = held["rows"], []
        for row in rows:
            small = row["market_ask"] is not None and (
                max(row["qty"] * row["market_ask"], row["cost_gp"] or 0) * LEFTOVER_DIVISOR
                < bankroll
            )
            held["leftovers" if small else "rows"].append(row)
    if snap.params.bank_relist:
        # After the fold, so a small leftover never takes the one relist turn.
        apply_banked(snap, held)
        held["banked"] = [row for row in held["rows"] if waiting_banked(row)]
    return held


def banked_from(conn: sqlite3.Connection, item_id: int, before: int | None = None) -> dict | None:
    """The sell an item's units were taken off the GE from (Params.bank_relist): its newest sell
    offer, or the newest before lifecycle `before`, when that one was cancelled with units left
    once it had been listed for its patience: SELL_PATIENCE_S, or RELIST_WINDOW_S when it was
    itself a relist. Returns {ask, at, opened}, else None.

    Nothing is stored for this, and the ledger does not say why a sell was cancelled. One
    cancelled sooner was a change of price or of mind, and its units list at once as before. An
    open or sold-out newest sell means nothing is banked, and so does a buy of the item that
    filled since: those are other units. Callers that know when the units were bought also check
    it was before `opened`."""
    row = conn.execute(
        "SELECT lifecycle_id, limit_price, opened_max_ts, closed_max_ts, state, filled_qty, "
        "total_quantity FROM offer_lifecycles WHERE side = 'SELL' AND item_id = ? "
        "AND (? IS NULL OR lifecycle_id < ?) ORDER BY lifecycle_id DESC LIMIT 1",
        (item_id, before, before),
    ).fetchone()
    if (
        row is None
        or row["state"] != "CANCELLED"
        or row["filled_qty"] >= row["total_quantity"]
        or row["closed_max_ts"] is None
    ):
        return None
    listed = row["closed_max_ts"] - row["opened_max_ts"]
    if listed < RELIST_WINDOW_S:
        return None
    bought_since = conn.execute(
        "SELECT 1 FROM offer_lifecycles WHERE side = 'BUY' AND item_id = ? AND filled_qty > 0 "
        "AND lifecycle_id > ? AND (? IS NULL OR lifecycle_id < ?)",
        (item_id, row["lifecycle_id"], before, before),
    ).fetchone()
    if bought_since is not None:
        return None
    # Between the two patiences only a relist had been listed long enough.
    if listed < SELL_PATIENCE_S and not is_relist(
        conn, item_id, row["lifecycle_id"], row["limit_price"]
    ):
        return None
    return {"ask": row["limit_price"], "at": row["closed_max_ts"], "opened": row["opened_max_ts"]}


def is_relist(conn: sqlite3.Connection, item_id: int, lifecycle_id: int, price: int) -> bool:
    """A sell that lists units at the ask an earlier sell of theirs was taken off at
    (banked_from). The same units at another price are a new listing."""
    lot = banked_from(conn, item_id, lifecycle_id)
    return lot is not None and lot["ask"] == price


def apply_banked(snap: Snapshot, held: dict) -> None:
    """Bank and relist for the held rows (Params.bank_relist): a row whose units came off a sell
    (banked_from) gets `banked` = {ask, at, opened, relist, reasons}. At most one lot lists again
    at a time, the best score, and none while an earlier relist is still open; that row takes
    verdict.relist_call's list call. The others keep their held_call numbers for the checklists,
    and Sell & offers and the slot reservation leave them out (see waiting_banked). Rows their
    own rule cuts, rows the hold clock has stepped in on and units of unknown cost keep their
    calls, as their sells did."""
    conn = snap.conn
    relisting = any(
        is_relist(conn, row["item_id"], row["lifecycle_id"], row["limit_price"])
        for row in conn.execute(
            "SELECT lifecycle_id, item_id, limit_price FROM offer_lifecycles "
            "WHERE state = 'OPEN' AND side = 'SELL'"
        ).fetchall()
    )
    lots = []
    for row in held["rows"]:
        if (
            row["verdict"] == "cut"
            or row["cost_status"] != "full"
            or hold_step(snap.params, row["bought_ts"], snap.now) is not None
        ):
            continue
        lot = banked_from(conn, row["item_id"])
        # Units bought after that sell opened were never on it.
        if lot is None or row["bought_ts"] > lot["opened"]:
            continue
        call, score = relist_call(
            qty=row["qty"],
            ask=lot["ask"],
            unit_cost=row["avg_cost"],
            banked_at=lot["at"],
            now=snap.now,
            buckets=snap.recent_buckets(row["item_id"]),
            stale=not snap.recent_ts,
            exempt=row["item_id"] in snap.exempt,
        )
        row["banked"] = lot | {"relist": False, "reasons": call.reasons}
        lots.append((score, row, call))
    ready = [lot for lot in lots if lot[0] > 0]
    if not ready:
        return
    # The best score lists; ties go to the lot longest off the GE, then the lower item id.
    ready.sort(key=lambda lot: (-lot[0], lot[1]["banked"]["at"], lot[1]["item_id"]))
    first = None if relisting else ready[0]
    for lot in ready:
        _, row, call = lot
        if lot is not first:
            row["banked"]["reasons"] = (
                "Buyers are paying its ask, and another relist goes first: one at a time.",
            )
            continue
        row["banked"]["relist"] = True
        row.update(
            suggested_ask=call.price,
            verdict=call.verdict,
            reasons=call.reasons,
            note=call.note,
            basis=call.basis,
            break_even=call.break_even,
            expected_profit_gp=(
                row["qty"] * net_proceeds(call.price, row["item_id"] in snap.exempt)
                - row["cost_gp"]
            ),
        )


def waiting_banked(row: dict) -> bool:
    """A held row whose units stay off the GE for now: no list step and no slot kept for it."""
    return "banked" in row and not row["banked"]["relist"]


def _quoted_ask(conn: sqlite3.Connection, item_id: int, offer_ids: list[int]) -> int | None:
    """The lowest ask the app quoted with these buy offers of `item_id`, where they were linked
    app picks (event_offer_links); None without one. A decanted lot keeps the buy offer of
    another dose, so only offers of the item itself count."""
    if not offer_ids:
        return None
    return conn.execute(
        "SELECT min(l.rec_ask) FROM event_offer_links l JOIN event_offers o USING (offer_id) "
        "WHERE l.status = 'app' AND o.side = 'buy' AND o.item_id = ? "
        f"AND l.offer_id IN ({','.join('?' * len(offer_ids))})",
        (item_id, *offer_ids),
    ).fetchone()[0]


def _test_until(conn: sqlite3.Connection, slot: dict) -> int | None:
    """The end of the bid placement test's horizon for the buy in this GE slot, when the event
    log linked it as a test buy (placed at exactly a test row's bid); else None."""
    offers = _slot_buy_offers(conn, slot)
    row = (
        conn.execute(
            "SELECT o.placed_ts FROM event_offer_links l JOIN event_offers o USING (offer_id) "
            "WHERE l.offer_id = ? AND l.bid_test = 1",
            offers,
        ).fetchone()
        if offers
        else None
    )
    return None if row is None or row[0] is None else row[0] + placement.HORIZON_S


def _window_end(snap: Snapshot, slot: dict) -> int | None:
    """When the buy window of the overnight pick in this GE slot ends, when the event log linked
    the buy to one: as recorded with the pick, else from the overnight schedule at the time it was
    shown (as Start of day reads it, cockpit.night_bids); None for any other buy."""
    offers = _slot_buy_offers(snap.conn, slot)
    row = (
        snap.conn.execute(
            "SELECT l.shown_ts, (SELECT e.window_end_ts FROM recommendation_exposures e "
            "WHERE e.rec_id = l.rec_id AND e.shown_ts = l.shown_ts) FROM event_offer_links l "
            "WHERE l.offer_id = ? AND l.status = 'app' AND l.mode = 'overnight'",
            offers,
        ).fetchone()
        if offers
        else None
    )
    if row is None:
        return None
    if row[1] is not None:
        return row[1]
    p = settings.load_params("overnight")
    return overnight.execution_schedule(
        row[0], p.horizon_h, p.play_start_h, p.play_end_h, snap.cfg.display_tz
    ).buy_end_at


def _slot_buy_offers(conn: sqlite3.Connection, slot: dict) -> list[int]:
    """The event ledger's buy offer in a GE slot (still uncleared), as a one-item list."""
    row = conn.execute(
        "SELECT offer_id FROM event_offers WHERE slot = ? AND side = 'buy' AND item_id = ? "
        "AND price = ? AND total = ? AND cleared_ts IS NULL ORDER BY offer_id DESC LIMIT 1",
        (slot["slot"], slot["item_id"], slot["price"], slot["qty"]),
    ).fetchone()
    return [row[0]] if row else []


def reserved_sell_slots(
    snap: Snapshot, ge: dict, bankroll: int, already_listing: frozenset[int] = frozenset()
) -> int:
    """GE slots the held items will need for their sell offers: one per row holdings_view shows
    against `bankroll`, so negligible leftovers folded into the summary line need none."""
    return sum(
        row["item_id"] not in already_listing
        for row in holdings_view(snap, ge, bankroll)["rows"]
        if not waiting_banked(row)
    )


def _crossing_since(snap: Snapshot, item_id: int, side: str, price: int, since: int):
    """Volume that traded through `price` in complete, non-suspect 5m buckets starting at or after
    `since`, through the newest fetched one: (volume, through_ts), or (None, None)."""
    start = -(-since // PERIOD_S["5m"]) * PERIOD_S["5m"]
    fetched = [
        row[0]
        for row in snap.conn.execute(
            "SELECT ts FROM fetch_log WHERE endpoint = '5m' AND n_items > 0 AND ts >= ? "
            "AND ts <= ? ORDER BY ts",
            (start, snap.now - PERIOD_S["5m"]),
        )
    ]
    if not fetched:
        return None, None
    stop = fetched[-1] + PERIOD_S["5m"]
    expected = set(range(start, stop, PERIOD_S["5m"]))
    suspects = quality.suspect_buckets(snap.conn, "5m", start, stop, share=snap.cfg.suspect_share)
    if not expected <= set(fetched) or expected & suspects:
        return None, None
    volume = 0
    for avg_high, high_vol, avg_low, low_vol in snap.conn.execute(
        "SELECT avg_high, high_vol, avg_low, low_vol FROM bucket_5m "
        "WHERE item_id = ? AND ts >= ? AND ts < ?",
        (item_id, start, stop),
    ):
        if side == "buy" and avg_low is not None and avg_low <= price:
            volume += low_vol
        elif side == "sell" and avg_high is not None and avg_high >= price:
            volume += high_vol
    return volume, stop


def apply_holding_watch(row: dict, watched_ids) -> dict:
    """Keep collected items for a watch without changing their slot or its collectible balance."""
    if row["item_id"] not in watched_ids:
        return row
    if row.get("action") == "list":
        return row | {
            "action": "collect",
            "listing_qty": 0,
            "action_price": None,
            "action_qty": None,
            "unit_profit": None,
            "total_gp": None,
            "exit_price": None,
            "basis": None,
            "note": None,
            "reasons": ("Kept for later.",),
        }
    return (row | {"listing_qty": 0}) if row.get("listing_qty") else row


def slot_board(snap: Snapshot, ge: dict | None) -> list[dict]:
    """One entry per occupied slot of the latest GE Bridge snapshot, with one verdict.

    Keys: slot, seen, side ("buy"/"sell"), state, item_id, name, price, qty, filled, remaining,
    spent, avg_price (spent / filled, rounded), lifecycle_id, opened_min_ts, opened_max_ts, age_s
    (since the latest possible opening), snapshot_ts, snapshot_age_s, live (fresh logged-in
    snapshot), unit_cost (sells: the listed units' observed average cost; finished buys: the
    slot's own average price), last_fill_ts, the verdict.Call fields (verdict, action,
    action_price, action_qty, unit_profit, total_gp, break_even, collect_gp, collect_qty, market,
    market_age_s, exit_price, idle_s, reasons, note), realised_profit_gp (sells: observed flip
    profit of this offer so far, or None) and probable_fill (stale snapshots, active offers: an
    estimate, see positions.probable_fill). Sells with every listed unit's cost known are judged
    against break-even, with the oldest of those units' buy time as the hold age.
    """
    if not ge:
        return []
    conn, now = snap.conn, snap.now
    lifecycles = {
        row["slot_index"]: row
        for row in conn.execute("SELECT * FROM offer_lifecycles WHERE state = 'OPEN'")
    }
    split = bridge_views.split_listed(bridge_views.open_lots(conn), ge["slots"])
    live = bool(ge["fresh"])
    # Reserve carried coins once, in GE slot order, across the actionable raises.
    unconfirmed = ge_events.unconfirmed_buys(conn, ge, now)
    cash = ge["inventory_cash"] if ge["cash_known"] and not unconfirmed.waiting else 0
    capture = None
    older = ge_events.legacy_collections(conn, ge["slots"], ge["saved_at"])
    board = []
    for slot in sorted(ge["slots"], key=lambda s: s["slot"]):
        if slot["state"] == "EMPTY":
            continue
        item_id, state = slot["item_id"], slot["state"]
        side = "buy" if state in offer_ledger.BUY_STATES else "sell"
        life = lifecycles.get(slot["slot"])
        if life is not None and not (
            life["item_id"] == item_id
            and life["limit_price"] == slot["price"]
            and life["total_quantity"] == slot["qty"]
            and life["side"] == side.upper()
        ):
            life = None
        exempt = item_id in snap.exempt
        filled, spent = slot["filled"], slot["spent"]
        resale_supported = not filters.resale_supported(item_id)
        collected_qty, collected_gp = (
            (slot["collected_qty"], slot["collected_gp"])
            if "collected_gp" in slot
            else older.get(slot["slot"], (None, None))
        )
        if collected_qty is not None and not ge_bridge.plausible_collections(
            state, slot["price"], slot["qty"], filled, spent, collected_qty, collected_gp
        ):
            collected_qty = collected_gp = None
        remaining = slot["qty"] - filled
        placed_at = life["opened_max_ts"] if life is not None else ge["saved_at"]
        finished = is_finished(state, slot["qty"], filled)
        unit_cost = held_since = None
        if slot["price"] > 0 and resale_supported:
            if side == "buy" and finished and filled and 0 < spent <= slot["price"] * filled:
                unit_cost = _ceil_div(spent, filled)
            elif side == "sell" and not finished:
                backing, _, listed = split.get(item_id, ([], [], 0))
                if (
                    listed
                    and sum(lot.qty for lot in backing) == listed
                    and all(lot.cost_gp is not None for lot in backing)
                ):
                    unit_cost = _ceil_div(sum(lot.cost_gp for lot in backing), listed)
                    held_since = min(lot.bought_ts for lot in backing)
        last_fill = None
        if life is not None:
            last_fill = conn.execute(
                "SELECT max(interval_high_ts) FROM offer_fill_events WHERE lifecycle_id = ?",
                (life["lifecycle_id"],),
            ).fetchone()[0]
        open_buy = side == "buy" and not finished
        test_until = _test_until(conn, slot) if open_buy else None
        window_end = _window_end(snap, slot) if open_buy else None
        buckets, latest = snap.recent_buckets(item_id), snap.latest(item_id)
        # One bucket more, so a bucket straddling the window's start is not lost.
        history = (
            snap.buckets_since(item_id, max(placed_at, now - SELL_PATIENCE_S) - PERIOD_S["5m"])
            if side == "sell"
            else ()
        )
        call = slot_call(
            item_id=item_id,
            side=side,
            state=state,
            price=slot["price"],
            qty=slot["qty"],
            filled=filled,
            collected_qty=collected_qty,
            collected_gp=collected_gp,
            spent=spent,
            placed_at=placed_at,
            last_fill_at=last_fill,
            now=now,
            buckets=buckets,
            latest=latest,
            stale=not snap.recent_ts,
            unit_cost=unit_cost,
            held_since=held_since,
            exempt=exempt,
            params=snap.params,
            history=history,
            placed_known=life is not None,
            quoted_ask=(
                _quoted_ask(conn, item_id, _slot_buy_offers(conn, slot)) if side == "buy" else None
            ),
            test_until=test_until,
            window_end=window_end,
            relist=(
                snap.params.bank_relist
                and side == "sell"
                and life is not None
                and is_relist(conn, item_id, life["lifecycle_id"], slot["price"])
            ),
        )
        if open_buy and slot["slot"] in unconfirmed.changed:
            # The snapshot's paid/collected counters no longer bound its refundable escrow.
            # The next confirmed board restores its own call; other slots retain theirs.
            call = Call("stale", reasons=("A newer buy event is waiting for the GE slot update.",))
        refund = (
            end_of_session.cancel_cash(slot["price"], slot["qty"], filled, spent, collected_gp)
            if open_buy
            else 0
        )
        raise_cash = 0
        if live and open_buy and call.action == "reprice":
            call, raise_cash = fund_bid_raise(call, slot["price"], refund, cash)
            cash -= raise_cash
        # Whether buyers are paying an open sell's ask, from the evidence its call reads (r68 U5):
        # since placement, or over the last SELL_PATIENCE_S of an older listing.
        watch_from = (
            max(placed_at, now - SELL_PATIENCE_S)
            if side == "sell" and not finished and life is not None
            else None
        )
        # A fill of the sell is a buyer paying its ask too, also one no bar's average shows.
        paid = (
            [last_reach(slot["price"], placed_at, now, [*buckets, *history], latest), last_fill]
            if watch_from is not None
            else []
        )
        ask_paid_at = max((t for t in paid if t is not None), default=None)
        realised = None
        if life is not None and side == "sell" and resale_supported:
            realised = conn.execute(
                "SELECT sum(p.realised_profit_gp) FROM offer_fill_pairs p "
                "JOIN offer_fill_events e ON e.event_id = p.sell_event_id "
                "WHERE e.lifecycle_id = ?",
                (life["lifecycle_id"],),
            ).fetchone()[0]
        # The owner's units in this slot: a sell's unsold rest, a buy's uncollected fills. Their
        # break-even is shown whatever the call, also while prices are stale.
        if side == "buy":
            owned = filled - (collected_qty or 0)
            paid = (
                _ceil_div(spent, filled) if filled and 0 < spent <= slot["price"] * filled else None
            )
        else:
            owned, paid = (0 if finished else remaining), unit_cost
        estimate = None
        if not live and not finished and slot["price"] > 0:
            if capture is None:
                capture = _side_capture(snap)
            crossing, through = _crossing_since(snap, item_id, side, slot["price"], ge["saved_at"])
            estimate = {
                "estimate": probable_fill(
                    crossing=crossing,
                    remaining=remaining,
                    capture=capture(item_id, side),
                ),
                "crossing": crossing,
                "remaining": remaining,
                "capture": capture(item_id, side),
                "since_ts": ge["saved_at"],
                "through_ts": through,
            }
        name = item_name(conn, item_id)
        board.append(
            {
                "slot": slot["slot"],
                "seen": slot["seen"],
                "side": side,
                "bond_purchase": side == "buy" and not resale_supported,
                "state": state,
                "item_id": item_id,
                "name": name or f"Item {item_id}",
                "catalogued": name is not None,
                "price": slot["price"],
                "qty": slot["qty"],
                "filled": filled,
                "remaining": remaining,
                "spent": spent,
                "collected_gp": collected_gp,
                "listing_qty": max(
                    0, (filled if side == "buy" else remaining) - (collected_qty or 0)
                )
                if (side == "buy" and resale_supported) or (side == "sell" and finished)
                else 0,
                "cancel_cash": refund,
                "raise_cash": raise_cash,
                "avg_price": offer_ledger.average_price(spent, filled) if filled else None,
                "lifecycle_id": life["lifecycle_id"] if life is not None else None,
                "opened_min_ts": life["opened_min_ts"] if life is not None else None,
                "opened_max_ts": life["opened_max_ts"] if life is not None else None,
                "age_s": now - life["opened_max_ts"] if life is not None else None,
                "snapshot_ts": ge["saved_at"],
                "snapshot_age_s": now - ge["saved_at"],
                "live": live,
                "unit_cost": unit_cost,
                "last_fill_ts": last_fill,
                "verdict": call.verdict,
                "ask_watch_from": watch_from,
                "ask_window_s": None if watch_from is None else now - watch_from,
                "ask_paid_at": ask_paid_at,
                # When the bid's life ends (Params.bid_life_min), for Sell & offers' timer.
                "life_ends_at": (
                    life_ends_at(
                        placed_at,
                        snap.params,
                        placed_known=life is not None,
                        test_until=test_until,
                        window_end=window_end,
                    )
                    if open_buy and resale_supported
                    else None
                ),  # fmt: skip
                "action": call.action,
                "action_price": call.price,
                "action_qty": call.qty,
                "unit_profit": call.unit_profit,
                "total_gp": call.total_gp,
                "break_even": call.break_even,
                "collect_gp": call.collect_gp,
                "collect_minimum": call.collect_minimum,
                "collect_qty": call.collect_qty,
                "market": call.market,
                "market_age_s": call.market_age_s,
                "exit_price": call.exit_price,
                "idle_s": call.idle_s,
                "reasons": call.reasons,
                "note": call.note,
                "basis": call.basis,
                "realised_profit_gp": realised,
                "probable_fill": estimate,
                "owned": owned > 0,
                "owned_break_even": break_even_ask(paid, exempt)
                if paid is not None and resale_supported
                else None,
                "market_15m": (
                    positions.market_ask(snap.recent_buckets(item_id), now)
                    if owned > 0 and (side == "sell" or resale_supported)
                    else None
                ),
            }
        )
    return [apply_holding_watch(row, snap.holding_watches) for row in board]


def _side_capture(snap: Snapshot) -> Callable[[int, str], float]:
    """Calibrated capture for an item's band and offer side, else the configured prior."""
    tiers, summaries = calibration.capture_estimates(
        snap.conn, snap.now, snap.cfg, *calibration.tier_priors(snap.params)
    )

    def capture(item_id: int, side: str) -> float:
        if item_id not in tiers:
            return snap.params.capture
        return summaries[tiers[item_id]]["sides"][side]["estimate"]

    return capture


# --- form parsing ---------------------------------------------------------------------------


def _id(text: str) -> int | None:
    """A row id from form text, or None. str.isdigit alone also accepts '²', which int rejects."""
    text = text.strip()
    return int(text) if text.isascii() and text.isdigit() and len(text) <= 18 else None


# --- routes ---------------------------------------------------------------------------------


def register(
    app: FastAPI,
    cfg: Config,
    clock: Callable[[], float],
    templates: Jinja2Templates,
    pulse: Pulse,
) -> None:
    htmx_only = [Depends(require_htmx)]

    def snapshot(conn: sqlite3.Connection, now: int) -> Snapshot:
        return Snapshot(conn, now, cfg, settings.load_params(), reference_data.load_tax_exempt())

    # Each snapshot post tells the pulse whether it changed what the page shows, so a repeat
    # (the plugin's minute heartbeat, the timer's unchanged slot file) refreshes only the strip.
    def stored(conn: sqlite3.Connection, table: str, column: str) -> str | None:
        row = conn.execute(f"SELECT {column} FROM {table} WHERE id = 1").fetchone()
        return None if row is None else row[0]

    @app.post("/integration/flipping-utilities", dependencies=htmx_only)
    def fu_update(payload: dict) -> dict:
        now = int(clock())
        with closing(db.account_connection(cfg)) as conn:
            before = stored(conn, "fu_snapshot", "slots_json")
            try:
                fu_snapshot.save(conn, payload, now)
            except ValueError as e:
                raise HTTPException(422, str(e)) from e
            changed = stored(conn, "fu_snapshot", "slots_json") != before
        pulse.record("fu", now, changed=changed)
        return {"ok": True}

    @app.post("/integration/bank-memory", dependencies=htmx_only)
    def bank_update(payload: dict) -> dict:
        now = int(clock())
        with closing(db.account_connection(cfg)) as conn:
            before = stored(conn, "bank_snapshot", "items_json")
            try:
                bank_snapshot.save(conn, payload, now)
            except ValueError as e:
                raise HTTPException(422, str(e)) from e
            changed = stored(conn, "bank_snapshot", "items_json") != before
        pulse.record("bank", now, changed=changed)
        return {"ok": True}

    def bridge_view(conn: sqlite3.Connection, now: int) -> dict | None:
        """What the page reads from the snapshot, without its timestamps: a newer observation
        of the same account is no change, but going fresh or stale is."""
        ge = ge_bridge.load(conn, now)
        return ge and {k: v for k, v in ge.items() if k not in ("saved_at", "checked_at")}

    @app.post("/integration/ge-bridge", dependencies=htmx_only)
    def ge_update(payload: dict) -> dict:
        now = int(clock())
        with closing(db.account_connection(cfg)) as conn:
            before = bridge_view(conn, now)
            bank = stored(conn, "bank_snapshot", "items_json")
            try:
                ge_bridge.save(conn, payload, now, cfg=cfg)
            except (TypeError, ValueError) as e:
                raise HTTPException(422, str(e)) from e
            changed = bridge_view(conn, now) != before
            bank_changed = stored(conn, "bank_snapshot", "items_json") != bank
        pulse.record("snapshot", now, changed=changed)
        if bank_changed:  # the banked items GE Bridge sends with the snapshot
            pulse.record("bank", now, changed=True)
        return {"ok": True}

    # --- positions ---

    @app.get("/positions", response_class=HTMLResponse)
    def positions_page(request: Request) -> HTMLResponse:
        now = int(clock())
        with closing(db.account_connection(cfg)) as conn:
            snap = snapshot(conn, now)
            ge = ge_bridge.load(conn, now)
            board = slot_board(snap, ge)
            held = holdings_view(snap, ge)
            market_stale = not snap.recent_ts
            bank = bank_snapshot.load(conn)
            if bank:
                for item in bank["items"]:
                    row = conn.execute(
                        "SELECT name FROM items WHERE item_id = ?", (item["item_id"],)
                    ).fetchone()
                    item["name"] = row["name"] if row else f"Item {item['item_id']}"
                    item["catalogued"] = row is not None
                    item["ask"] = item["proceeds"] = None
                    if (
                        row
                        and item["item_id"] not in (995, 13204, filters.UNTRADEABLE_BOND)
                        and item["item_id"] not in snap.holding_watches
                    ):
                        prices = [
                            b.avg_high
                            for b in snap.recent_buckets(item["item_id"])
                            if b.ts >= now - 1800 and b.avg_high is not None and b.high_vol > 0
                        ]
                        if prices:
                            item["ask"] = max(1, round(statistics.median(prices)) - 1)
                            item["proceeds"] = item["qty"] * net_proceeds(
                                item["ask"], item["item_id"] in snap.exempt
                            )
                bank["items"].sort(
                    key=lambda item: (-(item["proceeds"] or 0), item["name"].casefold())
                )
        return templates.TemplateResponse(
            request,
            "positions.html",
            {
                "ge": ge,
                "slot_board": board,
                "holdings": held,
                "now": now,
                "market_stale": market_stale,
                "bank": bank,
            },
        )

    @app.post("/holdings/{item_id}/hold")
    @app.post("/holdings/{item_id}/release")
    def holding_watch_change(request: Request, item_id: int) -> Response:
        origin = request.headers.get("origin")
        if request.headers.get("sec-fetch-site") == "cross-site" or (
            origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}"
        ):
            raise HTTPException(403, "Holding changes must be submitted from this site")
        if not 0 < item_id <= 2**31 - 1:
            raise HTTPException(404, "unknown item")
        with closing(db.account_connection(cfg)) as conn:
            if request.url.path.endswith("/release"):
                changed = holding_watch.release(conn, item_id)
            else:
                if item_name(conn, item_id) is None:
                    raise HTTPException(404, "unknown item")
                holding_watch.save(conn, item_id, int(clock()), cfg)
                changed = True
        if changed:
            pulse.holding_preference_changed()
        if request.headers.get("HX-Request") == "true":
            return Response(status_code=204, headers={"HX-Trigger": "holdings-changed"})
        return RedirectResponse("/flip#sell", status_code=303)

    @app.post("/holdings/{item_id}/dismiss", dependencies=htmx_only, response_class=HTMLResponse)
    def holding_dismiss(item_id: int, qty: str = Form("")) -> Response:
        """Keep an item the owner is not selling off the "to sell" list until its quantity
        changes. `qty` is the quantity the owner saw."""
        with closing(db.account_connection(cfg)) as conn:
            name = item_name(conn, item_id)
            if name is None:
                raise HTTPException(404, "unknown item")
            amount = _id(qty)
            if not amount:
                raise HTTPException(422, "quantity must be a whole number > 0")
            bridge_views.dismiss(conn, item_id, amount, int(clock()))
        pulse.holding_preference_changed()
        # The page offers Undo after the confirmed dismissal.
        hidden = json.dumps({"holding-dismissed": {"item_id": item_id, "name": name}})
        return Response(status_code=204, headers={"HX-Trigger": hidden})

    @app.post("/holdings/forget-gone", dependencies=htmx_only)
    def holdings_forget_gone(item: str = Form("")) -> Response:
        """Forget the tracked buys no longer in inventory (`item`: only that item's): units sold
        or used while the event log did not see it (ge_events.forget). Only from the exact
        ledger, which the line counts, and a fresh inventory: units bought since an old one look
        gone. Read and written in one transaction, so a second click finds nothing to forget."""
        item_id = _id(item) if item else None
        if item and not item_id:
            raise HTTPException(422, "item must be an item id")
        now = int(clock())
        with closing(db.account_connection(cfg)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            ge = ge_bridge.load(conn, now)
            if not ge_events.active(conn) or not (ge and ge["inventory_known"]):
                raise HTTPException(409, "Log in so your inventory is current, then try again")
            gone = bridge_views.holdings(conn, ge, now)["gone"]
            if item_id is not None:
                gone = {item_id: gone[item_id]} if item_id in gone else {}
            if gone:
                ge_events.forget(conn, gone)
        if gone:
            pulse.holding_preference_changed()
        return Response(status_code=204, headers={"HX-Trigger": "holdings-changed"})

    @app.post("/holdings/forgotten/restore", dependencies=htmx_only)
    def holdings_restore_forgotten(item: str = Form(""), t: str = Form("")) -> Response:
        """Undo one forget (ge_events.unforget): its units are unsold stock again at their cost.
        Harmless twice."""
        item_id, t_ms = _id(item), _id(t)
        if not item_id or not t_ms:
            raise HTTPException(422, "item and t must be whole numbers > 0")
        with closing(db.account_connection(cfg)) as conn:
            restored = ge_events.unforget(conn, item_id, t_ms)
        if restored:
            pulse.holding_preference_changed()
        return Response(status_code=204, headers={"HX-Trigger": "holdings-changed"})

    @app.post("/holdings/{item_id}/restore", dependencies=htmx_only, response_class=HTMLResponse)
    def holding_restore(item_id: int) -> Response:
        """Undo "Not selling": the item is listed to sell again."""
        with closing(db.account_connection(cfg)) as conn:
            if item_name(conn, item_id) is None:
                raise HTTPException(404, "unknown item")
            restored = bridge_views.restore(conn, item_id)
        if restored:
            pulse.holding_preference_changed()
        return Response(status_code=204)

    profit_routes.register(app, cfg, clock, templates)
