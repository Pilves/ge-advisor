"""Storing GE Bridge event batches, the collector's cursor, and the Bridge views preferring the
event ledger over snapshot diffs while it is current."""

import json
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from ge_advisor import allowance_events, bank_snapshot, bridge_views, db, ge_bridge, ge_events
from ge_advisor.config import Config
from ge_advisor.web.app import create_app

NOW = 1_794_906_600  # 2026-11-17T09:10Z
T0 = (NOW - 600) * 1000
ITEM, OTHER = 4151, 11840
ANCHOR = "ab" * 32


def offer_event(kind, s, slot, side, item, price, total, done, spent, **extra):
    state = {
        ("buy", "cancelled"): "CANCELLED_BUY",
        ("sell", "cancelled"): "CANCELLED_SELL",
        ("buy", "completed"): "BOUGHT",
        ("sell", "completed"): "SOLD",
    }.get((side, kind), "BUYING" if side == "buy" else "SELLING")
    return {
        "t": T0 + s * 1000,
        "type": kind,
        "slot": slot,
        "itemId": item,
        "side": side,
        "state": state,
        "price": price,
        "total": total,
        "done": done,
        "spent": spent,
        **extra,
    }


def partial_buy_cancelled(s=0, slot=3, qty=40, gp=39_040):
    """Placed, part-filled, cancelled and collected within half a minute."""
    return [
        offer_event("placed", s, slot, "buy", ITEM, 976, 4_334, 0, 0),
        offer_event("fill", s + 5, slot, "buy", ITEM, 976, 4_334, qty, gp, qty=qty, gp=gp),
        offer_event("cancelled", s + 20, slot, "buy", ITEM, 976, 4_334, qty, gp),
        offer_event("cleared", s + 25, slot, "buy", ITEM, 976, 4_334, qty, gp),
    ]


def quick_sale(s, qty=40, price=1_100, slot=4):
    gross = qty * price
    return [
        offer_event("placed", s, slot, "sell", ITEM, price, qty, 0, 0),
        offer_event("fill", s + 2, slot, "sell", ITEM, price, qty, qty, gross, qty=qty, gp=gross),
        offer_event("completed", s + 2, slot, "sell", ITEM, price, qty, qty, gross),
        offer_event("cleared", s + 4, slot, "sell", ITEM, price, qty, qty, gross),
    ]


def batch(events, frm=0, to=None, *, eof=True, read_at=None, anchor=ANCHOR, skipped=0):
    to = frm + 100 * len(events) if to is None else to
    return {
        "from": frm,
        "to": to,
        "anchor": anchor if to else "",
        "eof": eof,
        "read_at": read_at if read_at is not None else NOW * 1000,
        "skipped": skipped,
        "events": events,
    }


def snapshot(at, *, inventory=()):
    slots = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    return dict(
        saved_at=at,
        logged_in=True,
        bank_seen=at,
        bank_loaded=True,
        inventory_loaded=True,
        ge_loaded=True,
        bank_cash=0,
        inventory_cash=0,
        slots=slots,
        inventory=[{"item_id": i, "qty": q} for i, q in inventory],
    )


@pytest.fixture
def conn(tmp_path):
    with closing(db.connect(tmp_path / "events.db")) as connection:
        db.migrate(connection)
        db.upsert_items(
            connection,
            [
                (ITEM, "Abyssal whip", True, 70, None, None, None),
                (OTHER, "Dragon boots", True, 70, None, None, None),
            ],
            NOW,
        )
        for ts in range(NOW // 3600 * 3600 - 6 * 3600, NOW + 3600, 3600):
            db.upsert_buckets(connection, "1h", ts, [(ITEM, 1_100.0, 50, 1_000.0, 50)])
        yield connection


def counts(conn):
    return tuple(
        conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        for table in ("ge_bridge_events", "event_offers", "event_fills", "event_trips")
    )


# --- validation ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"item": "Abyssal whip"},  # names are never accepted
        {"market": {"guide": 1, "active": 1}},
        {"side": "both"},
        {"state": "WAITING"},
        {"done": 5_000},  # beyond the offer's quantity
        {"price": "976"},
        {"offline": 1},
        {"since": T0 + 10_000},  # after the event itself
        {"t": NOW * 1000 + 2 * 86_400_000},
    ],
)
def test_events_outside_the_whitelist_are_rejected(change):
    event = offer_event("cancelled", 1, 3, "buy", ITEM, 976, 4_334, 40, 39_040) | change
    with pytest.raises(ValueError):
        ge_events.check_event(event, NOW * 1000)


def test_history_rows_and_unknown_types_are_rejected():
    for event in (
        {"t": T0, "type": "history", "rows": [{"i": 2, "text": "Sold:"}]},
        {"t": T0, "type": "login", "world": 351},
        {"t": T0, "type": "decant", "doses": 4, "from": [], "to": [{"id": 1, "quantity": 1}]},
        offer_event("collected", 1, 3, "buy", ITEM, 976, 10, 1, 976)
        | {"qty": 1, "coins": 0, "collectedQty": 1, "collectedCoins": 0}
        | {"items": [{"id": ITEM, "quantity": 1, "name": "Abyssal whip"}]},
    ):
        with pytest.raises(ValueError):
            ge_events.check_event(event, NOW * 1000)


def test_cursor_fields_are_checked(conn):
    for bad in (
        batch([]) | {"anchor": "not-a-hash"},
        batch([], frm=500, to=100),
        batch([], to=0) | {"anchor": ANCHOR},
        batch([]) | {"extra": 1},
        batch([]) | {"skipped": -1},
    ):
        with pytest.raises(ValueError):
            ge_events.save(conn, bad, NOW)
    assert counts(conn) == (0, 0, 0, 0)


# --- storage and cursor -------------------------------------------------------------------------


def test_duplicate_and_overlapping_batches_store_each_event_once(conn):
    events = partial_buy_cancelled() + quick_sale(60)
    assert ge_events.save(conn, batch(events[:5]), NOW)["inserted"] == 5
    first = counts(conn)
    assert ge_events.save(conn, batch(events[:5]), NOW)["inserted"] == 0
    assert counts(conn) == first
    # An overlapping batch (a re-read after a lost response) adds only the new lines.
    assert ge_events.save(conn, batch(events[2:], frm=200), NOW)["inserted"] == 3
    assert counts(conn) == (8, 2, 2, 1)
    trip = conn.execute("SELECT qty, cost_gp, profit_gp FROM event_trips").fetchone()
    assert tuple(trip) == (40, 39_040, 44_000 - 40 * 22 - 39_040)


def test_cursor_moves_only_from_where_it_points_or_from_a_restart(conn):
    events = partial_buy_cancelled()
    ge_events.save(conn, batch(events[:2], frm=0, to=300), NOW)
    assert ge_events.cursor(conn) == {"offset": 300, "anchor": ANCHOR}
    # An outdated run that started elsewhere stores its events but cannot move the cursor.
    ge_events.save(conn, batch(events[2:], frm=100, to=900, anchor="cd" * 32), NOW)
    assert ge_events.cursor(conn)["offset"] == 300 and counts(conn)[0] == 4
    # The file was truncated or replaced: the collector restarts at 0 and the cursor follows.
    restarted = [{"t": T0 + 100_000, "type": "start"}] + partial_buy_cancelled(s=110, slot=5)
    result = ge_events.save(conn, batch(events + restarted, frm=0, to=250), NOW)
    assert result == {"inserted": 5, "dropped": 0, "offset": 250}
    assert counts(conn)[2] == 2  # two fills, the repeated one stored once


def test_two_readers_acknowledge_the_winning_log_identity_across_archive_boundaries(conn):
    # The timer and follow reader see the same base. Draining the archive and moving to a
    # different file at the same byte offset must acknowledge the actual winner, including hash.
    base = ge_events.cursor(conn)
    first = batch([{"t": T0, "type": "login"}], to=180) | {"base": base}
    second = batch([{"t": T0 + 1000, "type": "logout"}], to=180, anchor="cd" * 32) | {"base": base}
    assert ge_events.save(conn, first, NOW)["anchor"] == ANCHOR
    ack = ge_events.save(conn, second, NOW)
    assert (ack["offset"], ack["anchor"]) == (180, ANCHOR)
    assert ack["inserted"] == 1
    # A browser can observe a newly selected live successor while it is empty. This proves
    # coverage at its read time but must leave the archive identity recoverable on next read.
    still_empty = batch([], frm=0, to=0, read_at=(NOW + 1) * 1000) | {
        "base": ge_events.cursor(conn)
    }
    ack = ge_events.save(conn, still_empty, NOW + 1)
    assert (ack["offset"], ack["anchor"]) == (180, ANCHOR)
    assert conn.execute("SELECT covered_to FROM ge_bridge_event_cursor").fetchone()[0] == NOW + 1
    floor, read_ms = conn.execute(
        "SELECT json_extract(value_json, '$.floor'), json_extract(value_json, '$.read_ms') "
        "FROM settings WHERE key=?",
        (allowance_events.CURSOR_KEY,),
    ).fetchone()
    assert (floor, read_ms) == (NOW, (NOW + 1) * 1000)
    next_archive = batch([], frm=0, to=180, anchor="ef" * 32, eof=False) | {
        "base": ge_events.cursor(conn)
    }
    ack = ge_events.save(conn, next_archive, NOW)
    assert (ack["offset"], ack["anchor"]) == (180, "ef" * 32)


def test_an_unreadable_event_is_dropped_without_holding_back_the_rest(conn):
    events = partial_buy_cancelled()
    events.insert(2, events[1] | {"itemId": 0, "price": 0})  # e.g. a future plugin change
    result = ge_events.save(conn, batch(events, frm=0, to=500, skipped=1), NOW)
    assert result == {"inserted": 4, "dropped": 1, "offset": 500}
    assert conn.execute("SELECT skipped_lines FROM ge_bridge_event_cursor").fetchone()[0] == 2
    assert counts(conn) == (4, 1, 1, 0)
    # An empty live file (just rotated) is complete as read.
    ge_events.save(conn, batch([], frm=0, to=0, read_at=(NOW + 30) * 1000), NOW + 30)
    assert ge_events.cursor(conn) == {"offset": 0, "anchor": ""}


def test_a_drained_rotated_file_resets_the_cursor_to_the_live_files_start(conn):
    ge_events.save(conn, batch(partial_buy_cancelled()[:2], frm=0, to=300), NOW)
    ge_events.save(conn, batch(partial_buy_cancelled()[2:], frm=300, to=0, eof=False), NOW)
    assert ge_events.cursor(conn) == {"offset": 0, "anchor": ""}


def test_small_ledger_batches_and_empty_refresh_keep_the_same_ledger(conn, monkeypatch):
    monkeypatch.setattr(ge_events, "FOLD_BATCH", 1)
    ge_events.save(conn, batch(partial_buy_cancelled() + quick_sale(60)), NOW)
    assert counts(conn) == (8, 2, 2, 1)
    ge_events.rebuild(conn)
    assert counts(conn) == (8, 2, 2, 1)
    assert conn.execute("SELECT cost_gp FROM event_trips").fetchone()[0] == 39_040
    monkeypatch.setattr(ge_events, "_load_state", lambda *_: pytest.fail("Read unchanged lots"))
    assert not ge_events.refresh(conn, now=NOW)


def test_events_arriving_out_of_time_order_rebuild_the_ledger(conn):
    events = partial_buy_cancelled() + quick_sale(60)
    ge_events.save(conn, batch(events[4:]), NOW)
    # Without the buy, the sale had no known cost.
    assert conn.execute("SELECT cost_gp FROM event_trips").fetchone()[0] is None
    ge_events.save(conn, batch(events[:4], frm=0), NOW)
    assert conn.execute("SELECT cost_gp FROM event_trips").fetchone()[0] == 39_040
    assert counts(conn) == (8, 2, 2, 1)


def test_a_new_derivation_version_rebuilds_and_a_failed_fold_keeps_raw_events(conn, monkeypatch):
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    conn.execute("UPDATE event_ledger_state SET version = 0")
    conn.commit()
    assert not ge_events.active(conn)
    ge_events.save(conn, batch([], frm=400, to=400), NOW)
    assert ge_events.active(conn) and counts(conn) == (4, 1, 1, 0)

    def broken(*args, **kwargs):
        raise RuntimeError("derivation bug")

    monkeypatch.setattr(ge_events, "fold", broken)
    with pytest.raises(RuntimeError):
        ge_events.save(conn, batch(quick_sale(60), frm=400), NOW)
    # Raw events and the cursor are kept; readers fall back until a refresh catches up.
    assert counts(conn)[0] == 8 and ge_events.cursor(conn)["offset"] == 800
    assert not ge_events.active(conn)
    monkeypatch.undo()
    ge_events.refresh(conn)
    assert ge_events.active(conn) and counts(conn) == (8, 2, 2, 1)


# --- the views prefer exact events ----------------------------------------------------------


def test_a_buy_the_snapshots_never_saw_keeps_its_cost_in_holdings(conn):
    """The owner's case: filled, cancelled and collected between two snapshots."""
    ge_bridge.save(conn, snapshot(NOW - 610), NOW - 610)
    ge_bridge.save(conn, snapshot(NOW - 550, inventory=[(ITEM, 40)]), NOW - 550)

    def row(at):
        held = bridge_views.holdings(conn, ge_bridge.load(conn, at), at)
        return next(r for r in held["rows"] if r["item_id"] == ITEM)

    before = row(NOW - 540)
    assert before["cost_status"] == "unknown" and before["cost_gp"] is None
    ge_events.save(conn, batch(partial_buy_cancelled(), read_at=(NOW - 545) * 1000), NOW - 540)
    after = row(NOW - 540)
    assert (after["cost_status"], after["cost_qty"], after["cost_gp"]) == ("full", 40, 39_040)
    assert after["bought_ts"] == T0 // 1000 + 5


def test_flip_profit_counts_each_sale_once_from_the_event_ledger(conn):
    ge_bridge.save(conn, snapshot(NOW - 10), NOW - 10)
    ge_events.save(conn, batch(partial_buy_cancelled() + quick_sale(60)), NOW)
    profit = bridge_views.flip_profit(conn, now=NOW, tz="Europe/Tallinn")
    week = profit["last_7_days"]
    assert (week["profit_gp"], week["units"], week["round_trips"]) == (4_080, 40, 1)
    assert profit["liquidations"] == {"units": 0, "net_proceeds_gp": 0, "unknown_units": 0}
    assert profit["per_item"][0]["cost_gp"] == 39_040


def test_a_lagging_event_log_falls_back_to_snapshot_diffs(conn):
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    assert ge_events.active(conn)
    assert bridge_views.open_lots(conn)[ITEM][0].cost_gp == 39_040
    # A slot snapshot well past what the event log covers: the event ledger is not current.
    ge_bridge.save(conn, snapshot(NOW + ge_events.LAG_S + 1), NOW + ge_events.LAG_S + 1)
    assert not ge_events.active(conn)
    assert bridge_views.open_lots(conn) == {}  # the snapshot tracker never saw the buy


def test_forgotten_units_stay_forgotten_through_rebuilds_at_no_profit_or_loss(conn):
    """The owner's case: bought, then sold or used while no reader sent the events."""
    ge_bridge.save(conn, snapshot(NOW - 10), NOW - 10)  # nothing carried
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)

    def gone():
        return bridge_views.holdings(conn, ge_bridge.load(conn, NOW), NOW)["gone"]

    assert gone() == {ITEM: 40}
    ge_events.forget(conn, gone())
    assert gone() == {} and bridge_views.open_lots(conn) == {}
    flows = conn.execute(f"SELECT * FROM ({bridge_views._COST_FLOWS}) ORDER BY ts").fetchall()
    # Its cost leaves the stock as it entered: the Profit page marks no loss for it.
    assert [tuple(f) for f in flows] == [
        (T0 // 1000 + 5, ITEM, 40, 39_040),
        (T0 // 1000 + 25, ITEM, -40, -39_040),
    ]
    # A sale after it pairs with nothing, also once the ledger is rebuilt.
    ge_events.save(conn, batch(quick_sale(60), frm=400), NOW)
    ge_events.rebuild(conn)
    assert [r[0] for r in conn.execute("SELECT lot_id FROM event_trips")] == [None]
    assert bridge_views.open_lots(conn) == {}


def test_an_event_in_the_forgets_millisecond_folds_the_same_way_as_in_a_rebuild(conn):
    ge_bridge.save(conn, snapshot(NOW - 10), NOW - 10)
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    ge_events.forget(conn, {ITEM: 40})
    # A sale logged in the same millisecond as the newest event the forget saw, arriving after it.
    sale = [
        offer_event("placed", 25, 4, "sell", ITEM, 1_100, 40, 0, 0),
        offer_event("fill", 25, 4, "sell", ITEM, 1_100, 40, 40, 44_000, qty=40, gp=44_000),
    ]
    ge_events.save(conn, batch(sale, frm=400), NOW)

    def trips():
        return [tuple(r) for r in conn.execute("SELECT qty, cost_gp FROM event_trips")]

    assert trips() == [(40, 39_040)]
    ge_events.rebuild(conn)
    assert trips() == [(40, 39_040)]


def test_two_forgets_with_no_event_between_are_restored_one_at_a_time(conn):
    ge_bridge.save(conn, snapshot(NOW - 10), NOW - 10)
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    ge_events.forget(conn, {ITEM: 15})
    ge_events.forget(conn, {ITEM: 10})
    later, first = ge_events.forgotten(conn)  # newest first, each its own key
    assert (first["dropped"], later["dropped"]) == (15, 10) and later["t_ms"] > first["t_ms"]
    assert [lot.qty for lot in bridge_views.open_lots(conn)[ITEM]] == [15]
    assert ge_events.unforget(conn, ITEM, first["t_ms"])
    assert [lot.qty for lot in bridge_views.open_lots(conn)[ITEM]] == [30]


def test_a_late_sale_from_before_a_forget_keeps_its_cost(conn):
    ge_bridge.save(conn, snapshot(NOW - 10), NOW - 10)
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    ge_events.forget(conn, {ITEM: 40})
    # Another PC's log arrives later with a sale of 10 before the forget: the rebuild pairs it
    # with the buy, and the forget drops only the 30 left.
    ge_events.save(conn, batch(quick_sale(10, qty=10), frm=400), NOW)
    assert [tuple(r) for r in conn.execute("SELECT qty, cost_gp FROM event_trips")] == [(10, 9_760)]
    assert bridge_views.open_lots(conn) == {} and ge_events.held_lots(conn) == []
    flows = conn.execute(f"SELECT qty, cost FROM ({bridge_views._COST_FLOWS})").fetchall()
    assert sorted(tuple(f) for f in flows) == [(-30, -29_280), (-10, -9_760), (40, 39_040)]


# --- buy offer -> recommendation links -----------------------------------------------------------


def recommend(conn, rec_id, shown_ts, *, bid=976, sold=12.5, sampled=True):
    """A recommendation of ITEM at `bid`, shown at `shown_ts`."""
    with conn:
        conn.execute(
            "INSERT INTO screener_recommendations (rec_id, fingerprint, mode, item_id, "
            "rec_buy_price, rec_sell_price, rec_qty, liquidity_tier, created_ts, last_seen_ts, "
            "assumed_capture_rate, expected_sold_qty) "
            "VALUES (?, ?, 'flip_now', ?, ?, 1100, 4334, 2, ?, ?, 0.05, ?)",
            (rec_id, f"fp{rec_id}", ITEM, bid, shown_ts, shown_ts, sold),
        )
        if not sampled:
            conn.execute(
                "INSERT INTO recommendation_exposures (rec_id, shown_ts) VALUES (?, ?)",
                (rec_id, shown_ts),
            )
            return
        conn.execute(
            "INSERT INTO recommendation_exposures (rec_id, shown_ts, forecast_json) "
            "VALUES (?, ?, json_object('expected_sold_qty', ?, 'recorded_at_ms', ?))",
            (rec_id, shown_ts, sold, shown_ts * 1000),
        )


def links(conn):
    return [
        tuple(row)
        for row in conn.execute(
            "SELECT offer_id, status, rec_id, rec_bid, expected_sold_qty, linked_at "
            "FROM event_offer_links ORDER BY offer_id"
        )
    ]


def test_buys_are_linked_once_when_first_seen_and_the_backfill_is_idempotent(conn):
    placed = T0 // 1000
    recommend(conn, 1, placed - 120)
    recommend(conn, 2, placed - 3_600, bid=500)  # exposures were being recorded well before
    # The first buy was placed before this batch, as on the first run after the migration.
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    assert links(conn) == [(1, "app", 1, 976, 12.5, NOW)]
    # A later buy at a price the page never showed; the sale gets no link at all.
    later = partial_buy_cancelled(s=100, slot=5)
    later[0]["price"] = later[1]["price"] = later[2]["price"] = later[3]["price"] = 990
    ge_events.save(conn, batch(later + quick_sale(200), frm=400), NOW + 60)
    assert links(conn) == [(1, "app", 1, 976, 12.5, NOW), (5, "none", None, None, None, NOW + 60)]
    # Nothing is linked twice, even after a rebuild re-derives the offers.
    ge_events.rebuild(conn)
    assert ge_events.link_buys(conn, NOW + 120) == 0
    assert len(links(conn)) == 2


def test_buys_before_the_exposure_record_are_unknown_not_own_picks(conn):
    # Exposures only start after the buy's look-back window began.
    recommend(conn, 1, T0 // 1000 - 60, bid=500)
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    assert links(conn)[0][1] == "unknown"


def test_buys_older_than_exposure_retention_are_unknown(conn):
    recommend(conn, 1, T0 // 1000 - 7_200, bid=500)
    later = NOW + 3 * 86_400  # the window's exposures could have been pruned by now
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    conn.execute("DELETE FROM event_offer_links")
    assert ge_events.link_buys(conn, later) == 1
    assert links(conn)[0][1] == "unknown"


def market(conn, at, high):
    """Closed 5m buckets up to `at` with buyers at `high`: a 15-min price of round(high) - 1."""
    end = at // 300 * 300
    for ts in range(end - 1_800, end, 300):
        db.upsert_buckets(conn, "5m", ts, [(ITEM, float(high), 50, 1_000.0, 50)])
        db.record_fetch(conn, "5m", ts, ts + 20, 200, 1_500)


def view(conn, tmp_path, at):
    from ge_advisor.config import Config
    from ge_advisor.engine.model import Params
    from ge_advisor.web import trade_log

    snap = trade_log.Snapshot(conn, at, Config(db_path=tmp_path / "v.db"), Params(), frozenset())
    ge = ge_bridge.load(conn, at)
    return trade_log, snap, ge


def test_carried_units_of_a_linked_app_pick_list_at_the_ask_it_was_planned_at(conn, tmp_path):
    recommend(conn, 1, T0 // 1000 - 120)  # planned to sell at 1,100
    ge_bridge.save(conn, snapshot(NOW - 610), NOW - 610)
    ge_bridge.save(conn, snapshot(NOW - 550, inventory=[(ITEM, 40)]), NOW - 550)
    ge_events.save(conn, batch(partial_buy_cancelled(), read_at=(NOW - 545) * 1000), NOW - 540)
    market(conn, NOW - 540, 1_051)  # the 15-min price is 1,050
    trade_log, snap, ge = view(conn, tmp_path, NOW - 540)
    (row,) = trade_log.holdings_view(snap, ge)["rows"]
    assert row["buy_offer_ids"] == [1]
    # Each 1 gp under its multiple of 50, for the same net (tax.off_round_ask).
    assert (row["suggested_ask"], row["basis"], row["market_ask"]) == (1_099, "planned", 1_049)
    # Not an app pick: the 15-min price.
    conn.execute("UPDATE event_offer_links SET status = 'none', rec_id = NULL, mode = NULL, "
                 "shown_ts = NULL, rec_bid = NULL, rec_ask = NULL, rec_qty = NULL, "
                 "expected_sold_qty = NULL, liquidity_tier = NULL")  # fmt: skip
    (row,) = trade_log.holdings_view(snap, ge)["rows"]
    assert (row["suggested_ask"], row["basis"]) == (1_049, "market")


def test_a_bought_slot_of_a_linked_app_pick_sells_at_the_ask_it_was_planned_at(conn, tmp_path):
    recommend(conn, 1, T0 // 1000 - 120)
    bought = [
        offer_event("placed", 0, 3, "buy", ITEM, 976, 40, 0, 0),
        offer_event("fill", 5, 3, "buy", ITEM, 976, 40, 40, 39_040, qty=40, gp=39_040),
        offer_event("completed", 5, 3, "buy", ITEM, 976, 40, 40, 39_040),
    ]
    payload = snapshot(NOW - 550)
    payload["slots"][3] |= dict(state="BOUGHT", item_id=ITEM, price=976, qty=40, filled=40,
                                spent=39_040)  # fmt: skip
    ge_bridge.save(conn, snapshot(NOW - 610), NOW - 610)
    ge_bridge.save(conn, payload, NOW - 550)
    ge_events.save(conn, batch(bought, read_at=(NOW - 545) * 1000), NOW - 540)
    market(conn, NOW - 540, 1_051)
    trade_log, snap, ge = view(conn, tmp_path, NOW - 540)
    (slot,) = trade_log.slot_board(snap, ge)
    assert (slot["verdict"], slot["action"]) == ("buy_complete", "list")
    assert (slot["action_price"], slot["basis"]) == (1_099, "planned")  # 1 under the 1,100
    # A link belongs to its own item: a decanted lot keeps another dose's buy offer.
    assert trade_log._quoted_ask(conn, OTHER, [1]) is None
    assert trade_log._quoted_ask(conn, ITEM, [1]) == 1_100


def test_a_live_buy_of_a_linked_app_pick_is_judged_at_the_ask_it_was_planned_at(conn, tmp_path):
    recommend(conn, 1, T0 // 1000 - 120)  # planned to sell at 1,100
    buying = [offer_event("placed", 0, 3, "buy", ITEM, 976, 40, 0, 0)]
    payload = snapshot(NOW - 550)
    payload["slots"][3] |= dict(state="BUYING", item_id=ITEM, price=976, qty=40)
    ge_bridge.save(conn, payload, NOW - 550)
    ge_events.save(conn, batch(buying, read_at=(NOW - 545) * 1000), NOW - 540)
    # Sellers at 1,000, past the 976 bid; the 15-min price 1,020 nets 1,000, so a raise to 1,001
    # would lose 1 gp a unit. At the planned 1,100 it keeps 77.
    market(conn, NOW - 540, 1_021)
    trade_log, snap, ge = view(conn, tmp_path, NOW - 540)
    (slot,) = trade_log.slot_board(snap, ge)
    assert (slot["verdict"], slot["action_price"], slot["exit_price"]) == ("behind", 1_001, 1_100)
    conn.execute("UPDATE event_offer_links SET status = 'none', rec_id = NULL, mode = NULL, "
                 "shown_ts = NULL, rec_bid = NULL, rec_ask = NULL, rec_qty = NULL, "
                 "expected_sold_qty = NULL, liquidity_tier = NULL")  # fmt: skip
    (slot,) = trade_log.slot_board(snap, ge)
    assert (slot["verdict"], slot["action"], slot["exit_price"]) == ("no_margin", "cancel", 1_020)


def test_a_live_overnight_pick_is_kept_until_its_buy_window_ends_then_cancelled(conn, tmp_path):
    from ge_advisor import settings
    from ge_advisor.engine import overnight

    shown = T0 // 1000 - 120
    recommend(conn, 1, shown)
    with conn:
        conn.execute("UPDATE screener_recommendations SET mode = 'overnight'")
    buying = [offer_event("placed", 0, 3, "buy", ITEM, 976, 40, 0, 0)]
    payload = snapshot(NOW - 550)
    payload["slots"][3] |= dict(state="BUYING", item_id=ITEM, price=976, qty=40)
    ge_bridge.save(conn, payload, NOW - 550)
    ge_events.save(conn, batch(buying, read_at=(NOW - 545) * 1000), NOW - 540)
    market(conn, NOW - 540, 1_100)  # sellers at 1,000: the day rule would raise to 1,001
    trade_log, snap, ge = view(conn, tmp_path, NOW - 540)
    # Without a recorded window, the overnight schedule from when the pick was shown.
    p = settings.load_params("overnight")
    end = overnight.execution_schedule(
        shown, p.horizon_h, p.play_start_h, p.play_end_h, snap.cfg.display_tz
    ).buy_end_at
    assert end > NOW - 540
    (slot,) = trade_log.slot_board(snap, ge)
    assert (slot["verdict"], slot["action"]) == ("hold", None)
    assert slot["note"].startswith("overnight pick, buy window")
    # A recorded window that has ended: cancel, freeing the 39,040 reserved.
    with conn:
        conn.execute("UPDATE recommendation_exposures SET window_end_ts = ?", (NOW - 600,))
    (slot,) = trade_log.slot_board(snap, ge)
    assert (slot["verdict"], slot["action"], slot["collect_gp"]) == (
        "window_over",
        "cancel",
        39_040,
    )
    # A day pick keeps the day rule.
    with conn:
        conn.execute("UPDATE event_offer_links SET mode = 'flip_now'")
    (slot,) = trade_log.slot_board(snap, ge)
    assert (slot["verdict"], slot["action_price"]) == ("behind", 1_001)


def test_a_rebuild_relinks_buys_whose_window_the_stored_exposures_still_cover(conn):
    placed = T0 // 1000
    recommend(conn, 1, placed - 120, bid=972)  # 4 gp under the 976 placed: an app pick now
    recommend(conn, 2, placed - 3_600, bid=500)  # exposures were being recorded well before
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    assert links(conn) == [(1, "app", 1, 972, 12.5, NOW)]
    # A link written under the old max(1 gp, 0.2%) rule said "none"...
    with conn:
        conn.execute(
            "UPDATE event_offer_links SET status = 'none', rec_id = NULL, mode = NULL, "
            "shown_ts = NULL, rec_bid = NULL, rec_ask = NULL, rec_qty = NULL, "
            "expected_sold_qty = NULL, liquidity_tier = NULL"
        )
    # ...and stays as written until the ledger is rebuilt for a new derivation.
    assert ge_events.link_buys(conn, NOW + 60) == 0
    assert links(conn)[0][1] == "none"
    assert ge_events.link_buys(conn, NOW + 60, relink=True) == 1
    assert links(conn) == [(1, "app", 1, 972, 12.5, NOW + 60)]


def test_a_relink_keeps_links_whose_window_began_before_the_exposure_record(conn):
    recommend(conn, 1, T0 // 1000 - 60, bid=500)  # the record starts inside the buy's window
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    with conn:
        conn.execute("UPDATE event_offer_links SET linked_at = 1")
    assert ge_events.link_buys(conn, NOW + 60, relink=True) == 0
    assert links(conn) == [(1, "unknown", None, None, None, 1)]


def test_a_version_rebuild_on_save_relinks(conn):
    recommend(conn, 1, T0 // 1000 - 120, bid=972)
    recommend(conn, 2, T0 // 1000 - 3_600, bid=500)
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    with conn:
        # Incomplete older link: a real change proves this upgrade ran the ordinary relink.
        conn.execute("UPDATE event_offer_links SET linked_at=1, expected_sold_qty=NULL")
        conn.execute("UPDATE event_ledger_state SET version = 3")
    ge_events.save(conn, batch([]), NOW + 60)
    assert links(conn)[0][4:] == (12.5, NOW + 60)


@pytest.mark.parametrize(("version", "late"), [(2, False), (3, False), (3, True), (4, True)])
def test_relink_preserves_the_forecast_captured_at_placement(conn, version, late):
    placed = T0 // 1000
    recommend(conn, 1, placed - 120, bid=972)
    recommend(conn, 2, placed - 3_600, bid=500)
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    query = (
        "SELECT rec_id, rec_bid, rec_ask, rec_qty, expected_sold_qty, liquidity_tier "
        "FROM event_offer_links"
    )
    original = tuple(conn.execute(query).fetchone())
    original_link = links(conn)
    with conn:
        # The row is mutable, even though the forecast already attached to a buy is historical.
        conn.execute(
            "UPDATE screener_recommendations SET rec_buy_price=973, rec_sell_price=1101, "
            "rec_qty=100, expected_sold_qty=13.1, liquidity_tier=1 WHERE rec_id=1"
        )
        conn.execute("UPDATE event_ledger_state SET version = ?", (version,))
    events = [{"t": T0 - 1000, "type": "login"}] if late else []
    ge_events.save(conn, batch(events, frm=400), NOW + 60)
    assert tuple(conn.execute(query).fetchone()) == original
    assert links(conn) == original_link
    assert ge_events.link_buys(conn, NOW + 120, relink=True) == 0
    assert links(conn) == original_link


@pytest.mark.parametrize("original_sold", [None, 12.5])
def test_relink_keeps_the_original_forecast_identity_and_rechecks_test_eligibility(
    conn, original_sold
):
    placed = T0 // 1000
    recommend(conn, 1, placed - 120, bid=972, sold=original_sold)
    recommend(conn, 2, placed - 3600, bid=500)
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    original = links(conn)
    # A subsequently discovered exposure would win an exact-price match over the historical one.
    recommend(conn, 3, placed - 60, bid=976, sold=17)
    with conn:
        conn.execute(
            "UPDATE screener_recommendations SET bid_arm='plus1', bid_ref=975 WHERE rec_id=3"
        )
    assert ge_events.link_buys(conn, NOW + 60, relink=True) == 1
    assert links(conn)[0][:-1] == original[0][:-1]
    arm = "SELECT bid_arm, bid_ref, bid_test FROM event_offer_links"
    assert tuple(conn.execute(arm).fetchone()) == ("plus1", 975, 1)
    # A second arm at the very same price makes the experiment assignment ambiguous.
    recommend(conn, 4, placed - 30, bid=976, sold=4)
    with conn:
        conn.execute(
            "UPDATE screener_recommendations SET bid_arm='join', bid_ref=976 WHERE rec_id=4"
        )
    assert ge_events.link_buys(conn, NOW + 90, relink=True) == 1
    assert links(conn)[0][:-1] == original[0][:-1]
    assert tuple(conn.execute(arm).fetchone()) == ("join", 976, 0)


def test_relink_never_backfills_a_missing_forecast_from_the_mutable_recommendation(conn):
    placed = T0 // 1000
    recommend(conn, 1, placed - 120, sold=None)
    recommend(conn, 2, placed - 3600, bid=500)
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    with conn:
        conn.execute("UPDATE screener_recommendations SET expected_sold_qty=0 WHERE rec_id=1")
    assert ge_events.link_buys(conn, NOW + 30, relink=True) == 0
    assert links(conn)[0][4] is None
    with conn:
        conn.execute("UPDATE screener_recommendations SET expected_sold_qty=1 WHERE rec_id=1")
    assert ge_events.link_buys(conn, NOW + 60, relink=True) == 0
    assert links(conn)[0][4:] == (None, NOW)


def test_failed_relink_keeps_the_old_links_and_retries_with_the_rebuild(conn, monkeypatch):
    placed = T0 // 1000
    recommend(conn, 1, placed - 120, bid=972)
    recommend(conn, 2, placed - 3600, bid=500)
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    original = links(conn)
    with conn:
        conn.execute("UPDATE event_ledger_state SET version = 2")
    path = conn.execute("PRAGMA database_list").fetchone()["file"]

    def fail(*args):
        # A concurrent Profit request must see the complete, previously committed view.
        with closing(db.connect(path)) as reader:
            assert links(reader) == original
            assert reader.execute("SELECT version FROM event_ledger_state").fetchone()[0] == 2
        raise RuntimeError("interrupted forecast attribution")

    with monkeypatch.context() as patch:
        patch.setattr(ge_events, "link_buy", fail)
        with pytest.raises(RuntimeError, match="interrupted forecast"):
            ge_events.save(conn, batch([], frm=400), NOW + 60)
    assert links(conn) == original
    assert conn.execute("SELECT version FROM event_ledger_state").fetchone()[0] == 2
    ge_events.save(conn, batch([], frm=400), NOW + 61)
    assert conn.execute("SELECT version FROM event_ledger_state").fetchone()[0] == ge_events.VERSION
    assert links(conn) == original


# --- web endpoints ------------------------------------------------------------------------------


def test_forget_drops_the_tracked_buys_the_page_shows_gone(tmp_path):
    cfg = Config(db_path=tmp_path / "web.db")
    clock = [NOW]
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: clock[0])) as client:
        hx = {"HX-Request": "true"}
        events = batch(partial_buy_cancelled())
        client.post("/integration/ge-bridge-events", json=events, headers=hx)
        # No inventory seen yet: units bought since could look gone.
        assert client.post("/holdings/forget-gone", headers=hx).status_code == 409
        client.post("/integration/ge-bridge", json=snapshot(NOW - 10), headers=hx)
        page = client.get("/flip").text
        assert "1 tracked buy no longer in inventory" in page and "Forget all 1" in page
        assert client.post("/holdings/forget-gone").status_code == 403
        response = client.post("/holdings/forget-gone", headers=hx)
        assert response.status_code == 204 and response.headers["HX-Trigger"] == "holdings-changed"
        assert "no longer in inventory" not in client.get("/flip").text
        # A second click (or a stale page) finds nothing left to forget.
        assert client.post("/holdings/forget-gone", headers=hx).status_code == 204
        with closing(db.account_connection(cfg)) as conn:
            assert bridge_views.open_lots(conn) == {}
            assert len(ge_events._forgotten(conn)) == 1
        # Once the inventory is no longer fresh, nothing is forgotten.
        clock[0] = NOW + 3_600
        assert client.post("/holdings/forget-gone", headers=hx).status_code == 409


def boots_bought(s=30, slot=5):
    """10 Dragon boots bought at 500 each, collected."""
    return [
        offer_event("placed", s, slot, "buy", OTHER, 500, 10, 0, 0),
        offer_event("fill", s + 1, slot, "buy", OTHER, 500, 10, 10, 5_000, qty=10, gp=5_000),
        offer_event("completed", s + 1, slot, "buy", OTHER, 500, 10, 10, 5_000),
        offer_event("cleared", s + 2, slot, "buy", OTHER, 500, 10, 10, 5_000),
    ]


def test_each_gone_buy_is_listed_forgotten_alone_and_restored(tmp_path):
    cfg = Config(db_path=tmp_path / "web.db")
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        hx = {"HX-Request": "true"}
        events = batch(partial_buy_cancelled() + boots_bought())
        client.post("/integration/ge-bridge-events", json=events, headers=hx)
        client.post("/integration/ge-bridge", json=snapshot(NOW - 10), headers=hx)
        page = client.get("/flip").text
        assert "2 tracked buys no longer in inventory" in page and "Forget all 2" in page
        assert f"Item {ITEM} × 40" in page and f"Item {OTHER} × 10" in page
        forget = {"item": str(OTHER)}
        assert client.post("/holdings/forget-gone", data=forget, headers=hx).status_code == 204
        page = client.get("/flip").text
        assert "1 tracked buy no longer in inventory" in page and "1 forgotten" in page
        with closing(db.account_connection(cfg)) as conn:
            (entry,) = ge_events.forgotten(conn)
            assert (entry["item_id"], entry["dropped"], entry["cost_gp"]) == (OTHER, 10, 5_000)
            assert set(bridge_views.open_lots(conn)) == {ITEM}
        restore = {"item": str(OTHER), "t": str(entry["t_ms"])}
        for _ in range(2):  # harmless twice
            response = client.post("/holdings/forgotten/restore", data=restore, headers=hx)
            assert response.status_code == 204
        page = client.get("/flip").text
        assert "2 tracked buys no longer in inventory" in page and 'id="forgotten-list"' not in page
        bad = {"item": "x", "t": "1"}
        assert client.post("/holdings/forgotten/restore", data=bad, headers=hx).status_code == 422
        assert client.post("/holdings/forgotten/restore", data=restore).status_code == 403


def test_banked_items_sent_with_the_snapshot_are_not_gone(conn):
    ge_events.save(conn, batch(partial_buy_cancelled()), NOW)
    banked = snapshot(NOW - 10) | {"bank": [{"item_id": ITEM, "qty": 40}]}
    ge_bridge.save(conn, banked, NOW - 10)
    assert bridge_views.holdings(conn, ge_bridge.load(conn, NOW), NOW)["gone"] == {}
    assert bank_snapshot.load(conn)["items"] == [{"item_id": ITEM, "qty": 40}]
    stored = conn.execute("SELECT data_json FROM ge_bridge_snapshot").fetchone()[0]
    assert "bank" not in json.loads(stored)  # the slot snapshot stays as it was
    # A bank list the bank snapshot refuses is skipped; the slots still save.
    odd = snapshot(NOW - 5) | {"bank": [{"item_id": ITEM, "qty": 0}]}
    ge_bridge.save(conn, odd, NOW - 5)
    assert ge_bridge.load(conn, NOW)["saved_at"] == NOW - 5
    assert bank_snapshot.load(conn)["saved_at"] == NOW - 10


def test_collector_endpoints(tmp_path):
    cfg = Config(db_path=tmp_path / "web.db")
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        hx = {"HX-Request": "true"}
        url = "/integration/ge-bridge-events"
        assert client.get(url + "/cursor").status_code == 403
        assert client.get(url + "/cursor", headers=hx).json() == {
            "offset": 0,
            "anchor": "",
            "stream": False,
        }
        assert client.post(url, json=batch(partial_buy_cancelled())).status_code == 403
        response = client.post(url, json=batch(partial_buy_cancelled()), headers=hx)
        assert response.json() == {"ok": True, "inserted": 4, "dropped": 0, "offset": 400}
        history = batch([{"t": T0, "type": "history", "rows": []}], frm=400)
        response = client.post(url, json=history, headers=hx)
        assert response.json() == {"ok": True, "inserted": 0, "dropped": 1, "offset": 500}
        assert client.post(url, json={"events": []}, headers=hx).status_code == 422
        cursor = client.get(url + "/cursor", headers=hx).json()
        assert cursor == {"offset": 500, "anchor": ANCHOR, "stream": False}
