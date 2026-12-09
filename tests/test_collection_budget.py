"""Each checklist plans only the portion of a slot that still needs collecting."""

from contextlib import closing

import test_end_of_session
from test_end_of_session import NOW, A, save
from test_ge_events import batch, offer_event

from ge_advisor import db, ge_events
from ge_advisor.web.cockpit import Cockpit

setup = test_end_of_session.setup


def arranged(cfg, side, state, filled, spent, collected_qty, collected_gp):
    # The same lifecycle is present in the event log and the legacy account snapshot.
    at = NOW - 30
    events = []

    def add(kind, when, done, gross, **extra):
        e = offer_event(kind, 0, 0, side, A, 1000, 2, done, gross, **extra)
        events.append(e | {"t": when * 1000})

    add("placed", at - 3600, 0, 0)
    add(
        "fill",
        at - 3200,
        1,
        900 if side == "buy" else 1000,
        qty=1,
        gp=900 if side == "buy" else 1000,
    )
    add(
        "collected",
        at - 3100,
        1,
        900 if side == "buy" else 1000,
        items=[],
        qty=collected_qty,
        coins=collected_gp,
        collectedQty=collected_qty,
        collectedCoins=collected_gp,
    )
    if state == "SOLD":
        add("fill", at - 20, filled, spent, qty=1, gp=1000)
        add("completed", at - 20, filled, spent)
    elif state == "CANCELLED_BUY":
        add("cancelled", at - 20, filled, spent)
    save(cfg, {0: (state, A, 1000, 2, filled, spent)}, cash=1000, at=at - 2000, legacy=True)
    save(cfg, {0: (state, A, 1000, 2, filled, spent)}, cash=1000, at=at, legacy=True)
    with closing(db.account_connection(cfg)) as conn:
        assert ge_events.save(conn, batch(events, read_at=NOW * 1000), NOW)["dropped"] == 0


def test_collected_sale_proceeds_stay_out_of_the_two_checklist_budgets(setup):
    cfg, _ = setup
    arranged(cfg, "sell", "SOLD", 2, 2000, 0, 980)
    with closing(db.account_connection(cfg)) as conn:
        c = Cockpit(conn, NOW, cfg, {})
        assert c.board[0]["collect_gp"] == 980
        assert c.end_of_session["money"].amount == c.start_of_day["money"].amount == 1980


def test_collected_buy_price_improvement_stays_out_of_cancel_cash(setup):
    cfg, _ = setup
    arranged(cfg, "buy", "BUYING", 1, 900, 0, 100)
    with closing(db.account_connection(cfg)) as conn:
        c = Cockpit(conn, NOW, cfg, {})
        assert c.board[0]["action"] == "cancel"
        assert c.budget["freed"] == c.end_of_session["money"].freed == 1000


def test_cancelling_after_collecting_units_releases_the_listing_slot(setup):
    cfg, _ = setup
    arranged(cfg, "buy", "CANCELLED_BUY", 1, 900, 1, 0)
    with closing(db.account_connection(cfg)) as conn:
        c = Cockpit(conn, NOW, cfg, {})
        assert c.board[0]["collect_qty"] == 0
        assert c.end_of_session["money"].slots == c.start_of_day["money"].slots == 8


def test_active_cancel_releases_a_slot_after_all_bought_units_were_taken(setup):
    cfg, _ = setup
    arranged(cfg, "buy", "BUYING", 1, 900, 1, 100)
    with closing(db.account_connection(cfg)) as conn:
        c = Cockpit(conn, NOW, cfg, {})
        assert c.budget["amount"] == 2000 and c.budget["slots"] == 8


def test_legacy_snapshot_uses_only_collections_of_its_offer_known_by_its_timestamp(setup):
    cfg, _ = setup
    arranged(cfg, "sell", "SOLD", 2, 2000, 0, 980)
    at = NOW - 30
    later = offer_event(
        "collected",
        0,
        0,
        "sell",
        A,
        1000,
        2,
        2,
        2000,
        qty=0,
        coins=980,
        collectedQty=0,
        collectedCoins=1960,
        items=[],
    )
    later.update(state="SOLD", t=(at + 1) * 1000)
    with closing(db.account_connection(cfg)) as conn:
        ge_events.save(conn, batch([later], frm=0, read_at=NOW * 1000), NOW)
        assert Cockpit(conn, NOW, cfg, {}).board[0]["collect_gp"] == 980
        # A collection inside the snapshot's truncated second has ambiguous ordering.
        ge_events.save(conn, batch([later | {"t": at * 1000 + 10}], frm=0, read_at=NOW * 1000), NOW)
        assert Cockpit(conn, NOW, cfg, {}).board[0]["collect_gp"] is None


def test_missing_legacy_collection_evidence_counts_only_active_escrow(setup):
    cfg, _ = setup
    save(cfg, {0: ("BUYING", A, 1000, 2, 1, 900), 1: ("SOLD", A, 1000, 2, 2, 2000)}, legacy=True)
    with closing(db.account_connection(cfg)) as conn:
        c = Cockpit(conn, NOW, cfg, {})
        assert c.board[0]["cancel_cash"] == 1000
        assert c.board[1]["collect_gp"] is None
        assert c.end_of_session["money"].collect == 0


def test_snapshot_counters_are_authoritative_and_retries_keep_them(tmp_path):
    import copy

    import test_web_trade_log as t
    from store_fixture import seed_connection

    from ge_advisor import ge_bridge

    cfg = t.make_cfg(tmp_path / "market.db")
    with closing(seed_connection(cfg)) as conn:
        t.seed_market(conn)
    at = t.NOW - 30
    new = t.bridge_snapshot(at, {0: ("CANCELLED_SELL", t.WHIP, 1000, 10, 4, 4000)}, inventory=[])
    slot = new["slots"][0]
    slot.update(collected_qty=2, collected_gp=980)
    old = copy.deepcopy(new)
    del old["slots"][0]["collected_qty"], old["slots"][0]["collected_gp"]
    with closing(db.account_connection(cfg)) as conn:
        for payload in (old, new, old):
            ge_bridge.save(conn, payload, at)
        c = Cockpit(conn, t.NOW, cfg, {})
        row = c.board[0]
        assert c.end_of_session["money"].listing == c.start_of_day["money"].listing == 1
        assert row["collect_gp"] == 3 * 980
        assert row["collect_qty"] == 4  # six unsold, two already taken


def test_carried_and_uncollected_units_of_the_same_item_share_one_sell_slot(setup):
    cfg, held = setup
    held.append({"item_id": A})
    arranged(cfg, "buy", "BUYING", 1, 900, 0, 100)
    with closing(db.account_connection(cfg)) as conn:
        c = Cockpit(conn, NOW, cfg, {})
        assert c.budget["amount"] == 2000
        assert c.budget["slots"] == 7


def test_impossible_native_counters_do_not_release_cash_or_slots_or_reject_the_snapshot(setup):
    import test_web_trade_log as t

    from ge_advisor import ge_bridge

    cfg, _ = setup
    at = NOW - 30
    record = t.bridge_snapshot(
        at,
        {
            0: ("BUYING", A, 1000, 2, 1, 900),
            1: ("BUYING", A, 1000, 2, 1, 900),
            2: ("SELLING", A, 1000, 2, 1, 1000),
            3: ("SOLD", A, 1000, 2, 2, 2000),
        },
    )
    for idx, counters in enumerate([(2, 0), (0, 101), (1, 500), (0, 980)]):
        slot = record["slots"][idx]
        slot["collected_qty"], slot["collected_gp"] = counters
    with closing(db.account_connection(cfg)) as conn:
        ge_bridge.save(conn, record, at)
        first, second, third, good = Cockpit(conn, NOW, cfg, {}).board
        assert first["collected_gp"] is second["collected_gp"] is third["collected_gp"] is None
        assert first["listing_qty"] == second["listing_qty"] == 1
        assert first["cancel_cash"] == second["cancel_cash"] == 1000
        assert good["collect_gp"] == 980


def test_a_later_fill_cannot_make_an_impossible_legacy_collection_valid(setup):
    cfg, _ = setup
    arranged(cfg, "buy", "BUYING", 1, 900, 2, 0)
    at = NOW - 20
    # This new fill makes 2 collected look possible in the snapshot; the original
    # collection event had only one filled unit at the time it claimed two.
    later = offer_event("fill", 0, 0, "buy", A, 1000, 2, 2, 1800, qty=1, gp=900)
    later["t"] = (at - 1) * 1000
    save(cfg, {0: ("BUYING", A, 1000, 2, 2, 1800)}, at=at, legacy=True)
    with closing(db.account_connection(cfg)) as conn:
        ge_events.save(conn, batch([later], frm=0, read_at=NOW * 1000), NOW)
        row = Cockpit(conn, NOW, cfg, {}).board[0]
        assert row["collect_qty"] is row["collect_gp"] is None
        assert row["listing_qty"] == 2
