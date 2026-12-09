import re
from contextlib import closing

import pytest
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import db, ge_bridge, screener
from ge_advisor.config import Config
from ge_advisor.engine.model import Params
from ge_advisor.web import trade_log
from ge_advisor.web.app import create_app

NOW = 1794906013


def observation():
    slots = [
        {
            "slot": n,
            "state": "EMPTY",
            "item_id": 0,
            "price": 0,
            "qty": 0,
            "filled": 0,
            "spent": 0,
            "seen": True,
        }
        for n in range(8)
    ]
    slots[0] = {
        "slot": 0,
        "state": "BUYING",
        "item_id": 2,
        "price": 100,
        "qty": 10,
        "filled": 2,
        "spent": 200,
        "seen": True,
    }
    return {
        "saved_at": NOW - 10,
        "logged_in": True,
        "bank_seen": NOW - 20,
        "bank_loaded": True,
        "inventory_loaded": True,
        "ge_loaded": True,
        "bank_cash": 2000,
        "inventory_cash": 1000,
        "slots": slots,
    }


def test_snapshot_drives_cash_slots_and_blocks_duplicate_buy(tmp_path):
    cfg = Config(db_path=tmp_path / "test.db")
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        with closing(seed_connection(cfg)) as conn:
            db.upsert_items(conn, [(2, "Cannonball", True, 11000, None, None, None)], NOW)
        data = observation()
        url = "/integration/ge-bridge"
        assert client.post(url, json=data).status_code == 403
        assert client.post(url, json=data, headers={"HX-Request": "true"}).status_code == 200
        invalid = {**data, "slots": data["slots"][:-1]}
        assert client.post(url, json=invalid, headers={"HX-Request": "true"}).status_code == 422
        with closing(db.account_connection(cfg)) as conn:
            state = ge_bridge.load(conn, NOW)
            assert state["cash_known"] and state["slots_known"]
            context = trade_log.screen_context(conn, NOW, cfg)
            assert context.liquid == 1000 and context.bankroll == 1000
            assert screener.free_slots(conn, Params(), NOW) == 7
            assert screener.load_limit_used(conn, NOW)[2] == 11000
            assert not ge_bridge.load(conn, NOW + 181)["slots_known"]
            stale_context = trade_log.screen_context(conn, NOW + 181, cfg)
            assert stale_context.liquid == 0
        page = client.get("/flip").text
        # The plan sizes from the carried coins and the slots GE Bridge shows empty.
        assert re.search(r'data-budget-source="live" data-budget="1000" data-slots="7"', page)
        # Logged in and fresh: the game fact shows the age of the observed inventory and slots.
        assert re.search(
            r'<span class="dot" aria-hidden="true"></span><span class="k">Game</span>'
            r'<span class="v" data-since="\d+">\d+ s</span>',
            page,
        )


def test_active_buy_with_unknown_limit_blocks_another_recommendation(tmp_path):
    cfg = Config(db_path=tmp_path / "unknown-limit.db")
    with closing(seed_connection(cfg)) as conn:
        db.migrate(conn)
        db.upsert_items(conn, [(2, "Unknown limit", True, None, None, None, None)], NOW)
        ge_bridge.save(conn, observation(), NOW)
        assert screener.active_buy_items(conn, NOW) == frozenset({2})
        # Stale or logged out, the buy is still in its slot as far as anything can tell.
        assert screener.active_buy_items(conn, NOW + 181) == frozenset({2})


@pytest.mark.parametrize(
    "state,filled,held",
    [
        ("BOUGHT", 10, True),
        ("CANCELLED_BUY", 2, True),
        ("CANCELLED_BUY", 0, False),
        ("SELLING", 2, True),
        ("CANCELLED_SELL", 2, True),
        ("SOLD", 10, False),
        ("CANCELLED_SELL", 10, False),
    ],
)
def test_observed_inventory_blocks_new_exposure_fresh_or_last_seen(tmp_path, state, filled, held):
    with closing(db.connect(tmp_path / "inventory.db")) as conn:
        db.migrate(conn)
        data = observation()
        data["slots"][0].update(state=state, filled=filled)
        ge_bridge.save(conn, data, NOW)
        assert screener.held_item_ids(conn, NOW) == (frozenset({2}) if held else frozenset())
        assert screener.held_item_ids(conn, NOW + 181) == (frozenset({2}) if held else frozenset())


def test_partial_snapshot_preserves_positive_evidence_without_trusting_unseen_slots(tmp_path):
    with closing(db.connect(tmp_path / "partial.db")) as conn:
        db.migrate(conn)
        db.upsert_items(conn, [(2, "Cannonball", True, 11000, None, None, None)], NOW)
        data = observation()
        data["slots"][1].update(state="SELLING", item_id=3, qty=10, filled=2)
        data["slots"][2].update(state="BOUGHT", item_id=4, qty=10, filled=10, seen=False)
        data["slots"][3].update(state="BUYING", item_id=5, qty=10, seen=False)
        ge_bridge.save(conn, data, NOW)
        assert not ge_bridge.load(conn, NOW)["slots_known"]
        assert screener.active_buy_items(conn, NOW) == frozenset({2})
        assert screener.load_limit_used(conn, NOW) == {2: 11000}
        assert screener.held_item_ids(conn, NOW) == frozenset({3})
        assert screener.free_slots(conn, Params(), NOW) == 6
        # Stale, the last observation still says what is in the seen slots (offers keep trading
        # while logged out); the unseen ones stay unknown.
        assert screener.free_slots(conn, Params(), NOW + 181) == 6
        assert screener.active_buy_items(conn, NOW + 181) == frozenset({2})
        assert screener.held_item_ids(conn, NOW + 181) == frozenset({3})


@pytest.fixture
def bridge_conn(tmp_path):
    with closing(db.connect(tmp_path / "ordering.db")) as conn:
        db.migrate(conn)
        db.upsert_items(conn, [(2, "Cannonball", True, 11000, None, None, None)], NOW)
        yield conn


def test_a_game_pc_clock_running_ahead_still_reads_as_fresh(bridge_conn):
    # Streamed within a second of being written, from a PC whose clock runs 2 s ahead.
    conn = bridge_conn
    ge_bridge.save(conn, observation() | {"saved_at": NOW + 2, "bank_seen": NOW + 2}, NOW)
    state = ge_bridge.load(conn, NOW)
    assert state["fresh"] and state["cash_known"] and state["bank_cash_known"]
    assert not ge_bridge.load(conn, NOW + 2 + ge_bridge.MAX_AGE + 1)["fresh"]
    with pytest.raises(ValueError, match="future"):
        ge_bridge.save(conn, observation() | {"saved_at": NOW + 61}, NOW)


def test_bridge_post_accepts_an_occupied_slot_reported_without_a_price(tmp_path):
    cfg = Config(db_path=tmp_path / "priceless.db")
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        data = observation()
        data["slots"][1].update(state="SELLING", item_id=3, qty=10, filled=2)
        response = client.post("/integration/ge-bridge", json=data, headers={"HX-Request": "true"})
        assert response.status_code == 200
        with closing(db.account_connection(cfg)) as conn:
            # The snapshot still drives slots and holdings; only lifecycle history skips the slot.
            assert screener.free_slots(conn, Params(), NOW) == 6
            assert screener.held_item_ids(conn, NOW) == frozenset({3})
            history = conn.execute("SELECT slot_index, item_id, limit_price FROM offer_lifecycles")
            assert [tuple(row) for row in history] == [(0, 2, 100)]


def test_priceless_offer_neither_ends_nor_brackets_a_lifecycle(bridge_conn):
    conn = bridge_conn

    def lifecycles():
        return [
            tuple(row)
            for row in conn.execute(
                "SELECT slot_index, state, filled_qty, opened_min_ts, last_observed_ts, "
                "open_quality FROM offer_lifecycles ORDER BY slot_index"
            )
        ]

    ge_bridge.save(conn, observation(), NOW)
    priceless = observation() | {"saved_at": NOW + 50}
    priceless["slots"][0]["price"] = 0
    priceless["slots"][1].update(state="BUYING", item_id=3, qty=5)
    ge_bridge.save(conn, priceless, NOW + 60)
    assert lifecycles() == [(0, "OPEN", 2, NOW - 10, NOW - 10, "FIRST_SEEN")]

    priced = observation() | {"saved_at": NOW + 110}
    priced["slots"][0].update(filled=5, spent=500)
    priced["slots"][1].update(state="BUYING", item_id=3, price=40, qty=5)
    ge_bridge.save(conn, priced, NOW + 120)
    # The priceless sighting is not evidence that slot 1's offer opened after it, but the
    # empty slot seen before it still is.
    assert lifecycles() == [
        (0, "OPEN", 5, NOW - 10, NOW + 110, "FIRST_SEEN"),
        (1, "OPEN", 0, NOW - 10, NOW + 110, "BRACKETED"),
    ]
    # The resumed fill is bounded by the last priced observation of slot 0.
    fills = conn.execute(
        "SELECT qty_delta, interval_low_ts, interval_high_ts FROM offer_fill_events"
    )
    assert [tuple(row) for row in fills] == [(3, NOW - 10, NOW + 110)]


def inventory_snapshot(at, inventory=None):
    data = observation() | {"saved_at": at}
    if inventory is not None:
        data["inventory"] = [{"item_id": i, "qty": q} for i, q in inventory]
    return data


def test_payloads_with_and_without_carried_items_are_accepted(bridge_conn):
    ge_bridge.save(bridge_conn, inventory_snapshot(NOW - 10), NOW)  # today's forwarder
    assert "inventory" not in ge_bridge.load(bridge_conn, NOW)
    ge_bridge.save(bridge_conn, inventory_snapshot(NOW + 50, [(4151, 3), (13442, 7)]), NOW + 60)
    state = ge_bridge.load(bridge_conn, NOW + 60)
    assert state["inventory_known"] and state["inventory"][1] == {"item_id": 13442, "qty": 7}
    assert not ge_bridge.load(bridge_conn, NOW + 60 + ge_bridge.MAX_AGE + 1)["inventory_known"]


@pytest.mark.parametrize(
    "inventory",
    [
        {"item_id": 4151, "qty": 1},
        [{"item_id": 4151, "qty": 1}] * 2,
        [{"item_id": i, "qty": 1} for i in range(1, 30)],
        [{"item_id": 4151, "qty": 0}],
        [{"item_id": 4151, "qty": True}],
        [{"item_id": 4151, "qty": 1.0}],
        [{"item_id": 4151, "qty": 2**31}],
        [{"item_id": -1, "qty": 1}],
        [{"item_id": 4151, "qty": 1, "note": "x"}],
        [{"item_id": 4151, "qty": 1, "name": 5}],
        [{"item_id": 4151, "qty": 1, "name": "x" * 101}],
        [[4151, 1]],
    ],
)
def test_malformed_carried_items_reject_the_whole_snapshot(bridge_conn, inventory):
    payload = observation() | {"inventory": inventory}
    with pytest.raises(ValueError, match="inventory"):
        ge_bridge.save(bridge_conn, payload, NOW)
    assert ge_bridge.load(bridge_conn, NOW) is None


def test_carried_items_may_carry_the_item_name(bridge_conn):
    inventory = [{"item_id": 4152, "qty": 3, "name": "Abyssal whip"}]
    ge_bridge.save(bridge_conn, observation() | {"inventory": inventory}, NOW)
    assert ge_bridge.load(bridge_conn, NOW)["inventory"] == inventory


def test_absurd_slot_values_are_rejected_before_any_arithmetic(tmp_path):
    # A price x quantity product beyond 64 bits would overflow a STRICT INTEGER column.
    with closing(db.connect(tmp_path / "test.db")) as conn:
        db.migrate(conn)
        for field, value in (("price", 2**31), ("qty", 2**31), ("spent", 2**62 + 1)):
            data = observation()
            data["slots"][0][field] = value
            with pytest.raises(ValueError, match="invalid GE slot value"):
                ge_bridge.save(conn, data, NOW)
