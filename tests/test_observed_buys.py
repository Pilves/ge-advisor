"""Persistent buy-limit observations never invent fills or alter recorded cash."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from ge_advisor import db, ge_bridge
from ge_advisor.observed_buys import WINDOW

NOW = 1_794_906_000


def snapshot(at=NOW, *, filled=2, state="BUYING", **changes):
    slots = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    slots[0].update(
        state=state, item_id=2, price=100, qty=10, filled=filled, spent=filled * 100, **changes
    )
    return dict(
        saved_at=at,
        logged_in=True,
        bank_seen=at,
        bank_loaded=True,
        inventory_loaded=True,
        ge_loaded=True,
        bank_cash=0,
        inventory_cash=1000,
        slots=slots,
    )


def empty(at):
    data = snapshot(at)
    data["slots"][0] = data["slots"][1] | {"slot": 0}
    return data


def rows(conn, table):
    return [dict(r) for r in conn.execute(f"SELECT * FROM {table}")]


def observations(conn, at=NOW):
    return ge_bridge.buy_observations(conn, at)


@pytest.fixture
def conn(tmp_path):
    with closing(db.connect(tmp_path / "observed.db")) as connection:
        db.migrate(connection)
        yield connection


def test_partial_deltas_survive_collection_and_expire_independently(conn):
    for offset, filled, state in (
        (0, 2, "BUYING"),
        (60, 2, "BUYING"),
        (120, 5, "BUYING"),
        (180, 10, "BOUGHT"),
    ):
        ge_bridge.save(conn, snapshot(NOW + offset, filled=filled, state=state), NOW + offset)
    ge_bridge.save(conn, empty(NOW + 240), NOW + 240)
    usage = observations(conn, NOW + 240)
    assert [r["qty"] for r in usage] == [2, 3, 5]
    assert [r["expires_at"] for r in usage] == [
        NOW + WINDOW,
        NOW + 120 + WINDOW,
        NOW + 180 + WINDOW,
    ]
    assert {r["episode"] for r in usage} == {1}
    assert [r["basis"] for r in usage] == ["first_observation", "fill_increase", "fill_increase"]
    assert [r["qty"] for r in observations(conn, NOW + WINDOW)] == [3, 5]
    assert [r["qty"] for r in observations(conn, NOW + 120 + WINDOW)] == [5]
    assert observations(conn, NOW + 180 + WINDOW) == []
    assert all(rows(conn, table) == [] for table in ("offers", "fills", "cash_events"))


def test_identical_heartbeats_and_new_unchanged_observations_do_not_extend_expiry(conn):
    data = snapshot()
    ge_bridge.save(conn, data, NOW)
    original = observations(conn)
    for at in (NOW + 60, NOW + 120):
        ge_bridge.save(conn, data, at)
        assert observations(conn, at) == original
    for at in range(NOW + 180, NOW + WINDOW + 61, 60):
        ge_bridge.save(conn, snapshot(at), at)
    assert observations(conn, NOW + WINDOW) == []
    assert len(rows(conn, "ge_bridge_buy_observations")) == 1


def test_delayed_first_detection_and_future_source_skew_have_safe_expiry(conn):
    ge_bridge.save(conn, snapshot(), NOW + 500)
    usage = observations(conn, NOW + 500)
    assert usage[0]["source_at"] == NOW
    assert usage[0]["detected_at"] == NOW + 500
    assert usage[0]["expires_at"] == NOW + 500 + WINDOW
    assert observations(conn, NOW + 499) == []
    data = snapshot(NOW + 560, filled=5)
    ge_bridge.save(conn, data, NOW + 500)
    # The +60 s source skew is accepted and blocks capacity immediately, with later expiry.
    current = observations(conn, NOW + 500)
    assert [r["qty"] for r in current] == [
        2,
        5,
    ]  # Observation gap establishes an uncertain baseline.
    assert current[-1]["expires_at"] == NOW + 560 + WINDOW
    before = list(conn.iterdump())
    with pytest.raises(ValueError, match="future"):
        ge_bridge.save(conn, snapshot(NOW + 561), NOW + 500)
    assert list(conn.iterdump()) == before


@pytest.mark.parametrize("now", [-1, True, 1.5, 2**63 - 1])
def test_invalid_detection_clock_cannot_create_usage(conn, now):
    with pytest.raises(ValueError, match="detection time"):
        ge_bridge.save(conn, snapshot(), now)
    assert observations(conn) == []


def test_replayed_older_and_conflicting_same_second_snapshots_cannot_advance_state(conn):
    ge_bridge.save(conn, snapshot(), NOW)
    before = list(conn.iterdump())
    for data in (snapshot(NOW - 1, filled=8), snapshot(filled=8), empty(NOW)):
        with pytest.raises(ValueError, match="older|conflicting"):
            ge_bridge.save(conn, data, NOW + 1)
        assert list(conn.iterdump()) == before
    reordered = snapshot()
    reordered["slots"].reverse()
    ge_bridge.save(conn, reordered, NOW + 2)
    assert len(observations(conn, NOW + 2)) == 1
    assert ge_bridge.load(conn, NOW + 2)["checked_at"] == NOW + 2


@pytest.mark.parametrize("missing", ["logged_in", "ge_loaded", "seen"])
def test_untrusted_slots_neither_create_nor_erase_usage(conn, missing):
    data = snapshot(filled=5)
    if missing == "seen":
        data["slots"][0]["seen"] = False
    else:
        data[missing] = False
    ge_bridge.save(conn, data, NOW)
    assert observations(conn) == []
    ge_bridge.save(conn, snapshot(NOW + 1, filled=5), NOW + 1)
    assert [r["qty"] for r in observations(conn, NOW + 1)] == [5]
    data = empty(NOW + 2)
    if missing == "seen":
        data["slots"][0]["seen"] = False
    else:
        data[missing] = False
    ge_bridge.save(conn, data, NOW + 2)
    assert [r["qty"] for r in observations(conn, NOW + 200)] == [5]
    assert rows(conn, "ge_bridge_buy_slots")[0]["state"] == "BUYING"


@pytest.mark.parametrize(
    "previous_state,changes,basis,amount",
    [
        ("BUYING", {"price": 101}, "new_offer", 5),
        ("BUYING", {"qty": 20}, "new_offer", 5),
        ("BUYING", {"item_id": 3}, "new_offer", 5),
        ("BUYING", {"filled": 3, "spent": 300}, "uncertain_baseline", 3),
        ("BUYING", {"spent": 400}, "uncertain_baseline", 5),
        ("BOUGHT", {}, "new_offer", 5),
        ("CANCELLED_BUY", {}, "new_offer", 5),
    ],
)
def test_changed_offer_or_regressed_counters_start_a_new_local_episode(
    conn, previous_state, changes, basis, amount
):
    ge_bridge.save(conn, snapshot(filled=5, state=previous_state), NOW)
    data = snapshot(NOW + 60, filled=5)
    data["slots"][0].update(changes)
    ge_bridge.save(conn, data, NOW + 60)
    usage = observations(conn, NOW + 60)
    assert [r["qty"] for r in usage] == [5, amount]
    assert usage[-1]["episode"] == 2 and usage[-1]["basis"] == basis


def test_cancel_collect_and_reuse_same_slot_never_release_completed_buys(conn):
    ge_bridge.save(conn, snapshot(filled=5), NOW)
    ge_bridge.save(conn, snapshot(NOW + 1, filled=5, state="CANCELLED_BUY"), NOW + 1)
    ge_bridge.save(conn, empty(NOW + 2), NOW + 2)
    ge_bridge.save(conn, snapshot(NOW + 3, filled=5), NOW + 3)
    usage = observations(conn, NOW + 3)
    assert [r["qty"] for r in usage] == [5, 5]
    assert [r["episode"] for r in usage] == [1, 2]
    ge_bridge.save(conn, snapshot(NOW + 4, filled=10, state="SOLD"), NOW + 4)
    assert observations(conn, NOW + 4) == usage


def test_observation_gap_rebaselines_in_full_once_and_marks_possible_overlap(conn):
    ge_bridge.save(conn, snapshot(filled=5), NOW)
    ge_bridge.save(conn, snapshot(NOW + ge_bridge.MAX_AGE, filled=5), NOW + ge_bridge.MAX_AGE)
    assert len(observations(conn, NOW + ge_bridge.MAX_AGE)) == 1
    later = NOW + 2 * ge_bridge.MAX_AGE + 1
    ge_bridge.save(conn, snapshot(later, filled=5), later)
    usage = observations(conn, later)
    assert [r["qty"] for r in usage] == [5, 5]
    assert usage[-1]["basis"] == "uncertain_baseline" and usage[-1]["uncertain"]
    ge_bridge.save(conn, snapshot(later + 1, filled=5), later + 1)
    assert observations(conn, later + 1) == usage


def seed_old_snapshot(conn, data, checked):
    with conn:
        conn.execute(
            "INSERT INTO ge_bridge_snapshot VALUES (1, ?, ?, ?)",
            (data["saved_at"], checked, json.dumps(data)),
        )


def test_existing_snapshot_is_seeded_before_first_post_upgrade_collection(conn):
    seed_old_snapshot(conn, snapshot(filled=10, state="BOUGHT"), NOW + 90)
    ge_bridge.save(conn, empty(NOW + 120), NOW + 120)
    usage = observations(conn, NOW + 120)
    assert len(usage) == 1 and usage[0]["qty"] == 10
    assert usage[0]["detected_at"] == NOW + 90
    assert usage[0]["expires_at"] == NOW + 90 + WINDOW
    assert observations(conn, NOW + 90 + WINDOW) == []


def test_seeded_old_snapshot_and_gap_baseline_keep_explicit_possible_duplicate_evidence(conn):
    seed_old_snapshot(conn, snapshot(filled=10, state="BOUGHT"), NOW + 10)
    ge_bridge.save(conn, snapshot(NOW + 300, filled=10, state="BOUGHT"), NOW + 300)
    usage = observations(conn, NOW + 300)
    assert [r["qty"] for r in usage] == [10, 10]
    assert [r["basis"] for r in usage] == ["first_observation", "uncertain_baseline"]
    ge_bridge.save(conn, snapshot(NOW + 301, filled=10, state="BOUGHT"), NOW + 301)
    assert observations(conn, NOW + 301) == usage


def test_cooldown_survives_connection_restart_and_expiry_is_half_open(tmp_path):
    path = tmp_path / "restart.db"
    with closing(db.connect(path)) as conn:
        db.migrate(conn)
        ge_bridge.save(conn, snapshot(filled=10, state="BOUGHT"), NOW)
    with closing(db.connect(path)) as conn:
        assert [r["qty"] for r in observations(conn, NOW + WINDOW - 1)] == [10]
        assert observations(conn, NOW + WINDOW) == []


@pytest.mark.parametrize("trusted", [True, False])
def test_migration_seeds_existing_trusted_usage_immediately_without_later_double_seed(
    tmp_path, trusted
):
    path = tmp_path / "upgrade.db"
    with closing(db.connect(path)) as conn:
        for number, entry in db._pending(conn):
            if number <= 19:
                conn.executescript(
                    f"BEGIN IMMEDIATE;\n{entry.read_text()}\nPRAGMA user_version={number};\nCOMMIT;"
                )
        data = snapshot(filled=10, state="BOUGHT")
        data["slots"][0]["seen"] = trusted
        seed_old_snapshot(conn, data, NOW + 30)
        db.migrate(conn)
        assert [r["qty"] for r in observations(conn, NOW + 30)] == ([10] if trusted else [])
    with closing(db.connect(path)) as conn:
        before = observations(conn, NOW + 30)
        ge_bridge.save(conn, data, NOW + 60)
        ge_bridge.save(conn, empty(NOW + 90), NOW + 90)
        assert observations(conn, NOW + 90) == before
        if trusted:
            assert before[0]["expires_at"] == NOW + 30 + WINDOW
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def migrate_through(conn, last):
    for number, entry in db._pending(conn):
        if number <= last:
            conn.executescript(
                f"BEGIN IMMEDIATE;\n{entry.read_text()}\nPRAGMA user_version={number};\nCOMMIT;"
            )


def test_migration_forgets_buy_costs_backfilled_from_a_later_slot_occupant(tmp_path):
    with closing(db.connect(tmp_path / "cost.db")) as conn:
        migrate_through(conn, 20)
        with conn:
            # A Rune dart buy from episode 1; the slot now holds a Lightbearer sell, same episode.
            conn.execute(
                "INSERT INTO ge_bridge_buy_observations (slot, episode, item_id, qty, source_at, "
                "detected_at, expires_at, basis) VALUES (0, 1, 811, 100, ?, ?, ?, 'fill_increase')",
                (NOW, NOW, NOW + WINDOW),
            )
            conn.execute(
                "INSERT INTO ge_bridge_buy_slots VALUES "
                "(0, 1, 'SELLING', 25975, 2817622, 1, 1, 2817622, ?, ?)",
                (NOW + 60, NOW + 60),
            )
        migrate_through(conn, 21)
        cost = "SELECT unit_cost FROM ge_bridge_buy_observations ORDER BY id"
        assert [r[0] for r in conn.execute(cost)] == [2817622]  # the 0021 misattribution
        assert db.migrate(conn) >= 23
        assert [r[0] for r in conn.execute(cost)] == [0]
        assert [r["qty"] for r in observations(conn, NOW)] == [100]
        # A buy recorded after the upgrade still gets its own cost, not the sell's.
        ge_bridge.save(conn, snapshot(NOW + 120, filled=4), NOW + 120)
        assert [r[0] for r in conn.execute(cost)] == [0, 100]


def test_unit_cost_comes_from_this_offers_spent_counter_only(conn):
    def save(at, **slot):
        data = snapshot(at)
        data["slots"][0].update(slot)
        ge_bridge.save(conn, data, at)

    save(NOW, filled=2, spent=200)  # first observation: cumulative spent / filled
    save(NOW + 60, filled=5, spent=485)  # 3 more for 285
    save(NOW + 120, filled=7, spent=680)  # 2 more for 195, half rounds up
    save(NOW + 180, filled=8, spent=680)  # no spent change: the limit is only a bound, unknown
    # The slot is reused for a large sell of another item, then for a new buy.
    save(NOW + 240, state="SELLING", item_id=25975, price=2817622, qty=1, filled=1, spent=2817622)
    save(NOW + 300, item_id=3, price=40, qty=10, filled=4, spent=150)
    save(NOW + 360, filled=0, spent=0, price=0, state="EMPTY", item_id=0, qty=0)
    save(NOW + 420, price=0, filled=3, spent=0)  # no limit price and no spent: unknown
    usage = observations(conn, NOW + 420)
    assert [(r["item_id"], r["qty"], r["unit_cost"]) for r in usage] == [
        (2, 2, 100),
        (2, 3, 95),
        (2, 2, 98),
        (2, 1, 0),
        (3, 4, 38),
        (2, 3, 0),
    ]
    assert [r["basis"] for r in usage][-2:] == ["new_offer", "new_offer"]


def test_spend_beyond_the_limit_is_not_a_buy_cost(conn):
    ge_bridge.save(conn, snapshot(filled=2), NOW)
    data = snapshot(NOW + 60, filled=3)
    data["slots"][0]["spent"] = 400  # 200 more for one unit with a 100 gp limit
    ge_bridge.save(conn, data, NOW + 60)
    assert [r["unit_cost"] for r in observations(conn, NOW + 60)] == [100, 0]


def test_a_priceless_sighting_neither_restarts_the_offer_nor_counts_its_fills_again(conn):
    ge_bridge.save(conn, snapshot(filled=2), NOW)
    priceless = snapshot(NOW + 60, filled=2)
    priceless["slots"][0]["price"] = 0
    ge_bridge.save(conn, priceless, NOW + 60)
    ge_bridge.save(conn, snapshot(NOW + 120, filled=3), NOW + 120)
    usage = observations(conn, NOW + 120)
    assert [(r["qty"], r["unit_cost"], r["episode"]) for r in usage] == [(2, 100, 1), (1, 100, 1)]
    assert rows(conn, "ge_bridge_buy_slots")[0]["price"] == 100


def test_invalid_state_shape_is_rejected_without_changing_snapshot_or_usage(conn):
    data = snapshot()
    data["slots"][0]["state"] = ["BUYING"]
    with pytest.raises(ValueError, match="slot state"):
        ge_bridge.save(conn, data, NOW)
    assert observations(conn) == []
    assert rows(conn, "ge_bridge_snapshot") == []


@pytest.mark.parametrize("failure", ["second_usage", "latest_snapshot"])
def test_slot_state_usage_and_latest_snapshot_roll_back_together(conn, failure):
    ge_bridge.save(conn, empty(NOW), NOW)
    data = snapshot(NOW + 60, filled=5)
    data["slots"][1] = data["slots"][0] | {"slot": 1, "item_id": 3}
    before = list(conn.iterdump())
    if failure == "second_usage":
        trigger = "BEFORE INSERT ON ge_bridge_buy_observations WHEN new.item_id=3"
    else:
        trigger = "BEFORE UPDATE ON ge_bridge_snapshot"
    conn.executescript(
        f"CREATE TRIGGER deny_write {trigger} BEGIN SELECT RAISE(ABORT, 'injected'); END;"
    )
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        ge_bridge.save(conn, data, NOW + 60)
    assert not conn.in_transaction
    conn.execute("DROP TRIGGER deny_write")
    assert list(conn.iterdump()) == before


def test_concurrent_identical_first_snapshots_create_one_usage_event(tmp_path):
    path = tmp_path / "concurrent.db"
    with closing(db.connect(path)) as conn:
        db.migrate(conn)
    barrier = Barrier(2)

    def send(_):
        with closing(db.connect(path)) as conn:
            barrier.wait()
            ge_bridge.save(conn, snapshot(filled=10, state="BOUGHT"), NOW)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(send, range(2)))
    with closing(db.connect(path)) as conn:
        assert [r["qty"] for r in observations(conn)] == [10]
        assert len(rows(conn, "ge_bridge_buy_slots")) == 8
