"""Synthetic sell offers exercise the same event parser and folds used in the dated snapshots."""

from contextlib import closing

import pytest
from test_policy_fill_labels import T, event, save

from ge_advisor import db
from ml.stack_completion_labels import offers

D = T + 7_200_000


@pytest.fixture
def conn():
    with closing(db.connect(":memory:")) as c:
        db.migrate(c)
        yield c


def sell(at, kind, done=0, **kwargs):
    base = event(at, kind, done, **kwargs)
    state = {"BUYING": "SELLING", "CANCELLED_BUY": "CANCELLED_SELL", "BOUGHT": "SOLD"}
    return base | {"side": "sell", "state": state[base["state"]]}


def label(conn, events, *, until=D + 20_000, place=None, skipped=0):
    save(
        conn,
        [place if place is not None else sell(T, "placed"), *events],
        until=until,
        skipped=skipped,
    )
    (r,) = offers(conn)
    return r


def scores(r):
    return (r["label"], r["completed"], r["cleared"])


@pytest.mark.parametrize(("clear_ms", "expected"), [(D, (1, 1, 1)), (D + 1, (0, 1, 0))])
def test_complete_and_clear_millisecond_deadline(conn, clear_ms, expected):
    row = label(
        conn,
        [sell(D - 20, "fill", 6, units=6), sell(D, "completed", 6), sell(clear_ms, "cleared", 6)],
    )
    assert scores(row) == expected
    assert row["placed_ms"] == T and row["placed_ts"] == T // 1000
    assert (row["item_id"], row["price"], row["total"], row["placement_time_known"]) == (
        900001,
        21,
        6,
        True,
    )


@pytest.mark.parametrize(("when", "expected"), [(D, (0, 1, 0)), (D + 1, (0, 0, 0))])
def test_exact_final_unit_does_not_need_later_completion_marker(conn, when, expected):
    row = label(
        conn,
        [
            sell(T + 1, "fill", 5, units=5),
            sell(when, "fill", 6, units=1),
            sell(D + 10, "completed", 6),
            sell(D + 50, "cleared", 6),
        ],
    )
    assert scores(row) == expected


def test_cancellation_is_joint_failure_even_when_slot_cleared_in_time(conn):
    row = label(
        conn,
        [
            sell(T + 10, "fill", 1, units=1),
            sell(T + 20, "cancelled", 1),
            sell(T + 50, "cleared", 1),
        ],
    )
    assert scores(row) == (0, 0, 1) and row["reason"] == "cancelled_with_leftovers"


def test_collecting_coins_does_not_establish_slot_was_cleared(conn):
    collected = sell(D - 1, "collected", 6) | {
        "qty": 0,
        "coins": 126,
        "collectedQty": 0,
        "collectedCoins": 126,
        "items": [],
    }
    row = label(conn, [sell(T + 10, "fill", 6, units=6), sell(T + 50, "completed", 6), collected])
    assert scores(row) == (None, 1, None)


@pytest.mark.parametrize(("since", "expected"), [(D - 10, (0, None, 0)), (D, (0, 0, 0))])
def test_final_offline_batch_waits_for_provable_lower_or_upper_bounds(conn, since, expected):
    row = label(
        conn,
        [
            sell(D + 1, "fill", 6, units=6, since=since),
            sell(D + 1, "completed", 6),
            sell(D + 50, "cleared", 6),
        ],
    )
    assert scores(row) == expected


@pytest.mark.parametrize(
    ("when", "since", "expected"),
    [(D, D - 10, (1, 1, 1)), (D + 1, D - 10, (None, 1, None)), (D + 1, D, (0, 1, 0))],
)
def test_offline_clear_has_its_own_interval(conn, when, since, expected):
    row = label(
        conn,
        [
            sell(D - 30, "fill", 6, units=6),
            sell(D - 20, "completed", 6),
            sell(when, "cleared", 6, since=since),
        ],
    )
    assert scores(row) == expected


def test_unobserved_disappearance_preserves_an_earlier_verified_full_sale(conn):
    row = label(
        conn,
        [
            sell(D - 5, "fill", 6, units=6),
            sell(D - 4, "completed", 6),
            sell(D + 200, "cleared", 6, since=D - 3) | {"unobserved": True},
        ],
    )
    assert scores(row) == (None, 1, None) and row["reason"] == "unobserved_offer"


def test_lossless_new_same_millisecond_offer_does_not_inherit_slot_clear(conn):
    save(
        conn,
        [
            sell(T, "placed"),
            sell(T + 10, "cancelled"),
            sell(T + 10, "cleared"),
            sell(T + 10, "placed"),
            sell(T + 100, "fill", 6, units=6),
        ],
        until=D + 20_000,
    )
    first, second = offers(conn)
    assert first["offer_id"] != second["offer_id"]
    assert scores(first) == (0, 0, 1) and scores(second) == (None, 1, None)


def test_counters_must_reconcile_for_every_event_not_only_in_total(conn):
    assert scores(
        label(
            conn,
            [
                sell(T + 10, "fill", 4, units=4),
                sell(T + 20, "fill", 6, units=2),
                sell(T + 50, "cleared", 6),
            ],
        )
    ) == (1, 1, 1)
    with conn:
        conn.execute("UPDATE event_fills SET qty=3")
    row = next(offers(conn))
    assert scores(row) == (None, None, None) and row["reason"] == "unreconciled_counter"


@pytest.mark.parametrize(
    ("skipped", "offline", "reason"),
    [
        (0, True, "placement_time_unknown"),
        (1, True, "skipped_feed"),
        (1, False, "skipped_feed"),
        (0, False, "immature"),
    ],
)
def test_maturity_coverage_and_placement_flags(conn, skipped, offline, reason):
    row = label(
        conn,
        [sell(T + 50, "cancelled"), sell(T + 100, "cleared")],
        until=T + 1000,
        place=sell(T, "placed") | {"offline": offline},
        skipped=skipped,
    )
    assert scores(row) == (None, None, None) and row["reason"] == reason
    assert row["placement_time_known"] is (not offline)


def test_fails_closed_on_thin_or_later_archive(conn):
    row = label(conn, [sell(T + 1000, "cancelled")])
    assert scores(row) == (0, 0, None)
    with pytest.raises(ValueError, match="earlier physical snapshot"):
        list(offers(conn, as_of=D // 1000))
    with conn:
        conn.execute("UPDATE event_ledger_state SET last_event_id=0")
    assert next(offers(conn))["reason"] == "coverage_unknown"
    with conn:
        conn.execute("DELETE FROM ge_bridge_event_cursor")
    assert next(offers(conn))["reason"] == "coverage_unknown"


def test_unknown_open_offer_and_post_epoch_sell_placements_only(conn):
    save(
        conn,
        [sell(T - 500, "baseline"), event(T - 3, "placed"), sell(T, "placed")],
        until=D + 20_000,
    )
    (row,) = offers(conn)
    assert scores(row) == (None, None, None) and row["reason"] == "timing_unknown"


def test_impossible_execution_after_cancel_never_labels_an_offer(conn):
    row = label(
        conn,
        [
            sell(T + 50, "cancelled"),
            sell(T + 100, "fill", 6, units=6),
            sell(T + 101, "completed", 6),
            sell(T + 200, "cleared", 6),
        ],
    )
    assert scores(row) == (None, None, None) and row["reason"] == "unreconciled_counter"


def test_detects_bad_offline_fill_provenance(conn):
    label(conn, [sell(D + 50, "fill", 6, units=6, since=D - 1), sell(D + 100, "cleared", 6)])
    with conn:
        conn.execute("UPDATE event_fills SET basis='exact'")
    assert next(offers(conn))["reason"] == "unreconciled_counter"
