"""Synthetic quantity counters through the public plugin ingest and offer fold."""

from contextlib import closing

import pytest
from test_policy_fill_labels import T, save
from test_stack_completion_labels import sell

from ge_advisor import db
from ml.owner_quantity_labels import HORIZON, offers

D = T + HORIZON * 1000


@pytest.fixture
def conn():
    with closing(db.connect(":memory:")) as c:
        db.migrate(c)
        yield c


def single(conn, events, *, until=D + 20_000, place=None, skipped=0):
    save(
        conn, [sell(T, "placed") if place is None else place, *events], until=until, skipped=skipped
    )
    (row,) = offers(conn)
    return row


def interval(row):
    return row["lower"], row["upper"]


def test_actual_cancel_freezes_partial_and_same_slot_relist_adds_nothing(conn):
    save(
        conn,
        [
            sell(T, "placed"),
            sell(T + 10, "fill", 2, units=2),
            sell(T + 20, "cancelled", 2),
            sell(T + 30, "cleared", 2),
            sell(T + 30, "placed"),
            sell(T + 40, "fill", 6, units=6),
            sell(T + 50, "completed", 6),
        ],
        until=T + 1000,
    )
    first, next_order = offers(conn)
    assert interval(first) == (2, 2) and first["cancelled_in_time"]
    assert interval(next_order) == (6, 6) and not next_order["cancelled"]
    assert not first["horizon_elapsed"] and not next_order["horizon_elapsed"]


@pytest.mark.parametrize(("clock", "expected"), [(D - 1, (3, 3)), (D, (3, 3)), (D + 1, (1, 1))])
def test_millisecond_boundary_and_immediate_execution(conn, clock, expected):
    row = single(
        conn,
        [sell(clock, "fill", 3, units=2), sell(D + 10, "cancelled", 3)],
        place=sell(T, "placed", 1),
    )
    assert interval(row) == expected


@pytest.mark.parametrize(("since", "expected"), [(D - 1, (1, 4)), (D, (1, 1))])
def test_offline_interval_and_later_cancellation_only_bound_observed_units(conn, since, expected):
    row = single(
        conn,
        [
            sell(T + 1, "fill", 1, units=1),
            sell(D + 3, "fill", 4, units=3, since=since),
            sell(D + 5, "cancelled", 4),
        ],
    )
    assert interval(row) == expected and row["cancelled"] and not row["cancelled_in_time"]


def test_one_counter_can_mix_exact_and_gap_increments(conn):
    row = single(
        conn,
        [
            sell(T + 10, "fill", 1, units=1),
            # 2 units in an unobserved interval, 1 exact after cutoff.
            sell(D + 1, "fill", 4, units=1),
            sell(D + 5, "cancelled", 4),
        ],
    )
    assert interval(row) == (1, 3)


def test_open_partial_remainder_is_unknown_even_with_elapsed_cursor(conn):
    row = single(conn, [sell(T + 1, "fill", 3, units=3)])
    assert row["horizon_elapsed"] and interval(row) == (3, 6)


def test_unobserved_disappearance_does_not_imply_final_counter(conn):
    row = single(
        conn,
        [
            sell(T + 1, "fill", 1, units=1),
            sell(D - 1, "cleared", 1, since=T + 1) | {"unobserved": True},
        ],
    )
    assert row["reason"] == "unobserved_offer" and interval(row) == (1, 6)


def test_nothing_after_cursor_contributes(conn):
    row = single(conn, [sell(T + 1, "fill", 2, units=2), sell(D + 1, "cancelled", 2)])
    assert interval(row) == (2, 2)
    with conn:
        conn.execute("UPDATE ge_bridge_event_cursor SET covered_to=?", (T // 1000 + 1,))
    row = next(offers(conn))
    assert row["reason"] == "immature_cursor" and interval(row) == (2, 6)
    assert not row["cancelled"]


@pytest.mark.parametrize(
    ("skipped", "placement", "why"),
    [
        (1, sell(T, "placed"), "skipped_feed"),
        (0, sell(T, "placed", since=T), "placement_time_unknown"),
    ],
)
def test_unknown_data_and_unconfirmed_timing_remain_unresolved(conn, skipped, placement, why):
    row = single(conn, [sell(T + 2, "cancelled")], skipped=skipped, place=placement)
    assert interval(row) == (0, 6) and row["reason"] == why


def test_reconciliation_and_training_as_of_guard(conn):
    single(conn, [sell(T + 2, "fill", 2, units=2), sell(T + 3, "cancelled", 2)])
    with pytest.raises(ValueError, match="earlier physical"):
        list(offers(conn, as_of=T // 1000))
    with conn:
        conn.execute("UPDATE event_fills SET qty=1")
    row = next(offers(conn))
    assert row["reason"] == "unreconciled_counter" and interval(row) == (0, 6)
