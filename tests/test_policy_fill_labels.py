"""Synthetic lifecycles through the real event fold. No external or account data."""

from contextlib import closing

import pytest

from ge_advisor import db, ge_events
from ml.policy_fill.labels import offers

T = 1_800_000_000_123
H = T + 300_000


@pytest.fixture
def conn():
    with closing(db.connect(":memory:")) as c:
        db.migrate(c)
        yield c


def mark(t, kind):
    return {"t": t, "type": kind}


def event(t, kind, done=0, *, units=None, since=None, item=900001, qty=6):
    result = {
        "t": t,
        "type": kind,
        "slot": 0,
        "side": "buy",
        "itemId": item,
        "price": 21,
        "total": qty,
        "done": done,
        "spent": 21 * done,
        "state": {
            "cancelled": "CANCELLED_BUY",
            "completed": "BOUGHT",
            "cleared": "CANCELLED_BUY",
        }.get(kind, "BUYING"),
    }
    if units is not None:
        result.update(qty=units, gp=units * 21)
    if since is not None:
        result.update(offline=True, since=since)
    return result


def save(c, rows, *, until=H + 30_000, skipped=0):
    current = ge_events.cursor(c)
    payload = {
        "from": current["offset"],
        "to": current["offset"] + 100 * len(rows),
        "anchor": "cd" * 32,
        "read_at": until,
        "events": rows,
        "skipped": skipped,
        "eof": True,
    }
    ge_events.save(c, payload, (until + 999) // 1000)


def one(c, rows, **kwargs):
    save(c, [mark(T - 1_000, "login"), event(T, "placed"), *rows], **kwargs)
    (row,) = offers(c)
    return row["label"], row["reason"]


@pytest.mark.parametrize(("when", "expected"), [(H, 1), (H + 1, 0)])
def test_exact_fill_uses_the_millisecond_horizon(conn, when, expected):
    assert (
        one(conn, [event(when, "fill", 1, units=1), event(H + 2_000, "cancelled", 1)])[0]
        == expected
    )


@pytest.mark.parametrize(
    ("lo", "hi", "want"),
    [
        (H - 100, H, (1, "bounded_fill")),
        (H - 1, H + 1, (None, "straddling_fill")),
        (H, H + 1, (0, "terminal_counter")),
    ],
)
def test_offline_endpoints_and_terminal_deduplication(conn, lo, hi, want):
    # Two terminal signals for one offer. A straddling fill stays unknown even after cancellation.
    assert (
        one(
            conn,
            [
                mark(T + 1_000, "logout"),
                mark(hi, "login"),
                event(hi, "fill", 1, units=1, since=lo),
                event(hi + 1, "cancelled", 1),
                event(hi + 2, "cleared", 1),
            ],
        )
        == want
    )


@pytest.mark.parametrize(
    ("when", "want"), [(H - 1, (1, "bounded_fill")), (H + 1, (None, "straddling_fill"))]
)
def test_counter_gap_uses_latest_bound(conn, when, want):
    assert one(conn, [event(when, "cancelled", 1), event(when + 1, "cleared", 1)]) == want


def test_unknown_logout_can_be_resolved_by_a_later_zero_counter(conn):
    assert one(conn, [mark(T + 1_000, "logout")]) == (None, "observation_ended")
    save(
        conn,
        [mark(H + 31_000, "login"), event(H + 32_000, "cancelled")],
        until=H + 40_000,
    )
    assert [(r["label"], r["reason"]) for r in offers(conn)] == [(0, "cancelled_unfilled")]


def test_cancelled_zero_and_next_slot_occupant_are_separate_offers(conn):
    save(
        conn,
        [
            mark(T - 1_000, "login"),
            event(T, "placed"),
            event(T + 500, "cancelled"),
            event(T + 1_000, "cleared"),
            event(T + 1_100, "placed", item=900002),
            event(T + 1_300, "fill", 1, units=1, item=900002),
        ],
    )
    (first, second) = offers(conn)
    assert (first["label"], second["label"]) == (0, 1)
    assert first["offer_id"] != second["offer_id"]


def test_disappearing_offer_cannot_supply_a_negative(conn):
    assert one(conn, [event(H + 1_000, "cleared") | {"unobserved": True}]) == (
        None,
        "unobserved_offer",
    )


def test_undamaged_observation_through_horizon_and_no_fills(conn):
    assert one(conn, []) == (0, "observed_window")


@pytest.mark.parametrize(
    ("rows", "want"),
    [
        ([], (None, "skipped_feed")),
        ([event(T + 1_000, "fill", 1, units=1)], (1, "exact_fill")),
    ],
)
def test_skipped_log_never_manufactures_a_zero_and_always_sets_flag(conn, rows, want):
    assert one(conn, rows, skipped=1) == want
    assert next(offers(conn))["skipped_feed"] is True


def test_maturity_filter_is_uniform_even_for_an_immediate_fill(conn):
    assert one(conn, [event(T + 100, "fill", 1, units=1)], until=H - 1) == (
        None,
        "immature",
    )


def test_as_of_rejects_hindsight_from_a_later_database(conn):
    assert one(conn, [event(T + 1_000, "cancelled")]) == (0, "cancelled_unfilled")
    with pytest.raises(ValueError, match="earlier snapshot"):
        list(offers(conn, as_of=H // 1000))
    wall = (H + 30_000 + 999) // 1000
    r = next(offers(conn, as_of=wall))
    assert r["available_at"] <= wall and r["placed_received_at"] <= wall
    assert set(r) == {
        "offer_id",
        "item_id",
        "placed_ts",
        "price",
        "total",
        "label",
        "reason",
        "available_at",
        "placed_received_at",
        "skipped_feed",
    }


def test_incomplete_terminal_counter_does_not_override_a_missing_purchase(conn):
    assert one(conn, [event(H - 1, "fill", 2, units=2), event(H + 2_000, "cancelled", 2)]) == (
        1,
        "exact_fill",
    )
    with conn:
        conn.execute("DELETE FROM event_fills")
    row = next(offers(conn))
    assert (row["label"], row["reason"]) == (None, "unreconciled_counter")


def test_no_cursor_or_unfolded_history_is_never_a_negative(conn):
    assert one(conn, []) == (0, "observed_window")
    with conn:
        conn.execute("UPDATE event_ledger_state SET last_event_id=0")
    assert next(offers(conn))["reason"] == "coverage_unknown"
    with conn:
        conn.execute("DELETE FROM ge_bridge_event_cursor")
    assert next(offers(conn))["reason"] == "coverage_unknown"


def test_sell_offer_labels_use_the_correct_slot_and_fill_side(conn):
    def sell(row):
        return row | {
            "side": "sell",
            "slot": 1,
            "state": {"BUYING": "SELLING", "CANCELLED_BUY": "CANCELLED_SELL"}[row["state"]],
        }

    save(
        conn,
        [
            mark(T - 1_000, "login"),
            event(T, "placed"),
            sell(event(T + 1, "placed")),
            sell(event(T + 60_000, "fill", 1, units=1)),
            event(T + 61_000, "cancelled"),
            sell(event(T + 62_000, "cancelled", 1)),
        ],
    )
    assert [r["label"] for r in offers(conn)] == [0]
    assert [(r["label"], r["reason"]) for r in offers(conn, side="sell")] == [(1, "exact_fill")]
    with pytest.raises(ValueError, match="side"):
        list(offers(conn, side="both"))
