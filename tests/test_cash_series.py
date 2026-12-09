"""Cash over time, for the record only (r68 R3): each GE Bridge save whose carried or banked coins
differ from the newest row adds (ts, inventory_cash, bank_cash); rows go after 30 days."""

from test_ge_events import NOW
from test_ge_events import conn as events_conn  # noqa: F401 (a fixture)

from ge_advisor import ge_bridge


def payload(at, carried, banked, *, logged_in=True, inventory=True, bank=True):
    slots = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    return dict(saved_at=at, logged_in=logged_in, bank_seen=at if bank else 0, bank_loaded=bank,
                inventory_loaded=inventory, ge_loaded=True, bank_cash=banked,
                inventory_cash=carried, slots=slots)  # fmt: skip


def series(conn):
    return [tuple(r) for r in conn.execute("SELECT * FROM cash_series ORDER BY ts")]


def test_a_row_per_change_with_unknown_sides_null(events_conn):  # noqa: F811
    t = NOW - 1_000
    saves = [
        (t, 5_000_000, 20_000_000, {}),
        (t + 10, 5_000_000, 20_000_000, {}),  # unchanged: no row
        (t + 20, 4_000_000, 20_000_000, {}),  # a bid placed
        (t + 30, 4_000_000, 25_000_000, {}),  # coins banked
        (t + 40, 4_000_000, 25_000_000, {"logged_in": False}),  # logged out: carried unknown
        (t + 50, 4_000_000, 25_000_000, {"logged_in": False}),
        (t + 60, 4_000_000, 25_000_000, {}),  # back
        (t + 70, 4_000_000, 25_000_000, {"bank": False}),  # bank not loaded
    ]
    for at, carried, banked, kw in saves:
        ge_bridge.save(events_conn, payload(at, carried, banked, **kw), NOW)
    # A same-second replay of the newest save adds nothing.
    ge_bridge.save(events_conn, payload(t + 70, 4_000_000, 25_000_000, bank=False), NOW)
    assert series(events_conn) == [
        (t, 5_000_000, 20_000_000),
        (t + 20, 4_000_000, 20_000_000),
        (t + 30, 4_000_000, 25_000_000),
        (t + 40, None, 25_000_000),
        (t + 60, 4_000_000, 25_000_000),
        (t + 70, 4_000_000, None),
    ]


def test_rows_older_than_thirty_days_go(events_conn):  # noqa: F811
    t = NOW - 40 * 86_400
    ge_bridge.save(events_conn, payload(t, 1, 2), NOW)
    ge_bridge.save(events_conn, payload(t + 9 * 86_400, 3, 4), NOW)
    ge_bridge.save(events_conn, payload(t + 30 * 86_400, 5, 6), NOW)  # 30 days exactly: kept
    assert [r[0] for r in series(events_conn)][0] == t
    ge_bridge.save(events_conn, payload(t + 30 * 86_400 + 1, 7, 8), NOW)
    assert [r[0] for r in series(events_conn)] == [
        t + 9 * 86_400,
        t + 30 * 86_400,
        t + 30 * 86_400 + 1,
    ]
