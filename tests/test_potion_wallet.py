import sqlite3

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import potion_wallet as wallet  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402

BASE = wallet.START
ISSUE = BASE + 30
PRAYER_4 = 2434
PRAYER_3 = 139
PRAYER_FAMILY = ("group", 139)


def receipts():
    return {start: start + 315 for start in range(BASE, BASE + 8 * 3600, 300)}


def place(w, ticket, bars, arrivals, *, patient=False):
    events = wallet.legs(ticket, bars, arrivals, patient=patient, exempt=False)
    w.place(ticket, PRAYER_FAMILY, ticket.qty, True, events)


def test_receipt_in_decision_second_cannot_finance_a_new_order():
    w = wallet.Wallet(capital=400, slots=1)
    t = wallet.Ticket(ISSUE, PRAYER_4, 100, 130, 4)
    seen = receipts()
    seen[BASE + 300] = ISSUE + 1800  # late first buy receipt, exactly at the next decision
    bars = {
        (PRAYER_4, BASE + 300): Bar(low=Side(95, 4)),
        (PRAYER_4, BASE + 2100): Bar(high=Side(132, 4)),
    }
    place(w, t, bars, seen)
    assert w.state(ISSUE + 1800)[:4] == (0, 400, 0, 0)
    cash, escrow, cost, free, excluded, debits = w.state(ISSUE + 1801)
    assert (cash, escrow, cost, free) == (200, 0, 200, 0)
    assert PRAYER_3 in excluded
    assert debits == ((0, ISSUE, PRAYER_4, 2, BASE + 600, ISSUE + 1801, BASE + 15000),)
    # Sale evidence can still arrive after the matching interval closed.
    assert w.state(BASE + 2415)[:4] == (200, 0, 200, 0)
    assert w.state(BASE + 2416)[:4] == (456, 0, 0, 1)
    assert PRAYER_3 not in w.state(BASE + 2416)[4]
    assert len(w.state(BASE + 14999)[5]) == 1 and not w.state(BASE + 15000)[5]


def test_empty_bid_releases_at_its_deadline_if_all_receipts_are_known():
    w = wallet.Wallet(capital=400, slots=1)
    t = wallet.Ticket(ISSUE, PRAYER_4, 100, 130, 4)
    place(w, t, {}, receipts())
    assert w.state(ISSUE + 1799)[:4] == (0, 400, 0, 0)
    assert w.state(ISSUE + 1800)[:4] == (400, 0, 0, 1)
    assert not w.pending and not w.stock and not w.debits


def test_partial_clearance_carries_inventory_and_excludes_prayer_sibling_at_reuse():
    w = wallet.Wallet()
    t = wallet.Ticket(ISSUE, PRAYER_4, 100, 130, 4)
    seen = receipts()
    bars = {
        (PRAYER_4, BASE + 300): Bar(low=Side(100, 8)),
        (PRAYER_4, BASE + 7500): Bar(low=Side(72.8, 5)),  # two units crossing, 71 GP net each
    }
    place(w, t, bars, seen)
    cash, escrow, cost, free, excluded, _ = w.state(ISSUE + 9000)
    assert (cash, escrow, cost, free) == (wallet.CAPITAL - 400 + 142, 0, 200, 8)
    assert w.stock[PRAYER_4] == {"units": 2, "cost": 200}
    assert PRAYER_3 in excluded and PRAYER_4 in excluded
    sibling = wallet.Ticket(ISSUE + 9000, PRAYER_3, 100, 130, 1)
    with pytest.raises(ValueError, match="conflicting"):
        w.place(sibling, PRAYER_FAMILY, 1000, True, [])
    # Even a generous terminal market print cannot book an appreciation gain or free more cash.
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE bucket_5m (item_id, ts, avg_low, low_vol, avg_high, high_vol)")
        mark_start = wallet.FINAL - 600
        conn.execute(
            "INSERT INTO bucket_5m VALUES (?,?,?,?,?,?)", (PRAYER_4, mark_start, 200, 5, None, 0)
        )
        result = wallet.value(w, conn, {mark_start: mark_start + 315}, set())
    finally:
        conn.close()
    assert result["stock_mark_gp"] == result["stock_basis_gp"] == 200
    assert result["cash_gp"] == cash and result["ending_marked_gp"] == cash + 200
    assert result["all"]["realized_gp"] == result["marked_gain_gp"] == -58
