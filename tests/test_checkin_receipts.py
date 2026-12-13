"""Verify public paper accounting without a live account or external data."""

import pytest

from ml.checkin_receipts import (
    HOUR,
    STEP,
    Window,
    check_quotes,
    net,
    quartiles,
    reconcile,
    supported,
)


def window(bars, *, delay=15, stop=55):
    source = {
        "end": stop * STEP,
        "archive": {"at": stop * STEP + 120},
        "receipts": [(t * STEP, (t + 1) * STEP + delay, 500) for t in range(stop)],
        "bars": [(1, t * STEP, *b) for t, *b in bars],
    }
    return Window(source, 0, stop * STEP)


def order(**kwargs):
    return dict(item=1, price=95, limit=2, qty=4, exempt=False) | kwargs


def test_reset_counted_from_end_of_first_fill_and_lost_excess_is_discarded():
    tape = window(
        [
            (0, 95, 1, None, None),
            (1, 95, 26, None, None),
            (49, 95, 80, None, None),
            (50, 95, 4, None, None),
            (51, 95, 6, None, None),
        ]
    )
    assert tape.buy(order(), (100, 100)) == (3, [[STEP, 2], [51 * STEP, 1]])


def test_equal_and_better_volume_separate_on_both_legs():
    tape = window([(0, 95, 50, 120, 50), (1, 94.99, 10, 120.01, 10)])
    assert tape.buy(order(), (100, 0))[0] == 1
    assert tape.buy(order(), (100, 22))[0] == 2
    assert tape.sell(1, 120, 4, (100, 10)) == 1
    assert tape.sell(1, 120, 4, (100, 22)) == 2
    assert tape.sell(1, 0, 4, (100, 100)) == 0


def test_late_bar_cannot_fill_but_can_mark_a_holding():
    tape = window([(0, 94.99, 100, 121, 100)], delay=30, stop=1)
    assert tape.support["missing"] == [0] and tape.marks[1] == 94
    assert tape.buy(order(), (100, 100)) == (0, [])
    assert tape.sell(1, 120, 4, (100, 100)) == 0


def test_small_or_premature_market_receipts_do_not_supply_volume():
    receipts = [(t * STEP, (t + 1) * STEP + 15, 500) for t in range(3)]
    receipts.extend([(900, 1202, 249), (1200, 1499, 500), (1500, 1810, 250)])
    assert set(supported(receipts)) == {0, 300, 600, 1500}


def test_reconcile_one_sale_and_a_markdown_without_counting_a_proposed_price():
    purchase = window([(0, 95, 20, None, None)])
    sale = window([(0, 80, 5, 120, 10)])
    row = dict(
        item=1,
        bought=2,
        orders=[[0, 2]],
        ask=120,
        sold=1,
        paid=190,
        revenue=118,
        realized=23,
        mark=79,
    )
    report = dict(
        terms=[100, 100],
        cash=27_999_928,
        stock=95,
        marked=79,
        realized=23,
        net=7,
        history=[row],
    )
    reconcile([order()], report, purchase, {"1": 120}, sale)
    with pytest.raises(ValueError, match="Position"):
        reconcile([order()], report, purchase, {"1": 119}, sale)
    with pytest.raises(ValueError, match="Marked return"):
        reconcile([order()], {**report, "net": 23}, purchase, {"1": 120}, sale)


def test_tax_rounds_per_unit_and_caps_per_unit():
    assert [net(price, False) for price in (49, 50, 100, 300_000_000)] == [
        49,
        49,
        98,
        295_000_000,
    ]
    assert net(100, True) == 100


def test_quartiles_require_twelve_hours_on_both_sides_and_preserve_net():
    rows = [(n + 0.9, 1, n + 90.9, 1) for n in range(2, 14)]
    assert quartiles(rows, False) == (4, 99)
    assert quartiles(rows, True) == (4, 100)
    assert quartiles(rows[:-1] + [(12, 0, 100, 1)], False) == (0, 0)
    assert quartiles(rows[:-1] + [(12, 1, 100, 0)], False) == (0, 0)
    assert quartiles([(19, 5, 250_000_050, 6)] * 12, False) == (19, 250_000_050)


def test_prices_for_new_bids_and_old_holdings_are_rebuilt_separately():
    snapshot = {"at": 24 * HOUR + 120}
    old = {"boards": {"a": [dict(item=1, exempt=False), dict(item=3, exempt=True)]}}
    data = {
        "end": 24 * HOUR,
        "archive": snapshot,
        "receipts": [(t * HOUR, (t + 1) * HOUR + 25, 525) for t in range(24)],
        "bars": [(i, t * HOUR, 42, 4, i * 50, 2) for t in range(12, 24) for i in (1, 2)],
    }
    doc = dict(
        boards={"a": [dict(item=2, exempt=True, price=42, ask=100)]},
        market=snapshot,
        hours={"at": data["end"]},
        hour_count=24,
        sales={"1": 49, "3": 0},
    )
    check_quotes(data, doc, old)
    with pytest.raises(ValueError, match="Updated sale price"):
        check_quotes(data, {**doc, "sales": {"1": 50, "3": 0}}, old)
    data["receipts"][-1] = (23 * HOUR, snapshot["at"], 525)
    with pytest.raises(ValueError, match="Information after decision"):
        check_quotes(data, doc, old)
