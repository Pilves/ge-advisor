from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ge_advisor.engine.model import UpdateWindow  # noqa: E402
from ge_advisor.engine.score import in_update_window  # noqa: E402
from ml.event_risk import replay, report, rules, signals  # noqa: E402
from ml.roundtrip.market import BAR, DAY, HOUR, STEP, Grid, midnight  # noqa: E402


def test_pause_sensitivity_requires_a_benefit_and_a_cost_and_all_six_comparisons():
    v = report.sensitivity([120, 0, -60, 10, -70, -30, -30])
    assert v["mean_cost_gp"] == 30
    assert v["break_even"] == 0.2
    for event, placebos in ((-1, [-10] * 6), (0, [-10] * 6), (10, [2] * 6), (10, [0] * 6)):
        assert report.sensitivity([event, *placebos])["break_even"] is None
    with pytest.raises(ValueError):
        report.sensitivity([10, -20])


def test_marked_results_and_closing_sales_are_distinct():
    control = dict(
        gp=10, daily_gp=[5, 5], available_hours=384, by_item={1: 10}, closing_sale={"gp": 16}
    )
    trial = dict(
        gp=30,
        daily_gp=[15, 15],
        available_hours=384,
        by_item={1: 40, 2: -10},
        closing_sale={"gp": 14},
    )
    v = report.compare(trial, control)
    assert v["change_gp"] == 20
    assert v["winning_dates"] == 2
    assert v["sale_change_gp"] == -2
    assert v["without_best_item_gp"] == -10
    assert v["without_best_day_gp"] == 10
    assert v["paired_95_low"] == v["blocks_95_high"] == 10
    with pytest.raises(ValueError, match="Daily differences"):
        report.compare({**trial, "gp": 33}, control)


def test_report_rejects_unexplained_omissions_and_excess_funding():
    counter = dict(
        placed=7, proposed=12, paused=3, unaffordable=2, protected=7, max_protected_gp=10_000_000
    )
    assert report.counts(counter, 7, "dated_pause")["young"] == 0
    for field in ("placed", "proposed", "protected", "max_protected_gp"):
        with pytest.raises(ValueError):
            report.counts({**counter, field: counter[field] + 1}, 7, "dated_pause")
    assert report.counts({**counter, "max_protected_gp": 12_500_000}, 7, "eighth")["protected"] == 7


def test_current_and_dated_pause_clock_and_summer_time():
    current = rules.Rule("wednesday")
    by_date = rules.Rule("calendar")
    raid = rules.Rule("dated_pause")
    for day, utc in [("2026-10-20", 10), ("2026-12-01", 11)]:
        start = midnight(day) + utc * HOUR
        assert not by_date.pause(start - HOUR * 2)
        assert by_date.pause(start - HOUR * 2 + 1)
        assert by_date.pause(start + HOUR * 4 - 1)
        assert not by_date.pause(start + HOUR * 4)
        assert not current.pause(start)
        assert raid.pause(start) == (day == "2026-10-20")
    decision = int(datetime(2026, 10, 20, 9, 20, 30, tzinfo=UTC).timestamp())
    assert raid.pause(decision) and not current.pause(decision)
    window = UpdateWindow()
    for t in range(midnight("2026-10-15") + 30, midnight("2026-12-11"), STEP):
        assert current.pause(t) == in_update_window(t, 2, window)


def test_limits_unchanged_off_window_and_released_after_five_days():
    t = midnight("2026-10-19")
    dated, eighth, short = [rules.Rule(k) for k in ("dated", "eighth", "short")]
    assert dated.limit(t - 1, 1000) is None
    assert dated.limit(t, 1000) == 100
    assert dated.limit(t + 7 * DAY - 1, 1000) == 100
    assert dated.limit(t + 7 * DAY, 1000) is None
    assert eighth.limit(t, 1000) == 125
    assert short.limit(t + 4 * DAY - 1, 1000) == 100
    assert short.limit(t + 4 * DAY, 1000) is None
    assert rules.Rule("always").limit(t - DAY, 1001) == 100
    assert rules.Rule("market", alerts={t}).limit(t + STEP, 1000) is None
    assert rules.Rule("market", alerts={t}).limit(t, 1000) == 100
    for label in ("young", "market", "other"):
        with pytest.raises(ValueError):
            rules.Rule(label)


def test_admission_preserves_choice_and_does_not_mutate_shared_offers():
    ts = midnight("2026-10-20")
    orders = [
        {"item_id": 1, "bid": 8, "qty": 33},
        {"item_id": 2, "bid": 101, "qty": 1},
        {"item_id": 3, "bid": 8, "qty": 4},
    ]
    rule = rules.Rule("dated")
    assert rule.apply(ts, orders, 1000) == [{**orders[0], "qty": 12}, orders[2]]
    assert rule.counts["unaffordable"] == rule.counts["reduced"] == 1
    assert rule.counts["placed"] == rule.counts["protected"] == 2
    assert rules.Rule("unchanged").apply(ts, orders, 1000) == orders
    assert [o["qty"] for o in orders] == [33, 1, 4]
    age = rules.Rule("young", first={1: ts, 2: ts - 21 * DAY, 3: ts + DAY})
    assert age.apply(ts, orders, 1000) == orders
    assert age.apply(ts + 1, orders, 1000) == orders[1:]
    assert age.apply(ts + DAY + 1, orders, 1000) == orders[1:2]
    assert age.apply(ts + 22 * DAY, orders, 1000) == orders
    assert rules.Rule("dated_pause").apply(ts + 9 * HOUR, orders, 1000) == []


def test_guard_tracks_original_budget_when_raising_after_window_or_cancelled():
    class Manager:
        cash = 430
        capital = 1000
        rule = rules.Rule("dated")

        def _manage_buy(self, slot, ticket, _at, price):
            if price < 0:
                raise RuntimeError("Manager failed")
            possible = 0 if not price else (self.cash + ticket.unspent) // price * price
            self.cash += ticket.unspent - possible
            ticket.unspent = possible

    account = rules.guarded(Manager)()
    position = SimpleNamespace(ts=midnight("2026-10-25"), spent=30, unspent=45)
    later = position.ts + 2 * DAY
    with pytest.raises(RuntimeError, match="Manager failed"):
        account._manage_buy(1, position, later, -1)
    assert account.cash == 430 and position.unspent == 45
    account._manage_buy(1, position, later, 16)
    assert position.unspent == 64 and account.cash == 411
    account._manage_buy(1, position, later, 0)
    assert position.unspent == 0 and account.cash == 475
    position.unspent = 71
    with pytest.raises(ValueError, match="Overcommitted"):
        account._manage_buy(1, position, later, 0)


def test_risk_audit_checks_order_and_quantity_ledger():
    rule = rules.Rule("always")
    rule.apply(1, [dict(item_id=1, qty=15, bid=10)], 1000)
    order = SimpleNamespace(ts=1, bid=10, qty=10, unspent=0, spent=96)
    book = SimpleNamespace(rule=rule, open={}, closed=[order], capital=1000)
    assert rules.audit(book)["max_protected_gp"] == 100
    order.spent = 101
    with pytest.raises(ValueError, match="budget"):
        rules.audit(book)
    book.closed.clear()
    with pytest.raises(ValueError, match="reconcile"):
        rules.audit(book)


def test_breadth_requires_received_hours_and_ten_units_on_both_sides_of_time():
    bars = np.zeros((25, 4), dtype=BAR)
    bars["low"][:12] = 100
    bars["low"][12:] = [95, 96, 90, 60]
    bars["lv"][:] = 1
    bars["lv"][:3, 2] = 0
    bars["lv"][12:15, 3] = 0
    seen = (np.arange(25) + 1) * STEP + 10
    grid = Grid(0, STEP, bars, seen)
    ts = 2 * HOUR + 30
    assert signals.count_declines(grid, ts) == 1
    bars["low"][24] = 10
    assert signals.count_declines(grid, ts) == 1
    bars["lv"][0, 2] = 1
    assert signals.count_declines(grid, ts) == 2
    seen[23] = ts
    assert signals.count_declines(grid, ts) is None
    seen[23] = 0
    assert signals.count_declines(grid, ts) is None


def test_first_trade_uses_earliest_receipt_and_excludes_initial_activity():
    n = 8 * DAY // STEP
    bars = np.zeros((n, 4), dtype=BAR)
    seen = (np.arange(n) + 1) * STEP + 10
    bars["lv"][0, 0] = 1
    bars["lv"][-10, 0] = 1
    bars["hv"][-6, 1] = 1
    bars["lv"][-5, 1] = 1
    seen[-6] = seen[-4]
    bars["lv"][-3, 2] = 1
    bars["lv"][-2, 3] = 1
    seen[-3] = 0
    market = SimpleNamespace(start=0, five=Grid(0, STEP, bars, seen), ids=[0, 1, 2, 3])
    assert signals.new_items(market, seen[-2]) == {1: seen[-5]}
    assert signals.new_items(market, seen[-1]) == {1: seen[-5], 3: seen[-2]}


def test_missing_signals_never_fire_and_alert_lifetime_crosses_account_start():
    first = 8 * DAY + 30
    stop = first + 6 * HOUR
    counts = {ts: 1 for ts in range(30, stop, STEP)}
    counts[first - STEP] = 9
    counts[first] = None
    counts[first + 3 * HOUR] = 2
    alerts, triggers = signals.rolling_alerts(counts, first, stop)
    assert triggers == {first - STEP: (9, 1.0), first + 3 * HOUR: (2, 1.0)}
    assert first in alerts
    assert first + 2 * HOUR - STEP not in alerts
    assert first + 5 * HOUR - STEP in alerts and first + 5 * HOUR not in alerts
    prefix = signals.rolling_alerts(counts, first, first + 3 * HOUR)
    assert prefix[0] == {t for t in alerts if t < first + 3 * HOUR}


def test_placebo_weeks_use_exactly_one_tuesday_and_full_cap():
    for n in range(7):
        start, stop, tuesday, modes = replay.period(f"week{n}")
        assert tuesday == rules.RAID + timedelta(weeks=n)
        assert tuesday.weekday() == 1
        assert start == midnight(tuesday.isoformat()) - DAY and stop == start + 7 * DAY
        assert "tuesday" in modes
        cap = rules.Rule("dated", launch=tuesday)
        assert cap.limit(start, 100) == cap.limit(stop - 1, 100) == 10
        assert cap.limit(stop, 100) is None
    with pytest.raises(ValueError):
        replay.period("week7")
