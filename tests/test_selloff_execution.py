"""Synthetic tape exercises the frozen bid and exit mechanics without game or account data."""

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml.selloff_execution import Bar, Side, _paired, _queue, _take, offers, replay  # noqa: E402


def bar(low=2000, high=2000, volume=100):
    return Bar(Side(low, volume), Side(high, volume))


def run(future, qty=3, exempt=False):
    return replay(1940, 2000, qty, exempt, [bar()] * 12, future, 0.5)


def test_limit_cash_and_gp_rounding():
    assert offers(100.99, 3) == (97, 100, 3)
    assert offers(1_000_000, 80) == (970_000, 1_000_000, 2)
    assert offers(5_000_000, 80)[2] == 0
    assert offers(1000, None)[2] is None


def test_r19_no_arbitrary_deep_tail_two_flow_minute_queue_and_whole_units():
    assert _take(1000, Side(1011, 1000), True, False, 1, 0)[0] == 0
    assert _take(1000, Side(1010, 100), True, False, 0.5, 0)[0] == 2
    assert _take(1000, Side(989, 1000), False, False, 1, 0)[0] == 0
    queue, known = _queue(100, [bar(100.25, 101, 40)] * 12, True)
    assert known and queue == 12
    assert _take(100, Side(100.25, 40), True, True, 1, queue) == (9, 0)
    assert _take(100, Side(100.25, 40), True, True, 0.5, queue) == (4, 0)


def test_placement_and_reaction_then_tax_at_ask():
    tape = [bar(low=1900)] + [bar(low=1940)] * 23
    r = run(tape)
    assert (r["first_buy_minute"], r["first_sale_minute"]) == (5, 15)
    assert r["strict_pnl_gp"] == 3 * (1960 - 1940)
    assert run(tape, exempt=True)["strict_pnl_gp"] == 3 * 60
    assert run([bar(low=1700)] + [bar()] * 23)["strict_pnl_gp"] == 0


def test_partial_entry_handoff_and_limited_terminal_volume():
    tape = [bar(high=1800)] * 24
    tape[1] = bar(low=1940, volume=8)  # two units
    tape[5] = bar(low=1940, volume=4)  # one more
    tape[6] = bar(high=2000)
    tape[-1] = bar(low=1800, volume=4)  # 1 immediate exit; no double use of terminal bar
    r = run(tape, qty=9)
    assert (r["bought"], r["sold_at_ask"], r["liquidated"], r["inventory"]) == (3, 0, 1, 2)
    assert r["realized_matched_gp"] == 1764 - 1940
    assert r["net_cash_flow_gp"] == 1764 - 3 * 1940
    assert r["strict_pnl_gp"] is None
    assert r["pnl_upper_gp"] == r["net_cash_flow_gp"] + 2 * 1960


def test_unknown_active_data_is_bounded_not_an_identified_zero():
    tape = [bar()] * 24
    tape[2] = None
    r = run(tape)
    assert r["bought"] == r["net_cash_flow_gp"] == 0
    assert r["strict_pnl_gp"] is None
    assert (r["pnl_lower_gp"], r["pnl_upper_gp"]) == (-3 * 1940, 60)
    # An unknown late bucket cannot change an order whose buy expired unfilled.
    assert run([bar()] * 10 + [None] * 14)["strict_pnl_gp"] == 0
    r.update(ts=1, item_id=2)
    assert _paired([r], [r])["strict_mean_delta_per_offered_slot_gp_bounds"] == [0, 0]


def test_six_hour_rest_and_unavailable_terminal_never_mark_at_stale_price():
    tape = [bar(high=1800)] * 72
    tape[1] = bar(low=1940, volume=40)
    tape[23] = None
    tape[40] = bar(high=2000)
    assert run(tape[:24])["inventory"] == 3
    assert run(tape[:24])["strict_pnl_gp"] is None
    assert run(tape)["first_sale_minute"] == 200
    assert run(tape)["realized_matched_gp"] == 60


def test_later_snapshot_appends_outcomes_without_revising_prior_bars_or_catalogue(monkeypatch):
    import sqlite3
    from contextlib import contextmanager

    from ml import selloff_execution as execution

    @contextmanager
    def snapshot(path, *, market_only):
        assert market_only
        with sqlite3.connect(":memory:") as conn:
            conn.executescript(
                "CREATE TABLE items(item_id,buy_limit,updated_at);"
                "CREATE TABLE fetch_log(endpoint,ts,fetched_at,n_items,http_status);"
                "CREATE TABLE bucket_5m(item_id,ts,avg_low,low_vol,avg_high,high_vol);"
            )
            price, limit = (900, 10) if path == "original" else (3333, 100)
            conn.execute("INSERT INTO items VALUES (1,?,0)", (limit,))
            for t in [900, 1200] if path == "original" else [1200, 1500]:
                conn.execute("INSERT INTO fetch_log VALUES ('5m',?,?,25,200)", (t, t + 305))
                conn.execute("INSERT INTO bucket_5m VALUES (1,?,?,4,?,4)", (t, price, price))
            yield conn

    monkeypatch.setattr(execution, "open_snapshot", snapshot)
    catalogue, arrivals, tape, original_last = execution._market(
        "original", "extra", [1], 900, 1500
    )
    assert catalogue[1][0] == 10 and original_last == 1200
    assert sorted(arrivals) == [900, 1200, 1500]
    assert tape[1, 1200].low.price == 900 and tape[1, 1500].low.price == 3333
