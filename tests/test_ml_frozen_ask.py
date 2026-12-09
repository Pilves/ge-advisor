import sqlite3
from contextlib import closing

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from test_policy_fill_labels import T, save  # noqa: E402
from test_stack_completion_labels import sell  # noqa: E402

from ge_advisor import db  # noqa: E402
from ge_advisor.engine.model import Bucket  # noqa: E402
from ml import frozen_ask as a  # noqa: E402
from ml import frozen_ask_study as scoring  # noqa: E402
from ml.owner_quantity_labels import offers  # noqa: E402


def fixture(ts):
    old = a.prior(ts)
    bars = [Bucket(t, 10.0, 10, None, 0) for t in old]
    paths = np.zeros((4, 24, 2))
    paths[:, :, 0] = 1
    paths[:, :, 1] = 1 / 12
    return a.FrozenAsk({42: paths}), old, bars


def test_integrate_crossed_volume_then_apply_quantity_cap_per_path():
    ts = a.FIT_AVAILABLE_AT + 3600
    model, old, bars = fixture(ts)
    # Ten public units per five minutes. Independent midpoint quadrature checks the
    # integral for both saturation branches without sharing its closed form.
    for qty in (1, 5, 10, 100):
        for secs in (300, 541, 5400, 7200):
            units = model.units(ts, 42, 10, qty, secs, old, bars)
            volume = secs / 300 * 10
            mean = np.minimum(qty, (np.arange(200_000) + 0.5) / 200_000 * volume).mean()
            assert units == pytest.approx(mean, abs=1e-7)
            assert model.units(ts, 42, 11, qty, secs, old, bars) == 0


def test_abstain_on_uncontrolled_time_horizon_or_support():
    ts = a.FIT_AVAILABLE_AT + 3600
    model, old, bars = fixture(ts)
    assert model.units(ts, 50, 10, 9, 300, old, bars) is None
    assert model.units(ts, 42, 10, 9, 299, old, bars) is None
    assert model.units(ts, 42, 10, 9, 7201, old, bars) is None
    assert model.units(ts, 42, 10, 9, 300, old[:-1], bars) is None
    assert model.units(ts, 42, 10, 9, 300, old, bars[:6]) is None
    assert model.predict(None, a.FIT_AVAILABLE_AT - 1, 42, 10, 9, 300) is None
    assert model.predict(None, a.CUTOFF - 1, 42, 10, 9, 300, allow_retrospective=True) is None
    assert model.predict(None, ts, 42, 10, True, 300) is None


def test_strict_bar_issue_and_receipt_boundaries():
    ts = a.FIT_AVAILABLE_AT + 3600
    model, old, bars = fixture(ts)
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript("""
            CREATE TABLE fetch_log(endpoint,ts,n_items,fetched_at,http_status,revised);
            CREATE TABLE bucket_5m(ts,item_id,avg_high,high_vol,avg_low,low_vol);
        """)
        for b in bars:
            conn.execute("INSERT INTO fetch_log VALUES('5m',?,1000,?,200,0)", (b.ts, b.ts + 315))
            conn.execute("INSERT INTO bucket_5m VALUES(?,42,10,10,NULL,0)", (b.ts,))
        # Every response is available before this decision. A future price cannot alter it.
        conn.execute("INSERT INTO bucket_5m VALUES(?,42,5000,999999,NULL,0)", (ts + 300,))
        assert model.predict(conn, ts, 42, 10, 1000, 300) == pytest.approx(5)
        conn.execute("UPDATE fetch_log SET fetched_at=? WHERE ts=?", (ts, old[0]))
        assert model.predict(conn, ts, 42, 10, 1000, 300) is None
        conn.execute("UPDATE fetch_log SET fetched_at=ts+315, revised=1 WHERE ts=?", (old[0],))
        assert model.predict(conn, ts, 42, 10, 1000, 300) is None


def test_held_quantity_and_partial_sell_at_the_requested_deadline():
    with closing(db.connect(":memory:")) as conn:
        db.migrate(conn)
        between = T + 3600 * 1000
        save(
            conn,
            [
                sell(T, "placed"),
                sell(between, "fill", 2, units=2),
                sell(between + 1, "cancelled", 2),
            ],
            until=T + 5410 * 1000,
        )
        assert [(r["lower"], r["upper"]) for r in offers(conn, horizon_seconds=5400)] == [(2, 2)]
        assert [(r["lower"], r["upper"]) for r in offers(conn)] == [(0, 0)]


def test_hand_matches_native_session_with_flat_profile_and_balanced_trailing_volume():
    # Native sale-only EP2 with known purchased stock and flat 100 units/hour of flow.
    ts = a.CUTOFF + 86400
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript("""
            CREATE TABLE fetch_log(endpoint,ts,n_items,fetched_at,http_status,revised);
            CREATE TABLE bucket_5m(ts,item_id,avg_high,high_vol,avg_low,low_vol);
            CREATE TABLE bucket_1h(ts,item_id,avg_high,high_vol,avg_low,low_vol);
        """)
        for t in range(ts - 3900, ts - 300, 300):
            conn.execute("INSERT INTO fetch_log VALUES('5m',?,900,?,200,0)", (t, t + 315))
            conn.execute("INSERT INTO bucket_5m VALUES(?,42,100,10,98,10)", (t,))
        for t in range(ts - 2 * 86400, ts - 3600, 3600):
            conn.execute("INSERT INTO fetch_log VALUES('1h',?,1300,?,200,0)", (t, t + 4200))
            conn.execute("INSERT INTO bucket_1h VALUES(?,42,100,120,98,120)", (t,))
        native, pace = scoring.hand(conn, ts, 42, 100, 400, 5400)
        assert native == pytest.approx(0.545 * 0.5 * 120 * 1.5)
        assert pace == pytest.approx(0.765 * 0.5 * 120 * 1.5)


def test_delayed_window_includes_only_overlapping_donor_candles_and_keeps_current_terms():
    ts = a.FIT_AVAILABLE_AT + 3600
    model, known, bars = fixture(ts)
    path = model.paths[42]
    # No sale is feasible after minute 30. All future trading in this donor was in the bid phase.
    path[:, 6:, 0] = 0.5
    assert model.units(ts, 42, 10, 1000, 5400, known, bars) == pytest.approx(30)
    assert model.scenario_units(ts, 42, 10, 1000, 5400, known, bars, start_after_seconds=1800) == 0
    # Exactly [29:30,34:30) contains 30 seconds of crossing volume from donor bar 5.
    assert model.scenario_units(ts, 42, 10, 1000, 300, known, bars, start_after_seconds=1770) == (
        pytest.approx(0.5)
    )
    # Exposure for 300 seconds straddling two tradable bars still adds to one bar.
    assert model.scenario_units(ts, 42, 10, 1000, 300, known, bars, start_after_seconds=15) == (
        pytest.approx(5)
    )
    for delay in (-1, True, 1800.25, 1801):
        assert (
            model.predict_delayed(None, ts, 42, 10, 1000, 5400, start_after_seconds=delay) is None
        )
    assert model.scenario_units(ts, 42, 10, 1000, 300, known, bars, start_after_seconds=6900) == 0


def test_delayed_sql_inputs_are_measured_at_bid_issue(monkeypatch):
    ts = a.FIT_AVAILABLE_AT + 3600
    model, known, bars = fixture(ts)
    calls = []

    def decision_inputs(conn, clock, item):
        calls.append((clock, item))
        assert clock == ts
        return known, bars

    monkeypatch.setattr(a, "inputs", decision_inputs)
    assert model.predict_delayed(None, ts, 42, 10, 1000, 5400, start_after_seconds=1800) == (
        pytest.approx(90)
    )
    assert calls == [(ts, 42)]
    future = [*bars, Bucket(ts + 1800, 10000, 100_000, None, 0)]
    assert (
        model.scenario_units(ts, 42, 10, 1000, 5400, known, future, start_after_seconds=1800)
        is None
    )
