"""Near its day high (R26): where stock held, just bought or listed sits in its day's range."""

from contextlib import closing

import pytest
from store_fixture import seed_connection

from ge_advisor import db, ge_bridge, screener
from ge_advisor.engine import day_range
from ge_advisor.engine.model import Bucket
from ge_advisor.web import trade_log

H = 3600
NOW = 1795035900  # 5m-aligned: Wed 2026-11-18 21:05Z
LAST = NOW // H * H - H
KNOWN = frozenset(range(LAST - 30 * H, LAST + H, H))


def hourly(highs: dict[int, float] | None = None, base=1000.0):
    """24 closed hours whose instant-buy averages climb from `base` to `base` + 100; `highs`
    overrides hours by how many hours back from the last one."""
    out = {}
    for k in range(30):
        ts = LAST - k * H
        hi = (highs or {}).get(k, base + 100 - 100 * min(k, 23) / 23)
        out[ts] = Bucket(ts, hi, 50, hi - 20, 50)
    return out


def recent(price, n=3):
    return [Bucket(NOW - (i + 1) * 300, price, 10, price - 20, 10) for i in range(n)]


def test_near_the_high_is_the_top_tenth_of_the_days_instant_buy_range():
    # The day ran 1,000 to 1,100: the top tenth starts at 1,090.
    at = day_range.day_range(hourly(), KNOWN, recent(1090.0), NOW)
    assert at == day_range.DayRange(low=1000, high=1100, now=1090) and at.near_high
    assert not day_range.day_range(hourly(), KNOWN, recent(1089.0), NOW).near_high
    above = day_range.day_range(hourly(), KNOWN, recent(1130.0), NOW)
    assert above.near_high and above.now > above.high  # past the day's high counts
    # A flat day has no high to be near.
    flat = {ts: Bucket(ts, 1000.0, 50, 990.0, 50) for ts in hourly()}
    assert not day_range.day_range(flat, KNOWN, recent(1000.0), NOW).near_high


def test_the_day_is_the_last_24_known_closed_hours():
    # 24 hours back is outside the day; unknown (suspect or unfetched) hours do not count.
    old_spike = hourly({24: 5000.0})
    assert day_range.day_range(old_spike, KNOWN, recent(1095.0), NOW).high == 1100
    spike = hourly({5: 5000.0})
    assert day_range.day_range(spike, KNOWN, recent(1095.0), NOW).high == 5000
    assert day_range.day_range(spike, KNOWN - {LAST - 5 * H}, recent(1095.0), NOW).high == 1100
    # A bucket still in progress is not part of the day.
    live = hourly() | {LAST + H: Bucket(LAST + H, 9000.0, 50, 8000.0, 50)}
    assert day_range.day_range(live, KNOWN | {LAST + H}, recent(1095.0), NOW).high == 1100


def test_no_range_without_enough_hours_or_a_15_min_price():
    six = {ts: b for ts, b in hourly().items() if (LAST - ts) // H < 6}
    assert day_range.day_range(six, KNOWN, recent(1095.0), NOW) is not None
    five = {ts: b for ts, b in six.items() if ts != LAST - 5 * H}
    assert day_range.day_range(five, KNOWN, recent(1095.0), NOW) is None
    assert day_range.day_range(hourly(), KNOWN, recent(1095.0, n=1), NOW) is None
    stale = [Bucket(NOW - 20 * 60, 1095.0, 10, 1075.0, 10)] * 3
    assert day_range.day_range(hourly(), KNOWN, stale, NOW) is None


SELLING, HELD, MID = 7, 8, 9


@pytest.fixture
def page(tmp_path, monkeypatch):
    import test_web_trade_log as web
    from fastapi.testclient import TestClient

    from ge_advisor.web.app import create_app

    cfg = web.make_cfg(tmp_path / "day-high.db")
    with closing(seed_connection(cfg)) as conn, conn:
        db.upsert_items(
            conn,
            [(i, f"Item {i}", False, 1000, None, None, 1) for i in (SELLING, HELD, MID)],
            updated_at=NOW - 30 * 86400,
        )
    snap = web.bridge_snapshot(NOW - 30, {0: ("SELLING", SELLING, 1150, 100, 0, 0)}, inventory=[])
    with closing(db.account_connection(cfg)) as conn:
        ge_bridge.save(conn, snap, NOW - 30)
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: ((NOW - 300,), []))
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: ([], web.meta()))
    prices = {SELLING: 1095.0, HELD: 1100.0, MID: 1040.0}
    monkeypatch.setattr(
        trade_log.Snapshot, "recent_buckets", lambda self, item_id: recent(prices[item_id])
    )
    seen = {}

    def hours(conn, ids, now, cfg_):
        seen["ids"] = set(ids)
        return {i: tuple(hourly().values()) for i in ids}, KNOWN

    monkeypatch.setattr(screener, "recent_hours", hours)

    def held(item_id, qty=40):
        return {"item_id": item_id, "name": f"Item {item_id}", "qty": qty, "listed_qty": 0,
                "avg_cost": 900, "cost_qty": qty, "cost_status": "known", "verdict": "list",
                "break_even": 919, "suggested_ask": prices[item_id] - 1,
                "market_ask": prices[item_id] - 1,
                "market_15m": prices[item_id] - 1,
                "basis": "market", "note": None, "expected_profit_gp": 1, "flags": [],
                "age_s": 600}  # fmt: skip

    rows = [held(HELD), held(MID)]
    monkeypatch.setattr(
        trade_log, "holdings_view", lambda *a, **kw: {"rows": list(rows), "leftovers": []}
    )

    def get(path="/flip"):
        with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(NOW))) as client:
            return client.get(path).text

    return get, rows, seen, web


def test_held_and_listed_stock_near_its_day_high_is_tagged_and_counted(page):
    get, rows, seen, web = page
    text = get()
    sell = text.split('id="sell"', 1)[1].split("</section>", 1)[0]
    assert seen["ids"] == {SELLING, HELD, MID}
    assert "near day high: 1,095 of 1,100" in web.row(sell, "slot", 0)
    assert "at day high: 1,100" in web.row(sell, "held", HELD)
    assert "day high:" not in web.row(sell, "held", MID)
    assert '<b id="near-high-count">2</b> of your items near their day high' in sell
    assert "<b>Near day high:</b>" in sell  # the help explains the tag while it shows
    # The section refreshes alone with the same count.
    assert '<b id="near-high-count">2</b>' in get("/flip/section/sell")
    rows.pop(0)
    assert '<b id="near-high-count">1</b> of your items near its day high' in get()


def test_nothing_near_its_high_leaves_the_section_as_it_was(page, monkeypatch):
    get, rows, seen, web = page
    rows[:] = [rows[1]]
    monkeypatch.setattr(trade_log.Snapshot, "recent_buckets", lambda self, item_id: recent(1040.0))
    text = get()
    assert "day high:" not in text and "Near day high" not in text and "near-high-count" not in text


def test_no_tag_on_stale_prices(page, monkeypatch):
    get, rows, seen, web = page
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: ((NOW - 4000,), []))
    text = get()
    assert "day high:" not in text and "Near day high" not in text and "near-high-count" not in text


@pytest.mark.parametrize(
    ("side", "verdict", "collect_qty", "tagged"),
    [
        ("buy", "buy_complete", 0, False),
        ("buy", "buy_complete", None, False),
        ("buy", "buy_complete", 3, True),
        ("sell", "sell_complete", 0, False),
        ("sell", "sell_complete", 2, True),
    ],
)
def test_only_stock_still_in_the_collection_box_gets_a_day_high(side, verdict, collect_qty, tagged):
    from ge_advisor.web.cockpit import _sells

    assert (
        _sells({"kind": "slot", "side": side, "verdict": verdict, "collect_qty": collect_qty})
        is tagged
    )
