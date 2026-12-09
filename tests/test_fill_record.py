"""The owner's own fill record (fill_record) and the fill column it feeds (cockpit.fill_view)."""

import math
from contextlib import closing

import pytest

from ge_advisor import bid_test, db, fill_record, ge_events
from ge_advisor.config import Config
from ge_advisor.engine.max_order import BETA
from ge_advisor.fill_record import MIN_OFFERS, Offer, kaplan_meier, leg, summary
from ge_advisor.web.cockpit import fill_view


def test_kaplan_meier_counts_censored_offers_only_while_they_were_open():
    # 4 offers: fills at 60 s and 400 s; one cancelled at 120 s, one still open at 600 s.
    pairs = [(60, True), (120, False), (400, True), (600, False)]
    # By 300 s: one fill among 4 at risk -> 1/4.
    assert kaplan_meier(pairs, 300) == pytest.approx(0.25)
    # By 500 s: then 1 of the 2 still at risk at 400 s -> 1 - 3/4 x 1/2.
    assert kaplan_meier(pairs, 500) == pytest.approx(0.625)
    # Counting the cancelled one as unfilled would say 1/4 at 500 s: 2 of 4, not 0.625.
    assert kaplan_meier([], 300) == 0.0
    # A fill and a cancellation at the same second: the fill is counted first.
    assert kaplan_meier([(100, True), (100, False)], 100) == pytest.approx(0.5)


def offer(side="buy", first=None, stop=900, pace=1.0, dip=False, placed=0):
    return Offer(side, placed, first, stop, pace, dip)


def test_thirds_by_pace_need_three_times_the_minimum_and_fall_back_to_the_pooled_figure():
    fast = [offer(first=60, pace=0.1)] * MIN_OFFERS
    middle = [offer(first=60, pace=1.0)] * (MIN_OFFERS // 2) + [offer(pace=1.0)] * (MIN_OFFERS // 2)
    slow = [offer(stop=600, pace=9.0)] * MIN_OFFERS
    record = summary(fast + middle + slow)
    assert leg(record, "buy", 0.05) | {} == {
        "n": MIN_OFFERS, "p": 1.0, "median_first_s": 60, "group": "fastest"
    }  # fmt: skip
    assert leg(record, "buy", 2.0)["group"] == "middle" and leg(record, "buy", 2.0)["p"] == 0.5
    assert leg(record, "buy", math.inf) == {
        "n": MIN_OFFERS, "p": 0.0, "median_first_s": None, "group": "slowest"
    }  # fmt: skip
    # One offer short of three thirds: the side's pooled figure, labelled as all offers.
    pooled = summary((fast + middle + slow)[1:])
    assert pooled["buy"]["thirds"] is None
    assert leg(pooled, "buy", 0.05)["group"] == "all" and leg(pooled, "buy", 0.05)["n"] == 59
    # Under the minimum, no figure: the row falls back to the curve's estimate.
    assert leg(summary(fast[1:]), "buy", 0.05) is None
    assert leg(summary(fast), "sell", 0.05) is None


def test_tied_paces_use_the_pool_for_empty_and_undersized_thirds():
    record = summary([offer(pace=1.0)] * 19 + [offer(first=60, pace=2.0)] * 41)
    for pace in (0.5, 1.0):
        cell = leg(record, "buy", pace)
        assert cell["group"] == "all" and cell["n"] == 60
        assert cell["p"] == pytest.approx(41 / 60)
    assert leg(record, "buy", 2.0)["n"] == 41
    all_tied = summary([offer(first=60, pace=math.inf)] * 60)
    cell = leg(all_tied, "buy", 3.0)
    assert cell["group"] == "all" and cell["p"] == 1.0


def test_dip_record_counts_fills_within_an_hour_and_how_long_unfilled_bids_stayed():
    record = summary(
        [
            offer(first=1800, dip=True),
            offer(first=4000, stop=5000, dip=True),  # filled, but after the hour
            offer(stop=120, dip=True),
            offer(stop=240, dip=True),
            offer(first=10, dip=False),
        ]
    )
    assert record["buy"]["dip"] == {"n": 4, "filled": 1, "median_open_s": 180}


def numbers(**kw):
    # 12 buckets; the curve credits the bid with 300 units, of 1,200 instant-sells in the hour.
    base = dict(K=12, touch_buy=300.0, touch_sell=600.0, hourly_buy_vol=1200.0,
                buy_time_h=4.0, sell_time_h=1.0, expected_bought_qty=37.4)  # fmt: skip
    return base | kw


def test_fill_view_takes_each_legs_third_or_labels_the_curves_time_an_estimate():
    record = summary(
        [offer(first=30, pace=p) for p in (0.1, 1.0, 10.0) for _ in range(MIN_OFFERS)]
        + [offer("sell", first=30, pace=0.5)] * 5
    )
    # 400 units at 300 per hour and beta: 400 / (0.765 x 300) = 1.74 h, the middle third.
    view = fill_view(numbers(), 400, record)
    assert fill_record.pace_h(400, 300.0, 12) == pytest.approx(400 / (BETA * 300))
    assert view["buy"]["group"] == "middle" and view["buy"]["n"] == MIN_OFFERS
    # Five asks are too few: the sell leg is the curve's time, marked as an estimate.
    assert view["sell"] == {"estimate_h": 1.0} and view["dip"] is None
    # The curve credits the bid with 50 of 1,200 instant-sells (4%): a dip bid.
    low = fill_view(numbers(touch_buy=50.0), 400, record)
    assert low["dip"] == {"n": 0, "filled": 0, "median_open_s": None, "expected_bought": 37.4}
    assert fill_view(numbers(touch_buy=60.0), 400, record)["dip"] is not None  # 5%: at most
    assert fill_view(numbers(touch_buy=61.0), 400, record)["dip"] is None
    assert fill_view({"K": 12}, 400, record) is None  # Overnight rows have no touch numbers


# --- reading the event log ----------------------------------------------------------------


def test_load_reads_placement_first_fill_and_the_stop_from_the_event_log(tmp_path):
    cfg = Config(db_path=tmp_path / "record.db")
    t0 = 1794906000
    with closing(db.connect(cfg.db_path)) as conn:
        db.migrate(conn)
        db.upsert_items(conn, [(4151, "Abyssal whip", True, 70, None, None, 1)], updated_at=t0)
        for k in range(1, 13):  # the hour before placement: 100 instant-sells at 1,000 each 5m
            db.upsert_buckets(conn, "5m", t0 - 300 * k, [(4151, 1100.0, 100, 1000.0, 100)])
        events = [
            {"t": (t0 - 60) * 1000, "type": "login"},
            {"t": t0 * 1000, "type": "placed", "slot": 0, "itemId": 4151, "side": "buy",
             "state": "BUYING", "price": 1001, "total": 40, "done": 0, "spent": 0},
            {"t": (t0 + 90) * 1000, "type": "fill", "slot": 0, "itemId": 4151, "side": "buy",
             "state": "BUYING", "price": 1001, "total": 40, "done": 10, "spent": 10010,
             "qty": 10, "gp": 10010},
            {"t": (t0 + 100) * 1000, "type": "placed", "slot": 1, "itemId": 4151, "side": "buy",
             "state": "BUYING", "price": 950, "total": 40, "done": 0, "spent": 0},
            {"t": (t0 + 400) * 1000, "type": "logout"},
        ]  # fmt: skip
        batch = {"from": 0, "to": 500, "anchor": "ab" * 32, "eof": True,
                 "read_at": (t0 + 500) * 1000, "skipped": 0, "events": events}  # fmt: skip
        ge_events.save(conn, batch, t0 + 500)

        def kept():
            return sum(
                1 for db_path, _ in fill_record._paces if db_path == str(db.account_path(cfg))
            )

        # 10 and 8 min after placement the hour before may still be arriving: paced, not kept.
        assert len(fill_record.offers(conn, t0 + 600, cfg)) == 2 and kept() == 0
        found = fill_record.offers(conn, t0 + 1000, cfg)
        assert kept() == 2
    first, second = found
    assert (first.placed, first.first, first.stop) == (t0, t0 + 90, t0 + 400)
    # At 1,001 the bid sits 10 bp over every bucket's 1,000: capture 0.5 of 1,200 per hour.
    assert first.pace_h == pytest.approx(40 / (BETA * 600)) and not first.dip
    # At 950 it is 5% under: capture 0.01 of the hour's sellers, a dip bid, still unfilled.
    assert second.first is None and second.stop == t0 + 400 and second.dip


@pytest.mark.parametrize(("eof", "expected_s"), [(True, 60), (False, 0)])
def test_stalled_collector_stops_observation_at_its_confirmed_progress(tmp_path, eof, expected_s):
    cfg = Config(db_path=tmp_path / "coverage.db")
    t0 = 1794906000
    with closing(db.connect(cfg.db_path)) as conn:
        db.migrate(conn)
        db.upsert_buckets(conn, "5m", t0 - 300, [(4151, 1100.0, 10, 1000.0, 10)])
        events = [
            {"t": (t0 - 10) * 1000, "type": "login"},
            {"t": t0 * 1000, "type": "placed", "slot": 0, "itemId": 4151, "side": "buy",
             "state": "BUYING", "price": 1001, "total": 40, "done": 0, "spent": 0},
        ]  # fmt: skip
        batch = {"from": 0, "to": 400, "anchor": "ab" * 32, "eof": eof,
                 "read_at": (t0 + 60) * 1000, "skipped": 0, "events": events}  # fmt: skip
        ge_events.save(conn, batch, t0 + 60)
        (record,) = fill_record.offers(conn, t0 + 900, cfg)
        assert record.stop == t0 + expected_s
        offer_id = conn.execute("SELECT offer_id FROM event_offers").fetchone()[0]
        picks = [(offer_id, "plus1", 1000.0)]
        (test_buy,) = bid_test.load_buys(conn, t0 + 900, picks)
        assert test_buy.stop == t0 + expected_s
        if eof:
            assert fill_record.offers(conn, t0 + 30, cfg)[0].stop == t0 + 30
        conn.execute("DELETE FROM ge_bridge_event_cursor")
        assert fill_record.offers(conn, t0 + 900, cfg) == []
        assert bid_test.load_buys(conn, t0 + 900, picks) == []
