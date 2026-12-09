"""The bid placement test's record: outcome statistics with censoring, the stop rules, the
migration and the link that carries a buy's arm."""

import shutil
from contextlib import closing
from dataclasses import replace
from importlib.resources import files

import pytest
import test_ge_events as ev

from ge_advisor import bid_test, db, ge_events, lead
from ge_advisor.bid_test import Buy, conclusions, outcomes, stop_reason
from ge_advisor.engine.model import Bucket
from ge_advisor.engine.tax import net_proceeds

NOW = 1_795_000_000
T = NOW - 7_200  # placement time of the synthetic buys
ITEM = 4151


def buy(arm="plus1", *, ref=99.6, total=100, placed=T, stop=None, fills=(),
        priced=None, sold=(0, 0), item=ITEM, offer=1):  # fmt: skip
    """A test buy; fills as (seconds after placing, qty, gp)."""
    seen = tuple((placed + s, q, gp) for s, q, gp in fills)
    filled = sum(q for _, q, _ in fills)
    return Buy(
        offer_id=offer,
        item_id=item,
        arm=arm,
        ref=ref,
        total=total,
        placed=placed,
        stop=placed + 3_600 if stop is None else placed + stop,
        fills=seen,
        priced=priced or (filled, sum(gp or 0 for _, _, gp in fills)),
        sold=sold,
        exempt=False,
    )


def plus1(result, key, tier="under_1k"):
    return result[tier]["arms"]["plus1"]["metrics"][key]["value"]


def test_first_fill_chances_stop_the_clock_at_cancels_and_logouts():
    buys = [
        buy(fills=[(60, 10, 1_000)], stop=3_600, offer=1),
        buy(stop=120, offer=2),  # cancelled unfilled after 2 min
        buy(fills=[(600, 10, 1_000)], stop=3_600, offer=3),
        buy(stop=3_600, offer=4),  # never filled, watched for an hour
    ]
    got = outcomes(buys, {}, NOW)
    # Kaplan-Meier: 1 of 4 by 5 min; the cancelled one leaves the risk set at 2 min, so the fill
    # at 10 min is 1 of the 2 still at risk: 1 - 3/4 x 1/2.
    assert plus1(got, "first_5") == pytest.approx(0.25)
    assert plus1(got, "first_15") == pytest.approx(0.625)
    assert got["under_1k"]["arms"]["plus1"]["n"] == 4


def test_observed_share_uses_each_mature_order_once_and_stays_bounded():
    buys = [
        buy(total=10, fills=[(60, 8, 800)], stop=120),
        buy(total=10, fills=[(180, 10, 1000)]),
        buy(placed=NOW - 30),  # has not reached either deadline
    ]
    got = outcomes(buys, {}, NOW)
    assert plus1(got, "share_15") == pytest.approx(0.9)
    assert plus1(got, "share_60") == pytest.approx(0.9)
    assert plus1(outcomes([buys[-1]], {}, NOW), "share_15") is None
    assert plus1(outcomes(buys[:2], {}, NOW, through=T + 899), "share_15") is None


def test_realised_gp_per_mature_order_counts_unfilled_buys_and_waits_for_missing_costs():
    old = NOW - 6 * 3600
    rows = [
        replace(buy(placed=old), realised_6h=100),
        replace(buy(placed=old), realised_6h=0),
        replace(buy(placed=old + 1), realised_6h=None),
    ]
    assert plus1(outcomes(rows, {}, NOW), "gp_per_order_6h") == 50
    missing = outcomes([*rows, replace(buy(placed=old), realised_6h=None)], {}, NOW)
    metric = missing["under_1k"]["arms"]["plus1"]["metrics"]["gp_per_order_6h"]
    assert metric["value"] is None and metric["ci"] is None


def market(at, high, item=ITEM):
    """Closed 5m buckets in the 15 min before `at` with buyers at `high`."""
    end = at // 300 * 300
    return [Bucket(ts, float(high), 50, high - 10.0, 50) for ts in range(end - 900, end, 300)]


def test_markouts_take_the_15_min_price_after_each_fill_and_wait_for_the_horizon():
    fill_at = T + 60
    buckets = sorted(
        set(market(fill_at + 900, 110) + market(fill_at + 3_600, 105)), key=lambda b: b.ts
    )
    got = outcomes([buy(fills=[(60, 10, 1_000)])], {ITEM: buckets}, NOW)
    # The 15-min price is 1 gp under the median instant-buy: 109 then 104; net of the 2% tax.
    assert plus1(got, "mark_15_gp") == pytest.approx(net_proceeds(109) - 100)
    assert plus1(got, "mark_60_gp") == pytest.approx(net_proceeds(104) - 100)
    assert plus1(got, "mark_60_bp") == pytest.approx((net_proceeds(104) - 100) / 100 * 1e4)
    # Before the hour has passed, the 60-min markout waits.
    early = outcomes([buy(fills=[(60, 10, 1_000)])], {ITEM: buckets}, fill_at + 1_000)
    assert plus1(early, "mark_15_gp") is not None and plus1(early, "mark_60_gp") is None


def test_price_improvement_is_against_the_plus1_bid_on_filled_units():
    # P 99.6: +1 gp bid 101. A join buy filled 10 at 100 and 10 at 99 (it crossed a seller).
    got = outcomes([buy("join", fills=[(30, 10, 1_000), (90, 10, 990)])], {}, NOW)
    join = got["under_1k"]["arms"]["join"]["metrics"]
    assert join["improve_gp"]["value"] == pytest.approx(1.5)
    assert join["improve_bp"]["value"] == pytest.approx(30 / 1_990 * 1e4)


def test_realised_profit_and_tiers_by_the_reference_price():
    got = outcomes(
        [buy(sold=(10, 70)), buy(ref=999.4, sold=(5, 5), offer=2), buy(ref=999.6, offer=3)],
        {},
        NOW,
    )
    assert plus1(got, "realised_gp") == pytest.approx((70 + 5) / 15)
    # 999.6 rounds to 1,000: the upper tier.
    assert got["under_1k"]["arms"]["plus1"]["n"] == 2 and got["over_1k"]["arms"]["plus1"]["n"] == 1


def many(arm, n, *, fill_s, gp_each, start=0):
    return [
        buy(
            arm,
            fills=[(fill_s, 10, gp_each * 10)] if fill_s is not None else (),
            offer=start + i,
            item=start + i,
        )  # fmt: skip
        for i in range(n)
    ]


def test_differences_against_plus1_come_with_intervals_and_the_verdict_waits_for_the_target():
    # join fills like +1 gp and pays 1 gp less per unit; deep fills half as often.
    buys = (
        many("plus1", 160, fill_s=60, gp_each=101)
        + many("join", 160, fill_s=60, gp_each=100, start=1_000)
        + many("deep", 80, fill_s=60, gp_each=99, start=2_000)
        + many("deep", 80, fill_s=None, gp_each=0, start=3_000)
    )
    got = outcomes(buys, {}, NOW)
    arms = got["under_1k"]["arms"]
    join_fill = arms["join"]["metrics"]["first_15"]["diff"]
    assert join_fill["value"] == pytest.approx(0) and join_fill["ci"] == (0, 0)
    deep_fill = arms["deep"]["metrics"]["first_15"]["diff"]
    assert deep_fill["value"] == pytest.approx(-0.5) and deep_fill["ci"][1] < 0
    assert arms["join"]["metrics"]["improve_gp"]["diff"]["value"] == pytest.approx(1)
    assert arms["plus1"]["metrics"]["first_15"]["diff"] is None
    said = conclusions(got)
    assert "deep" not in said["under_1k"][0]  # the upper tier has no buys: nothing concluded
    assert said["over_1k"][0].startswith("0 of the 150 test buys needed")
    assert said["under_1k"][0].startswith("Join showed no measurable difference from +1 gp")
    assert said["under_1k"][1].startswith(
        "25 bp under got a first fill within 15 min 50 points less often than +1 gp"
    )
    # Under the target in a tier nothing is said, however clear the data look.
    small = outcomes(buys[:100] + buys[160:260] + buys[320:420], {}, NOW)
    assert conclusions(small)["under_1k"][0].startswith("100 of the 150 test buys needed")


def test_outcomes_are_reproducible():
    buys = many("plus1", 30, fill_s=60, gp_each=101) + many("join", 30, fill_s=600, gp_each=100)
    assert outcomes(buys, {}, NOW) == outcomes(buys, {}, NOW)


def full(n=bid_test.TARGET):
    return {(t, a): n for t in bid_test.TIERS for a in ("plus1", "join", "deep")}


def test_the_test_stops_at_the_target_in_both_tiers_or_after_14_days():
    start = NOW - 86_400
    assert stop_reason(full(), start, NOW) == "target"
    short = full() | {("over_1k", "deep"): bid_test.TARGET - 1}
    assert stop_reason(short, start, NOW) is None
    assert stop_reason(short, NOW - 14 * 86_400, NOW) == "days"
    assert stop_reason(short, NOW - 14 * 86_400 + 1, NOW) is None
    assert stop_reason({}, None, NOW) is None  # not started


@pytest.fixture
def conn(tmp_path):
    with closing(db.connect(tmp_path / "t.db")) as c:
        db.migrate(c)
        yield c


def test_status_assigns_only_while_on_and_not_stopped(conn):
    assert bid_test.status(conn, NOW, True)["assigning"]
    assert not bid_test.status(conn, NOW, False)["assigning"]
    with conn:
        bid_test.mark_started(conn, NOW - 15 * 86_400)
        bid_test.mark_started(conn, NOW)  # the first start stays
    state = bid_test.status(conn, NOW, True)
    assert (state["stopped"], state["assigning"], state["day"]) == ("days", False, 14)


def test_the_migration_adds_the_arm_columns_to_a_schema_26_database(tmp_path, monkeypatch):
    old = tmp_path / "migrations"
    old.mkdir()
    for entry in files("ge_advisor.migrations").iterdir():
        if entry.name.endswith(".sql") and int(entry.name[:4]) <= 26:
            shutil.copy(entry, old / entry.name)
    monkeypatch.setattr(db, "files", lambda _pkg: old)
    with closing(db.connect(tmp_path / "26.db")) as c:
        assert db.migrate(c) == 26
        ev.recommend(c, 1, NOW - 60, sampled=False)
        monkeypatch.undo()
        # The 26 -> 27 step on its own, independently of later schema additions.
        pending = db._pending
        monkeypatch.setattr(db, "_pending", lambda c: [(n, p) for n, p in pending(c) if n <= 27])
        assert db.migrate(c) == 27
        row = c.execute("SELECT rec_buy_price, bid_arm, bid_ref FROM screener_recommendations")
        assert tuple(row.fetchone()) == (976, None, None)
        cols = {r[1] for r in c.execute("PRAGMA table_info(event_offer_links)")}
        assert {"bid_arm", "bid_ref", "bid_test"} <= cols


def arm_rec(conn, rec_id, shown_ts, *, bid, arm, ref=975.6):
    ev.recommend(conn, rec_id, shown_ts, bid=bid)
    with conn:
        conn.execute(
            "UPDATE screener_recommendations SET bid_arm = ?, bid_ref = ? WHERE rec_id = ?",
            (arm, ref, rec_id),
        )


def test_a_buy_at_exactly_the_shown_test_bid_counts_and_another_price_is_its_own(ev_conn):
    conn = ev_conn
    placed = ev.T0 // 1000
    arm_rec(conn, 1, placed - 120, bid=976, arm="plus1")
    ev.recommend(conn, 2, placed - 3_600, bid=500)  # exposures were being recorded before
    ge_events.save(conn, ev.batch(ev.partial_buy_cancelled()), ev.NOW)
    row = conn.execute("SELECT status, bid_arm, bid_ref, bid_test FROM event_offer_links")
    assert tuple(row.fetchone()) == ("app", "plus1", 975.6, 1)
    assert bid_test.counts(conn)[("under_1k", "plus1")] == 1
    # The owner typed 976 where the page showed a join bid of 975: still an app pick, not a test
    # buy.
    with conn:
        conn.execute("DELETE FROM event_offer_links")
        conn.execute("UPDATE screener_recommendations SET rec_buy_price = 975, bid_arm = 'join' "
                     "WHERE rec_id = 1")  # fmt: skip
    assert ge_events.link_buys(conn, ev.NOW + 60) == 1
    row = conn.execute("SELECT status, rec_bid, bid_arm, bid_test FROM event_offer_links")
    assert tuple(row.fetchone()) == ("app", 975, "join", 0)
    assert sum(bid_test.counts(conn).values()) == 0


@pytest.fixture
def ev_conn(tmp_path):
    """test_ge_events' database: the whip and the buy helpers' item."""
    with closing(db.connect(tmp_path / "events.db")) as c:
        db.migrate(c)
        db.upsert_items(c, [(ev.ITEM, "Abyssal whip", True, 70, None, None, None)], ev.NOW)
        yield c


def test_six_hour_profit_uses_covered_sales_with_known_costs_and_a_common_deadline(ev_conn):
    conn = ev_conn
    placed = ev.T0 // 1000
    end = placed + 6 * 3600
    buys = ev.partial_buy_cancelled()
    early_sale = ev.quick_sale(100, qty=10)
    late_sale = ev.quick_sale(6 * 3600, qty=30)
    ge_events.save(
        conn, ev.batch(buys + early_sale + late_sale, read_at=(end + 10) * 1000), end + 10
    )
    offer = conn.execute("SELECT offer_id FROM event_offers WHERE side = 'buy'").fetchone()[0]

    def recorded(at):
        (row,) = bid_test.load_buys(conn, at, [(offer, "plus1", 975)])
        return row.realised_6h

    assert recorded(end - 1) is None
    assert recorded(end + 10) == 10 * (1100 - 22 - 976)
    conn.execute("UPDATE event_trips SET profit_gp = NULL WHERE sold_ts < ?", (end,))
    assert recorded(end + 10) is None


@pytest.mark.parametrize(("placed_shift", "expected"), [(0, None), (1, 0)])
def test_offline_sale_placed_at_six_hour_deadline_can_have_filled_at_deadline(
    ev_conn, placed_shift, expected
):
    conn = ev_conn
    start = ev.T0 // 1000
    end = start + 6 * 3600
    events = ev.partial_buy_cancelled() + ev.quick_sale(6 * 3600 + placed_shift, qty=10)
    ge_events.save(conn, ev.batch(events, read_at=(end + 10) * 1000), end + 10)
    db.upsert_buckets(conn, "5m", end - 300, [(ev.ITEM, 1050.0, 10, 1000.0, 10)])
    db.upsert_buckets(conn, "5m", end - 600, [(ev.ITEM, 1050.0, 10, 1000.0, 10)])
    # Its fill is interval-timed. An order placed at the deadline could execute immediately.
    conn.execute(
        "UPDATE event_fills SET basis = 'offline', low_ts = ? WHERE side = 'sell'", (end - 2,)
    )
    offer = conn.execute("SELECT offer_id FROM event_offers WHERE side = 'buy'").fetchone()[0]
    assert bid_test._realised_by(conn, offer, end, end + 10) == expected
    pick = {"offer_id": offer, "item_id": ev.ITEM, "unobserved": False}
    marked = lead.window_profit(conn, pick, end, end + 10, exempt=False)
    assert marked == (None if placed_shift == 0 else 40 * (net_proceeds(1000) - 976))
    from ge_advisor import shadow_scores

    assert shadow_scores.realised(conn, pick, end, end + 10, False) == marked


@pytest.mark.parametrize("before_deadline", [True, False])
def test_only_sales_from_original_buy_lots_count_after_a_decant(ev_conn, before_deadline):
    from test_profit_report import STAM1, STAM4, offer, trade

    conn = ev_conn
    start = ev.T0 // 1000
    end = start + bid_test.PROFIT_HORIZON_S
    decanted = start + 300 if before_deadline else end + 300
    now = decanted + 300 if decanted > end else end + 300
    db.upsert_items(
        conn,
        [
            (item, name, True, 2000, None, None, None)
            for item, name in [(STAM4, "Stamina potion(4)"), (STAM1, "Stamina potion(1)")]
        ],
        start,
    )
    # Of three original potions, sell one outright and convert two. Four one-dose outputs sell
    # as singles and the other four recombine and sell as a four-dose potion of the original ID.
    events = [
        *trade(start, 0, "buy", STAM4, 1000, 3, 3000),
        *trade(start + 100, 1, "sell", STAM4, 1100, 1, 1100),
        {"t": decanted * 1000, "type": "decant", "doses": 8,
         "from": [{"id": STAM4, "quantity": 2}], "to": [{"id": STAM1, "quantity": 8}]},
        *trade(decanted + 30, 1, "sell", STAM1, 300, 4, 1200),
        {"t": (decanted + 60) * 1000, "type": "decant", "doses": 4,
         "from": [{"id": STAM1, "quantity": 4}], "to": [{"id": STAM4, "quantity": 1}]},
        # First sight of this filled sale. The ledger pairs its gap fill with the recombined lot.
        offer("baseline", decanted + 100, 2, "sell", STAM4, 1400, 1, 1, 1400),
    ]  # fmt: skip
    ge_events.save(conn, ev.batch(events, read_at=now * 1000), now)
    buy_id = conn.execute("SELECT offer_id FROM event_offers WHERE side='buy'").fetchone()[0]
    (row,) = bid_test.load_buys(conn, now, [(buy_id, "plus1", 999)])
    assert row.sold == (1, 78)
    assert row.realised_6h == (None if before_deadline else 78)
    db.upsert_buckets(conn, "5m", end - 300, [(STAM4, 1050.0, 10, 1000.0, 10)])
    pick = {"offer_id": buy_id, "item_id": STAM4, "unobserved": False}
    assert lead.window_profit(conn, pick, end, now, False) == (None if before_deadline else 38)
    from ge_advisor import shadow_scores

    db.upsert_buckets(conn, "5m", end - 600, [(STAM4, 1050.0, 10, 1000.0, 10)])
    assert shadow_scores.realised(conn, pick, end, now, False) == (None if before_deadline else 38)
