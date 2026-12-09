"""Buy now with every GE slot taken (next-up picks), and which flags earn a chip on a row."""

from contextlib import closing
from dataclasses import replace

import pytest
import test_web_trade_log as t
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import db, ge_bridge, screener
from ge_advisor.engine.max_order import top_offers
from ge_advisor.web import trade_log
from ge_advisor.web.app import create_app
from ge_advisor.web.cockpit import next_up_budget, row_tags

UPDATE = "weekly update window"
UNSTABLE = "spread not persistent (8/12 buckets)"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(screener, "_cached", None)
    cfg = t.make_cfg(tmp_path / "buy-now.db")
    with (
        closing(seed_connection(cfg)) as conn,
        TestClient(create_app(cfg, run_ingest=False, clock=lambda: t.NOW)) as client,
    ):
        t.seed_market(conn)  # a steady whip the real engine passes: bid 1,001, ask 1,099
        yield client, conn


def full_slots(conn, slots, cash):
    """A fresh GE Bridge snapshot with all 8 slots taken and `cash` coins carried."""
    payload = t.bridge_snapshot(t.NOW - 30, dict(enumerate(slots)))
    payload["inventory_cash"] = cash
    ge_bridge.save(conn, payload, t.NOW - 30)


def buy_section(page):
    return page.split('id="buy"', 1)[1].split("</section>", 1)[0]


def exposures(conn, panel=None):
    """Exposures of rows recorded as before DECISIONS 189, or of record-only rows of `panel`."""
    return conn.execute(
        "SELECT count(*) FROM recommendation_exposures JOIN screener_recommendations "
        "USING (rec_id) WHERE record_only IS ? AND (? IS NULL OR shown_json ->> 'panel' = ?)",
        (None if panel is None else 1, panel, panel),
    ).fetchone()[0]


# 7 x 100,000 gp of bonds and one 40,040 gp offer; 30,000 gp carried.
BONDS = [("BUYING", t.BOND, 10, 10_000, 0, 0)] * 7


def test_full_slots_show_next_up_picks_sized_at_the_smallest_open_offer(env, set_params):
    client, conn = env
    set_params(bid_experiment=False)  # see test_web_bid_test for it on
    full_slots(conn, [*BONDS, ("BUYING", t.BOND, 7, 5_720, 0, 0)], cash=30_000)
    buy = buy_section(client.get("/flip").text)
    assert 'data-next="buy"' not in buy
    assert "No free slots" not in buy and "data-reason" not in buy
    assert "<b>Slots full</b>: next up when one frees, sized at" in buy
    assert '<b title="40,040 gp">40.0K</b> each (your smallest open offer)' in buy
    # 40,040 // 1,001 = 40 whips, under the 70 left of the buy limit.
    assert t.copied(t.row(buy, "plan", t.WHIP)) == {"Buy": 1_001, "Sell": 1_099, "Qty": 40}
    # Not placeable yet: nothing is recorded as before, the pick only for the record.
    assert exposures(conn) == 0 and exposures(conn, "next_up") == 1


def test_free_cash_sizes_next_up_picks_when_it_covers_the_smallest_offer(env):
    client, conn = env
    full_slots(conn, [*BONDS, ("BUYING", t.BOND, 7, 5_720, 0, 0)], cash=50_050)
    buy = buy_section(client.get("/flip").text)
    assert '<b title="50,050 gp">50.0K</b> each (your free cash)' in buy
    assert t.copied(t.row(buy, "plan", t.WHIP))["Qty"] == 50


def test_items_in_an_open_offer_stay_out_of_the_next_up_picks(env):
    client, conn = env
    full_slots(conn, [*BONDS, ("BUYING", t.WHIP, 1_001, 40, 0, 0)], cash=30_000)
    buy = buy_section(client.get("/flip").text)
    assert t.row(buy, "plan", t.WHIP) is None and "Slots full" not in buy
    assert 'data-reason="no_slots"' in buy and "No free slots" in buy


def test_a_free_slot_plans_as_before_and_is_recorded(env):
    client, conn = env
    full_slots(conn, [*BONDS, ("EMPTY", 0, 0, 0, 0, 0)], cash=30_000)
    buy = buy_section(client.get("/flip").text)
    assert 'data-next="buy"' in t.row(buy, "plan", t.WHIP)
    assert "Slots full" not in buy and t.copied(t.row(buy, "plan", t.WHIP))["Qty"] == 29
    assert exposures(conn) == 1


def test_empty_slots_kept_for_selling_say_so_and_still_show_next_up(env, monkeypatch):
    client, conn = env
    monkeypatch.setattr(trade_log, "reserved_sell_slots", lambda *args: 1)
    payload = t.bridge_snapshot(t.NOW - 30, dict(enumerate([*BONDS, ("EMPTY", 0, 0, 0, 0, 0)])))
    payload |= {"inventory_cash": 50_050, "inventory": [{"item_id": t.TBOW, "qty": 1}]}
    ge_bridge.save(conn, payload, t.NOW - 30)
    buy = buy_section(client.get("/flip").text)
    assert "<b>No free slots</b> (1 kept for selling): next up when one frees" in buy
    assert "<b>Slots full</b>" not in buy
    # 50,050 carried is under the smallest open offer (100,000): 99 whips, capped at the 70 left.
    assert '<b title="100,000 gp">100K</b> each (your smallest open offer)' in buy
    assert t.copied(t.row(buy, "plan", t.WHIP))["Qty"] == 70


def test_a_what_if_budget_sizes_next_up_picks_as_given(env):
    client, conn = env
    full_slots(conn, [*BONDS, ("BUYING", t.BOND, 7, 5_720, 0, 0)], cash=30_000)
    buy = buy_section(client.get("/flip?budget=20020").text)
    assert 'data-next="buy"' not in buy
    assert '<b title="20,020 gp">20.0K</b> each (your what-if budget)' in buy
    assert t.copied(t.row(buy, "plan", t.WHIP))["Qty"] == 20
    assert exposures(conn) == 0


def slot(state, price, qty, index=0):
    return dict(
        slot=index, state=state, item_id=1, price=price, qty=qty, filled=0, spent=0, seen=True
    )


def snapshot(*slots, fresh=True):
    return {"fresh": fresh, "ge_loaded": True, "slots": list(slots)}


def test_next_up_budget_is_free_cash_or_the_smallest_open_offer():
    ge = snapshot(slot("SELLING", 1_000, 3_000), slot("BUYING", 500, 2_000, 1))
    assert next_up_budget(2_000_000, ge, 8) == {"amount": 2_000_000, "source": "free"}
    assert next_up_budget(999_999, ge, 8) == {"amount": 1_000_000, "source": "offer"}
    # Empty slots and slots past the account's count are not offers. A stale snapshot's are: its
    # offers are still in the slots while logged out.
    ignored = snapshot(slot("EMPTY", 0, 0), slot("BUYING", 1, 1, 3))
    assert next_up_budget(5, ignored, 3) == {"amount": 5, "source": "free"}
    assert next_up_budget(5, snapshot(slot("BUYING", 9, 9), fresh=False), 8)["amount"] == 81
    assert next_up_budget(-10, None, 8) == {"amount": 0, "source": "free"}


def pick(item_id, rank_ep=10, **fields):
    return replace(t.cand(item_id=item_id), numbers={"rank_ep": rank_ep}, **fields)


def test_top_offers_take_passed_sized_positive_picks_one_per_family():
    picks = [
        pick(1, 30),
        pick(2, 50, buy_limit_group=9),
        pick(3, 40, buy_limit_group=9),  # same family as 2
        pick(4, 60, qty=0),
        pick(5, 70, passed=False, reasons=("buy already active for this item",)),
        pick(6, 0),
    ]
    assert [p.item_id for p in top_offers(picks, 3)] == [2, 1]
    assert [p.item_id for p in top_offers(picks, 1)] == [2]


def rows(*flag_sets):
    return [{"flags": flags} for flags in flag_sets]


def test_update_window_never_reaches_a_row_and_is_reported_once():
    plan = rows((UPDATE, "spread spike (3.1x baseline > 3x)"), (UPDATE,))
    assert row_tags(plan) is True
    assert [r["tags"] for r in plan] == [("spread spike (3.1x baseline > 3x)",), ()]
    assert row_tags(rows(("market moved",))) is False


@pytest.mark.parametrize(("flagged", "of", "shown"), [(1, 3, True), (1, 2, False), (3, 3, False)])
def test_unstable_spread_shows_only_on_a_minority_of_rows(flagged, of, shown):
    plan = rows(*[(UNSTABLE, "bid behind market")] * flagged, *[()] * (of - flagged))
    row_tags(plan)
    assert all((UNSTABLE in r["tags"]) is shown for r in plan[:flagged])
    assert all("bid behind market" in r["tags"] for r in plan[:flagged])


SELLERS = "sellers dominated the last hour (60% of units traded were instant-sells)"
EDGE = "margin under one 15-minute price move (0.8% margin, 1.3% typical move)"


@pytest.mark.parametrize("flag", [SELLERS, EDGE])
@pytest.mark.parametrize(("flagged", "of", "shown"), [(1, 3, True), (2, 4, False), (4, 4, False)])
def test_order_flow_and_move_flags_show_only_where_they_tell_rows_apart(flag, flagged, of, shown):
    plan = rows(*[(flag,)] * flagged, *[()] * (of - flagged))
    row_tags(plan)
    assert all((flag in r["tags"]) is shown for r in plan[:flagged])


def test_buy_now_says_update_day_once_and_drops_chips_every_row_carries(env, monkeypatch):
    client, _ = env
    flagged = replace(t.cand(), flags=(UPDATE, UNSTABLE, "spread spike (3.1x baseline > 3x)"))
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: ([flagged], t.meta()))
    buy = buy_section(client.get("/flip").text)
    assert buy.count("Weekly game update during this session") == 1
    chips = t.row(buy, "plan", t.WHIP).split('class="c-buy', 1)[0]
    assert ">unusual margin<" in chips
    assert ">game update<" not in chips and ">margin comes and goes<" not in chips
    assert UNSTABLE in buy  # still listed in the row's details


def test_rows_show_the_owners_own_fill_record_or_say_low_bid(env, monkeypatch):
    from ge_advisor import fill_record
    from ge_advisor.fill_record import MIN_OFFERS, Offer

    client, _ = env
    bids = [Offer("buy", 0, 30 if i % 2 else None, 900, p, False) for p in (0.1, 1, 9)
            for i in range(MIN_OFFERS)]  # fmt: skip
    dips = [Offer("buy", 0, None, 120, 50.0, True)] * 5 + [Offer("buy", 0, 600, 900, 50.0, True)]
    record = fill_record.summary(bids + dips)  # no asks: the sell leg is the curve's estimate
    monkeypatch.setattr(fill_record, "load", lambda *a: record)
    curve = dict(K=12, touch_sell=600.0, hourly_buy_vol=1200.0, buy_time_h=3.6, sell_time_h=0.5)
    touch = replace(t.cand(), numbers=t.cand().numbers | curve | {"touch_buy": 300.0})
    low = replace(
        t.cand(item_id=t.TBOW, name="Twisted bow"),
        numbers=t.cand().numbers | curve | {"touch_buy": 30.0, "expected_bought_qty": 0.8},
    )
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: ([touch, low], t.meta()))
    buy = buy_section(client.get("/flip").text)
    row = t.row(buy, "plan", t.WHIP)
    cell = row.split('class="c-time"', 1)[1].split("</td>", 1)[0]
    # 4 units at 300 per hour: the fastest third of his bids, half of which filled within 5 min.
    assert ">buy 50%<" in cell and "sell ~30 m est." in cell and "~3 h" not in cell
    assert "in the fastest third by market pace: 50% got a first fill within 5 min" in row
    # 30 of 1,200 instant-sells: a low bid, with his record of 6 such bids instead of a time.
    low_row = t.row(buy, "plan", t.TBOW)
    assert "low bid · 1 of 6 filled" in low_row and "buy ~" not in low_row
    assert "Fills only if a seller dumps" in low_row
    assert "1 of your 6 bids this low filled within an hour" in low_row
    assert "Fill ≤ 5 min" in buy and "Est. time" not in buy and "to buy and sell" not in buy


def test_a_relative_value_flag_is_a_short_neutral_chip_with_its_why_in_the_title(env, monkeypatch):
    client, _ = env
    why = (
        "cheap vs (4): its price per dose is 2.3 sd under its usual ratio to Prayer potion(4);"
        " such gaps have usually halved within about 5 h"
    )
    flagged = replace(t.cand(), flags=(why,))
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: ([flagged], t.meta()))
    buy = buy_section(client.get("/flip").text)
    chips = t.row(buy, "plan", t.WHIP).split('class="c-buy', 1)[0]
    assert '<span class="tag" title="cheap vs (4): its price per dose is 2.3 sd' in chips
    assert ">cheap vs (4)<" in chips
    assert "<li>cheap vs (4): its price per dose is 2.3 sd under" in buy  # the Why panel


def test_the_plans_picks_read_top_down_by_what_each_should_earn(env, monkeypatch):
    client, _ = env
    small = replace(t.cand(), ep=1_000.0)
    big = replace(t.cand(item_id=t.TBOW, name="Twisted bow"), ep=90_000.0)
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: ([small, big], t.meta()))
    buy = buy_section(client.get("/flip").text)
    assert buy.index(t.row(buy, "plan", t.TBOW)) < buy.index(t.row(buy, "plan", t.WHIP))


DEATH = 560


def test_a_joined_cheap_item_says_so_in_its_details(env, set_params):
    """A 93 / 96 item whose last hour straddles two ticks on each side: one tick inside leaves
    nothing after tax, so the engine joins the queues (score.join_quote) and the row says so."""
    client, conn = env
    set_params(bid_experiment=False)
    db.upsert_items(conn, [(DEATH, "Death rune", False, 25_000, None, None, 180)], t.H0)
    for i, ts in enumerate(range(t.T - 2 * 3600, t.T, t.M5)):
        low, high = (93.0, 96.0) if i % 2 == 0 else (93.4, 96.4)
        db.upsert_buckets(conn, "5m", ts, [(DEATH, high, 10_000, low, 10_000)])
    for ts in range(t.T - 7 * 86400, t.T, 3600):
        db.upsert_buckets(conn, "1h", ts, [(DEATH, 96.2, 120_000, 93.2, 120_000)])
    page = client.get("/flip").text
    buy = buy_section(page)
    plan = t.row(buy, "plan", DEATH)
    assert t.copied(plan) | {"Qty": 0} == {"Buy": 93, "Sell": 96, "Qty": 0}
    # The prices are the Buy and Sell cells; the details say why they sit in the queues.
    assert '<dd data-quote="join">1 gp is a big step at this price' in plan
    assert "join 93" not in plan
    assert t.row(page, "vol", DEATH) is None  # the same joined quote: not repeated in Volume flips
    assert 'data-quote="join"' not in t.row(buy, "plan", t.WHIP)
