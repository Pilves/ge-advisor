"""Start of day through the cockpit: the money and slots today's picks may use (never more than
there will be, across a grid of GE Bridge states), the matching of offers to last night's picks
through the event log, what the night did, and the page."""

from contextlib import closing

import pytest
import test_web_trade_log as t
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import db, ge_bridge, ge_events, offer_ledger, screener
from ge_advisor.engine import start_of_day as sod
from ge_advisor.engine.model import Candidate
from ge_advisor.engine.tax import net_proceeds
from ge_advisor.web import cockpit, trade_log
from ge_advisor.web.app import create_app

H = 3600
NOW = t.NOW  # the morning
PICKS = range(5001, 5009)  # last night's overnight picks
DAY, TODAY, SOLD = 6001, 6002, 6003  # a day bid left overnight, a buy placed this morning, a sell
TODAYS = range(7001, 7013)  # what today's screen passes

# --- the night through the event log and the cockpit --------------------------------------------


def pick(item, bid=1_000, qty=100):
    return Candidate(item, f"Pick {item}", True, (), (), bid=bid, ask=bid * 11 // 10,
                     unit_profit=bid // 20, qty=qty, capital_tied=bid * qty, selected=True,
                     numbers={"capture": 0.2})  # fmt: skip


def offer(kind, at, slot, side, item, price, total, done=0, spent=0, **extra):
    done_state = "BOUGHT" if side == "buy" else "SOLD"
    state = {"placed": "BUYING" if side == "buy" else "SELLING", "fill": "BUYING",
             "completed": done_state, "cleared": done_state,
             "cancelled": "CANCELLED_BUY" if side == "buy" else "CANCELLED_SELL"}[kind]  # fmt: skip
    fields = {"slot": slot, "itemId": item, "side": side, "state": state, "price": price,
              "total": total, "done": done, "spent": spent}  # fmt: skip
    return {"t": at * 1000, "type": kind} | fields | extra


def log(conn, events, at):
    ge_events.save(
        conn,
        {
            "from": 0,
            "to": 100,
            "anchor": "ab" * 32,
            "eof": True,
            "read_at": at * 1000,
            "skipped": 0,
            "events": sorted(events, key=lambda e: e["t"]),
        },  # fmt: skip
        at,
    )


def snapshot(conn, at, slots, *, cash=2_000_000, bank=0, logged_in=True):
    payload = t.bridge_snapshot(at, slots, inventory=[], logged_in=logged_in)
    payload.update(inventory_cash=cash, bank_cash=bank)
    ge_bridge.save(conn, payload, at)


def evening(conn, out, bids, *, picked=PICKS, day=(), login=None, extra=(), window_h=8):
    """Overnight picks of `picked` shown 10 min before the logout at `out` (at the bid each was
    placed at, recorded with a `window_h` buy window); bids (slot, item, price, qty, done, spent)
    placed a minute after and filled up to `done` an hour into the night; the logout and, when
    given, the next login. Day bids are placed a day earlier."""
    shown = out - 600
    placed = {item: (price, qty) for _, item, price, qty, _, _ in bids}
    with conn:
        offer_ledger.persist_recommendations(
            conn,
            [pick(i, *placed.get(i, (1_000, 100))) for i in picked],
            now=shown,
            mode="overnight",
            window_end_ts=shown + window_h * H,
        )
    events = [{"t": out * 1000, "type": "logout"}, *extra]
    for k, (slot, item, price, qty, done, spent) in enumerate(bids):
        at = (out - 86_400 if item in day else shown + 60) + k
        events.append(offer("placed", at, slot, "buy", item, price, qty))
        if done:
            events.append(offer("fill", out + H, slot, "buy", item, price, qty, done, spent,
                                qty=done, gp=spent))  # fmt: skip
    if login is not None:
        events.append({"t": login * 1000, "type": "login"})
    log(conn, events, max(NOW, out + 1))


@pytest.fixture
def setup(tmp_path, monkeypatch):
    cfg = t.make_cfg(tmp_path / "sod.db")
    monkeypatch.setattr(screener, "_cached", None)
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: ((NOW - 400,), []))
    held = []
    monkeypatch.setattr(
        trade_log, "holdings_view", lambda *a, **kw: {"rows": list(held), "leftovers": []}
    )

    def run_screen(conn, now, cfg_, params, ctx, mode="session"):
        # One slot's share of the plan's cash each, the first oversized on purpose so only the
        # final guard keeps the picks within the money.
        share = max(0, ctx.liquid) // max(1, ctx.slots or 1)
        cands = []
        for k, item in enumerate(TODAYS):
            qty = (share // 1_000) * (3 if k == 0 else 1)
            cands.append(Candidate(item, f"Today {k}", True, (), (), bid=1_000, ask=1_200,
                                   unit_profit=176, qty=qty, capital_tied=1_000 * qty,
                                   ep=1_000.0 - k, selected=k < (ctx.slots or 0)))  # fmt: skip
        return cands, {"plan_slots": ctx.slots}

    monkeypatch.setattr(screener, "run_screen", run_screen)
    return cfg, held


def morning(cfg, query=None):
    with closing(db.account_connection(cfg)) as conn, conn:
        conn.execute("BEGIN")
        c = cockpit.Cockpit(conn, NOW, cfg, query or {})
        return c.start_of_day, c.morning_due, c.night_bids


def collect_gp(slots):
    total = 0
    for state, _, price, qty, _filled, spent in slots.values():
        if state == "SOLD":
            assert price % 50 == 0  # all sell fixtures have an uncapped, on-step limit
            total += spent - spent // 50
        elif state == "BOUGHT":
            total += price * qty - spent
    return total


OUT_OVER, OUT_OPEN = NOW - 9 * H, NOW - 5 * H  # buy windows end NOW - 1 h 10 and NOW + 2 h 50
BIDS = [(i, PICKS[i], 1_000, 1_000, 0, 0) for i in range(8)]
GRID = {
    "logged out, every pick's window over": (
        OUT_OVER, None, BIDS[:6] + [(6, PICKS[6], 1_000, 1_000, 300, 290_000),
                                    (7, PICKS[7], 2_000, 500, 50, 99_000)],
        {}, dict(cash=4_000_000, bank=6_000_000, logged_in=False),
    ),
    "logged in, windows open, a day bid, a sale, a buy placed today": (
        OUT_OPEN, NOW - 600, BIDS[:3] + [(3, PICKS[3], 1_000, 1_000, 1_000, 990_000),
                                         (4, DAY, 3_000, 2_000, 400, 1_200_000)],
        {5: ("SOLD", SOLD, 1_500, 1_000, 1_000, 1_520_000), 6: ("BUYING", TODAY, 800, 500, 0, 0)},
        dict(cash=3_000_000, bank=10_000_000),
    ),
    "every slot a pick in its window": (OUT_OPEN, None, BIDS, {}, dict(cash=9_000_000)),
    "no coins, everything over": (OUT_OVER, None, BIDS[:2], {}, dict(cash=0, logged_in=False)),
}  # fmt: skip


def state(cfg, name):
    out, login, bids, others, kw = GRID[name]
    slots = {}
    for slot, item, price, qty, done, spent in bids:
        slots[slot] = ("BOUGHT" if done == qty else "BUYING", item, price, qty, done, spent)
    slots |= others
    with closing(db.account_connection(cfg)) as conn:
        extra = [offer("placed", NOW - 300, 6, "buy", TODAY, 800, 500)] if 6 in others else []
        evening(conn, out, bids, day=(DAY,), login=login, extra=extra)
        at = out if not kw.get("logged_in", True) else NOW - 30
        snapshot(conn, at, slots, **kw)
    return out, slots, kw


@pytest.mark.parametrize("name", GRID)
def test_the_checklist_never_asks_for_more_gp_or_offers_than_there_will_be(setup, name):
    cfg, _ = setup
    out, slots, kw = state(cfg, name)
    s, due, _ = morning(cfg)
    m = s["money"]
    login = GRID[name][1] or (None if kw.get("logged_in") is False else NOW - 30)
    assert due and s["night"] == sod.Night(out, login)  # a fresh snapshot is a login
    window_open = out == OUT_OPEN
    for b in s["bids"]:
        want = "leave" if b["pick"] and window_open else "cancel"
        assert b["call"].action == want, b["item_id"]
    cancelled = [b for b in s["bids"] if b["call"].action == "cancel"]
    freed = sum(b["price"] * b["qty"] - b["spent"] for b in cancelled)
    cash = kw["cash"] + kw.get("bank", 0)  # bank seen at the snapshot: counted live and stale
    assert m.amount == cash + freed + collect_gp(slots)
    sells = sum(v[0] == "SELLING" for v in slots.values())
    listing = len(
        {v[1] for v in slots.values() if v[0] == "BOUGHT" and v[4] > 0}
        | {b["item_id"] for b in cancelled if b["filled"] > 0}
    )
    leaving = sum(b["call"].action == "leave" for b in s["bids"]) + len(s["today"])
    assert m.slots == max(0, 8 - sells - listing - leaving)
    # The invariant: never more offers than slots, never more gp than there will be.
    assert len(s["rows"]) <= m.slots
    assert sum(r["cost"] for r in s["rows"]) <= m.amount
    if m.slots and m.amount:
        assert s["rows"] and all(r["item_id"] in TODAYS for r in s["rows"])
    else:
        assert s["rows"] == []


def test_offers_are_matched_to_last_nights_picks_by_the_event_log(setup):
    cfg, _ = setup
    state(cfg, "logged in, windows open, a day bid, a sale, a buy placed today")
    s, _, night_bids = morning(cfg)
    shown = OUT_OPEN - 600
    by_item = {b["item_id"]: b for b in night_bids}
    assert set(by_item) == {*PICKS[:4], DAY}
    assert all(by_item[i]["pick"] and by_item[i]["window_end"] == shown + 8 * H for i in PICKS[:4])
    assert by_item[PICKS[0]]["quoted_ask"] == 1_100  # the pick's ask, for the list price
    assert not by_item[DAY]["pick"] and by_item[DAY]["window_end"] is None
    calls = {b["item_id"]: (b["call"].action, b["call"].why) for b in s["bids"]}
    window = ("leave", "buy window open")
    assert calls == {
        PICKS[0]: window,
        PICKS[1]: window,
        PICKS[2]: window,
        DAY: ("cancel", "day bid"),
    }
    assert [e["item_id"] for e in s["today"]] == [TODAY]  # placed after the night: it stays
    r = s["result"]
    assert (r.bids, r.picks, r.filled, r.day_bids, r.day_gp) == (5, 4, 2, 1, 6_000_000)
    assert r.units == 1_400 and r.paid == 990_000 + 1_200_000
    # The finished pick lists at the higher of its planned ask and the 15-min price: no recent
    # trades here, so at its planned ask (1 gp under the round 1,100, for the same net), and the
    # mark is taken there after tax.
    assert {e["item_id"]: e["action_price"] for e in s["collect"] if e["side"] == "buy"} == {
        PICKS[3]: 1_099
    }


def test_a_part_filled_bid_is_cancelled_and_lists_what_it_bought(setup):
    cfg, _ = setup
    state(cfg, "logged out, every pick's window over")
    s, _, _ = morning(cfg)
    bid = next(b for b in s["bids"] if b["item_id"] == PICKS[6])
    assert bid["call"].action == "cancel" and bid["call"].frees == 1_000_000 - 290_000
    assert bid["filled"] == 300 and bid["list_price"] == 1_099  # its pick's ask, off the 1,100
    assert s["source"] == "last_seen"
    r = s["result"]
    assert r.worth == 300 * net_proceeds(1_100) + 50 * net_proceeds(2_200) and r.unpriced == 0


def test_picks_shown_but_none_placed_are_reported_until_the_morning_places_something(setup):
    cfg, _ = setup
    with closing(db.account_connection(cfg)) as conn:
        evening(conn, OUT_OVER, [], login=NOW - 600)
        snapshot(conn, NOW - 30, {})
    s, due, _ = morning(cfg)
    assert due and s["result"].bids == 0 and s["result"].picks_shown
    with closing(db.account_connection(cfg)) as conn:
        log(conn, [offer("placed", NOW - 120, 0, "buy", TODAY, 800, 500)], NOW)
    assert not morning(cfg)[1]


def test_nothing_is_due_without_a_night_or_once_the_night_is_handled(setup):
    cfg, _ = setup
    with closing(db.account_connection(cfg)) as conn:
        log(conn, [{"t": (NOW - 2 * H) * 1000, "type": "logout"},
                   {"t": (NOW - H) * 1000, "type": "login"}], NOW)  # fmt: skip
        snapshot(conn, NOW - 30, {0: ("BUYING", TODAY, 800, 500, 0, 0)})
    s, due, bids = morning(cfg)
    assert not due and s["night"] is None and bids == [] and s["bids"] == []
    assert [e["item_id"] for e in s["today"]] == [TODAY]


def test_a_handled_night_and_a_sell_resting_from_before_it_are_not_due(setup):
    cfg, _ = setup
    login = NOW - 900
    with closing(db.account_connection(cfg)) as conn:
        evening(conn, OUT_OVER, [(0, PICKS[0], 1_000, 1_000, 0, 0)], login=login,
                extra=[offer("placed", OUT_OVER - 7_200, 1, "sell", SOLD, 1_500, 100)])  # fmt: skip
        snapshot(conn, NOW - 60, {0: ("BUYING", PICKS[0], 1_000, 1_000, 0, 0),
                                  1: ("SELLING", SOLD, 1_500, 100, 0, 0)})  # fmt: skip
    assert morning(cfg)[1]  # the night's bid is still there
    with closing(db.account_connection(cfg)) as conn:
        log(conn, [offer("cancelled", login + 60, 0, "buy", PICKS[0], 1_000, 1_000),
                   offer("cleared", login + 65, 0, "buy", PICKS[0], 1_000, 1_000),
                   offer("placed", login + 120, 0, "buy", TODAY, 800, 500)], NOW)  # fmt: skip
        snapshot(conn, NOW - 30, {0: ("BUYING", TODAY, 800, 500, 0, 0),
                                  1: ("SELLING", SOLD, 1_500, 100, 0, 0)})  # fmt: skip
    s, due, _ = morning(cfg)
    # Cancelled and replaced: only the sell listed before the night is left, and it is no reason.
    assert not due and s["night"] is not None and s["bids"] == []
    assert [e["item_id"] for e in s["sells"]] == [SOLD]


def test_the_night_counts_only_what_bought_after_the_logout_and_the_recorded_window(setup):
    cfg, _ = setup
    with closing(db.account_connection(cfg)) as conn:
        # Recorded with a 2 h window: over by now, whatever today's overnight setting says.
        evening(conn, OUT_OPEN, [(0, PICKS[0], 1_000, 1_000, 0, 0)], window_h=2)
        day = [offer("placed", OUT_OPEN - 86_400, 1, "buy", DAY, 3_000, 2_000),
               offer("fill", OUT_OPEN - 3_600, 1, "buy", DAY, 3_000, 2_000, 100, 300_000,
                     qty=100, gp=300_000)]  # fmt: skip
        log(conn, day, NOW)
        snapshot(conn, OUT_OPEN, {0: ("BUYING", PICKS[0], 1_000, 1_000, 0, 0),
                                  1: ("BUYING", DAY, 3_000, 2_000, 100, 300_000)},
                 logged_in=False)  # fmt: skip
    s, _, bids = morning(cfg)
    assert {b["item_id"]: b["window_end"] for b in bids} == {
        PICKS[0]: OUT_OPEN - 600 + 2 * H,
        DAY: None,
    }
    assert [b["call"].why for b in s["bids"]] == ["window over", "day bid"]
    r = s["result"]
    # The day bid's 100 bought the day before are not the night's; its unspent gp sat idle.
    assert (r.bids, r.filled, r.units, r.day_bids) == (2, 0, 0, 1)
    assert r.idle == 1_000_000 + 6_000_000 - 300_000


# --- the page ---------------------------------------------------------------------------------


def page(cfg, path):
    with TestClient(create_app(cfg, run_ingest=False, clock=t.Clock(NOW))) as client:
        return client.get(path).text


def test_start_of_day_shows_in_the_strip_only_after_a_night_and_keeps_its_mode(setup):
    cfg, _ = setup
    state(cfg, "logged out, every pick's window over")
    normal = page(cfg, "/flip")
    assert 'href="/flip?mode=morning">Review overnight offers</a>' in normal
    assert 'href="/flip?mode=night">Plan overnight offers</a>' in normal
    body = page(cfg, "/flip?mode=morning")
    assert 'id="morning"' in body and 'id="sell"' not in body and 'id="buy"' not in body
    assert ">Review overnight offers</a>" not in body and ">Plan overnight offers</a>" not in body
    assert 'hx-get="/flip/section/morning?mode=morning"' in body
    assert 'href="/flip">Back to trading</a>' in body
    assert "Your account as last seen 9 h ago" in body
    assert "<b>Last night:</b> 8 bids, all overnight picks" in body
    assert 'id="sod-bid-0"' in body and ">Cancel<" in body and "Raise" not in body
    assert "then list 300 at 1,099" in body
    assert 'id="sod-place-7001"' in body  # today's picks, sized to what the steps free
    section = page(cfg, "/flip/section/morning?mode=morning")
    assert section.lstrip().startswith('<section class="panel night-mode" id="morning"')


def test_with_nothing_from_the_night_the_page_is_unchanged(setup, monkeypatch):
    cfg, _ = setup
    login = NOW - 900
    with closing(db.account_connection(cfg)) as conn:
        # A night whose bid was collected and a morning that has placed its own offer since.
        evening(conn, OUT_OVER, [(0, PICKS[0], 1_000, 1_000, 1_000, 990_000)], login=login)
        log(conn, [offer("completed", login + 5, 0, "buy", PICKS[0], 1_000, 1_000, 1_000, 990_000),
                   offer("cleared", login + 60, 0, "buy", PICKS[0], 1_000, 1_000, 1_000, 990_000),
                   offer("placed", login + 120, 0, "buy", TODAY, 800, 500)], NOW)  # fmt: skip
        snapshot(conn, NOW - 30, {0: ("BUYING", TODAY, 800, 500, 0, 0)})
    handled = page(cfg, "/flip")
    # Only the overnight plan is available after every offer from the night has been handled.
    assert "Review overnight offers" not in handled and "mode=morning" not in handled
    assert 'Refresh</button>\n  <a class="btn done-btn" href="/flip?mode=night">' in handled
    # ... and the page is the one rendered when the log shows no night at all.
    monkeypatch.setattr(sod, "last_night", lambda *a, **kw: None)
    assert page(cfg, "/flip") == handled


@pytest.mark.parametrize("arm", ["plus1", "join", "deep"])
def test_todays_picks_bid_at_their_test_arm_and_are_recorded_as_buy_now_records_them(
    tmp_path, monkeypatch, arm
):
    import test_web_bid_test as bt

    monkeypatch.setattr(screener, "_cached", None)
    bt.draw(monkeypatch, arm)
    cfg = t.make_cfg(tmp_path / "sod-arms.db")
    with closing(seed_connection(cfg)) as conn:
        t.seed_market(conn)  # the whip the real engine passes: P = 1,000
        evening(conn, OUT_OVER, [(0, t.TBOW, 10_000, 10, 0, 0)], picked=[t.TBOW])
        snapshot(conn, OUT_OVER, {0: ("BUYING", t.TBOW, 10_000, 10, 0, 0)}, cash=30_000,
                 logged_in=False)  # fmt: skip
    body = page(cfg, "/flip?mode=morning")
    row = body.split('id="sod-place-4151"', 1)[1].split("</tr>", 1)[0]
    qty = t.copied(row)["Qty"]
    assert t.copied(row) == {"Buy": bt.BIDS[arm], "Qty": qty}
    assert (f'data-bid-arm="{arm}"' in row and ">price test<" in row) == (arm != "plus1")
    with closing(db.account_connection(cfg)) as conn:
        shown = conn.execute(
            "SELECT item_id, rec_buy_price, rec_qty, bid_arm, bid_ref "
            "FROM screener_recommendations WHERE mode = 'flip_now'"
        ).fetchall()
    assert [tuple(r) for r in shown] == [(t.WHIP, bt.BIDS[arm], qty, arm, 1_000.0)]


def test_a_pick_bought_overnight_and_listed_by_hand_counts_for_the_night_and_stays_listed(setup):
    cfg, _ = setup
    item, login = PICKS[0], NOW - 900
    with closing(db.account_connection(cfg)) as conn:
        evening(conn, OUT_OVER, [(0, item, 1_000, 1_000, 0, 0)], login=login)
        bought = dict(qty=1_000, gp=950_000, offline=True, since=OUT_OVER * 1000)
        log(conn, [offer("fill", login + 5, 0, "buy", item, 1_000, 1_000, 1_000, 950_000, **bought),
                   offer("completed", login + 5, 0, "buy", item, 1_000, 1_000, 1_000, 950_000),
                   offer("cleared", login + 60, 0, "buy", item, 1_000, 1_000, 1_000, 950_000),
                   offer("placed", login + 120, 0, "sell", item, 1_100, 1_000)], NOW)  # fmt: skip
        snapshot(conn, NOW - 30, {0: ("SELLING", item, 1_100, 1_000, 0, 0)})
    s, due, _ = morning(cfg)
    assert s["bids"] == [] and [e["item_id"] for e in s["sells"]] == [item]
    r = s["result"]
    assert (r.bids, r.picks, r.filled, r.units, r.paid) == (1, 1, 1, 1_000, 950_000)
    assert r.worth == 1_000 * net_proceeds(1_100) and r.idle == 50_000
    assert not due  # nothing left from the night, and the morning has placed an offer
