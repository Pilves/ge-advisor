"""One-GP trial. Use synthetic events through the real ledger and both HTTP entry points."""

import re
from contextlib import closing

import pytest
import test_ge_events as history
from test_checkin_web import AT, HOUR, ITEM, NOW, populate

from ge_advisor import checkin_trial as trial
from ge_advisor import db, ge_events, ignore_list
from ge_advisor.config import Config

ORIGIN = "https://trade.test"
DUE = NOW + 1000
BASE = NOW - history.T0 // 1000
TERMS = ((ITEM, 4, 100),)


@pytest.fixture()
def cfg(tmp_path):
    cfg = Config(db_path=tmp_path / "market.db", checkin_dir=tmp_path / "models")
    cfg.checkin_dir.mkdir()
    populate(cfg)
    with closing(db.market_connection(cfg)) as conn:
        db.upsert_items(conn, [(ITEM + 1, "Second", True, 50, None, None, None)], NOW - HOUR)
        with conn:
            conn.execute("UPDATE items SET buy_limit=100 WHERE item_id=?", (ITEM,))
        for t in range(AT - HOUR * 408, AT, HOUR):
            db.upsert_buckets(
                conn,
                "1h",
                t,
                [(ITEM, 5, 2000, 4, 2000), (ITEM + 1, 52, 200, 50, 200)],
                fetched_at=t + HOUR + 30,
            )
    return cfg


def initial(conn):
    start = {"t": (NOW - 30) * 1000, "type": "login"}
    assert ge_events.save(conn, history.batch([start], read_at=NOW * 1000), NOW)["inserted"] == 1
    assert ge_events.active(conn)


def observe(conn, events, now=DUE + 300):
    payload = history.batch(events, frm=ge_events.cursor(conn)["offset"], read_at=now * 1000)
    assert ge_events.save(conn, payload, now)["dropped"] == 0


def order(start, *, qty=100, bid=4, bought=0, sold=0, sale_time=None, since=None, item=ITEM):
    def event(kind, shift, done, side="buy", **extra):
        price = bid if side == "buy" else 5
        return history.offer_event(
            kind,
            BASE + shift,
            1,
            side,
            item,
            price,
            qty if side == "buy" else sold,
            done,
            done * price,
            **extra,
        )

    rows = [event("placed", start, 0)]
    if bought:
        rows.append(event("fill", start + 1, bought, qty=bought, gp=bought * bid))
    rows += [
        event("completed" if bought == qty else "cancelled", start + 2, bought),
        event("cleared", start + 3, bought),
    ]
    if sold:
        at = sale_time - NOW if sale_time else start + 5
        details = {"offline": True, "since": since * 1000} if since else {}
        rows += [
            event("placed", start + 4, 0, "sell"),
            event("fill", at, sold, "sell", qty=sold, gp=sold * 5, **details),
            event("completed", at, sold, "sell"),
            event("cleared", at + 1, sold, "sell"),
        ]
    return rows


def register(conn, at=NOW, terms=TERMS):
    state = trial.view(conn, at)
    assert trial.save(conn, at, at + 170, DUE, terms, state["version"])


def test_matching_requires_exact_later_placement_and_credits_it_only_once(cfg):
    with closing(db.account_connection(cfg)) as conn:
        initial(conn)
        register(conn)
        register(conn, NOW + 1)
        assert trial.view(conn, NOW + 1)["plans"] == 1
        events = (
            order(0)
            + order(10, qty=99)
            + order(20, bid=5)
            + order(30, item=ITEM + 1)
            + order(40, bought=23, sold=19)
            + order(80)
            + order(170)
        )
        observe(conn, events + [{"t": (DUE + 1) * 1000, "type": "login"}])
        overdue = trial.view(conn, DUE + 300)
        assert overdue["count"] == len(overdue["rows"]) == 1
        row = overdue["rows"][0]
        assert row["placed"] == NOW + 40 and row["status"] == "Cancelled"
        assert (row["bought"], row["sold"], row["rate"]) == (23, 19, "19.0%")
        assert not overdue["decided"] and not overdue["step_down"]


@pytest.mark.parametrize(
    "when, since, expected, status",
    [
        (DUE, None, 18, "Cancelled"),
        (DUE + 1, None, 0, "Cancelled"),
        (DUE + 90, DUE + 1, 0, "Cancelled"),
        (DUE + 90, DUE - 1, None, "Sale time unclear"),
        (DUE, DUE - 10, 18, "Cancelled"),
    ],
)
def test_sale_timing_and_offline_intervals(cfg, when, since, expected, status):
    with closing(db.account_connection(cfg)) as conn:
        initial(conn)
        register(conn)
        observe(conn, order(10, bought=20, sold=18, sale_time=when, since=since))
        assert not trial.view(conn, DUE - 1)["count"]
        state = trial.view(conn, DUE + 300)
        assert state["rows"][0]["sold"] == expected
        assert state["rows"][0]["status"] == status
        assert state["count"] == int(expected is not None)


@pytest.mark.parametrize(
    "offset, since, expected",
    [(1, DUE - 1, 0), (1, None, 0), (0, DUE - 1, None), (-1, DUE - 1, None)],
)
def test_offline_fill_cannot_predate_a_known_sale_placement(cfg, offset, since, expected):
    with closing(db.account_connection(cfg)) as conn:
        initial(conn)
        register(conn)
        events = order(10, bought=25, sold=16, sale_time=DUE + 90, since=DUE - 1)
        for event in events:
            if event["type"] == "placed" and event["side"] == "sell":
                event["t"] = (DUE + offset) * 1000
            if event["type"] == "fill" and event["side"] == "sell" and not since:
                del event["since"]
        observe(conn, events)
        state = trial.view(conn, DUE + 300)
        row = state["rows"][0]
        assert row["sold"] == expected
        assert state["count"] == int(expected is not None)
        assert state["requested"] == (100 if expected is not None else 0)
        assert state["unclear"] == int(expected is None)
        assert row["profit"] == (0 if expected is not None else None)


def test_sale_first_seen_after_the_deadline_does_not_prove_a_late_placement(cfg):
    with closing(db.account_connection(cfg)) as conn:
        initial(conn)
        register(conn)
        events = order(10, bought=25, sold=16, sale_time=DUE + 90, since=DUE - 1)
        # A first sighting can be the fill itself. There was no sell placement event.
        observe(conn, [e for e in events if e["type"] != "placed" or e["side"] == "buy"])
        state = trial.view(conn, DUE + 300)
        assert state["unclear"] == 1
        assert state["count"] == 0
        assert state["profit"] is None


@pytest.mark.parametrize("price, net", [(52, 1), (50, -1), (51, 0)])
def test_measured_profit_uses_linked_on_time_sales_net_of_tax(cfg, price, net):
    with closing(db.account_connection(cfg)) as conn:
        initial(conn)
        register(conn, terms=((ITEM, 50, 100),))
        events = order(10, bid=50, bought=50, sold=16)
        for event in events:
            if event["side"] == "sell":
                event["price"] = price
                event["spent"] = event["done"] * price
                if event["type"] == "fill":
                    event["gp"] = event["spent"]
        # A later listing has an offline lower bound before the deadline. The
        # known sell placement is later, so only the earlier 16 units count.
        events += [
            event
            for event in order(1000, sold=34, sale_time=DUE + 90, since=DUE - 1)
            if event["side"] == "sell"
        ]
        observe(conn, events)
        state = trial.view(conn, DUE + 300)
        assert (state["count"], state["sold"], state["profit"]) == (1, 16, 16 * net)
        assert state["rows"][0]["profit"] == 16 * net
        with conn:
            conn.execute("UPDATE event_trips SET profit_gp=NULL WHERE sold_ts<=?", (DUE,))
        unpriced = trial.view(conn, DUE + 300)
        assert unpriced["count"] == 1 and unpriced["sold"] == 16
        assert unpriced["profit"] is None and unpriced["rows"][0]["profit"] is None


@pytest.mark.parametrize("fill, expected", [(379, True), (380, False), (900, False)])
def test_ten_placements_count_zeroes_weight_by_units_and_ignore_the_eleventh(cfg, fill, expected):
    with closing(db.account_connection(cfg)) as conn:
        initial(conn)
        for i in range(11):
            qty = 1000 if i == 0 else 100
            item = ITEM + i
            register(conn, NOW + i, ((item, 4, qty),))
            done = fill if i == 0 else (100 if i == 10 else 0)
            observe(conn, order(20 + i * 10, qty=qty, bought=done, sold=done, item=item))
        state = trial.view(conn, DUE + 300)
        assert state["requested"] == 1900
        assert state["count"] == 10 and state["decided"] and not state["can_save"]
        assert state["sold"] == fill
        assert state["step_down"] == expected
        assert state["rows"][1]["sold"] == 0 and state["rows"][1]["rate"] == "0.0%"


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE ge_bridge_event_cursor SET skipped_lines=1",
        "UPDATE event_offers SET unobserved=1 WHERE side='buy'",
        "UPDATE event_offers SET done_before=1",
        "UPDATE event_offers SET opening=1",
        "UPDATE event_offers SET done=42 WHERE side='buy'",
        "UPDATE event_fills SET basis='gap' WHERE side='buy'",
        "UPDATE event_fills SET basis='gap' WHERE side='sell'",
        "UPDATE event_offers SET unobserved=1 WHERE side='sell'",
        "UPDATE ge_bridge_event_cursor SET covered_to=1",
        "UPDATE event_ledger_state SET version=0",
    ],
)
def test_uncertain_matches_stay_visible_and_do_not_lower_the_rate(cfg, change):
    with closing(db.account_connection(cfg)) as conn:
        initial(conn)
        register(conn)
        observe(conn, order(10, bought=70, sold=18))
        with conn:
            conn.execute(change)
        state = trial.view(conn, DUE + 300)
        assert state["rows"][0]["sold"] is None
        assert not state["count"] and not state["requested"] and not state["rate"]


def test_clear_is_scoped_and_old_saves_cannot_overwrite_a_newer_plan(cfg):
    with closing(db.account_connection(cfg)) as conn:
        initial(conn)
        original = trial.view(conn, NOW)["version"]
        register(conn)
        assert not trial.save(conn, NOW, NOW + 120, DUE, TERMS, original)
        assert not trial.clear(conn, original)
        observe(conn, order(20))
        ignore_list.add(conn, ITEM, NOW)
        assert trial.clear(conn, trial.view(conn, DUE + 300)["version"])
        assert trial.view(conn, DUE + 300)["plans"] == 0
        assert ITEM in ignore_list.ids(conn)
        assert conn.execute("SELECT COUNT(*) FROM event_offers").fetchone()[0] == 1


def form(page, action):
    chunk = page.text.split(f'action="/check-ins/trial/{action}"')[1].split("</form>")[0]
    return dict(re.findall('name="(expires|token)" value="([^"]+)"', chunk))


def test_wait_for_login_after_offline_deadline_and_check_continuity(cfg):
    from ge_advisor import allowance_events

    with closing(db.account_connection(cfg)) as conn:
        initial(conn)
        register(conn)
        observe(conn, order(10, bought=55))
        quiet = trial.view(conn, DUE + 300)
        assert not quiet["count"] and quiet["rows"][0]["status"] == "Waiting for sync"
        observe(conn, [{"t": (DUE + 210) * 1000, "type": "login"}])
        later = trial.view(conn, DUE + 300)
        assert later["count"] == 1 and later["sold"] == 0
        with conn:
            conn.execute(
                "UPDATE settings SET value_json=json_set(value_json,'$.floor',?) WHERE key=?",
                (NOW + 3, allowance_events.CURSOR_KEY),
            )
        assert not trial.view(conn, DUE + 300)["count"]
