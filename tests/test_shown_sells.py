"""Every sell call the page shows is recorded for the record only (r68 R1): the price and
quantity each row tells the owner to type, its panel and when, in shown_sells. Nothing in the app
reads it."""

import json
from contextlib import closing

import pytest
from fastapi.testclient import TestClient
from test_end_of_session import NOW, A, B, save, setup  # noqa: F401 (setup: a fixture)

from ge_advisor import db, shown_sells
from ge_advisor.engine.verdict import Call
from ge_advisor.web import cockpit, trade_log
from ge_advisor.web.app import create_app


def row(**kw):
    return {"panel": "sell", "slot": 2, "item_id": A, "price": 1_090, "qty": 100,
            "verdict": "behind", "action": "reprice", "record": {"listed": 1_100}} | kw  # fmt: skip


def stored(conn):
    return [
        tuple(r)
        for r in conn.execute(
            "SELECT panel, slot, item_id, price, qty, verdict, action, first_ts, last_ts "
            "FROM shown_sells ORDER BY id"
        )
    ]


def test_one_row_per_advice_while_it_stays_the_same(setup):  # noqa: F811
    cfg, _ = setup
    with closing(db.account_connection(cfg)) as conn, conn:
        shown_sells.record(conn, [row()], NOW)
        shown_sells.record(conn, [row()], NOW + 30)  # within a minute: nothing written
        assert stored(conn) == [("sell", 2, A, 1_090, 100, "behind", "reprice", NOW, NOW)]
        shown_sells.record(conn, [row()], NOW + 600)
        shown_sells.record(conn, [row(price=1_080)], NOW + 660)  # new advice: a new row
        shown_sells.record(conn, [row(price=1_080, slot=None, panel="night")], NOW + 660)
        assert stored(conn) == [
            ("sell", 2, A, 1_090, 100, "behind", "reprice", NOW, NOW + 600),
            ("sell", 2, A, 1_080, 100, "behind", "reprice", NOW + 660, NOW + 660),
            ("night", None, A, 1_080, 100, "behind", "reprice", NOW + 660, NOW + 660),
        ]
        # Not shown for over 15 minutes: the same advice starts a new row.
        shown_sells.record(conn, [row(price=1_080)], NOW + 660 + shown_sells.GAP_S + 1)
        assert len(stored(conn)) == 4
        record = conn.execute("SELECT record_json FROM shown_sells LIMIT 1").fetchone()[0]
        assert json.loads(record) == {"listed": 1_100}
        # Nothing new and nothing due: no write.
        before = conn.total_changes
        shown_sells.record(conn, [row(price=1_080)], NOW + 660 + shown_sells.GAP_S + 30)
        assert conn.total_changes == before
        # Rows last shown over two days ago go.
        shown_sells.record(conn, [], NOW + 660 + shown_sells.RETENTION_S + 1)
        assert [r[7] for r in stored(conn)] == [NOW + 660 + shown_sells.GAP_S + 1]


def slot_row(**kw):
    return {"kind": "slot", "slot": 0, "item_id": A, "side": "sell", "price": 1_100,
            "remaining": 100, "verdict": "at_market", "action": None, "action_price": None,
            "action_qty": None, "collect_gp": 0, "probable_fill": None, "break_even": 1_020,
            "basis": None, "note": None, "market": 1_100} | kw  # fmt: skip


def held_row(**kw):
    return {"kind": "held", "item_id": B, "to_list": 386, "verdict": "list", "cost_status": "full",
            "suggested_ask": 212, "market_ask": 212, "break_even": 206, "basis": "market",
            "note": None} | kw  # fmt: skip


@pytest.mark.parametrize(
    ("r", "stale", "expected"),
    [
        (slot_row(), False, (1_100, 100, "keep")),
        (slot_row(verdict="behind", action="reprice", action_price=1_090, action_qty=100), False,
         (1_090, 100, "reprice")),
        (slot_row(verdict="cut", action="reprice", action_price=990, action_qty=100), False,
         (990, 100, "cut")),
        (slot_row(verdict="dead", action="cancel"), False, None),
        (slot_row(verdict="sell_complete", action="collect"), False, None),
        (slot_row(verdict="no_trades"), False, (1_100, 100, "keep")),  # Wait: leave it
        (slot_row(verdict="stale"), False, None),
        (slot_row(verdict="no_price", price=0), False, None),
        (slot_row(probable_fill={"estimate": "likely_filled"}), False, None),
        (slot_row(), True, None),  # prices stale: the step is a dash
        (slot_row(probable_fill={"estimate": "partly"}), True, (1_100, 100, "keep")),
        (slot_row(side="buy", verdict="buy_complete", action="list", action_price=1_150,
                  action_qty=40), True, (1_150, 40, "list")),
        (slot_row(side="buy", verdict="buy_complete", action="list", action_price=1_150,
                  action_qty=40, collect_gp=None), False, None),  # check the collection box
        (slot_row(side="buy", verdict="at_market"), False, None),
        (held_row(), False, (212, 386, "list")),
        (held_row(verdict="hold", suggested_ask=206), False, (206, 386, "list")),
        (held_row(), True, (206, 386, "list")),  # paused: list at break-even
        (held_row(cost_status="unknown", suggested_ask=None, break_even=None), False,
         (212, 386, "list")),
        (held_row(cost_status="unknown", suggested_ask=None, break_even=None), True, None),
        (held_row(suggested_ask=None), False, None),
    ],
)  # fmt: skip
def test_sell_and_offers_records_the_price_and_quantity_its_step_shows(r, stale, expected):
    calls = cockpit.sell_calls([r], stale, inventory_stale=False)
    assert [(c["price"], c["qty"], c["action"]) for c in calls] == ([expected] if expected else [])
    assert cockpit.sell_calls([held_row()], False, inventory_stale=True) == []


def test_checklists_and_bank_record_their_sells():
    plan = {
        "sells": [slot_row(slot=1, qty=100, filled=0, verdict="behind", action="reprice",
                           action_price=1_090, action_qty=100),
                  slot_row(slot=2, item_id=B, qty=50, filled=10, price=900),
                  slot_row(slot=3, verdict="no_trades", action="cancel", qty=5, filled=0)],
        "held": [{"item_id": B, "qty": 386, "verb": "List at", "price": 212, "why": "going",
                  "deadline": None},
                 {"item_id": A, "qty": 3, "verb": "Cut", "price": 990, "why": "past your limit",
                  "deadline": None},
                 {"item_id": A + 9, "qty": 7, "verb": None, "price": None, "why": None,
                  "deadline": None}],
        "collect": [slot_row(slot=4, side="buy", verdict="buy_complete", action="list",
                             action_price=850, action_qty=50)],
    }  # fmt: skip
    calls = cockpit.checklist_sell_calls(plan, "night", inventory_stale=False)
    assert [(c["panel"], c["slot"], c["item_id"], c["price"], c["qty"], c["action"])
            for c in calls] == [
        ("night", 1, A, 1_090, 100, "reprice"),
        ("night", 2, B, 900, 40, "keep"),
        ("night", None, B, 212, 386, "list"),
        ("night", None, A, 990, 3, "cut"),
        ("night", 4, A, 850, 50, "list"),
    ]  # fmt: skip
    assert len(cockpit.checklist_sell_calls(plan, "morning", inventory_stale=True)) == 3
    assert cockpit.checklist_sell_calls({"schedule": None, "candidates": []}, "night", False) == []
    bank = {"rows": [{"item_id": B, "qty": 20, "ask": 5_000, "usual": 4_000, "proceeds": 98_000}]}
    assert cockpit.bank_sell_calls(bank, market_stale=True) == []
    calls = cockpit.bank_sell_calls(bank, market_stale=False)
    assert [(c["panel"], c["price"], c["qty"], c["record"]) for c in calls] == [
        ("bank", 5_000, 20, {"usual": 4_000, "proceeds": 98_000})
    ]


@pytest.fixture
def board(setup, monkeypatch):  # noqa: F811
    """The board's calls by offer price (else the real rule), as test_freed_plan sets them."""
    cfg, held = setup
    chosen = {
        1_100: Call("behind", "reprice", 1_090, 100, 40),
        900: Call("at_market"),
        800: Call("buy_complete", "list", 850, 50, 30, collect_gp=0, collect_qty=50),
    }
    real = trade_log.slot_call

    def slot_call(**kw):
        return chosen.get(kw["price"]) or real(**kw)

    monkeypatch.setattr(trade_log, "slot_call", slot_call)
    held[:] = [{"item_id": B + 5, "name": "Darts", "qty": 386, "listed_qty": 0, "avg_cost": 201,
                "cost_qty": 386, "cost_status": "known", "verdict": "list", "break_even": 206,
                "suggested_ask": 212, "market_ask": 212, "market_15m": 212, "basis": "market",
                "note": None, "expected_profit_gp": 1_000, "flags": [], "age_s": 600}]  # fmt: skip
    save(cfg, {0: ("SELLING", A, 1_100, 100, 0, 0), 1: ("SELLING", B, 900, 50, 0, 0),
               2: ("BOUGHT", A + 2, 800, 50, 50, 40_000)})  # fmt: skip
    return cfg


def test_the_page_records_what_sell_and_offers_shows_and_the_checklist_its_own(board):
    with TestClient(create_app(board, run_ingest=False, clock=lambda: NOW)) as client:
        sell = client.get("/flip/section/sell").text
        client.get("/flip")
    with closing(db.account_connection(board)) as conn:
        rows = {r[:7] for r in stored(conn)}
    assert rows == {
        ("sell", 0, A, 1_090, 100, "behind", "reprice"),
        ("sell", 1, B, 900, 50, "at_market", "keep"),
        ("sell", 2, A + 2, 850, 50, "buy_complete", "list"),
        ("sell", None, B + 5, 212, 386, "list", "list"),
    }
    # Each recorded price is the one the row offers to copy.
    for price in (1_090, 850, 212):
        assert f'data-copy="{price}"' in sell
    with TestClient(create_app(board, run_ingest=False, clock=lambda: NOW)) as client:
        assert client.get(f"/flip?mode=night&started={NOW}").status_code == 200
    with closing(db.account_connection(board)) as conn:
        night = {r[:7] for r in stored(conn) if r[0] == "night"}
    assert night == {
        ("night", 0, A, 1_090, 100, "behind", "reprice"),
        ("night", 1, B, 900, 50, "at_market", "keep"),
        ("night", None, B + 5, 212, 386, None, "list"),
        ("night", 2, A + 2, 850, 50, "buy_complete", "list"),
    }


def test_a_failure_undoes_only_its_own_rows_and_is_logged_once(setup, monkeypatch, caplog):  # noqa: F811
    cfg, _ = setup
    monkeypatch.setattr(shown_sells, "_failed", False)
    with closing(db.account_connection(cfg)) as conn:
        with conn:
            conn.execute("INSERT INTO settings(key, value_json) VALUES ('before', '1')")
            # A float price: the STRICT INTEGER column refuses it after the first row is written.
            assert not shown_sells.record_quietly(conn, [row(), row(slot=3, price=1.5)], NOW)
            assert shown_sells.record_quietly(conn, [row(slot=4)], NOW)
        assert conn.execute("SELECT value_json FROM settings WHERE key = 'before'").fetchone()
        assert [r[1] for r in stored(conn)] == [4]
    assert cockpit._sell_call("sell", 1, {"item_id": A}, 212.0, 5, "list") == []
    assert cockpit._sell_call("sell", 1, {"item_id": A}, 212, True, "list") == []
    assert len(caplog.records) == 1 and "sell calls shown failed" in caplog.records[0].message


def test_a_failing_sell_record_leaves_the_buy_rows_and_the_page(board, monkeypatch, caplog):
    monkeypatch.setattr(shown_sells, "_failed", False)

    def broken(conn, rows, now):
        conn.execute(
            "INSERT INTO shown_sells (panel, slot, item_id, price, qty, verdict, action, "
            "record_json, first_ts, last_ts) VALUES ('sell', 0, 1, 1, 1, NULL, 'keep', '{}', 0, 0)"
        )
        raise RuntimeError("forced")

    monkeypatch.setattr(shown_sells, "record", broken)
    with TestClient(create_app(board, run_ingest=False, clock=lambda: NOW)) as client:
        assert client.get("/flip").status_code == 200
        assert client.get("/flip/section/sell").status_code == 200
    with closing(db.account_connection(board)) as conn:
        assert stored(conn) == []
        buys = conn.execute("SELECT count(*) FROM screener_recommendations").fetchone()[0]
    assert buys > 0
    assert [r.message for r in caplog.records if "sell calls" in r.message] == [
        "Recording the sell calls shown failed; they are not recorded"
    ]
