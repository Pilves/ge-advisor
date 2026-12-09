"""GE bond purchases arrive untradeable; a bond actually offered for sale is tradeable."""

from contextlib import closing

import test_start_of_day as morning
import test_web_trade_log as web
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import bank_snapshot, db, ge_bridge
from ge_advisor.engine.filters import TRADEABLE_BOND as BOND
from ge_advisor.engine.filters import UNTRADEABLE_BOND
from ge_advisor.web.app import create_app
from ge_advisor.web.cockpit import Cockpit


def market(conn):
    web.seed_market(conn)
    for ts in range(web.T - 2 * 3600, web.T, 300):
        db.upsert_buckets(conn, "5m", ts, [(BOND, 10_600_000, 10, 10_250_000, 10)])
    for ts in range(web.T - 7 * 86400, web.T, 3600):
        db.upsert_buckets(conn, "1h", ts, [(BOND, 8_000_000, 100, 7_900_000, 100)])


def test_bond_purchases_keep_their_escrow_and_only_release_observed_collections(tmp_path):
    cfg = web.make_cfg(tmp_path / "bond.db")
    now = web.NOW
    with closing(seed_connection(cfg)) as conn:
        market(conn)
        # An ordinary spread model would raise the bid and list the purchased units at 10.6M.
        morning.evening(
            conn,
            morning.OUT_OVER,
            [(0, BOND, 10_000_000, 2, 1, 9_900_000)],
            picked=[],
            login=now - 60,
        )
        slots = {
            0: ("BUYING", BOND, 10_000_000, 2, 1, 9_900_000),
            1: ("BOUGHT", BOND, 10_000_000, 1, 1, 9_800_000),
            2: ("CANCELLED_BUY", BOND, 10_000_000, 3, 1, 9_900_000),
            3: ("SOLD", BOND, 10_600_000, 1, 1, 10_600_000),
        }
        payload = web.bridge_snapshot(now, slots, inventory=[])
        payload["slots"][2].update(collected_gp=100_000, collected_qty=1)
        ge_bridge.save(conn, payload, now)
        c = Cockpit(conn, now, cfg, {})
        bid, bought, cancelled, sold = c.board
        assert bid["verdict"] == "personal_buy" and bid["action"] is None
        assert bid["filled"] == 1 and bid["avg_price"] == 9_900_000 and bid["raise_cash"] == 0
        assert bid["cancel_cash"] == 10_100_000 and c.planned[1]["amount"] == 1_000_000
        assert bought["action"] == cancelled["action"] == sold["action"] == "collect"
        assert [(r["collect_qty"], r["collect_gp"]) for r in (bought, cancelled, sold)] == [
            (1, 200_000),
            (0, 20_000_000),
            (0, 10_600_000),
        ]
        for row in (bid, bought, cancelled):
            assert row["listing_qty"] == 0 and row["owned_break_even"] is None
            assert row["unit_profit"] is None and row["exit_price"] is None
        assert sold["realised_profit_gp"] is None
        overnight_call = c.end_of_session["open_buys"][0]["call"]
        assert (overnight_call.action, overnight_call.frees) == ("leave", 10_100_000)
        start = c.start_of_day
        assert not start["bids"] and start["today"][0]["item_id"] == BOND
        assert (start["result"].unpriced, start["result"].worth) == (1, 0)
        for plan in (start, c.end_of_session):
            money = plan["money"]
            assert (money.freed, money.collect, money.amount) == (0, 30_800_000, 31_800_000)
            assert (money.leaving, money.listing, money.slots) == (1, 0, 7)
        with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(now))) as client:
            sell = client.get("/flip").text
            assert "Leave bid" in web.row(sell, "slot", 0)
            for slot in (1, 2):
                assert "Collect" in web.row(sell, "slot", slot)
                assert web.copied(web.row(sell, "slot", slot)) == {}
            assert "Bought: collect 1 and 200,000 gp" in client.get("/positions").text
            for mode, prefix in (("night", "eos"), ("morning", "sod")):
                body = client.get("/flip?mode=" + mode).text
                order = body.split(f'id="{prefix}-collect-1"', 1)[1].split("</tr>", 1)[0]
                assert "1 bought" in order and "then list" not in order
            assert not conn.execute("SELECT 1 FROM shown_sells WHERE item_id=?", (BOND,)).fetchone()


def test_only_a_physically_tradeable_bond_gets_a_sell_price_without_an_inferred_basis(tmp_path):
    cfg = web.make_cfg(tmp_path / "holdings.db")
    with closing(seed_connection(cfg)) as conn:
        market(conn)
        # There is an observed GE purchase, but the account separately holds an actual
        # tradeable bond and an untradeable one. The conversion fee was never observed.
        slots = {0: ("BOUGHT", BOND, 9_900_000, 2, 2, 19_800_000)}
        inventory = [(BOND, 1), (UNTRADEABLE_BOND, 1)]
        web.bridge(
            conn,
            (web.NOW - 120, {}),
            (web.NOW - 90, slots),
            (web.NOW - 60, {}, [(UNTRADEABLE_BOND, 2)]),
        )
        untradeable = Cockpit(conn, web.NOW, cfg, {}).holdings
        assert not untradeable["rows"] and not untradeable["gone"]
        web.bridge(conn, (web.NOW - 30, {}, inventory))
        assert not Cockpit(conn, web.NOW, cfg, {}).holdings["gone"]
        bank_snapshot.save(
            conn,
            {
                "saved_at": web.NOW,
                "items": [{"item_id": item, "qty": qty} for item, qty in inventory],
            },
            web.NOW,
        )
        c = Cockpit(conn, web.NOW, cfg, {})
        (held,) = c.holdings["rows"]
        assert held["item_id"] == BOND and held["qty"] == 1 and held["market_ask"] == 10_599_999
        assert held["cost_status"] == "unknown" and held["expected_profit_gp"] is None
        assert held["break_even"] is None
        assert [r["item_id"] for r in c.bank["rows"]] == [BOND]
        web.bridge(conn, (web.NOW, {1: ("SELLING", BOND, 10_500_000, 1, 0, 0)}))
        (listed,) = Cockpit(conn, web.NOW, cfg, {}).board
        assert listed["side"] == "sell" and listed["verdict"] == "at_market"
        assert listed["unit_cost"] is None and listed["unit_profit"] is None
