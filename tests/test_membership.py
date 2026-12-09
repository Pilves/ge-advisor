"""Membership is a time expense. Acquiring a bond only changes the next renewal budget."""

import json
import re
from contextlib import closing
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
import test_profit_report as pnl
from fastapi.testclient import TestClient

from ge_advisor import db, ge_events, membership
from ge_advisor.engine.filters import TRADEABLE_BOND
from ge_advisor.web.app import create_app

ZONE = ZoneInfo(pnl.TZ)


@pytest.fixture
def cfg(tmp_path):
    cfg = pnl.seed_profit_db(tmp_path)
    with closing(db.account_connection(cfg)) as conn, conn:
        fill(conn, pnl.NOW - 300, 2, 10_101_000)
    with closing(db.market_connection(cfg)) as conn, conn:
        db.upsert_latest(
            conn, [(TRADEABLE_BOND, 11_500_000, pnl.NOW - 60, None, None)], fetched_at=pnl.NOW
        )
    return cfg


def fill(conn, ts, qty, unit):
    offset = ge_events.cursor(conn)["offset"]
    ge_events.save(
        conn,
        {
            "from": offset,
            "to": offset + 500,
            "anchor": "bc" * 32,
            "eof": True,
            "read_at": (ts + 20) * 1000,
            "skipped": 0,
            "events": pnl.trade(ts, 7, "buy", TRADEABLE_BOND, unit, qty, unit * qty),
        },
        ts + 20,
    )


def test_three_bonds_buy_then_redeem(cfg):
    now = pnl.NOW
    due_date = datetime.fromtimestamp(now, ZONE).date() + timedelta(days=6)
    due = int(datetime.combine(due_date, datetime.min.time(), tzinfo=ZONE).timestamp())
    save = dict(action="save", version=0, expires=str(due_date), held=2, bonds=3)
    path = "/pnl/membership"
    with TestClient(create_app(cfg, clock=lambda: now, run_ingest=False)) as client:
        assert (
            client.post(path, data=save, headers={"Origin": "https://elsewhere.test"}).status_code
            == 403
        )
        assert "Set up a renewal plan" in client.get("/pnl").text
        page = client.post(path, data=save)
        assert page.status_code == 200
        assert "Buy 1 more bond when membership expires" in page.text
        assert "20,202,000 gp" in page.text and "31,702,000 gp" in page.text
        strip = client.get("/flip/section/strip").text
        assert "Membership renewal due" not in strip and "Today after membership" in strip
        with closing(db.account_connection(cfg)) as conn:
            plan = membership.load(conn)
            report = pnl.report(cfg)
            membership.apply_to_report(report, plan, now)
            assert plan["estimate"]["cost"] == 31_702_000
            assert report["period"]["membership_gp"] > 0
            series = json.loads(re.search(r'id="curve-data">(.*?)</script>', page.text).group(1))
            assert series["net"][0] == 0
            assert series["net"][-1] == series["realised"][-1] - report["period"]["membership_gp"]
        assert client.post(path, data=save).status_code == 409
        assert client.post(path, data=dict(action="redeem", version=1)).status_code == 422
        now = due + 3600
        assert "Buy 1 more bond" in client.get("/flip/section/strip").text
        with closing(db.account_connection(cfg)) as conn, conn:
            fill(conn, now - 120, 1, 9_000_001)
        assert "3 bonds ready" in client.get("/flip/section/strip").text
        assert "29,202,001 gp" in client.get("/pnl").text
        recorded = dict(action="redeem", version=1)
        assert client.post(path, data=recorded, follow_redirects=False).status_code == 303
        assert client.post(path, data=recorded).status_code == 409
        assert "Membership renewal due" not in client.get("/flip/section/strip").text
        with closing(db.account_connection(cfg)) as conn:
            plan = membership.load(conn)
            end = now + 45 * membership.DAY
            assert plan["due"] == end
            assert membership.view(conn, plan, now)["held"] == 0
            assert membership.expense(plan, due, now) == 0
            assert membership.expense(plan, now, now + 45 * membership.DAY) == 29_202_001
            assert membership.expense(plan, end, end + membership.DAY) == 0
            middle = now + 5 * membership.DAY + 1234
            assert (
                membership.expense(plan, now, middle) + membership.expense(plan, middle, end)
                == 29_202_001
            )


def test_one_bond_early_renewal_unknown_opening_cost_and_stale_quote(cfg):
    now = pnl.NOW + membership.DAY
    expires = datetime.fromtimestamp(now, ZONE).date() + timedelta(days=2)
    with TestClient(create_app(cfg, clock=lambda: now, run_ingest=False)) as client:
        # Three reported on hand, only two known in the ledger. The third is an opening balance.
        data = dict(action="save", version=0, expires=str(expires), held=3, bonds=1)
        assert "Awaiting price" in client.post("/pnl/membership", data=data).text
        form = dict(action="redeem", version=1)
        assert client.post("/pnl/membership", data=form).status_code == 422
        with closing(db.account_connection(cfg)) as conn:
            plan = membership.load(conn)
            assert membership.expense(plan, pnl.NOW, now) is None
            starts = plan["due"]
        assert client.post("/pnl/membership", data=form | {"paid_gp": "10m"}).status_code == 200
        with closing(db.account_connection(cfg)) as conn:
            plan = membership.load(conn)
            assert plan["due"] == starts + 14 * membership.DAY
            assert membership.expense(plan, starts, plan["due"]) == 10_000_000
            remaining = membership.view(conn, plan, now)
            assert (remaining["held"], remaining["total"]) == (2, 10_101_000)


def test_late_fills_and_an_open_plan_form_preserve_bonds(cfg):
    now = pnl.NOW
    expires = datetime.fromtimestamp(now, ZONE).date() + timedelta(days=6)
    form = dict(action="save", version=0, expires=str(expires), held=2, bonds=1)
    with TestClient(create_app(cfg, clock=lambda: now, run_ingest=False)) as client:
        assert client.post("/pnl/membership", data=form).status_code == 200
        now += 600
        assert (
            client.post("/pnl/membership", data=dict(action="redeem", version=1)).status_code == 200
        )
        # The Bridge uploads an additional fill from just before the redemption.
        with closing(db.account_connection(cfg)) as conn, conn:
            fill(conn, now - 100, 1, 9_000_005)
            plan = membership.load(conn)
            assert membership.view(conn, plan, now)["held"] == 2
            expires = datetime.fromtimestamp(plan["due"], ZONE).date()
        # The user only edited the next bundle size while the fill was arriving.
        edit = form | dict(version=2, bonds=3, held=1, displayed_held=1, expires=str(expires))
        assert client.post("/pnl/membership", data=edit).status_code == 200
        with closing(db.account_connection(cfg)) as conn:
            plan = membership.load(conn)
            assert plan["estimate"]["days"] == 14
            view = membership.view(conn, plan, now)
            assert (view["held"], view["spent"], view["missing"]) == (2, 19_101_005, 1)
