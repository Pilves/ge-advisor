"""Decision-facing estimates must expose their execution and loss assumptions."""

from contextlib import closing
from dataclasses import replace
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
import test_web_trade_log as t
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import db, screener
from ge_advisor.config import Config
from ge_advisor.engine.model import Candidate
from ge_advisor.engine.overnight import execution_schedule
from ge_advisor.web.app import create_app

NOW = 1794906450


@pytest.fixture
def client(tmp_path, monkeypatch):
    cfg = Config(db_path=tmp_path / "ge.db")
    candidate = Candidate(
        item_id=2,
        name="Cannonball",
        passed=True,
        reasons=(),
        flags=(),
        bid=1000,
        ask=1100,
        unit_profit=78,
        qty=20,
        capital_tied=20000,
        ep=2400,
        ep_per_capital=0.12,
        t_roundtrip_h=0.5,
        selected=True,
        numbers={"reaction_minutes": 5, "stress_exit": 900, "exit_loss": 2360},
    )
    meta = {
        "newest_ts": NOW - 600,
        "suspect_excluded": (),
        "stale": False,
        "considered": 1,
        "prefiltered": 0,
        "failures": {},
        "timings_ms": {},
    }

    def screen(*args, **kwargs):
        mode = kwargs.get("mode", args[5] if len(args) > 5 else "session")
        if mode == "overnight":
            return [
                replace(
                    candidate,
                    t_roundtrip_h=24,
                    numbers={
                        **candidate.numbers,
                        "hold_h": 24,
                        "buy_end_at": NOW + 8 * 3600,
                        "sell_start_at": NOW + 21 * 3600,
                        "sell_end_at": NOW + 24 * 3600,
                        "exit_window_h": 3,
                        "schedule_tz": "Europe/Tallinn",
                    },
                )
            ], meta
        return [candidate], meta

    monkeypatch.setattr(screener, "run_screen", screen)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        with closing(seed_connection(cfg)) as conn:
            db.upsert_items(conn, [(2, "Cannonball", True, 11000, None, None, None)], NOW)
        yield client


def test_item_explanation_keeps_stress_reference_separate_from_profit(client):
    response = client.get("/items/2")
    assert response.status_code == 200
    html = response.text
    assert "Return and exit scenario" in html
    assert "Scenario exit price per item</dt><dd>900 gp" in html
    assert "Scenario loss on this lot</dt><dd>2,360 gp" in html
    assert "not a guaranteed loss limit" in html


def test_overnight_plan_covers_the_wait_and_the_full_selling_window(client):
    section = client.get("/flip/section/overnight").text
    assert t.row(section, "night", 2) is not None
    # 11:07 Tallinn: bids rest for 8 hours, then sell for the rest of the 18:00-23:00 session.
    schedule = execution_schedule(NOW, 8, 18, 23, "Europe/Tallinn")
    start, end = (
        datetime.fromtimestamp(ts, ZoneInfo("Europe/Tallinn")).strftime("%H:%M")
        for ts in (schedule.sell_start_at, schedule.sell_end_at)
    )
    assert (start, end) == ("19:07", "23:00")
    assert f"sell {start}–{end}</p>" in section


@pytest.mark.parametrize("limit", [2000, None])
def test_shared_allowance_explanation_includes_sibling_usage_and_missing_limit(
    client, monkeypatch, limit
):
    original = screener.run_screen

    def screen(*args, **kwargs):
        candidates, meta = original(*args, **kwargs)
        return [
            replace(
                c,
                buy_limit_group=9,
                passed=limit is not None,
                numbers={
                    **c.numbers,
                    "shared_group": "Synthetic family",
                    "shared_limit": limit,
                    "shared_used": 1700,
                },
            )
            for c in candidates
        ], meta

    monkeypatch.setattr(screener, "run_screen", screen)
    html = client.get("/items/2").text
    assert "Synthetic family share a buy allowance" in html
    assert "Recent observed purchases across the listed doses: 1,700 units" in html
    if limit is None:
        assert "shared limit is unavailable or inconsistent, so this family is paused" in html
    else:
        assert "Combined limit: 2,000 units" in html
        why = client.get("/flip").text.split('id="why-2"', 1)[1].split("</tr>", 1)[0]
        assert "<dt>shared_group</dt><dd>Synthetic family</dd>" in why
        assert "<dt>shared_used</dt><dd>1,700</dd>" in why
        assert "<dt>shared_limit</dt><dd>2,000</dd>" in why


def test_overnight_shared_group_keeps_link_when_usage_numbers_are_absent(client, monkeypatch):
    screen = screener.run_screen

    def overnight(*args, **kwargs):
        candidates, meta = screen(*args, **kwargs)
        return [
            replace(c, buy_limit_group=9, numbers=c.numbers | {"shared_group": "Synthetic family"})
            for c in candidates
        ], meta

    monkeypatch.setattr(screener, "run_screen", overnight)
    response = client.get("/items/2?mode=overnight")
    assert response.status_code == 200
    assert "Synthetic family share a buy allowance" in response.text
    assert "/overnight#buy-limit-allowances" in response.text
    assert "Recent observed purchases across the listed doses" not in response.text
    assert "Combined limit:" not in response.text
    assert "this family is paused" not in response.text
