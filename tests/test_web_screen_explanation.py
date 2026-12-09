"""Empty and selected screens explain what blocked the plan, naming the real cause."""

from contextlib import closing
from dataclasses import replace

import pytest
import test_web_trade_log as t
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import screener
from ge_advisor.web.app import create_app


@pytest.fixture
def env(tmp_path, monkeypatch):
    cfg = t.make_cfg(tmp_path / "screen-explanation.db")
    result = [[], t.meta()]
    monkeypatch.setattr(screener, "run_screen", lambda *args, **kwargs: tuple(result))
    with (
        closing(seed_connection(cfg)) as conn,
        TestClient(create_app(cfg, run_ingest=False, clock=lambda: t.NOW)) as client,
    ):
        yield client, conn, result


def eligible(ep, selected=False, item=t.WHIP):
    return replace(t.cand(item_id=item, qty=1), ep=ep, selected=selected)


def test_selected_plan_shows_the_combined_estimate(env):
    client, _, result = env
    result[:] = [[eligible(6000, True), eligible(6000, True, t.BOND)], t.meta()]
    page = client.get("/flip").text
    buy = page.split('id="buy"', 1)[1].split("</section>", 1)[0]
    assert '<b class="pos" title="12,000 gp">≈ +12.0K</b> in 2 h if sells rest' in buy
    assert t.row(page, "plan", t.WHIP) and t.row(page, "plan", t.BOND)
    assert "data-reason=" not in buy


def test_items_too_dear_for_one_slot_are_not_blamed_on_the_filters(env):
    client, _, result = env
    result[:] = [[replace(eligible(12000), qty=0)], t.meta() | {"plan_slot_cash": 2_500_000}]
    page = client.get("/flip").text
    assert 'data-reason="slot_cash"' in page
    assert "Every passing item costs more than one slot's share of cash</b> (2.50M)" in page
    assert '<a href="/flip?slots=1">plan one slot</a>' in page
    assert '<table class="grid plan">' not in page


def test_overnight_top_failures_are_visible_without_waiting(env):
    client, _, result = env
    candidate = replace(
        t.cand(), passed=False, selected=False, ep=-1000, reasons=("score not positive",)
    )
    result[:] = [
        [candidate],
        t.meta()
        | {
            "passed": 0,
            "considered": 61,
            "failures": {
                "spread not persistent": 20,
                "price anomaly": 1,
                "too few backtest nights": 31,
                "trailing simulated profit per night is not positive": 9,
            },
        },
    ]
    section = client.get("/flip/section/overnight").text
    assert "No bid passes tonight" in section
    assert (
        "Nothing passed: 31 too few backtest nights; 20 spread not persistent;"
        " 9 trailing simulated profit per night is not positive; 1 price anomaly." in section
    )


def test_history_only_failures_distinguish_data_readiness(env):
    client, _, result = env
    result[:] = [
        [],
        t.meta() | {"passed": 0, "failures": {"short history": 5, "too few paired": 2}},
    ]
    page = client.get("/flip").text
    assert 'data-reason="history"' in page and '<a href="/quality">Data health</a>' in page
    result[1] = t.meta() | {"passed": 0, "failures": {"short history": 5, "price anomaly": 2}}
    assert 'data-reason="filtered"' in client.get("/flip").text


def test_missing_recent_prices_remain_a_distinct_empty_state(env):
    client, _, result = env
    result[:] = [[], t.meta() | {"newest_ts": None, "considered": 0}]
    page = client.get("/flip").text
    assert 'data-reason="no_market"' in page
    assert 'data-reason="filtered"' not in page
