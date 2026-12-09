"""Maximum offers stay distinct from modeled fills."""

from contextlib import closing
from dataclasses import replace
from html import escape
from urllib.parse import urlencode

import pytest
import test_engine_score as engine_fixture
import test_web_trade_log as t
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import db, ge_bridge, screener
from ge_advisor.config import Config
from ge_advisor.web.app import create_app


def maximum_candidate(*, quantity=70, cash_cap=100, remaining=70, bound="buy limit"):
    return replace(
        t.cand(
            bid=1000,
            ask=1100,
            qty=quantity,
            max_order=1,
            cash_qty_cap=cash_cap,
            limit_remaining=remaining,
            offer_qty=quantity,
            quantity_bound=bound,
            expected_bought_qty=12,
            expected_completed_qty=8,
            expected_sold_units=8,
            expected_unsold_qty=4,
            expected_unsold_cost=4000,
            hold_h=2,
            buy_end_at=t.NOW + 3600,
            sell_start_at=t.NOW + 3900,
            sell_end_at=t.NOW + 7200,
            schedule_tz="Europe/Tallinn",
            reaction_minutes=5,
            stress_exit=900,
            exit_loss=quantity * 118,
        ),
        ep=624,
    )


@pytest.fixture
def env(tmp_path, monkeypatch):
    cfg = t.make_cfg(tmp_path / "max-order.db")
    clock = t.Clock(t.NOW)
    candidates = [maximum_candidate()]
    meta = t.meta() | {
        "plan_min_ep": 0,
        "plan_ep_before_minimum": 624,
        "plan_below_minimum": False,
    }
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: (candidates, meta))
    with (
        closing(seed_connection(cfg)) as conn,
        TestClient(create_app(cfg, run_ingest=False, clock=clock)) as client,
    ):
        yield client, conn, candidates, clock


@pytest.mark.parametrize("path", ["/flip", "/overnight"])
@pytest.mark.parametrize(
    "quantity,cash_cap,remaining,bound",
    [(70, 100, 70, "buy limit"), (20, 20, 70, "cash"), (20, 20, 20, "cash + buy limit")],
)
def test_maximum_offer_and_expected_fills_are_distinct(
    env, path, quantity, cash_cap, remaining, bound
):
    client, _, candidates, _ = env
    candidates[:] = [
        maximum_candidate(quantity=quantity, cash_cap=cash_cap, remaining=remaining, bound=bound)
    ]
    page = client.get(path).text
    # The whole offer is what the owner enters; the expected fills are an estimate beside it.
    assert t.copied(t.row(page, "plan", t.WHIP))["Qty"] == quantity
    why = page.split(f'id="why-{t.WHIP}"', 1)[1].split("</tr>", 1)[0]
    assert f"<dt>Sized by</dt><dd>{bound}</dd>" in why
    assert f"<dt>In 2 h</dt><dd>~8 of {quantity} sold if the sell rests: ≈ +624" in why
    assert '<span class="muted">· ~4 still listed</span>' in why


def test_unselected_ideas_are_listed(env):
    client, _, candidates, _ = env
    candidates.append(replace(maximum_candidate(), item_id=t.BOND, selected=False))
    page = client.get("/flip").text
    assert t.row(page, "plan", t.WHIP) is not None and t.row(page, "plan", t.BOND) is None
    assert t.row(page, "idea", t.BOND) is not None


def test_what_if_plan_links_keep_the_budget_slots_and_row_through_watch_actions(env):
    client, _, _, _ = env
    plan = "/flip?budget=1.5m&slots=2"
    row = plan + f"#plan-{t.WHIP}"
    detail = f"/items/{t.WHIP}?" + urlencode({"back": row})
    assert f'href="{escape(detail)}"' in t.row(client.get(plan).text, "plan", t.WHIP)
    item = client.get(detail)
    assert f'href="{escape(row)}">Back to Flip</a>' in item.text
    watched = client.post(f"/watchlist/{t.WHIP}", data={"action": "add", "return_to": detail})
    assert f'href="{escape(row)}">Back to Flip</a>' in watched.text
    assert f'name="return_to" value="{escape(detail)}"' in watched.text


@pytest.mark.parametrize("mode", ["session", "overnight"])
def test_item_detail_preserves_offer_and_estimate_distinction(env, mode):
    client, _, _, _ = env
    page = client.get(f"/items/{t.WHIP}?mode={mode}").text
    assert "Offer size and estimated fills" in page
    assert "Estimated units bought and sold</dt><dd>8 of 70" in page
    assert "Remaining buy allowance</dt><dd>70 units" in page
    assert "Per-lot scenario budget" not in page
    assert "time to repeat the trade" not in page


def test_unknown_allowance_is_visible_without_a_fabricated_remaining_limit(env):
    client, _, candidates, _ = env
    candidates[:] = [maximum_candidate(quantity=100, remaining=None, bound="cash")]
    plan = t.row(client.get("/flip").text, "plan", t.WHIP)
    assert '<dt>Buy limit left</dt><dd><span class="muted">unknown</span>' in plan


@pytest.mark.parametrize("failure", ["zero_cash", "exhausted_limit", "no_sell_window"])
def test_real_engine_item_capacity_rejections_render_without_forecast_fields(
    tmp_path, failure, set_params
):
    now = engine_fixture.NOW
    cfg = Config(db_path=tmp_path / "rejected-capacity.db", model_epoch=0)
    with closing(seed_connection(cfg)) as conn:
        db.migrate(conn)
        db.upsert_items(conn, [(1, "Capacity example", False, 250, None, None, 1)], now)
        item = engine_fixture.make_item()
        for period, buckets in (("5m", item.recent), ("1h", item.baseline)):
            for b in buckets:
                db.upsert_buckets(
                    conn,
                    period,
                    b.ts,
                    [(1, b.avg_high, b.high_vol, b.avg_low, b.low_vol)],
                    fetched_at=now - 1,
                )
        if failure == "zero_cash":  # GE Bridge sees no coins carried
            ge_bridge.save(conn, t.bridge_snapshot(now - 10) | {"inventory_cash": 0}, now - 10)
        if failure == "no_sell_window":
            set_params(horizon_h=0.25, reaction_minutes=60.0)
        if failure == "exhausted_limit":  # GE Bridge saw the whole limit bought, then sold
            bought = {0: ("BOUGHT", 1, 1003, 250, 250, 250 * 1003)}
            ge_bridge.save(conn, t.bridge_snapshot(now - 100, bought), now - 100)
            ge_bridge.save(conn, t.bridge_snapshot(now - 50), now - 50)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: now)) as client:
        response = client.get("/items/1")
    assert response.status_code == 200
    assert "Filtered out:" in response.text
    assert "Maximum quantity from cash and allowance" in response.text
    assert "not a recommended offer" in response.text
    assert "Estimated units bought and sold" not in response.text
    if failure == "no_sell_window":
        assert "no complete buy and sell windows fit" in response.text
        assert "250 units · limited by buy limit" in response.text
    else:
        assert "0 units · limited by" in response.text
