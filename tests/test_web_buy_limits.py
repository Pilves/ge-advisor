"""Allowance visibility survives filtered recommendations and collection of observed buys."""

from contextlib import closing

import pytest
import test_ge_bridge as bridge_fixture
import test_web_trade_log as t
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import db, ge_bridge, screener
from ge_advisor.web.app import create_app


@pytest.fixture
def env(tmp_path, monkeypatch):
    cfg = t.make_cfg(tmp_path / "limits-web.db")
    clock = t.Clock(t.NOW)
    candidates = []
    monkeypatch.setattr(screener, "run_screen", lambda *args, **kwargs: (candidates, t.meta()))
    with (
        closing(seed_connection(cfg)) as conn,
        TestClient(create_app(cfg, run_ingest=False, clock=clock)) as client,
    ):
        yield client, conn, clock, candidates, cfg


def observed(now, *, filled=0):
    data = bridge_fixture.observation() | {
        "saved_at": now,
        "bank_seen": now - 20,
        "inventory_cash": 10000000,
    }
    data["slots"][0] = data["slots"][1] | {"slot": 0}
    if filled:
        data["slots"][0].update(
            state="BOUGHT",
            item_id=t.WHIP,
            price=1000,
            qty=filled,
            filled=filled,
            spent=1000 * filled,
        )
    return data


def allowance_row(page, item=t.WHIP):
    return page.split(f'<tr data-limit-item="{item}">', 1)[1].split("</tr>", 1)[0]


@pytest.mark.parametrize("path", ["/flip", "/overnight"])
@pytest.mark.parametrize("filled", [30, 70])
def test_collected_observed_buys_remain_visible_with_partial_or_exhausted_capacity(
    env, path, filled
):
    client, conn, clock, _, _ = env
    ge_bridge.save(conn, observed(t.NOW, filled=filled), t.NOW)
    clock.now += 1
    ge_bridge.save(conn, observed(clock.now), clock.now)  # The player collected the bought item.
    page = client.get(path).text
    row = allowance_row(page)
    assert f">{filled} / 70<" in row
    assert f'title="{filled} observed"' in row
    left = "<b>0</b>" if filled == 70 else "40"
    assert f'data-label="Left">{left}</td>' in row
    assert f'data-limit-release-at="{t.NOW + 14400}"' in row
    assert "data-overlap" in row  # the first sighting is an uncertain baseline
    assert screener.load_limit_used(conn, clock.now)[t.WHIP] == filled
    assert t.count(conn, "event_fills") == t.count(conn, "event_offers") == 0


def test_expired_usage_needs_server_refresh_and_does_not_claim_overall_eligibility(env):
    client, conn, clock, _, _ = env
    ge_bridge.save(conn, observed(t.NOW, filled=70), t.NOW)
    clock.now += 1
    ge_bridge.save(conn, observed(clock.now), clock.now)
    before = client.get("/flip").text
    assert 'data-label="Left"><b>0</b></td>' in allowance_row(before)
    clock.now = t.NOW + 14400
    after = client.get("/flip").text
    assert "data-limit-item=" not in after
    assert "No observed buys are counting toward a limit." in after
    assert screener.load_limit_used(conn, clock.now) == {}
    # A stale account observation plans a fresh session from the last snapshot instead of
    # pausing, independently of the elapsed allowance.
    assert t.strip(after)["budget-source"] == "last_seen"
    assert 'data-reason="no_cash"' not in after


def test_an_observed_active_buy_has_no_guaranteed_timer(env):
    client, conn, clock, _, _ = env
    data = observed(clock.now)
    data["slots"][0].update(state="BUYING", item_id=t.WHIP, price=1000, qty=1)
    ge_bridge.save(conn, data, clock.now)
    row = allowance_row(client.get("/flip").text)
    assert "open buy: no fixed release" in row and "data-limit-release-at=" not in row


def test_unknown_limit_does_not_invent_remaining_or_release_time(env):
    client, conn, _, _, _ = env
    conn.execute("UPDATE items SET buy_limit=NULL WHERE item_id=?", (t.WHIP,))
    conn.commit()
    ge_bridge.save(conn, observed(t.NOW, filled=10), t.NOW)
    row = allowance_row(client.get("/flip").text)
    assert ">10 / unknown<" in row and 'data-label="Left">–</td>' in row
    assert 'data-label="Next capacity">– <span' in row and "data-limit-release-at=" not in row


def test_shared_family_is_one_visible_allowance_row(env):
    client, conn, _, _, _ = env
    ids = (139, 141, 143, 2434)
    db.upsert_items(
        conn, [(i, f"Prayer dose {i}", True, 100, None, None, None) for i in ids], t.NOW
    )
    data = observed(t.NOW - 10)
    data["slots"][0].update(
        state="BOUGHT", item_id=139, price=100, qty=100, filled=100, spent=10_000
    )
    ge_bridge.save(conn, data, t.NOW - 10)
    page = client.get("/flip").text
    assert page.count("data-limit-item=") == 1
    row = allowance_row(page, 139)
    assert ">100 / 100<" in row and 'data-label="Left"><b>0</b></td>' in row
    assert 'title="Shared across 4 variants"' in row
