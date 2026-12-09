"""Last instant-sell and instant-buy on Flip's rows (web/last_trades.py, GET /flip/prices)."""

import json
import re
from contextlib import closing
from dataclasses import replace

import pytest
import test_web_trade_log as t
from fastapi.testclient import TestClient
from store_fixture import seed_connection
from test_cockpit_holding_watch import blocked_renderer
from test_public_runtime import ORIGIN, device

from ge_advisor import db, ge_bridge, holding_watch, screener
from ge_advisor.accounts import Registry
from ge_advisor.config import Config
from ge_advisor.web import last_trades
from ge_advisor.web.app import create_app
from ge_advisor.web.public import account_config, create_public_app, provision
from ge_advisor.web.render_cache import Policy

SIDE = re.compile(
    r'data-side="(low|high)" data-at="(\d*)"( data-old)?[^>]*><span class="mkt-l">([^<]+)</span>'
    r' <b>([^<]+)</b> <span class="mkt-a"(?: data-since="(\d+)")?>([^<]*)</span>'
)


def shown(fragment: str, item_id: int) -> dict:
    """side -> (label, number, data-at, data-since, age text, old) of the item's last trades."""
    box = fragment.split(f'<span class="mkt" data-mkt="{item_id}">', 1)[1]
    found = {}
    for side, at, old, label, number, since, age in SIDE.findall(box)[:2]:
        found[side] = (label, number, at, since, age, bool(old))
    return found


def latest(cfg, rows, fetched_at=t.T):
    with closing(db.market_connection(cfg)) as conn:
        db.upsert_latest(conn, rows, fetched_at=fetched_at)


def test_the_read_answers_only_the_asked_ids_from_the_market_file_alone(tmp_path):
    cfg = t.make_cfg(tmp_path / "market.db")
    latest(
        cfg,
        [
            (t.WHIP, 1_100, t.T - 30, 1_000, t.T - 20),
            (t.BOND, 5_000_000, t.T - 10, None, None),  # nobody sold at once on record
            (t.TBOW, None, None, 900, None),  # a price without a time is no trade to show
            (2, 200, t.T, 190, t.T),  # not asked for
        ],
    )
    whip = {"low": 1_000, "low_time": t.T - 20, "high": 1_100, "high_time": t.T - 30}
    expected = {
        t.WHIP: whip,
        t.BOND: {"low": None, "low_time": None, "high": 5_000_000, "high_time": t.T - 10},
        t.TBOW: {"low": None, "low_time": None, "high": None, "high_time": None},
    }
    assert last_trades.read(cfg, [t.WHIP, t.BOND, t.TBOW, 999, t.WHIP]) == expected
    assert last_trades.read(cfg, []) == {}
    # Only the market file is opened: an account store that does not exist changes nothing.
    nowhere = replace(cfg, accounts_dir=tmp_path / "no-such-account")
    assert last_trades.read(nowhere, [t.WHIP]) == {t.WHIP: whip}
    assert not (tmp_path / "no-such-account").exists()


@pytest.mark.parametrize(
    "text", ["a", "1,,2", "1;2", "0", "-1", "2147483648", "١", " 1", ",".join(["1"] * 201)]
)
def test_ids_are_up_to_200_item_ids_in_ascii_digits(text):
    with pytest.raises(ValueError):
        last_trades.parse_ids(text)


def test_ids_parse():
    assert last_trades.parse_ids("") == []
    assert last_trades.parse_ids("4151,13190") == [4151, 13190]
    assert len(last_trades.parse_ids(",".join(["1"] * 200))) == 200


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(screener, "_cached", None)
    cfg = t.make_cfg(tmp_path / "rows.db")
    with closing(seed_connection(cfg)) as conn:
        t.seed_market(conn)  # whip: instant-buy 1,100 at T-30, instant-sell 1,000 at T-20
        latest(cfg, [(t.BOND, 5_000_000, t.NOW - 70, None, None)])
        # The bow's instant-sell is 15 min 1 s old, its instant-buy unknown.
        latest(cfg, [(t.TBOW, None, None, 900_000_000, t.NOW - 901)])
        payload = t.bridge_snapshot(
            t.NOW - 30, {0: ("SELLING", t.BOND, 5_100_000, 1, 0, 0)}, inventory=[(t.TBOW, 1)]
        )
        payload["inventory_cash"] = 30_000
        ge_bridge.save(conn, payload, t.NOW - 30)
        holding_watch.save(conn, t.TBOW, t.NOW - 30, cfg)
    yield cfg


def test_buy_sell_and_kept_rows_show_both_sides_with_ages_a_dash_and_an_old_side(env):
    with TestClient(create_app(env, run_ingest=False, clock=lambda: t.NOW)) as client:
        page = client.get("/flip").text
        sell = client.get("/flip/section/sell").text
        buy = client.get("/flip/section/buy").text
    for fragment in (page, buy):
        plan = t.row(fragment, "plan", t.WHIP)
        assert shown(plan, t.WHIP) == {
            "low": ("instant-sell", "1,000", str(t.T - 20), str(t.T - 20), "33 s", False),
            "high": ("instant-buy", "1,100", str(t.T - 30), str(t.T - 30), "43 s", False),
        }
        # Separate from the prices to type, which keep their own labels.
        typed = t.copied(plan)
        assert (typed["Buy"], typed["Sell"]) == (1_001, 1_099)
    for fragment in (page, sell):
        slot = fragment.split('id="slot-0"', 1)[1].split("</tbody>", 1)[0]
        assert shown(slot, t.BOND) == {
            "low": ("instant-sell", "–", "", "", "", False),
            "high": ("instant-buy", "5,000,000", str(t.NOW - 70), str(t.NOW - 70), "1 m", False),
        }
        kept = fragment.split('id="kept-for-later"', 1)[1].split("</section>", 1)[0]
        old = str(t.NOW - 901)
        assert shown(kept, t.TBOW) == {
            "low": ("instant-sell", "900,000,000", old, old, "15 m", True),
            "high": ("instant-buy", "–", "", "", "", False),
        }


def test_a_section_served_from_an_earlier_computation_shows_the_current_trades(env):
    app = create_app(
        env, run_ingest=False, clock=lambda: t.NOW, render_policy=Policy(max_age_s=60, wait_s=0.01)
    )
    with TestClient(app) as client:
        assert shown(t.row(client.get("/flip").text, "plan", t.WHIP), t.WHIP)["low"][1] == "1,000"
        with blocked_renderer(client):
            latest(env, [(t.WHIP, 1_100, t.T - 30, 1_001, t.NOW - 2)], fetched_at=t.NOW)
            page = client.get("/flip").text
    assert 'id="upd-buy-' in page  # Buy now is the earlier computation's
    low = shown(t.row(page, "plan", t.WHIP), t.WHIP)["low"]
    assert low[1:3] == ("1,001", str(t.NOW - 2))


def test_the_endpoint_answers_the_asked_ids_and_refuses_anything_else(env):
    with TestClient(create_app(env, run_ingest=False, clock=lambda: t.NOW)) as client:
        response = client.get(f"/flip/prices?ids={t.WHIP},{t.TBOW},999")
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"
        assert response.json() == {
            str(t.WHIP): {"low": 1_000, "low_time": t.T - 20, "high": 1_100, "high_time": t.T - 30},
            str(t.TBOW): {
                "low": 900_000_000,
                "low_time": t.NOW - 901,
                "high": None,
                "high_time": None,
            },
        }
        assert client.get("/flip/prices").json() == {}
        for ids in ("4151,x", ",".join(["1"] * 201), "0"):
            assert client.get("/flip/prices", params={"ids": ids}).status_code == 422


def test_public_trades_need_a_session_and_are_the_same_market_rows_for_every_account(tmp_path):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    latest(cfg, [(t.WHIP, 1_100, t.T - 30, 1_000, t.T - 20), (t.BOND, 5_000_000, t.T, None, None)])
    reg = Registry(tmp_path / "registry.db", provision=lambda store: provision(cfg, store))
    app = create_public_app(cfg, registry=reg, origin=ORIGIN, clock=lambda: t.NOW, max_active=1)
    with TestClient(app, base_url=ORIGIN, follow_redirects=False) as client:
        url = f"/flip/prices?ids={t.WHIP},{t.BOND},{t.TBOW}"
        anonymous = client.get(url)
        assert anonymous.status_code == 401 and "low" not in anonymous.text
        answers = []
        for digest, carried in (("1" * 64, t.WHIP), ("2" * 64, t.BOND)):
            token, _ = reg.connect(digest)
            # Each player carries something different; neither changes what the read answers.
            with closing(db.account_connection(account_config(cfg, reg.device(token)))) as conn:
                payload = t.bridge_snapshot(t.NOW - 30, inventory=[(carried, 7)])
                ge_bridge.save(conn, payload, t.NOW - 30)
            response = client.get(url, headers=device(token))
            assert response.status_code == 200
            assert response.headers["Cache-Control"] == "private, no-store"
            answers.append(response.content)
    expected = {str(k): v for k, v in last_trades.read(cfg, [t.WHIP, t.BOND, t.TBOW]).items()}
    assert answers[0] == answers[1] and json.loads(answers[0]) == expected
    assert all(set(row) == {"low", "low_time", "high", "high_time"} for row in expected.values())
