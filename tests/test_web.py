"""/healthz, /quality, /flip, /settings and the CLI, against a real SQLite file with ingest off.

The app gets a fixed clock and every test runs at two different minutes of the hour, so nothing
depends on when the suite runs.
"""

import re

import pytest
import test_web_trade_log as t
from fastapi.testclient import TestClient

from ge_advisor import db, screener
from ge_advisor.__main__ import main
from ge_advisor.config import Config
from ge_advisor.engine.model import Candidate
from ge_advisor.web.app import bucket_stale_after_s, create_app

H0 = 1794906000  # 2026-11-17T09:00Z


@pytest.fixture(params=[H0 + 7 * 60 + 13, H0 + 47 * 60 + 51], ids=["at-07", "at-47"])
def now(request):
    return request.param


@pytest.fixture
def cfg(tmp_path):
    return Config(db_path=tmp_path / "ge.db")


def seed(cfg, now, *, latest_age, newest_5m_age, newest_1h_age):
    """Ages are exact: the fetch_log key needn't be aligned for /healthz, only its age matters."""
    db.initialize_storage(cfg)
    conn = db.market_connection(cfg)
    db.set_poll_state(conn, "latest", ok_at=now - latest_age)
    db.upsert_latest(conn, [(2, 100, now - latest_age, 90, now - latest_age)], now - latest_age)
    db.record_fetch(conn, "5m", now - newest_5m_age, now, 200, 1500)
    db.record_fetch(conn, "1h", now - newest_1h_age, now, 200, 3000)
    db.set_poll_state(conn, "backfill", error="WikiAPIError: HTTP 503")
    conn.close()


def get(cfg, now, path):
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: now)) as client:
        return client.get(path)


def test_thresholds(cfg):
    # 2 periods + first-attempt delay + 300 s slack.
    assert (bucket_stale_after_s("5m", cfg), bucket_stale_after_s("1h", cfg)) == (915, 7530)


def test_healthz_ok_up_to_each_threshold(cfg, now):
    seed(cfg, now, latest_age=180, newest_5m_age=915, newest_1h_age=7530)
    resp = get(cfg, now, "/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["checks"] == {"latest": True, "5m": True, "1h": True}
    assert body["endpoints"]["latest"]["last_ok_age_s"] == 180
    assert body["endpoints"]["5m"]["newest_bucket_age_s"] == 915
    assert body["endpoints"]["1h"]["newest_bucket_age_s"] == 7530
    # Endpoints outside the checks are reported, not judged.
    assert body["endpoints"]["backfill"] == {
        "last_ok_age_s": None,
        "last_error": "WikiAPIError: HTTP 503",
    }


@pytest.mark.parametrize(
    ("ages", "failing"),
    [
        (dict(latest_age=181, newest_5m_age=600, newest_1h_age=3700), "latest"),  # > 3 x 60 s
        (dict(latest_age=30, newest_5m_age=916, newest_1h_age=3700), "5m"),
        (dict(latest_age=30, newest_5m_age=600, newest_1h_age=7531), "1h"),
    ],
)
def test_healthz_stale_one_second_past_each_threshold(cfg, now, ages, failing):
    seed(cfg, now, **ages)
    resp = get(cfg, now, "/healthz")
    assert resp.status_code == 503
    checks = resp.json()["checks"]
    assert [k for k, ok in checks.items() if not ok] == [failing]


def test_healthz_empty_db_is_unhealthy(cfg, now):
    resp = get(cfg, now, "/healthz")
    assert resp.status_code == 503
    assert resp.json()["checks"] == {"latest": False, "5m": False, "1h": False}


def test_quality_page_renders(cfg, now):
    seed(cfg, now, latest_age=30, newest_5m_age=600, newest_1h_age=7200)
    resp = get(cfg, now, "/quality")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    html = resp.text
    assert "<h1>Data health</h1>" in html
    assert "<td>/1h</td>" in html and "<td>/5m</td>" in html
    assert "Suspect (&lt; 50% of trailing median items)" in html
    assert "Duplicates can&#39;t happen" in html
    assert re.findall(r'<script src="([^"]+)"', html) == ["/static/htmx.min.js"]
    # The item count must be the number, not Jinja's dict.items method.
    latest_table = html.split("<h2>/latest</h2>", 1)[1]
    assert '<td class="n">1</td>' in latest_table
    assert "<td>30 s ago</td>" in latest_table
    assert "built-in method" not in html


def test_cli_quality(cfg, now, monkeypatch, capsys):
    monkeypatch.setenv("GE_DB_PATH", str(cfg.db_path))
    assert main(["quality"]) == 1
    assert "no database" in capsys.readouterr().err
    assert not cfg.db_path.exists()  # the report never creates a database

    seed(cfg, now, latest_age=30, newest_5m_age=600, newest_1h_age=7200)
    assert main(["quality"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Data quality at ")
    assert "/1h  " in out and "/5m  " in out


def test_cli_quality_refuses_an_unmigrated_db(cfg, now, monkeypatch, capsys):
    monkeypatch.setenv("GE_DB_PATH", str(cfg.db_path))
    seed(cfg, now, latest_age=30, newest_5m_age=600, newest_1h_age=7200)
    conn = db.market_connection(cfg)
    conn.execute("PRAGMA user_version = 0")  # as if the market baseline were pending
    conn.close()

    assert main(["quality"]) == 1
    assert "start the app once to migrate" in capsys.readouterr().err
    conn = db.market_connection(cfg)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 0  # untouched
    conn.close()


def test_root_serves_the_cockpit(cfg):
    with TestClient(create_app(cfg, run_ingest=False)) as client:
        r = client.get("/", follow_redirects=False)
    assert r.status_code == 200 and '<div id="cockpit">' in r.text
    assert r.text.index('id="how"') < r.text.index('id="daylow"') < r.text.index("<footer")


def test_item_history_page_and_unknown_item(cfg, now):
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: now)) as client:
        with db.market_connection(cfg) as conn:
            db.upsert_items(conn, [(2, "Cannonball", True, 11000, None, None, None)], now)
        page = client.get("/items/2")
        assert page.status_code == 200
        assert "<h1>Cannonball</h1>" in page.text
        assert "Recent market data is unavailable or stale" in page.text
        with db.market_connection(cfg) as conn:
            db.record_fetch(conn, "5m", int(now // 300 * 300) - 300, int(now), 200, 1500)
        assert "No recent trades" in client.get("/items/2").text
        assert client.get("/items/999999").status_code == 404


# --- /flip, with run_screen replaced by canned candidates ------------------------------------

NOW = H0 + 3 * 3600 + 13
NEWEST = NOW - 13 - 7 * 60  # 11:53Z bucket start, 7 min old


def cand(
    name, *, item_id=1, passed=True, selected=False, ep=1000.0, flags=(), reasons=(), **numbers
):
    return Candidate(
        item_id=item_id,
        name=name,
        passed=passed,
        reasons=reasons,
        flags=flags,
        bid=1_234_567,
        ask=1_260_000,
        unit_profit=567,
        qty=40,
        capital_tied=49_382_680,
        ep=ep,
        ep_per_capital=0.0123,
        t_roundtrip_h=0.75,
        selected=selected,
        numbers={"med_low": 1_234_566.5, "capture": 0.05, "K": 12, "vol_ratio": None} | numbers,
    )


def meta(newest=NEWEST, **kw):
    return {
        "recent_ts": (newest,),
        "suspect_excluded": [newest - 300],
        "newest_ts": newest,
        "considered": 1500,
        "prefiltered": 1300,
        "evaluated": 200,
        "passed": 2,
        "failures": {"spread not persistent": 1250, "price anomaly": 12},
        "timings_ms": {"total": 321},
        "cached": False,
    } | kw


def test_overnight_page_uses_overnight_engine(cfg, monkeypatch):
    calls = []

    def run_screen(conn, now, cfg, params, ctx, mode="session"):
        calls.append((mode, params))
        return [cand("Test item", selected=True)], meta()

    monkeypatch.setattr(screener, "run_screen", run_screen)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        # Overnight is a cockpit section: the old address opens it there.
        page = client.get("/overnight", follow_redirects=False)
        assert page.status_code == 303
        assert page.headers["location"] == "/flip?open=overnight#overnight"
        assert 'id="overnight"' in client.get(page.headers["location"]).text
        section = client.get("/flip/section/overnight")
    assert section.status_code == 200
    assert t.copied(t.row(section.text, "night", 1)) == {
        "Buy": 1_234_567,
        "Sell": 1_260_000,
        "Qty": 40,
    }
    mode, params = calls[-1]
    assert mode == "overnight" and params.horizon_h == 8 and params.baseline_days == 15


@pytest.fixture
def screen(monkeypatch):
    """Sets what run_screen returns; records the contexts it was called with."""
    state = {"result": ([], meta()), "ctx": []}

    def run_screen(conn, now, cfg, params, ctx):
        state["ctx"].append(ctx)
        return state["result"]

    monkeypatch.setattr(screener, "run_screen", run_screen)
    return state


def test_flip_renders_the_plan_ideas_numbers_and_flags(cfg, screen):
    screen["result"] = (
        [
            cand("Big EP", item_id=2, ep=9000.0),
            cand("Top pick", selected=True, flags=("market moved", "buy limit unknown")),
            cand("Rejected", item_id=3, passed=False, reasons=("price anomaly (z = 5.0 > 4)",)),
        ],
        meta(),
    )
    resp = get(cfg, NOW, "/flip")
    assert resp.status_code == 200
    html = resp.text
    assert re.search(r'<a href="/flip" aria-current="page">(<svg[^>]*>.*?</svg>)?Flip</a>', html)
    # No opening balance yet: the plan is sized from the labelled example amount.
    assert t.strip(html) == {"budget-source": "example", "budget": "14000000", "slots": "8"}

    # The selected offer is the plan; the passed but unselected one is an idea.
    plan = t.row(html, "plan", 1)
    assert t.copied(plan) == {"Buy": 1_234_567, "Sell": 1_260_000, "Qty": 40}
    assert '<span class="tag risk" title="market moved">price moved</span>' in plan
    assert '<span class="tag risk" title="buy limit unknown">buy limit unknown</span>' in plan
    assert t.row(html, "plan", 2) is None and t.row(html, "idea", 2) is not None
    assert t.row(html, "plan", 3) is None and t.row(html, "idea", 3) is None
    why = html.split('id="why-1"', 1)[1].split("</tr>", 1)[0]
    assert "<dt>med_low</dt><dd>1,234,566.5</dd>" in why
    assert "<dt>capture</dt><dd>0.05</dd>" in why
    assert "<dt>K</dt><dd>12</dd>" in why
    assert "<dt>vol_ratio</dt><dd>–</dd>" in why

    left_out = html.split('id="filter-reasons"', 1)[1].split("</details>", 1)[0]
    assert '<td>spread not persistent</td><td class="n">1,250</td>' in left_out
    assert '<td>too little recent 5-minute data</td><td class="n">1,300</td>' in left_out


def test_flip_caps_the_ideas_at_30_rows(cfg, screen):
    screen["result"] = ([cand(f"Item {i}", item_id=i) for i in range(1, 61)], meta())
    html = get(cfg, NOW, "/flip").text
    assert html.count('<tbody id="idea-') == 30
    assert "<b>30</b> passed without a slot" in html


def test_flip_without_usable_buckets(cfg, screen):
    # What run_screen returns when load_stage1 finds no bucket.
    empty = {"recent_ts": (), "suspect_excluded": [], "newest_ts": None, "considered": 0}
    screen["result"] = ([], empty | {"prefiltered": 0, "failures": {}, "timings_ms": {"total": 1}})
    html = get(cfg, NOW, "/flip").text
    assert 'data-reason="no_market"' in html
    assert '<table class="grid plan">' not in html


def test_flip_with_nothing_passing(cfg, screen):
    screen["result"] = ([cand("Rejected", passed=False, reasons=("x (1)",))], meta(passed=0))
    html = get(cfg, NOW, "/flip").text
    assert 'data-reason="filtered"' in html
    assert "1,250 spread not persistent; 12 price anomaly." in html
    assert '<table class="grid plan">' not in html


def test_healthz_rejects_future_poll_success(cfg, now):
    seed(cfg, now, latest_age=-60, newest_5m_age=600, newest_1h_age=3700)
    response = get(cfg, now, "/healthz")
    assert response.status_code == 503
    assert response.json()["checks"]["latest"] is False


def test_healthz_does_not_trust_a_recent_partial_bucket(cfg, now):
    seed(cfg, now, latest_age=30, newest_5m_age=600, newest_1h_age=3700)
    with db.market_connection(cfg) as conn:
        # Several complete but old buckets establish the normal market count.
        for i in range(10):
            db.record_fetch(conn, "5m", now - 1200 - i * 300, now, 200, 1500)
        db.record_fetch(conn, "5m", now - 600, now, 200, 10)
    response = get(cfg, now, "/healthz")
    assert response.status_code == 503
    assert response.json()["checks"]["5m"] is False


def test_healthz_empty_latest_success_does_not_refresh_old_data(cfg, now):
    seed(cfg, now, latest_age=30, newest_5m_age=600, newest_1h_age=3700)
    with db.market_connection(cfg) as conn:
        conn.execute("UPDATE latest SET fetched_at = ?", (now - 181,))
    response = get(cfg, now, "/healthz")
    assert response.status_code == 503
    assert response.json()["checks"]["latest"] is False
