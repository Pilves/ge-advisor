"""Freshness: each feed's state at its thresholds (late one second past the expected sync plus
GRACE_S, stale one second past the threshold the page already applies), the strip's summary,
and the strip and Data health as rendered."""

import re
from contextlib import closing

import pytest
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import db, ge_bridge
from ge_advisor.config import Config
from ge_advisor.freshness import (
    FRESH,
    GRACE_S,
    LATE,
    NONE,
    STALE,
    bucket_feed,
    fmt_ago,
    game_feed,
    latest_feed,
    strip_view,
)
from ge_advisor.ingest import bucket_stale_after_s
from ge_advisor.web.app import create_app

CFG = Config()
NOW = 1_795_000_200  # a 5-minute boundary + 200 s


def states(feed, *times):
    return [feed.state(t) for t in times]


def test_latest_is_late_after_a_missed_poll_and_stale_after_three_polls():
    feed = latest_feed(NOW, 60)
    late, stale = NOW + 60 + GRACE_S, NOW + 180  # /healthz: 3 x latest_poll_s
    assert states(feed, NOW, late, late + 1, stale, stale + 1) == [FRESH, FRESH, LATE, LATE, STALE]
    assert latest_feed(None, 60).state(NOW) == NONE


@pytest.mark.parametrize("period", ["5m", "1h"])
def test_a_bucket_feed_is_late_past_the_next_buckets_fetch_and_stale_where_the_page_pauses(period):
    p = {"5m": 300, "1h": 3600}[period]
    delay = {"5m": CFG.first_delay_5m_s, "1h": CFG.first_delay_1h_s}[period]
    newest = NOW - NOW % p - p
    feed = bucket_feed(period, newest, newest + p + delay, CFG)
    late = newest + 2 * p + delay + CFG.empty_retry_s + GRACE_S
    stale = newest + bucket_stale_after_s(period, CFG)
    assert late < stale
    assert states(feed, late, late + 1, stale, stale + 1) == [FRESH, LATE, LATE, STALE]
    assert feed.data_at == newest and feed.synced == newest + p + delay


def ge(**over):
    return {"saved_at": NOW - 5, "checked_at": NOW - 3, "logged_in": True, "fresh": True} | over


@pytest.mark.parametrize(("every", "via"), [(15, "stream"), (60, "timer")])
def test_game_is_late_after_its_collectors_period(every, via):
    feed = game_feed(ge(), NOW - 1, every)
    late = NOW - 1 + every + GRACE_S
    assert states(feed, late, late + 1) == [FRESH, LATE]


def test_game_turns_stale_exactly_when_ge_bridge_stops_calling_it_fresh(tmp_path):
    # Consistency with ge_bridge.load: one second past MAX_AGE from the older of its times.
    with closing(db.connect(tmp_path / "g.db")) as conn:
        db.migrate(conn)
        snapshot = {
            "saved_at": NOW - 5,
            "logged_in": True,
            "bank_seen": NOW - 60,
            "bank_loaded": True,
            "inventory_loaded": True,
            "ge_loaded": True,
            "bank_cash": 0,
            "inventory_cash": 1,
            "slots": [
                {
                    "slot": i,
                    "state": "EMPTY",
                    "item_id": 0,
                    "price": 0,
                    "qty": 0,
                    "filled": 0,
                    "spent": 0,
                    "seen": True,
                }
                for i in range(8)
            ],
        }
        ge_bridge.save(conn, snapshot, NOW)
        for t in (NOW - 5 + ge_bridge.MAX_AGE, NOW - 4 + ge_bridge.MAX_AGE):
            loaded = ge_bridge.load(conn, t)
            feed = game_feed(loaded, NOW, 15)
            assert (feed.state(t) == STALE) is (not loaded["fresh"])


def test_logged_out_is_never_stale_but_late_when_the_link_is_quiet():
    feed = game_feed(ge(logged_in=False, fresh=False), NOW, 15)
    assert feed.stale_at is None
    assert states(feed, NOW + 15 + GRACE_S, NOW + 86_400) == [FRESH, LATE]


def prices(latest_age=10, newest_age=400, hourly_age=4000):
    newest = NOW - newest_age
    hourly = NOW - hourly_age
    return [
        bucket_feed("5m", newest, newest + 315, CFG),
        latest_feed(NOW - latest_age, 60),
        bucket_feed("1h", hourly, hourly + 3630, CFG),
    ]


def test_the_strip_shows_the_latest_poll_while_all_is_fresh():
    view = strip_view(prices(), game_feed(ge(), NOW - 2, 15), ge(), NOW)
    assert view["prices"]["label"] == "Prices" and view["prices"]["since"] == NOW - 10
    assert view["prices"]["state"] == FRESH and view["game"]["state"] == FRESH
    assert view["alerts"] == []
    # The page turns the fact late at the first feed's late time, without asking the server.
    assert view["prices"]["late_at"] == NOW - 10 + 60 + GRACE_S


def test_the_strip_names_a_late_feed_and_says_what_a_stale_one_means():
    late = strip_view(prices(newest_age=700), game_feed(ge(), NOW, 15), ge(), NOW)
    assert (late["prices"]["label"], late["prices"]["state"]) == ("Prices", LATE)
    assert late["prices"]["since"] == NOW - 700 and late["alerts"] == []

    stale_ge = ge(saved_at=NOW - 400, checked_at=NOW - 400, fresh=False)
    view = strip_view(prices(newest_age=1000), game_feed(stale_ge, NOW - 400, 60), stale_ge, NOW)
    assert view["prices"]["state"] == STALE and view["game"]["state"] == STALE
    assert view["alerts"] == [
        {"text": "Prices", "since": NOW - 1000, "then": "buy advice paused"},
        {"text": "Game state", "since": NOW - 400, "then": "offers shown as last seen"},
    ]


def test_stale_latest_poll_keeps_its_clock_and_warns_only_when_relevant():
    market = prices(latest_age=190)
    logged_out = bridge(NOW, logged_in=False) | {"checked_at": NOW}
    for state in (None, logged_out):
        view = strip_view(market, game_feed(state, NOW, 15), state, NOW)
        assert (view["prices"]["state"], view["prices"]["label"]) == (STALE, "Latest trades")
        assert view["alerts"] == []
    logged_out["slots"][0]["state"] = "SELLING"
    view = strip_view(market, game_feed(logged_out, NOW, 15), logged_out, NOW)
    assert view["alerts"][0]["then"] == "offer checks use older trades"


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0, "0 s"),
        (59, "59 s"),
        (60, "1 m"),
        (3599, "59 m"),
        (3600, "1 h"),
        (3660, "1 h 1 m"),
        (48 * 3600, "2 d"),
        (49 * 3600, "2 d 1 h"),
        (None, "–"),
        (-3, "0 s"),
    ],
)
def test_ages_read_compactly(seconds, text):
    assert fmt_ago(seconds) == text


# --- as rendered --------------------------------------------------------------------------------


def seed(cfg, now, *, latest_age, newest_age, logged_in=True, saved_age=5):
    with closing(seed_connection(cfg)) as conn:
        db.migrate(conn)
        db.upsert_items(conn, [(2, "Cannonball", True, 11000, None, None, None)], now)
        db.set_poll_state(conn, "latest", ok_at=now - latest_age)
        db.upsert_latest(conn, [(2, 200, now - 30, 190, now - 30)], now - latest_age)
        newest = (now - newest_age) // 300 * 300
        db.upsert_buckets(conn, "5m", newest, [(2, 200.0, 10, 190.0, 10)], fetched_at=newest + 315)
        hourly = (now - 3600) // 3600 * 3600
        db.upsert_buckets(conn, "1h", hourly, [(2, 200.0, 10, 190.0, 10)], fetched_at=hourly + 3630)
    return newest


def bridge(now, *, logged_in=True, saved_age=5):
    return {
        "saved_at": now - saved_age,
        "logged_in": logged_in,
        "bank_seen": now - 600,
        "bank_loaded": True,
        "inventory_loaded": True,
        "ge_loaded": True,
        "bank_cash": 0,
        "inventory_cash": 5_000_000,
        "slots": [
            {
                "slot": i,
                "state": "EMPTY",
                "item_id": 0,
                "price": 0,
                "qty": 0,
                "filled": 0,
                "spent": 0,
                "seen": True,
            }
            for i in range(8)
        ],
    }


HX = {"HX-Request": "true"}


def strip_of(page: str) -> str:
    return page.split('id="strip"', 1)[1].split("</section>", 1)[0]


def test_strip_all_fresh_takes_two_facts_and_no_alert(tmp_path):
    cfg = Config(db_path=tmp_path / "s.db")
    seed(cfg, NOW, latest_age=14, newest_age=400)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        assert (
            client.post("/integration/ge-bridge", json=bridge(NOW), headers=HX).status_code == 200
        )
        report = {"mode": "stream", "ok": True, "read": True, "error": None, "every": 15}
        assert client.post(
            "/integration/collector", json=report | {"since": NOW - 600}, headers=HX
        ).json() == {"ok": True}
        strip = strip_of(client.get("/flip").text)
    assert 'data-now="1795000200"' in client.get("/flip/section/strip").text
    assert re.search(
        r'<span class="k">Prices</span><span class="v" data-since="1795000186">14 s</span>', strip
    )
    assert re.search(
        r'<span class="k">Game</span><span class="v" data-since="1795000195">5 s</span>', strip
    )
    assert "timer</span>" not in strip and "alert" not in strip
    assert 'data-state="fresh"' in strip


def test_strip_says_what_stale_prices_and_a_stale_game_mean(tmp_path):
    cfg = Config(db_path=tmp_path / "s.db")
    seed(cfg, NOW, latest_age=14, newest_age=1300)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        client.post("/integration/ge-bridge", json=bridge(NOW, saved_age=400), headers=HX)
        strip = strip_of(client.get("/flip").text)
    alert = strip.split('class="fact wide alert" role="status">', 1)[1].split("</div>", 1)[0]
    assert re.findall(
        r"<b>(\w[\w ]*) <span data-since=\"\d+\">([^<]+)</span> old:</b> ([^<]+)<", alert
    ) == [
        ("Prices", "25 m", "buy advice paused"),
        ("Game state", "6 m", "offers shown as last seen"),
    ]
    assert '<a href="/connect">Check the connection on your RuneLite computer</a>' in alert
    assert strip.count('data-state="stale"') == 2
    # Stale, the game fact ages from the state's observation, not from the last contact.
    assert re.search(
        r'<span class="k">Game</span><span class="v" data-since="\d+">6 m</span>', strip
    )


def test_strip_logged_out_and_on_the_timer(tmp_path):
    cfg = Config(db_path=tmp_path / "s.db")
    seed(cfg, NOW, latest_age=14, newest_age=400)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        client.post(
            "/integration/ge-bridge", json=bridge(NOW, logged_in=False, saved_age=1500), headers=HX
        )
        report = {"mode": "timer", "ok": True, "read": True, "error": None, "every": 60}
        client.post("/integration/collector", json=report, headers=HX)
        strip = strip_of(client.get("/flip").text)
        assert (
            client.get("/integration/ge-bridge-events/cursor", headers=HX).json()["stream"] is False
        )
    logged_out = r'<span class="v">Logged out</span><span class="k"><span data-since="\d+">'
    assert re.search(logged_out + "25 m</span> ago</span>", strip)
    assert "alert" not in strip and "no sync" not in strip


def test_the_collector_report_is_checked(tmp_path):
    cfg = Config(db_path=tmp_path / "c.db")
    good = {"mode": "stream", "ok": True, "read": True, "error": None, "every": 15}
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        assert client.post("/integration/collector", json=good).status_code == 403
        for bad in (
            good | {"mode": "cron"},
            good | {"ok": "yes"},
            good | {"every": 0},
            good | {"error": "x" * 101},
            good | {"since": NOW + 3600},
            good | {"extra": 1},
            {"mode": "stream"},
        ):
            assert client.post("/integration/collector", json=bad, headers=HX).status_code == 422
        assert client.post("/integration/collector", json=good, headers=HX).status_code == 200
        cursor = client.get("/integration/ge-bridge-events/cursor", headers=HX).json()
        assert cursor["stream"] is True


def test_snapshot_posts_tell_new_data_from_a_repeat(tmp_path):
    cfg = Config(db_path=tmp_path / "p.db")
    app = create_app(cfg, run_ingest=False, clock=lambda: NOW)
    with TestClient(app) as client:
        pulse = app.state.pulse
        client.post("/integration/ge-bridge", json=bridge(NOW, saved_age=10), headers=HX)
        # The plugin's minute heartbeat: same account, newer observation.
        client.post("/integration/ge-bridge", json=bridge(NOW, saved_age=5), headers=HX)
        changed = bridge(NOW, saved_age=1)
        changed["inventory_cash"] = 4_000_000
        client.post("/integration/ge-bridge", json=changed, headers=HX)
    assert [c for _, c in pulse.arrivals("snapshot", 0)] == [True, False, True]


def test_data_health_shows_the_pipeline(tmp_path):
    cfg = Config(db_path=tmp_path / "q.db")
    seed(cfg, NOW, latest_age=14, newest_age=400)
    app = create_app(cfg, run_ingest=False, clock=lambda: NOW)
    with TestClient(app) as client:
        client.post("/integration/ge-bridge", json=bridge(NOW), headers=HX)
        report = {"mode": "stream", "ok": True, "read": True, "error": None, "every": 15}
        client.post("/integration/collector", json=report | {"since": NOW - 600}, headers=HX)
        app.state.pulse.fail("latest", NOW - 300, "WikiAPIError: HTTP 502")
        page = client.get("/quality").text
    pipeline = page.split('<h2 id="pipeline">', 1)[1].split("<h2>Buckets</h2>", 1)[0]
    rows = re.findall(
        r"<tr>\s*<td data-label=\"Feed\"><b>([^<]+)</b>.*?class=\"badge (\w+)\"", pipeline, re.S
    )
    assert rows == [
        ("Latest trades", "fresh"),
        ("5-minute prices", "fresh"),
        ("Hourly prices", "fresh"),
        ("Game state", "fresh"),
    ]
    assert "WikiAPIError: HTTP 502" in pipeline
    assert '<span class="badge fresh">connected</span>' in pipeline
    assert pipeline.count("<svg") == 7
