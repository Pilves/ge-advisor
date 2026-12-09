"""Slot alerts (r68 U2): an opt-in per account, stored in settings, that the Flip page reads to
alert the person when an offer completes or a slot frees (static/slot-alerts.js). Off by default;
the page shows the switch and the strip the free-slot count the script compares."""

from contextlib import closing

from fastapi.testclient import TestClient
from test_end_of_session import NOW, A, save, setup  # noqa: F401 (setup: a fixture)

from ge_advisor import db, settings
from ge_advisor.web.app import create_app


def client(cfg):
    return TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW))


def test_off_by_default_and_the_switch_is_stored_per_account(setup):  # noqa: F811
    cfg, _ = setup
    with closing(db.account_connection(cfg)) as conn:
        assert settings.slot_alerts(conn) is False
        settings.set_slot_alerts(conn, True)
        assert settings.slot_alerts(conn) is True
        settings.set_slot_alerts(conn, False)
        assert settings.slot_alerts(conn) is False
        assert (
            conn.execute("SELECT count(*) FROM settings WHERE key = 'alerts.slots'").fetchone()[0]
            == 0
        )
        with conn:
            conn.execute("INSERT INTO settings(key, value_json) VALUES ('alerts.slots', '{')")
        assert settings.slot_alerts(conn) is False


def test_the_page_shows_the_switch_and_the_post_turns_it_on_and_off(setup):  # noqa: F811
    cfg, _ = setup
    save(cfg, {0: ("BUYING", A, 5_000, 1_000, 0, 0)})
    with client(cfg) as c:
        page = c.get("/flip").text
        assert 'id="slot-alerts" aria-pressed="false"' in page and ">Alerts off</button>" in page
        assert '<script defer src="/static/slot-alerts.js"></script>' in page
        assert c.post("/flip/alerts", data={"on": "true"}).status_code == 204
        assert 'id="slot-alerts" aria-pressed="true"' in c.get("/flip").text
        assert c.post("/flip/alerts", data={"on": "false"}).status_code == 204
        assert ">Alerts off</button>" in c.get("/flip").text
        refused = c.post(
            "/flip/alerts", data={"on": "true"}, headers={"origin": "https://elsewhere.example"}
        )
        assert refused.status_code == 403
        assert c.post("/flip/alerts", data={"on": "maybe"}).status_code == 422
    with closing(db.account_connection(cfg)) as conn:
        assert settings.slot_alerts(conn) is False


def test_the_strip_carries_the_free_slot_count(setup):  # noqa: F811
    cfg, _ = setup
    save(cfg, {0: ("BUYING", A, 5_000, 1_000, 0, 0), 3: ("SOLD", A + 1, 900, 10, 10, 9_000)})
    with client(cfg) as c:
        strip = c.get("/flip/section/strip").text
    assert 'data-free="6"' in strip and 'data-current="1"' in strip
