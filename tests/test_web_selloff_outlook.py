import json
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from ge_advisor import db
from ge_advisor.accounts import DEVICE_COOKIE, Registry
from ge_advisor.config import Config
from ge_advisor.web.app import create_app
from ge_advisor.web.public import create_public_app, provision
from ge_advisor.web.selloff_outlook import MAX_BYTES, next_check, read_outlook

START = 1_800_000_000
SHARED = {
    "status": "scored",
    "issued_at": START - 14,
    "as_of": START,
    "horizon_end": START + 1800,
    "eligible_items": 114,
    "rows": [
        {
            "item_id": 1,
            "reference_gp": 1040.7,
            "drop_probability": 0.25,
            "low_p50_gp": 1011,
            "low_p10_gp": 986,
            "alert": True,
        }
    ],
}
ROUTE = "/market/selloffs"


@pytest.fixture
def cfg(tmp_path):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    with closing(db.market_connection(cfg)) as conn, conn:
        db.upsert_items(conn, [(1, "Example <item>", False, 13, 1, 1, 1)], START)
    return cfg


def publish(cfg, forecast=SHARED):
    (cfg.db_path.parent / "selloff-outlook.json").write_text(json.dumps(forecast))


def test_current_window_is_linked_read_only_and_names_escaped(cfg):
    early = {
        "item_id": 2,
        "reference_gp": 240,
        "low_p50_gp": 236,
        "low_p10_gp": 215,
        "onset_probability": 0.142,
        "onset_item_baseline": 0.10,
    }
    with closing(db.market_connection(cfg)) as conn, conn:
        db.upsert_items(conn, [(2, "Second example", False, 13, 1, 1, 1)], START)
    publish(cfg, SHARED | {"early_watch": early})
    now = [START - 5]
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: now[0])) as client:
        assert f'href="{ROUTE}"' in client.get("/market").text
        for when in (START - 5, START + 1799):
            now[0] = when
            response = client.get(ROUTE)
            assert response.status_code == 200
            assert "no-store" in response.headers["Cache-Control"]
            assert (
                'href="/items/1?back=%2Fmarket%2Fselloffs">Example &lt;item&gt;</a>'
                in response.text
            )
            assert "25.0%" in response.text and "1,011" in response.text
            assert "all six buckets" in response.text
            assert ">Higher drop risk<" in response.text
            assert "Early warning · paper test" in response.text
            assert 'href="/items/2?back=%2Fmarket%2Fselloffs">Second example</a>' in response.text
            assert "14.2%" in response.text and "10.0%" in response.text
        detail = client.get("/items/1?back=%2Fmarket%2Fselloffs")
        assert f'href="{ROUTE}">Back to Price outlook</a>' in detail.text
        now[0] = START + 1800
        expired = client.get(ROUTE)
        assert "No current forecast" in expired.text
        assert "Example &lt;item&gt;" not in expired.text
        assert "Second example" not in expired.text


@pytest.mark.parametrize(
    "override",
    [
        {"as_of": START + 600},
        {"issued_at": START - 301},
        {"issued_at": START + 1},
        {"horizon_end": START + 600},
        {"eligible_items": 0},
        {"rows": SHARED["rows"] * 11},
        {"rows": SHARED["rows"] * 2},
        {"rows": [SHARED["rows"][0] | {"drop_probability": 1.1}]},
        {"rows": [SHARED["rows"][0] | {"reference_gp": float("nan")}]},
        {"rows": [SHARED["rows"][0] | {"low_p10_gp": 1012}]},
        {"rows": [SHARED["rows"][0] | {"alert": "false"}]},
    ],
)
def test_invalid_publish_is_hidden(tmp_path, override):
    cfg = Config(db_path=tmp_path / "market.db")
    publish(cfg, SHARED | override)
    assert read_outlook(cfg.db_path, START) is None


def test_missing_too_early_empty_and_oversized(cfg):
    base = cfg.db_path.parent / "selloff-outlook.json"
    assert read_outlook(cfg.db_path, START) is None
    alternate = cfg.db_path.parent / "other.json"
    alternate.write_text(json.dumps(SHARED))
    base.symlink_to(alternate)
    assert read_outlook(cfg.db_path, START) is None
    base.unlink()
    base.write_text("{" + " " * MAX_BYTES)
    assert read_outlook(cfg.db_path, START) is None
    base.write_text('{"broken":')
    assert read_outlook(cfg.db_path, START) is None
    publish(cfg, SHARED | {"eligible_items": 0, "status": "no_eligible_items", "rows": []})
    assert read_outlook(cfg.db_path, START - 15) is None
    assert read_outlook(cfg.db_path, START).status == "no_eligible_items"


def test_public_outlook_requires_linked_device_and_uses_shared_file(cfg):
    origin = "https://game.test"
    reg = Registry(
        cfg.db_path.parent / "registry.db", provision=lambda store: provision(cfg, store)
    )
    publish(cfg)
    app = create_public_app(cfg, registry=reg, origin=origin, clock=lambda: START)
    with TestClient(app, base_url=origin, follow_redirects=False) as client:
        assert client.get(ROUTE, headers={"Accept": "text/html"}).status_code == 303
        device, _ = reg.connect("2" * 64)
        response = client.get(ROUTE, headers={"Cookie": f"{DEVICE_COOKIE}={device}"})
        assert response.status_code == 200
        assert "Example &lt;item&gt;" in response.text


def test_refresh_checks_next_window_before_the_grid_and_retries_missing_file(cfg):
    publish(cfg)
    outlook = read_outlook(cfg.db_path, START)
    # Even an upcoming, already sealed forecast waits for the *following* publication.
    assert next_check(START - 5, outlook) == START + 1800 - 105
    assert next_check(START + 1694, outlook) == START + 1695
    assert next_check(START + 1695, outlook) == START + 1725
    assert next_check(START + 1798, outlook) == START + 1800
    assert next_check(START + 120, None) == START + 420
    assert next_check(START + 1680, None) == START + 1695
    assert next_check(START + 1725, None) == START + 1755
