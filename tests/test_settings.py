from contextlib import closing
from dataclasses import replace

import pytest
import test_web_trade_log as t
from fastapi.testclient import TestClient

from ge_advisor import db, screener, settings
from ge_advisor.engine.model import OVERNIGHT_DEFAULTS, Params
from ge_advisor.web.app import create_app


def test_the_code_defaults_are_the_settings():
    assert settings.load_params() == replace(Params(), capture=0.2)
    assert settings.load_params("session").capture == 0.2  # measured on the owner's offers (R1)
    night = settings.load_params("overnight")
    assert night == OVERNIGHT_DEFAULTS and night.horizon_h == float(Params().overnight_horizon_h)


def test_stored_params_rows_are_ignored(tmp_path, monkeypatch):
    cfg = t.make_cfg(tmp_path / "settings.db")
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: ([], t.meta()))
    with closing(db.account_connection(cfg)) as conn, conn:
        conn.executemany(
            "INSERT INTO settings (key, value_json) VALUES (?, ?)",
            [("params.slots", "3"), ("params.max_order", "true"), ("params.horizon_h", "1e300")],
        )
    with TestClient(create_app(cfg, run_ingest=False, clock=t.Clock(t.NOW))) as client:
        assert t.strip(client.get("/flip").text)["slots"] == "8"


def test_set_params_changes_both_modes_but_not_the_overnight_horizon(set_params):
    set_params(bid_experiment=False, horizon_h=4.0)
    assert settings.load_params().bid_experiment is False
    assert settings.load_params().horizon_h == 4.0
    night = settings.load_params("overnight")
    assert night.bid_experiment is False and night.horizon_h == 8.0


@pytest.mark.parametrize(
    ("text", "gp"),
    [
        ("14000000", 14_000_000),
        ("14,000,000", 14_000_000),
        (" 14 000 000 ", 14_000_000),
        ("14 000 000", 14_000_000),
        ("14_000_000", 14_000_000),
        ("14m", 14_000_000),
        ("5M", 5_000_000),
        ("1.5b", 1_500_000_000),
        ("2.5k", 2_500),
        ("0.001k", 1),
        ("0.00100000000000000000000000k", 1),
        ("1,250 k", 1_250_000),
        ("9223372036b", 9_223_372_036_000_000_000),
    ],
)
def test_parse_gp(text, gp):
    assert settings.parse_gp(text) == gp


@pytest.mark.parametrize(
    "text",
    ["", "0", "-5", "1.5", "abc", "²", "m", "5mm", "5 gp", "1..5m", "1.5.5b", ".5m", "5.m"]
    + ["0m", "0.0k", "-5m", "0.0001k", "1.2345k", "1e6", "5t", "1.00000000000000000000000000001k"],
)
def test_parse_gp_rejects(text):
    with pytest.raises(ValueError):
        settings.parse_gp(text)


def test_money_storage_boundary_is_validated_before_sqlite():
    assert settings.parse_gp(str(settings.MAX_GP)) == settings.MAX_GP
    with pytest.raises(ValueError, match="at most"):
        settings.parse_gp(str(settings.MAX_GP + 1))
    with pytest.raises(ValueError, match="at most"):
        settings.parse_gp("9223372037b")  # one billion past the last suffix amount that fits
