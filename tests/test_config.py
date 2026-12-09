from datetime import UTC, datetime
from pathlib import Path

import pytest

from ge_advisor.config import Config, load_config


def test_defaults():
    cfg = load_config({})
    assert cfg == Config()
    assert cfg.user_agent == "ge-advisor - no contact set (GE_USER_AGENT)"
    assert cfg.api_base == "https://prices.runescape.wiki/api/v2/osrs"
    assert cfg.db_path == Path("data/ge-advisor.db")
    assert (cfg.host, cfg.port) == ("127.0.0.1", 8710)
    assert cfg.display_tz == "Europe/Tallinn"
    assert cfg.model_epoch == datetime(2026, 9, 30, 8, tzinfo=UTC).timestamp()
    assert (cfg.retention_5m_days, cfg.backfill_5m_days) == (30, 7)
    assert (cfg.min_request_interval_s, cfg.latest_poll_s) == (2.0, 60)
    assert cfg.log_level == "INFO"
    assert (cfg.first_delay_5m_s, cfg.first_delay_1h_s, cfg.empty_retry_s) == (15, 30, 15)
    assert cfg.repoll_offsets_s == (4200,)
    assert (cfg.settle_s, cfg.mapping_refresh_s, cfg.backfill_rescan_s) == (1800, 86400, 3600)
    assert cfg.backfill_1h_start is None
    assert cfg.suspect_share == 0.5
    assert (cfg.visitor_budget_bytes, cfg.visitor_store_bytes, cfg.min_free_disk_bytes) == (
        2 * 1024**3,
        64 * 1024**2,
        10 * 1024**3,
    )
    assert cfg.client_address_header is None
    assert cfg.public_active_accounts == 64


def test_env_overrides_every_field():
    cfg = load_config(
        {
            "GE_USER_AGENT": "ge-advisor test - someone@example.com",
            "GE_API_BASE": "http://localhost:9/api",
            "GE_DB_PATH": "/var/lib/ge/x.db",
            "GE_HOST": "0.0.0.0",
            "GE_PORT": "9000",
            "GE_DISPLAY_TZ": "Europe/London",
            "GE_MODEL_EPOCH": "1790726400",
            "GE_RETENTION_5M_DAYS": "14",
            "GE_BACKFILL_5M_DAYS": "3",
            "GE_MIN_REQUEST_INTERVAL_S": "2.5",
            "GE_LATEST_POLL_S": "90",
            "GE_LOG_LEVEL": "DEBUG",
            "GE_FIRST_DELAY_5M_S": "20",
            "GE_FIRST_DELAY_1H_S": "45",
            "GE_EMPTY_RETRY_S": "30",
            "GE_REPOLL_OFFSETS_S": " 3700, 7300,",
            "GE_SETTLE_S": "3600",
            "GE_MAPPING_REFRESH_S": "43200",
            "GE_BACKFILL_RESCAN_S": "600",
            "GE_BACKFILL_1H_START": "1790726400",
            "GE_SUSPECT_SHARE": "0.4",
            "GE_VISITOR_BUDGET_BYTES": "1000000",
            "GE_VISITOR_STORE_BYTES": "1000",
            "GE_MIN_FREE_DISK_BYTES": "0",
            "GE_CLIENT_ADDRESS_HEADER": "X-GE-Client",
            "GE_PUBLIC_ACTIVE_ACCOUNTS": "12",
            "UNRELATED": "ignored",
        }
    )
    assert cfg == Config(
        user_agent="ge-advisor test - someone@example.com",
        api_base="http://localhost:9/api",
        db_path=Path("/var/lib/ge/x.db"),
        host="0.0.0.0",
        port=9000,
        display_tz="Europe/London",
        model_epoch=1790726400,
        retention_5m_days=14,
        backfill_5m_days=3,
        min_request_interval_s=2.5,
        latest_poll_s=90,
        log_level="DEBUG",
        first_delay_5m_s=20,
        first_delay_1h_s=45,
        empty_retry_s=30,
        repoll_offsets_s=(3700, 7300),
        settle_s=3600,
        mapping_refresh_s=43200,
        backfill_rescan_s=600,
        backfill_1h_start=1790726400,
        suspect_share=0.4,
        visitor_budget_bytes=1_000_000,
        visitor_store_bytes=1000,
        min_free_disk_bytes=0,
        client_address_header="X-GE-Client",
        public_active_accounts=12,
    )


@pytest.mark.parametrize("ua", ["", "   "])
def test_empty_user_agent_rejected(ua):
    with pytest.raises(ValueError, match="empty"):
        load_config({"GE_USER_AGENT": ua})


@pytest.mark.parametrize(
    "ua",
    [
        "python-requests/2.32.3",
        "Python-urllib/3.13",
        "curl/8.14.1",
        "CURL/8",
        "Java/21.0.5",
        "Apache-HttpClient/5.4",
        "RestSharp/112.1.0.0",
    ],
)
def test_default_library_user_agent_rejected(ua):
    with pytest.raises(ValueError, match="default library UA"):
        load_config({"GE_USER_AGENT": ua})


@pytest.mark.parametrize(
    "var,value",
    [
        ("GE_LATEST_POLL_S", "0"),
        ("GE_LATEST_POLL_S", "-60"),
    ],
)
def test_non_positive_interval_rejected(var, value):
    with pytest.raises(ValueError, match="must be positive"):
        load_config({var: value})


@pytest.mark.parametrize("value", ["0", "-2", "nan", "1.99"])
def test_request_interval_floor_is_two_seconds(value):
    with pytest.raises(ValueError, match=r">= 2\.0"):
        load_config({"GE_MIN_REQUEST_INTERVAL_S": value})


@pytest.mark.parametrize("tz", ["Mars/Olympus_Mons", "../etc/passwd", ""])
def test_unknown_tz_rejected(tz):
    with pytest.raises(ValueError, match="display_tz"):
        load_config({"GE_DISPLAY_TZ": tz})


def test_repoll_offsets_can_be_disabled():
    assert load_config({"GE_REPOLL_OFFSETS_S": ""}).repoll_offsets_s == ()


@pytest.mark.parametrize(
    "env,match",
    [
        ({"GE_FIRST_DELAY_5M_S": "-1"}, "first_delay"),
        ({"GE_FIRST_DELAY_1H_S": "-1"}, "first_delay"),
        ({"GE_EMPTY_RETRY_S": "14"}, "empty_retry_s must be >= 15"),
        ({"GE_REPOLL_OFFSETS_S": "4200,0"}, "repoll_offsets_s"),
        ({"GE_SETTLE_S": "0"}, "settle_s"),
        ({"GE_MAPPING_REFRESH_S": "-5"}, "mapping_refresh_s"),
        ({"GE_BACKFILL_RESCAN_S": "0"}, "backfill_rescan_s"),
        ({"GE_BACKFILL_1H_START": "-1"}, "backfill_1h_start"),
        ({"GE_SUSPECT_SHARE": "0"}, "suspect_share"),
        ({"GE_SUSPECT_SHARE": "1.5"}, "suspect_share"),
        ({"GE_SUSPECT_SHARE": "nan"}, "suspect_share"),
        ({"GE_RETENTION_5M_DAYS": "6"}, "retention_5m_days must be >= backfill_5m_days"),
        ({"GE_VISITOR_BUDGET_BYTES": "0"}, "visitor_budget_bytes"),
        ({"GE_VISITOR_STORE_BYTES": "-1"}, "visitor_store_bytes"),
        ({"GE_MIN_FREE_DISK_BYTES": "-1"}, "min_free_disk_bytes"),
        ({"GE_CLIENT_ADDRESS_HEADER": "X-GE-Client: 1"}, "client_address_header"),
        ({"GE_CLIENT_ADDRESS_HEADER": ""}, "client_address_header"),
        ({"GE_PUBLIC_ACTIVE_ACCOUNTS": "0"}, "public_active_accounts"),
    ],
)
def test_ingest_knobs_validated(env, match):
    with pytest.raises(ValueError, match=match):
        load_config(env)


def test_storage_paths_accept_strings():
    from ge_advisor import db

    cfg = Config(db_path=":memory:", accounts_dir="private")
    assert str(cfg.db_path) == ":memory:"
    assert db.account_path(cfg).parent.name == "private"
