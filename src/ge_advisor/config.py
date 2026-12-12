"""Deployment config, read from GE_* environment variables."""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# The API answers default library UAs with 403 (recon/API_FINDINGS.md §3).
_BLOCKED_UA_PREFIXES = (
    "python-requests",
    "python-urllib",
    "curl",
    "java",
    "apache-httpclient",
    "restsharp",
)


@dataclass(frozen=True)
class Config:
    user_agent: str = "ge-advisor - no contact set (GE_USER_AGENT)"
    api_base: str = "https://prices.runescape.wiki/api/v2/osrs"
    db_path: Path = Path("data/ge-advisor.db")
    host: str = "127.0.0.1"
    port: int = 8710
    display_tz: str = "Europe/Tallinn"
    # 2026-09-30T08:00Z: the API's data source switched at 07:35Z, so this is the first clean
    # 1h bucket (recon/API_FINDINGS.md §7).
    model_epoch: int = 1790755200
    retention_5m_days: int = 30
    backfill_5m_days: int = 7
    min_request_interval_s: float = 2.0
    latest_poll_s: int = 60
    log_level: str = "INFO"
    # Bucket polling, in seconds after a bucket closes (recon/API_FINDINGS.md §8). Buckets are
    # requested by explicit timestamp; the origin has them within ~2 s of close.
    first_delay_5m_s: int = 15
    first_delay_1h_s: int = 30
    empty_retry_s: int = 15
    # Cloudflare pins each explicit-timestamp bucket for 3600 s from the first request after close,
    # and other clients make that request ~1 s after close. A re-poll inside the hour gets the same
    # cached copy and can never see a revision, so the one re-poll is at close + 70 min. Only
    # suspect (partially published) buckets are re-polled: complete ones never changed (§8.3).
    repoll_offsets_s: tuple[int, ...] = (4200,)
    # An empty bucket younger than this counts as "not published yet"; older, it is recorded empty.
    settle_s: int = 1800
    mapping_refresh_s: int = 86400
    # Backfill re-reads fetch_log this often after a pass, so skipped or handed-off buckets heal
    # without a restart.
    backfill_rescan_s: int = 3600
    # None means model_epoch; a field default can't refer to another field.
    backfill_1h_start: int | None = None
    # A bucket with fewer items than this share of the trailing median is a suspected partial
    # publication (recon §8.3: 426, 63 and 76 items where ~1,450 was normal, and no flag).
    suspect_share: float = 0.5

    accounts_dir: Path | None = None
    # Public visitor storage, in bytes: all visitor stores together, one visitor store, and the
    # free disk the host keeps for everything else. Neither the owner's historical account nor
    # the private service is limited by them.
    visitor_budget_bytes: int = 2 * 1024**3
    visitor_store_bytes: int = 64 * 1024**2
    min_free_disk_bytes: int = 10 * 1024**3
    # The request header in which the public gateway reports the client's address, overwriting
    # whatever the client sent. Unset: signups are limited across the service only.
    client_address_header: str | None = None
    # Accounts the public service keeps loaded at once (about 7 MB, 2 threads and 7 open files
    # each). The least recently used makes room; a page it had open reconnects.
    public_active_accounts: int = 64
    # The folder Codex publishes the ML slot's model into (ml_live.py, DECISIONS 182). Unset: no
    # ML slot, and every page is as without it.
    ml_live_dir: Path | None = None
    # Opt-in, independent of the active session ranker.
    checkin_dir: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "db_path", Path(self.db_path))
        if self.accounts_dir is not None:
            object.__setattr__(self, "accounts_dir", Path(self.accounts_dir))
        if self.checkin_dir is not None:
            object.__setattr__(self, "checkin_dir", Path(self.checkin_dir))
        if self.ml_live_dir is not None:
            object.__setattr__(self, "ml_live_dir", Path(self.ml_live_dir))
        ua = self.user_agent.strip().lower()
        if not ua:
            raise ValueError("user_agent must not be empty")
        if ua.startswith(_BLOCKED_UA_PREFIXES):
            raise ValueError(f"user_agent {self.user_agent!r} looks like a default library UA")
        # The brief's etiquette rule is "at most one request every 2 s" for backfill; config may
        # slow it down but never speed it up. "not >=" so NaN is rejected too.
        if not self.min_request_interval_s >= 2.0:
            raise ValueError("min_request_interval_s must be >= 2.0 (API etiquette)")
        if self.latest_poll_s <= 0:
            raise ValueError("latest_poll_s must be positive")
        if self.first_delay_5m_s < 0 or self.first_delay_1h_s < 0:
            raise ValueError("first_delay_5m_s and first_delay_1h_s must be >= 0")
        # Empty explicit-timestamp answers are no-cache, so every retry reaches the wiki's origin.
        if self.empty_retry_s < 15:
            raise ValueError("empty_retry_s must be >= 15")
        if any(o <= 0 for o in self.repoll_offsets_s):
            raise ValueError("repoll_offsets_s must all be positive")
        if self.settle_s <= 0 or self.mapping_refresh_s <= 0 or self.backfill_rescan_s <= 0:
            raise ValueError("settle_s, mapping_refresh_s and backfill_rescan_s must be positive")
        if self.backfill_1h_start is not None and self.backfill_1h_start < 0:
            raise ValueError("backfill_1h_start must be >= 0")
        if not 0 < self.suspect_share <= 1:
            raise ValueError("suspect_share must be in (0, 1]")
        if self.visitor_budget_bytes <= 0 or self.visitor_store_bytes <= 0:
            raise ValueError("visitor_budget_bytes and visitor_store_bytes must be positive")
        if self.min_free_disk_bytes < 0:
            raise ValueError("min_free_disk_bytes must be >= 0")
        if self.client_address_header is not None and not re.fullmatch(
            "[A-Za-z0-9-]+", self.client_address_header
        ):
            raise ValueError("client_address_header must be a header name")
        if self.public_active_accounts < 1:
            raise ValueError("public_active_accounts must be positive")
        # Otherwise every restart would backfill 5m buckets that retention then deletes again.
        if self.retention_5m_days < self.backfill_5m_days:
            raise ValueError("retention_5m_days must be >= backfill_5m_days")
        try:
            ZoneInfo(self.display_tz)
        except (ZoneInfoNotFoundError, ValueError) as e:
            raise ValueError(f"unknown display_tz {self.display_tz!r}") from e


def _int_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in value.split(",") if part.strip())


_ENV_VARS = {
    "user_agent": ("GE_USER_AGENT", str),
    "api_base": ("GE_API_BASE", str),
    "db_path": ("GE_DB_PATH", Path),
    "accounts_dir": ("GE_ACCOUNTS_DIR", Path),
    "host": ("GE_HOST", str),
    "port": ("GE_PORT", int),
    "display_tz": ("GE_DISPLAY_TZ", str),
    "model_epoch": ("GE_MODEL_EPOCH", int),
    "retention_5m_days": ("GE_RETENTION_5M_DAYS", int),
    "backfill_5m_days": ("GE_BACKFILL_5M_DAYS", int),
    "min_request_interval_s": ("GE_MIN_REQUEST_INTERVAL_S", float),
    "latest_poll_s": ("GE_LATEST_POLL_S", int),
    "log_level": ("GE_LOG_LEVEL", str),
    "first_delay_5m_s": ("GE_FIRST_DELAY_5M_S", int),
    "first_delay_1h_s": ("GE_FIRST_DELAY_1H_S", int),
    "empty_retry_s": ("GE_EMPTY_RETRY_S", int),
    "repoll_offsets_s": ("GE_REPOLL_OFFSETS_S", _int_tuple),
    "settle_s": ("GE_SETTLE_S", int),
    "mapping_refresh_s": ("GE_MAPPING_REFRESH_S", int),
    "backfill_rescan_s": ("GE_BACKFILL_RESCAN_S", int),
    "backfill_1h_start": ("GE_BACKFILL_1H_START", int),
    "suspect_share": ("GE_SUSPECT_SHARE", float),
    "visitor_budget_bytes": ("GE_VISITOR_BUDGET_BYTES", int),
    "visitor_store_bytes": ("GE_VISITOR_STORE_BYTES", int),
    "min_free_disk_bytes": ("GE_MIN_FREE_DISK_BYTES", int),
    "client_address_header": ("GE_CLIENT_ADDRESS_HEADER", str),
    "public_active_accounts": ("GE_PUBLIC_ACTIVE_ACCOUNTS", int),
    "ml_live_dir": ("GE_ML_LIVE_DIR", Path),
    "checkin_dir": ("GE_CHECKIN_DIR", Path),
}


def load_config(env: Mapping[str, str] = os.environ) -> Config:
    return Config(
        **{field: cast(env[var]) for field, (var, cast) in _ENV_VARS.items() if var in env}
    )
