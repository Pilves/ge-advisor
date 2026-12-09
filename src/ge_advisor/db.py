"""SQLite storage: connection setup, migrations and market-data writes."""

import re
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Literal

from .config import Config

# Plain tuples in column order, so wiki_api's NamedTuples can be passed straight through.
# The item's seven fields, optionally followed by its icon file name.
ItemRow = tuple[int, str, bool, int | None, int | None, int | None, int | None]
LatestRow = tuple[int, int | None, int | None, int | None, int | None]
BucketRow = tuple[int, float | None, int, float | None, int]

_MIGRATION_FILE = re.compile(r"(\d{4})_.+\.sql")
_PERIOD_SECONDS = {"5m": 300, "1h": 3600}
_FETCH_UPSERT = """
    INSERT INTO fetch_log (endpoint, ts, fetched_at, http_status, n_items, revised)
    VALUES (?, ?, ?, ?, ?, ?)
    ON CONFLICT (endpoint, ts) DO UPDATE SET
        fetched_at = excluded.fetched_at, http_status = excluded.http_status,
        n_items = excluded.n_items, revised = fetch_log.revised + excluded.revised
"""


def connect(path: str | Path) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    # One connection per thread, enforced by sqlite3's default check_same_thread=True: a shared
    # connection lets readers see uncommitted writes and makes overlapping transactions fail.
    # Ingest writes on the event-loop thread; web requests open their own connection.
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")  # ":memory:" stays in "memory" mode
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


MARKET_TABLES = frozenset({"items", "latest", "bucket_5m", "bucket_1h", "fetch_log", "poll_state"})
ACCOUNT_TABLES = frozenset(
    {
        "bank_snapshot",
        "cash_series",
        "event_decant_lots",
        "event_fills",
        "event_ledger_state",
        "event_offer_links",
        "event_offers",
        "event_trips",
        "fu_snapshot",
        "ge_bridge_buy_observations",
        "ge_bridge_buy_slots",
        "ge_bridge_event_cursor",
        "ge_bridge_events",
        "ge_bridge_snapshot",
        "holding_dismissals",
        "offer_fill_events",
        "offer_fill_pairs",
        "offer_lifecycles",
        "offer_slot_observations",
        "recommendation_exposures",
        "screener_recommendations",
        "settings",
        "shown_sells",
        "watchlist",
    }
)
MARKET_ID = 0x47454D31  # GEM1, SQLite application_id
ACCOUNT_ID = 0x47454131  # GEA1


def market_cache_identity(conn: sqlite3.Connection) -> str | sqlite3.Connection:
    """A market file, or the connection itself for a private in-memory database."""
    paths = {name: path for _, name, path in conn.execute("PRAGMA database_list")}
    return paths.get("market", paths["main"]) or conn


def account_path(cfg: Config) -> Path:
    """The single Phase A account resolver. All account-derived cache keys use this identity."""
    folder = cfg.accounts_dir if cfg.accounts_dir is not None else cfg.db_path.parent / "accounts"
    return (folder / "default.db").resolve()


def _open_file(path: Path, mode: str = "rw") -> sqlite3.Connection:
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=" + mode, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA synchronous=NORMAL")
    except BaseException:
        conn.close()
        raise
    return conn


def _schema_objects(conn: sqlite3.Connection, schema: str):
    return conn.execute(
        f"SELECT type,name FROM {schema}.sqlite_schema WHERE type IN ('table','view') "
        "AND name NOT GLOB 'sqlite_*'"
    )


def _objects(conn: sqlite3.Connection, schema: str) -> set[str]:
    return {row[1].casefold() for row in _schema_objects(conn, schema)}


def _owns_tables(conn: sqlite3.Connection, schema: str, expected: frozenset[str]) -> bool:
    objects = list(_schema_objects(conn, schema))
    return (
        all(kind == "table" for kind, _ in objects)
        and {name.casefold() for _, name in objects} == expected
    )


def check_layout(conn: sqlite3.Connection) -> None:
    """Reject incomplete stores and names shadowing SQLite's temp, main, market resolution."""
    if (
        conn.execute("PRAGMA main.application_id").fetchone()[0] != ACCOUNT_ID
        or conn.execute("PRAGMA market.application_id").fetchone()[0] != MARKET_ID
        or not _owns_tables(conn, "market", MARKET_TABLES)
        or not _owns_tables(conn, "main", ACCOUNT_TABLES)
        or _objects(conn, "temp") & (MARKET_TABLES | ACCOUNT_TABLES)
    ):
        raise ValueError("Incomplete, invalid or shadowed account/market SQLite schema")


def account_connection(cfg: Config) -> sqlite3.Connection:
    conn = _open_file(account_path(cfg))
    try:
        market = cfg.db_path.resolve().as_uri() + "?mode=ro"
        conn.execute("ATTACH DATABASE ? AS market", (market,))
        check_layout(conn)
        return conn
    except BaseException:
        conn.close()
        raise


def market_connection(cfg: Config, *, readonly: bool = False) -> sqlite3.Connection:
    conn = _open_file(cfg.db_path, "ro" if readonly else "rw")
    try:
        if conn.execute("PRAGMA application_id").fetchone()[0] != MARKET_ID or not _owns_tables(
            conn, "main", MARKET_TABLES
        ):
            raise ValueError("Expected an initialized market database")
        return conn
    except BaseException:
        conn.close()
        raise


def initialize_storage(cfg: Config) -> None:
    """Create, convert, or resume the two files before the app accepts any requests."""
    from . import storage_split

    storage_split.initialize(cfg)
    with closing(account_connection(cfg)):
        pass


def _pending(conn: sqlite3.Connection) -> list[tuple[int, Traversable]]:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    pending = []
    app_id = conn.execute("PRAGMA main.application_id").fetchone()[0]
    root = files("ge_advisor.migrations")
    family = {MARKET_ID: "market", ACCOUNT_ID: "account"}.get(app_id)
    folder = root.joinpath(family) if family else root
    for entry in folder.iterdir():
        m = _MIGRATION_FILE.fullmatch(entry.name)
        if m and int(m[1]) > version:
            pending.append((int(m[1]), entry))
    return sorted(pending, key=lambda p: p[0])


def pending_migrations(conn: sqlite3.Connection) -> list[int]:
    return [number for number, _ in _pending(conn)]


def migrate(conn: sqlite3.Connection) -> int:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    for number, entry in _pending(conn):
        # executescript does no transaction control of its own, so the BEGIN/COMMIT around the
        # file and the user_version bump is what makes each migration all-or-nothing. IMMEDIATE
        # takes the write lock up front (waiting out busy_timeout) instead of failing midway when
        # another connection is writing.
        sql = entry.read_text(encoding="utf-8")
        try:
            conn.executescript(f"BEGIN IMMEDIATE;\n{sql}\nPRAGMA user_version = {number};\nCOMMIT;")
        except BaseException:
            if conn.in_transaction:
                conn.rollback()
            raise
        version = number
    return version


def upsert_items(conn: sqlite3.Connection, rows: Iterable[ItemRow], updated_at: int) -> int:
    with conn:
        cur = conn.executemany(
            """
            INSERT INTO items
                (item_id, name, members, buy_limit, lowalch, highalch, value, icon, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (item_id) DO UPDATE SET
                name = excluded.name, members = excluded.members, buy_limit = excluded.buy_limit,
                lowalch = excluded.lowalch, highalch = excluded.highalch, value = excluded.value,
                icon = coalesce(excluded.icon, items.icon), updated_at = excluded.updated_at
            """,
            # A row without the optional icon keeps the stored one.
            ((*row[:7], row[7] if len(row) > 7 else None, updated_at) for row in rows),
        )
    return cur.rowcount


def upsert_latest(conn: sqlite3.Connection, rows: Iterable[LatestRow], fetched_at: int) -> int:
    with conn:
        cur = conn.executemany(
            """
            INSERT INTO latest (item_id, high, high_time, low, low_time, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (item_id) DO UPDATE SET
                high = excluded.high, high_time = excluded.high_time, low = excluded.low,
                low_time = excluded.low_time, fetched_at = excluded.fetched_at
            """,
            ((*row, fetched_at) for row in rows),
        )
    return cur.rowcount


def upsert_buckets(
    conn: sqlite3.Connection,
    period: Literal["5m", "1h"],
    ts: int,
    rows: Iterable[BucketRow],
    *,
    fetched_at: int | None = None,
    repolled: bool = False,
) -> tuple[int, int]:
    """Returns (inserted, revised); optionally save its fetch observation atomically.

    Live and backfill ingest supply `fetched_at` so readers never see revised prices with the
    previous observation's coverage or revision count. Newly arriving rows on a re-poll count
    as revisions too; identical re-upserts count as neither.
    """
    if period not in _PERIOD_SECONDS:
        raise ValueError(f"unknown period {period!r}")
    if ts % _PERIOD_SECONDS[period]:
        raise ValueError(f"ts {ts} is not divisible by {_PERIOD_SECONDS[period]}")
    rows = tuple(rows)
    table = f"bucket_{period}"
    # Row-value IS NOT is NULL-safe per element, so NULL<->value changes count as revisions;
    # != would yield NULL there and silently skip them. Skipped updates add 0 to rowcount.
    upsert = f"""
        INSERT INTO {table} (ts, item_id, avg_high, high_vol, avg_low, low_vol)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT (ts, item_id) DO UPDATE SET
            avg_high = excluded.avg_high, high_vol = excluded.high_vol,
            avg_low = excluded.avg_low, low_vol = excluded.low_vol
        WHERE ({table}.avg_high, {table}.high_vol, {table}.avg_low, {table}.low_vol)
            IS NOT (excluded.avg_high, excluded.high_vol, excluded.avg_low, excluded.low_vol)
    """
    count = f"SELECT count(*) FROM {table} WHERE ts = ?"
    with conn:
        # Explicit and IMMEDIATE: the "before" count has to be read inside the write transaction,
        # and the implicit BEGIN would only start at the upsert.
        conn.execute("BEGIN IMMEDIATE")
        before = conn.execute(count, (ts,)).fetchone()[0]
        changed = conn.executemany(upsert, ((ts, *row) for row in rows)).rowcount
        inserted = conn.execute(count, (ts,)).fetchone()[0] - before
        revised = changed - inserted + (inserted if repolled else 0)
        if fetched_at is not None:
            conn.execute(_FETCH_UPSERT, (period, ts, fetched_at, 200, len(rows), revised))
    return inserted, revised


def record_fetch(
    conn: sqlite3.Connection,
    endpoint: str,
    ts: int,
    fetched_at: int,
    http_status: int,
    n_items: int,
    *,
    revised: int = 0,
) -> None:
    """`revised` is added to the stored count, so a bucket's re-polls accumulate."""
    with conn:
        conn.execute(
            _FETCH_UPSERT,
            (endpoint, ts, fetched_at, http_status, n_items, revised),
        )


def get_poll_state(conn: sqlite3.Connection, endpoint: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM poll_state WHERE endpoint = ?", (endpoint,)).fetchone()


def set_poll_state(
    conn: sqlite3.Connection,
    endpoint: str,
    *,
    ok_at: int | None = None,
    error: str | None = None,
    etag: str | None = None,
) -> None:
    """None means "leave unchanged". A success clears last_error unless an error is also given."""
    with conn:
        conn.execute(
            """
            INSERT INTO poll_state (endpoint, last_ok_at, last_error, etag)
            VALUES (:endpoint, :ok_at, :error, :etag)
            ON CONFLICT (endpoint) DO UPDATE SET
                last_ok_at = coalesce(excluded.last_ok_at, last_ok_at),
                last_error = CASE
                    WHEN excluded.last_error IS NOT NULL THEN excluded.last_error
                    WHEN excluded.last_ok_at IS NOT NULL THEN NULL
                    ELSE last_error
                END,
                etag = coalesce(excluded.etag, etag)
            """,
            {"endpoint": endpoint, "ok_at": ok_at, "error": error, "etag": etag},
        )


def prune_5m(conn: sqlite3.Connection, older_than_ts: int) -> int:
    """Deletes 5m buckets and their fetch_log rows with ts < older_than_ts; returns buckets."""
    with conn:
        deleted = conn.execute("DELETE FROM bucket_5m WHERE ts < ?", (older_than_ts,)).rowcount
        conn.execute("DELETE FROM fetch_log WHERE endpoint = '5m' AND ts < ?", (older_than_ts,))
    return deleted
