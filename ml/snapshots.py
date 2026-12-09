"""Read historical combined backups or an explicit pair of checkpointed market/account backups."""

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from ge_advisor import db


def _uri(path: Path) -> str:
    path = path.resolve(strict=True)
    # Immutable SQLite readers skip WAL replay. Never silently lose recent observations.
    for suffix in ("-wal", "-journal"):
        journal = path.with_name(path.name + suffix)
        if journal.exists() and journal.stat().st_size:
            raise ValueError("Use a checkpointed SQLite backup without a pending WAL or journal")
    return path.as_uri() + "?mode=ro&immutable=1"


@contextmanager
def open_snapshot(market: Path, account: Path | None = None, *, market_only: bool = False):
    """Yield a read-only snapshot. Private reports require one monolith or both named files."""
    market_uri = _uri(market)
    if account is not None and market.samefile(account):
        raise ValueError("The market and account backup paths must be distinct")
    with closing(
        sqlite3.connect(_uri(account) if account is not None else market_uri, uri=True)
    ) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        if account is not None:
            conn.execute("ATTACH DATABASE ? AS market", (market_uri,))
            db.check_layout(conn)
        else:
            marker = conn.execute("PRAGMA main.application_id").fetchone()[0]
            names = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_schema WHERE type='table' AND name NOT GLOB 'sqlite_*'"
                )
            }
            if marker == db.MARKET_ID:
                if names != db.MARKET_TABLES:
                    raise ValueError("Invalid market backup")
                if not market_only:
                    raise ValueError("Supply --account-db with a split market backup")
            elif marker != 0 or not db.MARKET_TABLES.issubset(names) or "event_offers" not in names:
                raise ValueError(
                    "Expected a combined backup or an explicitly named market/account pair"
                )
        yield conn
