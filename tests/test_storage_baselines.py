"""Compare the independent v1 schemas with the combined schema as it stood at version 28."""

import sqlite3
from contextlib import closing
from importlib.resources import files

import pytest

MIGRATIONS = files("ge_advisor.migrations")
MARKET = {"items", "latest", "bucket_5m", "bucket_1h", "fetch_log", "poll_state"}
# After the approved calibration trim, these have no reader or writer outside mixed migrations.
# This exclusion is for a new store. It does not authorize deleting old rows in a conversion.
INACTIVE = {
    "offers",
    "fills",
    "recommendations",
    "cash_events",
    "fill_price_corrections",
    "import_events",
    "import_review_events",
    "import_review_records",
    "offer_reconciliations",
    "paper_active",
    "paper_outcomes",
    "paper_run_items",
    "paper_runs",
    "paper_scenarios",
    "submission_receipts",
}


def open_baseline(path, kind):
    script = MIGRATIONS.joinpath(kind, "0001_baseline.sql").read_text()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(f"BEGIN IMMEDIATE;\n{script}\nCOMMIT;")
        assert conn.execute("PRAGMA user_version").fetchone() == (1,)
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    return path


def schema(conn):
    """Include implicit indexes with NULL SQL, partial indexes, triggers and table constraints."""
    return {
        (kind, name, owner): " ".join(sql.split()) if sql else None
        for kind, name, owner, sql in conn.execute(
            "SELECT type,name,tbl_name,sql FROM sqlite_schema"
        )
    }


def test_fresh_schema_pair_matches_legacy_28(tmp_path):
    with closing(sqlite3.connect(":memory:")) as legacy:
        legacy.execute("PRAGMA foreign_keys = ON")
        # Limit the independent reference to the 28 historical migrations. Future market/account
        # migrations can evolve each baseline without changing what its first version represents.
        scripts = sorted(
            (p for p in MIGRATIONS.iterdir() if p.name[:4].isdigit() and p.name.endswith(".sql")),
            key=lambda p: p.name,
        )
        through_28 = [s for s in scripts if int(s.name[:4]) <= 28]
        assert [int(s.name[:4]) for s in through_28] == list(range(1, 29))
        for script in through_28:
            legacy.executescript(script.read_text())
        original = schema(legacy)

    all_tables = {name for kind, name, _ in original if kind == "table"}
    assert len(all_tables) == 43 and MARKET | INACTIVE <= all_tables
    account_tables = all_tables - MARKET - INACTIVE
    assert len(account_tables) == 22
    for kind, tables in (("market", MARKET), ("account", account_tables)):
        path = open_baseline(tmp_path / f"{kind}.db", kind)
        with closing(sqlite3.connect(path)) as conn:
            expected = {key: ddl for key, ddl in original.items() if key[2] in tables}
            if kind == "account":
                watchlist = ("table", "watchlist", "watchlist")
                assert expected[watchlist].count(" REFERENCES items(item_id)") == 1
                expected[watchlist] = expected[watchlist].replace(" REFERENCES items(item_id)", "")
            assert schema(conn) == expected
            for name in tables:
                targets = {row[2] for row in conn.execute(f'PRAGMA foreign_key_list("{name}")')}
                assert targets <= tables


def test_attached_fresh_pair_enforces_its_own_constraints(tmp_path):
    market = open_baseline(tmp_path / "market.db", "market")
    account = open_baseline(tmp_path / "account.db", "account")
    with closing(sqlite3.connect(market)) as catalog, catalog:
        catalog.execute(
            "INSERT INTO items(item_id,name,members,updated_at) VALUES(1,'Lobster',0,0)"
        )
    with closing(sqlite3.connect(account.as_uri(), uri=True)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("ATTACH DATABASE ? AS market", (market.as_uri() + "?mode=ro",))
        # The catalog is in the market file; the watchlist write is entirely in the account file.
        conn.execute("INSERT INTO watchlist(item_id, target_margin, created_at) VALUES(1, 5, 1)")
        row = conn.execute("SELECT name FROM watchlist JOIN items USING (item_id)").fetchone()
        assert row == ("Lobster",)
        with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint"):
            conn.execute("UPDATE watchlist SET target_margin = 0")
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            conn.execute("INSERT INTO recommendation_exposures(rec_id, shown_ts) VALUES(1, 2)")
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
