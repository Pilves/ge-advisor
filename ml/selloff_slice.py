"""Write a small consistent checkpoint of recent shared prices to stdout for the paper trial."""

import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from ge_advisor import db


def recent_market(source: Path, decision: int, *, execution_inputs=False) -> bytes:
    """Copy only public five-minute data. The live ingester continues writing its WAL."""
    with (
        closing(
            sqlite3.connect(source.resolve(strict=True).as_uri() + "?mode=ro", uri=True)
        ) as src,
        closing(sqlite3.connect(":memory:")) as dst,
    ):
        src.execute("PRAGMA query_only=ON")
        src.execute("BEGIN")
        if src.execute("PRAGMA application_id").fetchone()[0] != db.MARKET_ID:
            raise ValueError("Expected the shared market database")
        for name, sql in src.execute("SELECT name,sql FROM sqlite_schema WHERE type='table'"):
            if name in db.MARKET_TABLES:
                dst.execute(sql)
        dst.execute(f"PRAGMA application_id={db.MARKET_ID}")
        start = decision - (12 if execution_inputs else 8) * 3600
        if execution_inputs:
            public_items = src.execute("SELECT * FROM items WHERE updated_at < ?", (decision,))
            placeholders = ",".join("?" for _ in public_items.description)
            dst.executemany(f"INSERT INTO items VALUES ({placeholders})", public_items)
        for name, clause in [
            ("fetch_log", "endpoint='5m' AND ts BETWEEN ? AND ?"),
            ("bucket_5m", "ts BETWEEN ? AND ?"),
        ]:
            cur = src.execute(f"SELECT * FROM {name} WHERE {clause}", (start, decision))
            marks = ",".join("?" for _ in cur.description)
            dst.executemany(f"INSERT INTO {name} VALUES ({marks})", cur)
        dst.commit()
        return dst.serialize()


if __name__ == "__main__":
    import os

    sys.stdout.buffer.write(
        recent_market(
            Path(os.environ["GE_DB_PATH"]),
            int(sys.argv[1]),
            execution_inputs="--execution-inputs" in sys.argv[2:],
        )
    )
