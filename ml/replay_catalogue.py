"""Build a dated market-only item catalogue from a locally saved official mapping receipt."""

import argparse
import gzip
import json
import math
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from ge_advisor import db
from ge_advisor.wiki_api import parse_mapping

MAPPING = "https://prices.runescape.wiki/api/v2/osrs/mapping"


def materialize(index, output):
    """Publish the earliest recorded successful mapping atomically, retaining its receipt time."""
    entries = [json.loads(line) for line in index.read_text().splitlines() if line.strip()]
    receipts = [rec for rec in entries if rec["status"] == 200 and rec["url"] == MAPPING]
    if not receipts:
        raise ValueError("No successful official mapping receipt in this index")
    receipt = min(receipts, key=lambda rec: rec["t_end_unix"])
    when = math.ceil(receipt["t_end_unix"])
    raw = (index.parent / receipt["raw"]).resolve()
    if not raw.is_relative_to(index.parent.resolve()):
        raise ValueError("Expected a saved response inside the indexed directory")
    response = gzip.decompress(raw.read_bytes())
    if len(response) != receipt["body_bytes"]:
        raise ValueError("Saved mapping length differs from its receipt")
    items = parse_mapping(json.loads(response))
    if not items or len({row.item_id for row in items}) != len(items):
        raise ValueError("Expected a nonempty mapping with unique item IDs")
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute(f"PRAGMA application_id={db.MARKET_ID}")
        db.migrate(conn)
        db.upsert_items(conn, items, when)
        output.parent.mkdir(parents=True, exist_ok=True)
        # A reader must see either the entire recovered catalogue or no new file.
        with tempfile.NamedTemporaryFile(dir=output.parent) as staged:
            staged.write(conn.serialize())
            staged.flush()
            os.link(staged.name, output)
    return len(items), when


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path, help="New immutable research catalogue path")
    args = parser.parse_args()
    count, receipt = materialize(args.index, args.output)
    print(f"Recovered {count} items available from UTC timestamp {receipt}")


if __name__ == "__main__":
    main()
