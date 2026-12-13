"""Standard-library helper mounted in the disconnected Python rehearsal container."""

import gzip
import json
import os
import runpy
import sqlite3
import sys
import time
import urllib.request
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

AGENT = "ge-advisor recorded replay - tester@example.com"
PORT = 19893
SOURCE = "file:/snapshot.db?mode=ro&immutable=1"
COLUMNS = {
    "items": "item_id,name,members,buy_limit,lowalch,highalch,value,icon",
    "latest": "item_id,high,high_time,low,low_time",
    "bucket_5m": "*",
    "bucket_1h": "*",
}


class Replay:
    def __init__(self, source):
        self.db = source
        self.fail_latest = True

    def reply(self, endpoint, query, agent):
        if agent != AGENT:
            return 403, {}
        if endpoint == "latest" and not query:
            if self.fail_latest:
                self.fail_latest = False
                return 503, {}
            rows = self.db.execute(f"SELECT {COLUMNS['latest']} FROM latest")
            return 200, {
                "data": {
                    str(i): {"high": h, "highTime": ht, "low": lo, "lowTime": lt}
                    for i, h, ht, lo, lt in rows
                }
            }
        if endpoint == "mapping" and not query:
            rows = self.db.execute(f"SELECT {COLUMNS['items']} FROM items")
            return 200, [
                dict(
                    id=i,
                    name=n,
                    members=bool(m),
                    limit=b,
                    lowalch=lo,
                    highalch=h,
                    value=v,
                    icon=icon,
                )
                for i, n, m, b, lo, h, v, icon in rows
            ]
        if endpoint in ("5m", "1h"):
            params = parse_qs(query, keep_blank_values=True)
            match params:
                case {"timestamp": [raw]} if len(params) == 1 and raw.isdecimal():
                    ts = int(raw)
                case _:
                    return 400, {}
            rows = self.db.execute(
                "SELECT item_id,avg_high,high_vol,avg_low,low_vol "
                f"FROM bucket_{endpoint} WHERE ts=?",
                (ts,),
            )
            data = {
                str(i): dict(avgHighPrice=h, highPriceVolume=hv, avgLowPrice=lo, lowPriceVolume=lv)
                for i, h, hv, lo, lv in rows
            }
            return (200, {"timestamp": ts, "data": data}) if data else (404, {})
        return 400, {}


def serve(source):
    replay = Replay(source)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            at = time.monotonic()
            url = urlsplit(self.path)
            endpoint = url.path.removeprefix("/v2/osrs/")
            agent = self.headers.get("User-Agent")
            code, payload = replay.reply(endpoint, url.query, agent)
            print(json.dumps(dict(at=at, endpoint=endpoint, ua=agent, status=code)), flush=True)
            body = gzip.compress(json.dumps(payload, allow_nan=False).encode(), compresslevel=2)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", PORT), Handler) as server:
        print("ready", flush=True)
        server.serve_forever()


def outage():
    """Reject connection failures and stale empty DBs as evidence of the injected outage."""
    report = runpy.run_path("/probe.py")["health_report"]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            status = report(opener, 8710)
        except OSError:
            pass
        else:
            error = status["endpoints"]["latest"].get("last_error")
            if not status["checks"]["latest"] and "HTTP 503" in str(error):
                return
            if status["checks"]["latest"]:
                break
        time.sleep(0.1)
    raise RuntimeError("Private /healthz did not report the injected /latest outage")


def receipt(cutoff):
    # This container's wall clock runs normally, just like the host updater.
    os.environ["GE_RELEASE_PORTS"] = "8710,8711"
    healthy = runpy.run_path("/probe.py")["healthy"]
    os.environ["GE_RELEASE_HEALTH_SECONDS"] = "125"
    healthy(minimum_latest=cutoff)
    os.environ["GE_RELEASE_HEALTH_SECONDS"] = "0"
    try:
        healthy(minimum_latest=int(time.time()) + 1)
    except RuntimeError as error:
        if "first successful latest poll" not in str(error.__cause__):
            raise
        return
    raise RuntimeError("Host readiness gate accepted inherited data")


def stopped_market(path):
    # A final read-only connection can leave committed pages in the WAL.
    # SQLite's immutable mode ignores them. Use it only when the journal
    # is absent, to avoid creating sidecars on a read-only mount.
    uri = path.as_uri() + "?mode=ro"
    wal = Path(f"{path}-wal")
    if not wal.exists() or not wal.stat().st_size:
        uri += "&immutable=1"
    return sqlite3.connect(uri, uri=True)


def compare(conn, start, end):
    """Compare every market value except receipt times against the attached source."""
    conn.execute("PRAGMA temp_store=MEMORY")  # EXCEPT may sort more than SQLite's page cache.
    if conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
        raise RuntimeError("Replayed database failed SQLite quick_check")
    latest = conn.execute("SELECT max(fetched_at) FROM latest").fetchone()[0]
    if latest is None or not start <= latest <= end:
        raise RuntimeError(f"Latest receipt {latest} outside replay clock {start}..{end}")
    counts = {}
    for table, columns in COLUMNS.items():
        actual = f"SELECT {columns} FROM main.{table}"
        expected = f"SELECT {columns} FROM source.{table}"
        if table.startswith("bucket_"):
            period = table.removeprefix("bucket_")
            # Scope by committed receipts, so dropping even an entire bucket is detectable.
            expected += (
                " WHERE ts IN (SELECT ts FROM main.fetch_log"
                f" WHERE endpoint='{period}' AND http_status=200 AND n_items>0)"
            )
        counts[table] = conn.execute(f"SELECT count(*) FROM main.{table}").fetchone()[0]
        if not counts[table]:
            raise RuntimeError(f"No {table} data ingested")
        for a, b in ((actual, expected), (expected, actual)):
            if conn.execute(f"{a} EXCEPT {b} LIMIT 1").fetchone() is not None:
                raise RuntimeError(f"Different {table} rows after replay")
    return counts


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["serve"]:
            with closing(sqlite3.connect(SOURCE, uri=True)) as db:
                serve(db)
        case ["outage"]:
            outage()
        case ["receipt", cutoff]:
            receipt(int(cutoff))
        case ["compare", first, last]:
            with closing(stopped_market(Path("/data/ge-advisor.db"))) as db:
                db.execute("ATTACH ? AS source", (SOURCE,))
                print(json.dumps(compare(db, int(first), int(last))))
        case _:
            raise SystemExit("Expected serve, outage, receipt or compare")
