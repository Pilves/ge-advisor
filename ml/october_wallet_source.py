"""Bounded, read-only-source public market materialization for the October wallet study."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import sqlite3
import struct
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ge_advisor import db, quality, storage_split
from ge_advisor.config import Config
from ml import wiki_5m_audit as archive
from ml.snapshots import _uri

AREA = Path.home() / ".local/share/ge-advisor/dev/research/r35"
SOURCE_VERSION = "october-wallet-source-v1"
PROTOCOL = Path(__file__).resolve().parents[1] / "research/r35/october-wallet-protocol.md"
PROTOCOL_SHA = "730f705aad7908786a3e407184a8ba1af2de58f333b542abe0aabe198dd7c3b1"
CATALOGUE_AT = 1794907639
ITEM_COLS = "item_id,name,members,buy_limit,lowalch,highalch,value,updated_at,icon"
PRICES = struct.Struct(">q d q d q")
TRAIN_LAG = {"5m": 315, "1h": 4200}
SCORE_LAG = {"5m": 315, "1h": 3630}
STEP = {"5m": 300, "1h": 3600}


class IncompleteSource(ValueError):
    """The archive's scheduled terminal receipt has not arrived yet."""


def require(ok, text):
    if not ok:
        raise ValueError(text)


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def canonical(value):
    return (
        json.dumps(value, allow_nan=False, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode()


def date(day, hour=0, minute=0):
    return int(datetime(2026, 10, day, hour, minute, tzinfo=UTC).timestamp())


@dataclass(frozen=True)
class Bounds:
    first_menu: int
    fit_day: int
    score_end: int

    @property
    def cutoff(self):
        return self.fit_day - 7200

    def starts(self, phase, period):
        step = STEP[period]
        # TRAIN contains only modeled receipts strictly before the embargo cutoff.
        # SCORE includes bars wholly closed by the end of the half-hour liquidation.
        stop = self.cutoff - TRAIN_LAG[period] if phase == "train" else self.score_end - step + 1
        return range(archive.FIRST, stop, step)


MAIN = Bounds(date(11), date(18), date(23, 0, 30))
PREFLIGHT = Bounds(date(7, 8), date(9), date(9, 0, 30))


@dataclass(frozen=True)
class Sources:
    official: Path
    hourly: Path
    static: Path
    hourly_sha: str
    static_sha: str
    catalogue_rows: int = 4681

    @classmethod
    def approved(cls):
        # Imported only by the registered ML runtime, not required by the standalone reader.
        from ml.warm_start import MAP_SHA, MARKET_SHA

        return cls(
            archive.ROOT,
            AREA / "ta-study/preissue/market-2221.db",
            AREA / "ta-study/catalogue-1117.db",
            MARKET_SHA,
            MAP_SHA,
        )


def readonly(path, *, frozen=False):
    uri = _uri(path) if frozen else path.resolve(strict=True).as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=10, isolation_level=None)
    con.execute("PRAGMA query_only=ON")
    con.execute("PRAGMA cache_size=-2048")
    return con


def market_layout(con):
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
    require(
        con.execute("PRAGMA application_id").fetchone()[0] == db.MARKET_ID
        and tables == db.MARKET_TABLES,
        "Expected exactly the six split public market tables",
    )


def verify_official(log, market, starts, now_ms):
    """Validate the active downloader's completed, bounded journal; never open its next clock."""
    market_layout(market)
    marker = market.execute(
        "SELECT etag FROM poll_state WHERE endpoint=?", (archive.MARKER,)
    ).fetchone()
    require(
        marker
        and json.loads(marker[0])
        == {
            "source": archive.SOURCE,
            "start": archive.FIRST,
            "end_exclusive": archive.END,
            "step_s": 300,
        },
        "Unexpected official archive endpoint or specification",
    )
    first, end, cursor = log.execute(
        "SELECT start_ts,end_ts,next_ts FROM progress WHERE id=1"
    ).fetchone()
    require(
        (first, end) == (archive.FIRST, archive.END)
        and first <= cursor <= end
        and cursor % 300 == 0,
        "Wrong official request cursor",
    )
    if cursor < starts[-1] + 300:
        raise IncompleteSource(
            f"Need completed starts through {starts[-1]}; next request is {cursor}"
        )
    rows = log.execute(
        "SELECT id,ts,started_ms,received_ms,http_status,outcome,n_items FROM attempts "
        "WHERE ts>=? AND ts<=? ORDER BY id",
        (starts[0], starts[-1]),
    ).fetchall()
    terminal = {}
    due = 0
    expected = starts[0]
    for _, ts, started, received, code, outcome, n in rows:
        require(
            ts == expected and archive.FIRST_ACQUISITION_MS <= started <= now_ms and started >= due,
            f"Wrong official acquisition order/time at {ts}",
        )
        if outcome == "interrupted":
            require(
                (received, code, n) == (None, None, None), f"Invalid interrupted receipt at {ts}"
            )
            due = started + 600_000
            continue
        require(
            isinstance(received, int) and started <= received <= now_ms,
            f"Invalid official response time at {ts}",
        )
        if outcome == "retry" or outcome == "unexpected_http" or outcome.startswith("transport_"):
            allowed = (
                (
                    outcome == "retry"
                    and (code == 429 or isinstance(code, int) and 500 <= code < 600)
                )
                or (outcome.startswith("transport_") and code is None)
                or (
                    outcome == "unexpected_http"
                    and isinstance(code, int)
                    and code < 500
                    and code not in (200, 404, 410, 429)
                )
            )
            require(allowed and n is None, f"Invalid retry status at {ts}")
            due = received + 600_000
            continue
        require(
            code == 200
            and isinstance(n, int)
            and n >= 0
            and outcome == ("nonempty" if n else "empty"),
            f"Unavailable, malformed or incomplete official market start {ts}",
        )
        terminal[ts] = ((received + 999) // 1000, 200, n, 0)
        due = received + 3199
        expected += 300
    require(expected == starts[-1] + 300, "Official terminal requests do not cover prefix")
    return terminal, rows


def receipts(con, period, starts, now_ms):
    rows = con.execute(
        "SELECT ts,fetched_at,http_status,n_items,revised FROM fetch_log "
        "WHERE endpoint=? AND ts>=? AND ts<=? ORDER BY ts",
        (period, starts[0], starts[-1]),
    ).fetchall()
    require([r[0] for r in rows] == list(starts), f"Missing {period} market start")
    for ts, when, status, n, revision in rows:
        require(
            ts + STEP[period] <= when <= (now_ms + 999) // 1000
            and status == 200
            and n >= 0
            and revision == 0,
            f"Invalid original {period} receipt at {ts}",
        )
    return rows


def copy_period(out, src, period, rows, phase, real, traded):
    table = "bucket_" + period
    fingerprint = hashlib.sha256(b"october-wallet-physical-bars-v1\0" + period.encode())
    total = 0
    for ts, when, code, n, revised in rows:
        values = src.execute(
            f"SELECT item_id,avg_high,high_vol,avg_low,low_vol FROM {table} "
            "WHERE ts=? ORDER BY item_id",
            (ts,),
        ).fetchall()  # Release this source read transaction before hashing or writing into output.
        require(len(values) == n, f"Physical count differs from {period} receipt at {ts}")
        fingerprint.update(struct.pack(">qq", ts, n))
        block = bytearray()
        for item, high, hv, low, lv in values:
            require(
                item > 0
                and hv >= 0
                and lv >= 0
                and (high is None) == (hv == 0)
                and (low is None) == (lv == 0)
                and (high is None or 1 <= high <= 2**53)
                and (low is None or 1 <= low <= 2**53),
                f"Invalid {period} volume/price at {ts}/{item}",
            )
            block.extend(
                PRICES.pack(
                    item,
                    high if high is not None else -1.0,
                    hv,
                    low if low is not None else -1.0,
                    lv,
                )
            )
            if traded is not None and (hv or lv):
                traded.add(item)
        fingerprint.update(block)
        tagged = ts + TRAIN_LAG[period] if phase == "train" else when
        out.execute(
            "INSERT INTO fetch_log VALUES(?,?,?,?,?,?)", (period, ts, tagged, code, n, revised)
        )
        out.executemany(f"INSERT INTO {table} VALUES(?,?,?,?,?,?)", ((ts, *r) for r in values))
        real.write(canonical(["market", period, ts, when, code, n, revised]))
        total += n
    return {
        "first": rows[0][0],
        "last": rows[-1][0],
        "starts": len(rows),
        "empty": sum(r[3] == 0 for r in rows),
        "empty_starts": [r[0] for r in rows if not r[3]],
        "count_suspect_starts": sorted(
            quality.flag_suspects([(t, n) for t, _, _, n, _ in rows if n], Config().suspect_share)
        ),
        "physical_rows": total,
        "first_received": min(r[1] for r in rows),
        "last_received": max(r[1] for r in rows),
        "physical_rows_sha256": fingerprint.hexdigest(),
    }


def item_fingerprint(rows):
    h = hashlib.sha256(b"october-wallet-frozen-catalogue-v1\0")
    for row in rows:
        h.update(canonical(row))
    return h.hexdigest()


def put_items(out, source, traded, expected_n):
    query = "SELECT " + ITEM_COLS + " FROM items ORDER BY item_id"
    rows = source.execute(query).fetchall()
    if traded is not None:
        require(
            len(rows) == expected_n and all(r[7] == CATALOGUE_AT for r in rows),
            "Wrong original static item catalogue or mapping receipt",
        )
        rows = [(*r[:7], archive.FIRST, r[8]) for r in rows if r[0] in traded]
    require(rows, "No supported items in bounded training catalogue")
    out.executemany("INSERT INTO items (" + ITEM_COLS + ") VALUES(?,?,?,?,?,?,?,?,?)", rows)
    return len(rows), item_fingerprint(rows)


def read_published(folder, expected):
    m = json.loads((folder / "manifest.json").read_bytes())
    require(
        all(m.get(k) == v for k, v in expected.items()),
        "Existing source has different boundaries or inputs",
    )
    require(
        digest(folder / "market.db") == m["market_sha256"]
        and digest(folder / "real_receipts.jsonl") == m["receipt_bytes_sha256"],
        "Published source file digest changed",
    )
    return m


def materialize(
    phase,
    output,
    bounds,
    sources,
    *,
    train_dir=None,
    now_ms=None,
    protocol=(PROTOCOL, PROTOCOL_SHA),
):
    require(phase in ("train", "score"), "Unknown phase")
    protocol_path, protocol_sha = protocol
    require(digest(protocol_path) == protocol_sha, "Wallet protocol identity changed")
    require(
        archive.FIRST < bounds.first_menu <= bounds.fit_day - 5 * 3600 < bounds.score_end
        and bounds.fit_day % 86400 == 0
        and bounds.score_end % 300 == 0,
        "Invalid wallet source boundaries",
    )
    require(
        (phase == "score") == (train_dir is not None), "Score requires its accepted TRAIN source"
    )
    now_ms = math.ceil(time.time() * 1000) if now_ms is None else now_ms
    expected = {
        "version": SOURCE_VERSION,
        "protocol_sha256": protocol_sha,
        "phase": phase,
        "model_epoch": archive.FIRST,
        "first_train_issue": bounds.first_menu,
        "fit_day": bounds.fit_day,
        "cutoff_exclusive": bounds.cutoff,
        "last_train_issue": bounds.fit_day - 5 * 3600,
        "score_end_with_closing": bounds.score_end,
        "hourly_source_sha256": sources.hourly_sha,
        "static_source_sha256": sources.static_sha,
    }
    train = None
    if phase == "score":
        expected_train = {**expected, "phase": "train"}
        train = read_published(train_dir, expected_train)
        expected.update(
            train_market_sha256=train["market_sha256"],
            train_manifest_sha256=digest(train_dir / "manifest.json"),
        )
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (output.parent / ("." + output.name + ".lock")).open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if output.exists():
            return read_published(output, expected)
        five = bounds.starts(phase, "5m")
        hours = bounds.starts(phase, "1h")
        require(five and hours and five[-1] < archive.END, "Source interval extends past archive")
        with (
            closing(readonly(sources.official / "requests.db")) as log,
            closing(readonly(sources.official / "market.db")) as active,
        ):
            terminals, attempts = verify_official(log, active, five, now_ms)
            five_receipts = receipts(active, "5m", five, now_ms)
            require(
                {r[0]: r[1:] for r in five_receipts} == terminals,
                "Official journal/market receipt mismatch",
            )
            require(
                digest(sources.hourly) == sources.hourly_sha
                and digest(sources.static) == sources.static_sha,
                "Frozen market/catalogue source digest changed",
            )
            stage = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
            try:
                market_file = stage / "market.db"
                receipt_file = stage / "real_receipts.jsonl"
                with (
                    closing(sqlite3.connect(market_file)) as out,
                    receipt_file.open("wb") as raw,
                    closing(readonly(sources.hourly, frozen=True)) as hourly_source,
                ):
                    market_layout(hourly_source)
                    hour_receipts = receipts(hourly_source, "1h", hours, now_ms)
                    out.execute(
                        "PRAGMA journal_mode=OFF"
                    )  # Disposable, unpublished staging DB only.
                    out.execute("PRAGMA cache_size=-32768")
                    out.execute("PRAGMA threads=0")
                    out.execute("PRAGMA synchronous=OFF")
                    out.execute("BEGIN")
                    storage_split._numbered(out, "market")
                    out.execute(f"PRAGMA application_id={db.MARKET_ID}")
                    indexes = out.execute(
                        "SELECT name,sql FROM sqlite_schema "
                        "WHERE name IN ('bucket_1h_item_ts','bucket_5m_item_ts')"
                    ).fetchall()
                    for name, _ in indexes:
                        out.execute(f"DROP INDEX {name}")
                    for row in attempts:
                        raw.write(canonical(["official_request", *row]))
                    traded = set() if phase == "train" else None
                    details = {
                        "5m": copy_period(out, active, "5m", five_receipts, phase, raw, traded),
                        "1h": copy_period(
                            out, hourly_source, "1h", hour_receipts, phase, raw, traded
                        ),
                    }
                    with closing(
                        readonly(
                            sources.static if train is None else train_dir / "market.db",
                            frozen=True,
                        )
                    ) as mapping:
                        n_items, catalogue_hash = put_items(
                            out, mapping, traded, sources.catalogue_rows
                        )
                    if train is not None:
                        require(
                            (n_items, catalogue_hash)
                            == (train["catalogue_items"], train["catalogue_sha256"]),
                            "SCORE and TRAIN catalogues differ",
                        )
                    for _, create in indexes:
                        out.execute(create)
                    out.commit()
                    out.execute("PRAGMA journal_mode=DELETE")
                    market_layout(out)
                    require(
                        out.execute("PRAGMA quick_check").fetchall() == [("ok",)]
                        and out.execute("SELECT count(*) FROM latest").fetchone() == (0,),
                        "Invalid bounded output",
                    )
                    raw.flush()
                    os.fsync(raw.fileno())
                require(
                    verify_official(log, active, five, now_ms) == (terminals, attempts)
                    and receipts(active, "5m", five, now_ms) == five_receipts,
                    "Completed source prefix changed during materialization",
                )
                with market_file.open("rb") as fp:
                    os.fsync(fp.fileno())
                manifest = {
                    **expected,
                    "built_at": math.ceil(time.time()),
                    "archive_source": archive.SOURCE,
                    "official_archive": str(sources.official.resolve()),
                    "raw_journal_attempts": len(attempts),
                    "last_required_official_start": five[-1],
                    "required_journal_cursor": five[-1] + 300,
                    "receipts_file": receipt_file.name,
                    "receipt_bytes_sha256": digest(receipt_file),
                    "market_file": market_file.name,
                    "market_sha256": digest(market_file),
                    "periods": details,
                    "archive_physical_rows_sha256": details["5m"]["physical_rows_sha256"],
                    "catalogue_items": n_items,
                    "catalogue_sha256": catalogue_hash,
                    "catalogue_projection_actual_at": CATALOGUE_AT,
                    "catalogue_projection_effective_at": archive.FIRST,
                    "timing": "modeled" if phase == "train" else "physical",
                    "modeled_training_lags": TRAIN_LAG,
                    "auto_scoring_lags": SCORE_LAG,
                    "latest_rows": 0,
                }
                if phase == "score":
                    closing_starts = list(range(bounds.score_end - 1800, bounds.score_end, 300))
                    gap = set(details["5m"]["empty_starts"]) | set(
                        details["5m"]["count_suspect_starts"]
                    )
                    manifest["closing"] = {
                        "starts": closing_starts,
                        "qualified_starts": [t for t in closing_starts if t not in gap],
                        "all_six_qualified": not gap.intersection(closing_starts),
                    }
                mf = stage / "manifest.json"
                with mf.open("wb") as fp:
                    fp.write(
                        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False).encode()
                        + b"\n"
                    )
                    fp.flush()
                    os.fsync(fp.fileno())
                for p in (market_file, receipt_file, mf):
                    p.chmod(0o444)
                sync_dir(stage)
                stage.rename(output)
                sync_dir(output.parent)
                return manifest
            finally:
                shutil.rmtree(stage, ignore_errors=True)


def sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("train", "score"))
    ap.add_argument("--preflight", action="store_true", help="Training-only October 7–8 preflight")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--train-dir", type=Path)
    args = ap.parse_args(argv)
    if args.preflight and args.phase != "train":
        ap.error("Only TRAIN may be materialized for the preflight")
    if not args.output.resolve().is_relative_to(AREA.resolve()):
        ap.error("Place October research outputs in the r35 research area")
    os.environ["SQLITE_TMPDIR"] = str(args.output.resolve().parent)
    try:
        result = materialize(
            args.phase,
            args.output,
            PREFLIGHT if args.preflight else MAIN,
            Sources.approved(),
            train_dir=args.train_dir,
        )
    except IncompleteSource as exc:
        ap.exit(75, str(exc) + "\n")
    except sqlite3.OperationalError as exc:
        code = getattr(exc, "sqlite_errorcode", 0) & 255
        if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            ap.exit(75, f"Temporary SQLite source lock: {exc}\n")
        raise
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
