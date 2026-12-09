"""Verify the registered five-minute archive offline, including its actual request receipts."""

import argparse
import fcntl
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

FIRST = 1790755200
END = 1794313200
PERIOD = 300
TOTAL = len(range(FIRST, END, PERIOD))
FIRST_ACQUISITION_MS = 1795132800000  # November 20, 2026 UTC
SOURCE = "https://prices.runescape.wiki/api/v2/osrs/5m"
MARKER = "ml.official-5m-postepoch.v1"
DATA_ERROR = 65
TEMPORARY_ERROR = 75
ROOT = Path.home() / ".local/share/ge-advisor/ml/wiki-5m-post-epoch-20261120"


def readonly(path):
    con = sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True, timeout=30)
    con.execute("PRAGMA query_only=ON")
    con.execute("BEGIN")
    return con


def utc(epoch):
    return datetime.fromtimestamp(epoch, UTC).isoformat(timespec="seconds")


def gap_ranges(categories):
    """Compress consecutive five-minute starts with the same missing-evidence reason."""
    result = []
    for ts in range(FIRST, END, PERIOD):
        kind = categories.get(ts, "pending")
        if kind == "nonempty":
            continue
        if result and result[-1]["end_exclusive"] == ts and result[-1]["kind"] == kind:
            result[-1]["end_exclusive"] += PERIOD
        else:
            result.append({"first": ts, "end_exclusive": ts + PERIOD, "kind": kind})
    return result


def audit(directory, *, journal_state=None):
    now = datetime.now(UTC)
    errors = []
    counts = Counter()
    categories = {}
    expected_rows = {}
    attempts = 0
    earliest = None
    latest = None
    retry_at = 0
    next_ts = FIRST
    in_flight = False

    def require(ok, message):
        if not ok:
            errors.append(message)

    with (
        closing(readonly(directory / "requests.db")) as journal,
        closing(readonly(directory / "market.db")) as market,
    ):
        cursor, wait, start, end = journal.execute(
            "SELECT next_ts,not_before_ms,start_ts,end_ts FROM progress WHERE id=1"
        ).fetchone()
        if journal_state is not None:
            journal_state.update(first=start, end_exclusive=end, next_ts=cursor)
        require((start, end) == (FIRST, END), "Wrong journal specification")
        require(FIRST <= cursor <= END and cursor % PERIOD == 0, "Invalid request cursor")
        spec = market.execute("SELECT etag FROM poll_state WHERE endpoint=?", (MARKER,)).fetchone()
        require(
            bool(spec)
            and json.loads(spec[0])
            == {"source": SOURCE, "start": FIRST, "end_exclusive": END, "step_s": PERIOD},
            "Wrong market archive specification",
        )
        require(market.execute("PRAGMA application_id").fetchone()[0] == 0x47454D31, "Wrong DB ID")
        receipts = {
            ts: (when, code, n)
            for endpoint, ts, when, code, n, revised in market.execute(
                "SELECT endpoint,ts,fetched_at,http_status,n_items,revised FROM fetch_log"
            )
            if endpoint == "5m" and revised == 0
        }
        total_receipts = market.execute("SELECT count(*) FROM fetch_log").fetchone()[0]
        require(len(receipts) == total_receipts, "Unexpected endpoint or revised receipt")
        for ts, started, received, code, outcome, n in journal.execute(
            "SELECT ts,started_ms,received_ms,http_status,outcome,n_items FROM attempts ORDER BY id"
        ):
            attempts += 1
            counts[outcome] += 1
            require(ts == next_ts and FIRST <= ts < END, f"Unexpected request order at {ts}")
            require(not in_flight, f"Earlier attempt still open at {ts}")
            require(
                FIRST_ACQUISITION_MS <= started <= now.timestamp() * 1000 + 1000,
                f"Invalid acquisition date at {ts}",
            )
            require(started >= retry_at, f"Request pacing or cooldown violated at {ts}")
            earliest = started if earliest is None else earliest
            if outcome in {"in_flight", "interrupted"}:
                require((received, code, n) == (None, None, None), f"Invalid interrupted row {ts}")
                in_flight = outcome == "in_flight"
                retry_at = started + 600000
                continue
            require(
                isinstance(received, int) and started <= received <= now.timestamp() * 1000 + 1000,
                f"Invalid response date at {ts}",
            )
            if not isinstance(received, int):
                continue
            latest = received
            if outcome in {"retry", "unexpected_http"} or outcome.startswith("transport_"):
                if outcome == "retry":
                    valid = code == 429 or isinstance(code, int) and 500 <= code < 600
                elif outcome.startswith("transport_"):
                    valid = code is None
                else:
                    valid = (
                        isinstance(code, int) and code not in {200, 404, 410, 429} and code < 500
                    )
                require(valid and n is None, f"Invalid retry record at {ts}")
                retry_at = received + 600000
                continue
            # Both clock readings were rounded upward to milliseconds.
            retry_at = received + 3199
            if outcome.startswith("invalid_"):
                category = "malformed"
                require(
                    code == 200 and n is None and ts not in receipts, f"Invalid bad payload {ts}"
                )
            else:
                category = outcome
                require(
                    (outcome == "nonempty" and code == 200 and isinstance(n, int) and n > 0)
                    or (outcome == "empty" and code == 200 and n == 0)
                    or (outcome == "unavailable" and code in {404, 410} and n == 0),
                    f"Invalid terminal outcome at {ts}",
                )
                require(
                    receipts.pop(ts, None) == ((received + 999) // 1000, code, n),
                    f"Market receipt disagrees with journal at {ts}",
                )
                if outcome == "nonempty":
                    expected_rows[ts] = n
            categories[ts] = category
            next_ts += PERIOD
        require(next_ts == cursor, "Cursor and terminal attempt sequence disagree")
        require(wait >= retry_at, "Persisted next-attempt time is earlier than recorded cooldown")
        # A live market commit can be just ahead of our journal snapshot. At completion no
        # unapplied receipt is possible. Always exclude receipts outside the registered interval.
        require(
            all(cursor <= ts < END and ts % PERIOD == 0 for ts in receipts),
            "Unexpected market receipt without a terminal request",
        )
        ended = cursor == END
        if ended:
            require(not in_flight, "Request still in flight at end")
            for name, con in (("market", market), ("requests", journal)):
                require(
                    con.execute("PRAGMA quick_check").fetchall() == [("ok",)], f"Damaged {name}"
                )
            # Use the timestamp/item primary key. One scan also checks every recorded price side.
            physical_rows = {}
            for ts, n, bad in market.execute(
                """SELECT ts,count(*),sum(
                       item_id <= 0 OR high_vol < 0 OR low_vol < 0
                       OR (avg_high IS NULL) != (high_vol = 0)
                       OR (avg_low IS NULL) != (low_vol = 0)
                       OR (avg_high IS NOT NULL AND avg_high NOT BETWEEN 1 AND 9007199254740992)
                       OR (avg_low IS NOT NULL AND avg_low NOT BETWEEN 1 AND 9007199254740992))
                   FROM bucket_5m GROUP BY ts"""
            ):
                require(bad == 0, f"Invalid stored price, volume or item at {ts}")
                physical_rows[ts] = n
            require(physical_rows == expected_rows, "Physical item rows disagree with receipts")
    coverage = Counter(categories.values())
    gaps = gap_ranges(categories)
    status = (
        "failed"
        if errors
        else "in_progress"
        if not ended
        else "verified_with_gaps"
        if gaps
        else "verified"
    )
    return {
        "status": status,
        "audited_at": now.isoformat(timespec="seconds"),
        "archive": str(directory.resolve()),
        "official_endpoint": SOURCE,
        "first": FIRST,
        "end_exclusive": END,
        "expected_starts": TOTAL,
        "terminal_starts": len(categories),
        "pending": TOTAL - len(categories),
        "next_ts": cursor,
        "journal_state": {"first": start, "end_exclusive": end, "next_ts": cursor},
        "nonempty": coverage["nonempty"],
        "empty": coverage["empty"],
        "unavailable": coverage["unavailable"],
        "malformed": coverage["malformed"],
        "reported_item_observations": sum(expected_rows.values()),
        "physical_item_rows_verified": ended and not errors,
        "first_request_utc": None if earliest is None else utc(earliest / 1000),
        "last_response_utc": None if latest is None else utc(latest / 1000),
        "request_attempts": attempts,
        "outcomes": dict(sorted(counts.items())),
        "gaps_closed_open": gaps,
        "violation_count": len(errors),
        "violations": errors[:32],
    }


def publish(report, target, handoff):
    """One atomic certificate, followed by an append-only, repeat-safe coordination note."""
    tmp = target.with_suffix(".part")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(target)
    fingerprint = hashlib.sha256(
        json.dumps({k: v for k, v in report.items() if k != "audited_at"}, sort_keys=True).encode()
    ).hexdigest()[:16]
    marker = f"<!-- wiki-5m-audit-{fingerprint} -->"
    status = report["status"]
    if "terminal_starts" in report:
        detail = (
            f"{report['terminal_starts']:,}/{TOTAL:,} starts reached a terminal outcome. "
            f"{report['nonempty']:,} returned trades, {report['empty']:,} returned empty HTTP 200, "
            f"{report['unavailable']:,} returned 404/410, {report['malformed']:,} were malformed "
            f"and {report['pending']:,} are pending. "
            f"The journal reports {report['reported_item_observations']:,} item observations."
        )
    elif status == "retryable_error":
        detail = report["error"]
    else:
        detail = report["violations"][0]
    if status.startswith("verified"):
        detail += (
            " Every stored item count and recorded receipt passed the offline comparison. "
            "Only nonempty dated buckets contain execution evidence."
        )
    else:
        detail += " Terminal verification is pending."
    with handoff.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        if marker not in f.read():
            f.write(
                f"\n## Official five-minute archive audit · {report['audited_at']}\n\n"
                f"**{status.replace('_', ' ')}.** {detail} "
                "The request timestamps are actual historical-backfill receipts. "
                f"[Coverage and exact gap intervals]({target.resolve()})\n\n{marker}\n"
            )


def temporary_read_error(exc):
    if isinstance(exc, OSError):
        return True
    if not isinstance(exc, sqlite3.DatabaseError):
        return False
    code = getattr(exc, "sqlite_errorcode", None)
    if code is None:
        return isinstance(exc, sqlite3.OperationalError)
    # SQLite extended result codes store the primary result in the low byte.
    return (code & 255) in {
        sqlite3.SQLITE_BUSY,
        sqlite3.SQLITE_LOCKED,
        sqlite3.SQLITE_IOERR,
        sqlite3.SQLITE_CANTOPEN,
        sqlite3.SQLITE_FULL,
        sqlite3.SQLITE_READONLY,
        sqlite3.SQLITE_PERM,
        sqlite3.SQLITE_NOMEM,
        sqlite3.SQLITE_INTERRUPT,
        sqlite3.SQLITE_PROTOCOL,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--handoff", type=Path)
    args = parser.parse_args()
    if bool(args.receipt) != bool(args.handoff):
        parser.error("--receipt and --handoff are supplied together")
    state = {}
    try:
        result = audit(args.directory, journal_state=state)
    except (OSError, sqlite3.DatabaseError, TypeError, ValueError) as exc:
        retry = temporary_read_error(exc)
        result = {
            "status": "retryable_error" if retry else "failed",
            "audited_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "archive": str(args.directory.resolve()),
            "official_endpoint": SOURCE,
            "journal_state": state,
            **({"error": str(exc)} if retry else {"violations": [str(exc)]}),
        }
    if args.receipt:
        try:
            publish(result, args.receipt, args.handoff)
        except OSError as exc:
            print(f"Could not publish archive verification: {exc}", file=sys.stderr)
            return TEMPORARY_ERROR
    print(json.dumps(result, indent=2))
    if result["status"] == "retryable_error":
        return TEMPORARY_ERROR
    if result["status"] == "failed":
        return DATA_ERROR
    return 0 if result["status"].startswith("verified") else 2


if __name__ == "__main__":
    sys.exit(main())
