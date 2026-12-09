"""Data-quality report: gaps, settled-empty and suspect buckets, revisions, /latest staleness.

`suspect_buckets` is also the filter later signal code uses to skip partially published buckets.
The detection itself lives in ingest, which uses it to decide re-polls; it is re-exported here.
"""

import sqlite3
from collections.abc import Iterable
from datetime import datetime
from zoneinfo import ZoneInfo

from ge_advisor import db
from ge_advisor.config import Config
from ge_advisor.ingest import MIN_TRAILING as MIN_TRAILING
from ge_advisor.ingest import PERIOD_S, expected_buckets, suspect_medians
from ge_advisor.ingest import TRAILING_N as TRAILING_N
from ge_advisor.ingest import flag_suspects as flag_suspects

WORST_N = 5
STALE_PRINT_S = 86400

DUPLICATES_NOTE = (
    "Duplicates can't happen: buckets are keyed (ts, item_id) and fetch_log (endpoint, ts), so a "
    "re-fetch updates in place. Revisions (rows changed or added after a bucket first had data) "
    "are the meaningful equivalent."
)


def compact_ranges(timestamps: Iterable[int], period_s: int) -> list[dict]:
    """Sorted bucket starts -> runs of consecutive buckets as {first, last, count}."""
    runs: list[dict] = []
    for ts in timestamps:
        if runs and ts == runs[-1]["last"] + period_s:
            runs[-1]["last"] = ts
            runs[-1]["count"] += 1
        else:
            runs.append({"first": ts, "last": ts, "count": 1})
    return runs


def suspect_buckets(
    conn: sqlite3.Connection, period: str, since_ts: int, until_ts: int, *, share: float
) -> set[int]:
    """Buckets in [since_ts, until_ts) that look partially published (see `flag_suspects`).

    The API serves such buckets with status 200 and no flag (recon §8.3), and only the item
    count gives them away. Reads fetch_log only; pass `share=cfg.suspect_share`.
    """
    return set(suspect_medians(conn, period, since_ts, until_ts, share))


def newest_usable_bucket(
    conn: sqlite3.Connection, period: str, now: float, cfg: Config
) -> int | None:
    """Newest nonempty, closed, non-suspect bucket in the last day, for feed health.

    A successful HTTP response alone does not establish usable market data. No recent usable
    bucket returns None, including a feed whose only rows are open or pre-model-epoch.
    """
    since = max(cfg.model_epoch, int(now - 86400))
    suspects = suspect_buckets(conn, period, since, int(now), share=cfg.suspect_share)
    rows = conn.execute(
        "SELECT ts FROM fetch_log WHERE endpoint = ? AND n_items > 0"
        " AND ts >= ? AND ts <= ? ORDER BY ts DESC",
        (period, since, now - PERIOD_S[period]),
    )
    return next((row[0] for row in rows if row[0] not in suspects), None)


def _endpoint_report(conn: sqlite3.Connection, period: str, now: float, cfg: Config) -> dict:
    p = PERIOD_S[period]
    expected = expected_buckets(period, now, cfg)
    rows = conn.execute(
        "SELECT ts, n_items, revised FROM fetch_log"
        " WHERE endpoint = ? AND ts >= ? AND ts < ? ORDER BY ts",
        (period, expected.start, expected.stop),
    ).fetchall()
    fetched = {r["ts"]: r["n_items"] for r in rows}
    suspects = suspect_medians(conn, period, expected.start, expected.stop, cfg.suspect_share)

    revised = sorted((r for r in rows if r["revised"]), key=lambda r: (-r["revised"], r["ts"]))
    return {
        "endpoint": period,
        "period_s": p,
        "start": expected[0] if expected else None,
        "end": expected[-1] if expected else None,
        "expected": len(expected),
        "fetched": len(rows),
        "missing": len(expected) - len(fetched),
        "missing_ranges": compact_ranges((ts for ts in expected if ts not in fetched), p),
        "empty_ranges": compact_ranges((r["ts"] for r in rows if r["n_items"] == 0), p),
        "suspect": [
            {"ts": ts, "n_items": fetched[ts], "median": median}
            for ts, median in sorted(suspects.items())
        ],
        "revisions": sum(r["revised"] for r in rows),
        "worst_revisions": [
            {"ts": r["ts"], "revised": r["revised"], "n_items": r["n_items"]}
            for r in revised[:WORST_N]
        ],
    }


def quality_report(conn: sqlite3.Connection, now: float, cfg: Config) -> dict:
    state = db.get_poll_state(conn, "latest")
    last_ok = state["last_ok_at"] if state else None
    items, stale = conn.execute(
        "SELECT count(*), coalesce(sum(max(coalesce(high_time, 0), coalesce(low_time, 0)) < ?), 0)"
        " FROM latest",
        (now - STALE_PRINT_S,),
    ).fetchone()
    return {
        "generated_at": now,
        "suspect_share": cfg.suspect_share,
        "endpoints": [_endpoint_report(conn, period, now, cfg) for period in ("1h", "5m")],
        "latest": {
            "last_ok_at": last_ok,
            "age_s": None if last_ok is None else now - last_ok,
            "n_items": items,
            "stale_24h": stale,
            "stale_share": stale / items if items else None,
        },
        "duplicates": DUPLICATES_NOTE,
    }


# --- rendering ------------------------------------------------------------------------------


def fmt_ts(ts: float | None, tz: str) -> str:
    if ts is None:
        return "-"
    return datetime.fromtimestamp(ts, ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M %Z")


def fmt_age(seconds: float | None) -> str:
    if seconds is None:
        return "never"
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 7200:
        return f"{seconds / 60:.0f} min"
    if seconds < 172800:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} d"


def _ranges_text(runs: list[dict], tz: str) -> str:
    if not runs:
        return "none"
    return ", ".join(
        fmt_ts(g["first"], tz)
        if g["count"] == 1
        else f"{fmt_ts(g['first'], tz)} .. {fmt_ts(g['last'], tz)} ({g['count']})"
        for g in runs
    )


def render_text(report: dict, tz: str) -> str:
    lines = [f"Data quality at {fmt_ts(report['generated_at'], tz)}", ""]
    for e in report["endpoints"]:
        span = (
            f"{fmt_ts(e['start'], tz)} .. {fmt_ts(e['end'], tz)}" if e["expected"] else "none yet"
        )
        lines += [
            f"/{e['endpoint']}  {span}",
            f"  expected {e['expected']}, fetched {e['fetched']}, missing {e['missing']}",
            f"  missing: {_ranges_text(e['missing_ranges'], tz)}",
            f"  settled empty: {_ranges_text(e['empty_ranges'], tz)}",
            f"  suspect (< {report['suspect_share']:.0%} of trailing median items): "
            + (
                ", ".join(
                    f"{fmt_ts(s['ts'], tz)} ({s['n_items']} vs {s['median']:.0f})"
                    for s in e["suspect"]
                )
                or "none"
            ),
            f"  revisions: {e['revisions']} rows"
            + (
                "; worst: "
                + ", ".join(
                    f"{fmt_ts(w['ts'], tz)} ({w['revised']} of {w['n_items']})"
                    for w in e["worst_revisions"]
                )
                if e["worst_revisions"]
                else ""
            ),
            "",
        ]
    latest = report["latest"]
    share = "-" if latest["stale_share"] is None else f"{latest['stale_share']:.1%}"
    last_ok = "never" if latest["age_s"] is None else f"{fmt_age(latest['age_s'])} ago"
    lines += [
        f"/latest  last success {last_ok}; {latest['n_items']} items, "
        f"{latest['stale_24h']} ({share}) with the newest print older than 24 h",
        "",
        report["duplicates"],
    ]
    return "\n".join(lines)
