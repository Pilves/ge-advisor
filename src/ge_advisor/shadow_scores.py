"""Shadow scores in the app (DECISIONS 140): read the committed tables, score the rows the cockpit
records (engine/shadow.py), and show on /calibration how the scored buys turned out.

Display only. A missing or malformed table, or any failure while scoring, means NULL scores and
nothing else: the cockpit records and shows exactly what it would without this module.
"""

import functools
import json
import logging
import sqlite3
from collections.abc import Iterable, Sequence
from importlib.resources import files

from ge_advisor import fill_record, lead, quality, reference_data
from ge_advisor.config import Config
from ge_advisor.engine import shadow
from ge_advisor.engine.model import Bucket

log = logging.getLogger(__name__)

TABLE_FILES = {"a8": "ranker_points_a8.json", "fill5": "fill5_lr8.json"}
# A8's label: the ask rests 6 h, then what is left is marked at the instant-sell price (R22 T1).
PROFIT_HORIZON_S = 6 * 3600
MARK_MAX_AGE_S = 24 * 3600
FILL_HORIZON_S = 300
# Thirds show once each would hold this many buys with a known outcome.
MIN_PER_THIRD = 10


def load_tables(folder=None) -> shadow.Tables:
    """Each table parsed from `folder` (default ge_advisor/data/shadow); a missing or malformed
    one is None."""
    folder = folder or files("ge_advisor.data").joinpath("shadow")
    parsed = {}
    for key, parse in (("a8", shadow.parse_points), ("fill5", shadow.parse_logistic)):
        try:
            doc = json.loads(folder.joinpath(TABLE_FILES[key]).read_text(encoding="utf-8"))
            parsed[key] = parse(doc)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            log.warning("shadow table %s unusable: %s", TABLE_FILES[key], e)
            parsed[key] = None
    return shadow.Tables(**parsed)


@functools.cache
def default_tables() -> shadow.Tables:
    return load_tables()


def _buckets(
    conn: sqlite3.Connection, period: str, ids: Sequence[int], starts: Sequence[int], cfg: Config
) -> dict[int, dict[int, Bucket]]:
    """Stored, non-suspect buckets at `starts` (from the model epoch on) per item, by start."""
    lo, hi = max(starts[0], cfg.model_epoch), starts[-1]
    suspects = quality.suspect_buckets(conn, period, lo, hi + 1, share=cfg.suspect_share)
    out: dict[int, dict[int, Bucket]] = {i: {} for i in ids}
    for item_id, *row in conn.execute(
        f"SELECT item_id, ts, avg_high, high_vol, avg_low, low_vol FROM bucket_{period} "
        "WHERE item_id IN (SELECT value FROM json_each(?)) AND ts >= ? AND ts <= ?",
        (json.dumps(list(ids)), lo, hi),
    ):
        if row[0] not in suspects:
            out[item_id][row[0]] = Bucket(*row)
    return out


def score_rows(
    conn: sqlite3.Connection,
    rows: Iterable,
    *,
    now: int,
    mode: str,
    cfg: Config,
    tables: shadow.Tables | None = None,
) -> dict[int, shadow.Scores]:
    """Shadow scores of the passed rows about to be recorded, by item id. Never raises."""
    try:
        tables = tables or default_tables()
        if tables.a8 is None and tables.fill5 is None:
            return {}
        mode = "overnight" if mode == "overnight" else "flip_now"
        shown = [r for r in rows if r.passed and r.bid is not None and r.bid > 0]
        ids = sorted({r.item_id for r in shown})
        if not ids:
            return {}
        five = _buckets(conn, "5m", ids, shadow.five_starts(now), cfg)
        hours = _buckets(conn, "1h", ids, shadow.hour_starts(now), cfg)
        return {
            r.item_id: shadow.row_scores(
                tables,
                now,
                five[r.item_id],
                hours[r.item_id],
                mode=mode,
                bid=r.bid,
                numbers=r.numbers,
            )
            for r in shown
        }
    except Exception:  # a shadow score must never stop the cockpit recording what it showed
        log.exception("shadow scoring failed; the rows are recorded without scores")
        return {}


# --- outcomes of scored buys ------------------------------------------------------------------


def realised(
    conn: sqlite3.Connection, pick, end: int, through: int | None, exempt: bool
) -> int | None:
    """Six-hour original-lot P&L when observed. Use the shadow study's price publication lag."""
    if through is None or end > through:
        return None
    return lead.window_profit(
        conn,
        pick,
        end,
        through,
        exempt,
        mark_starts=(end - MARK_MAX_AGE_S, end - shadow.FIVE_KNOWN_S),
    )


def thirds(pairs: Sequence[tuple[float, object]]) -> list[list[tuple[float, object]]]:
    """(score, outcome) pairs split into thirds by score, lowest first (fill_record's cut)."""
    xs = sorted(pairs, key=lambda p: p[0])
    k = len(xs) // 3
    return [xs[:k], xs[k : 2 * k], xs[2 * k :]]


def panel(conn: sqlite3.Connection, now: int) -> dict:
    """The /calibration panel: per model, the app picks bought with a score so far and, by
    third of the score, how they turned out (A8: realised gp per pick at 6 h; fill5: the
    Kaplan-Meier chance of a first fill within 5 min, the clock stopping as in fill_record)."""
    exempt = reference_data.load_tax_exempt()
    through = fill_record.observed_until(conn, now)
    picks = conn.execute(
        """
        SELECT o.offer_id, o.item_id, o.placed_ts, o.ended, o.ended_ts, o.cleared_ts, o.unobserved,
               l.shadow_a8, l.shadow_fill5,
               (SELECT min(f.ts) FROM event_fills f
                WHERE f.offer_id = o.offer_id AND f.basis = 'exact') AS first_fill
        FROM event_offer_links l JOIN event_offers o USING (offer_id)
        WHERE l.status = 'app' AND o.side = 'buy' AND o.placed_ts IS NOT NULL
          AND o.placed_ts <= ? AND (l.shadow_a8 IS NOT NULL OR l.shadow_fill5 IS NOT NULL)
        """,
        (now,),
    ).fetchall()
    a8 = [p for p in picks if p["shadow_a8"] is not None]
    profit = []
    for p in a8:
        end = p["placed_ts"] + PROFIT_HORIZON_S
        gp = realised(conn, p, end, through, p["item_id"] in exempt)
        if gp is not None:
            profit.append((p["shadow_a8"], gp))
    fill = [p for p in picks if p["shadow_fill5"] is not None]
    ends = fill_record.session_ends(conn, through) if fill and through is not None else []
    waits = []
    for p in fill:
        if through is None or p["placed_ts"] > through:
            continue
        cancelled = p["ended_ts"] if p["ended"] == "cancelled" else None
        stop = fill_record.clock_stop(p["placed_ts"], ends, through, p["cleared_ts"], cancelled)
        first = p["first_fill"] if p["first_fill"] is not None and p["first_fill"] <= stop else None
        seen = first is not None
        waits.append((p["shadow_fill5"], ((first if seen else stop) - p["placed_ts"], seen)))

    def a8_third(group):
        return {
            "n": len(group),
            "score": sum(s for s, _ in group) / len(group),
            "realised": sum(gp for _, gp in group) / len(group),
        }

    def fill_third(group):
        return {
            "n": len(group),
            "predicted": sum(s for s, _ in group) / len(group),
            "observed": fill_record.kaplan_meier([w for _, w in group], FILL_HORIZON_S),
        }

    return {
        "a8": {
            "scored": len(a8),
            "known": len(profit),
            "thirds": [a8_third(g) for g in thirds(profit)]
            if len(profit) >= 3 * MIN_PER_THIRD
            else None,
        },
        "fill5": {
            "scored": len(fill),
            "known": len(waits),
            "thirds": [fill_third(g) for g in thirds(waits)]
            if len(waits) >= 3 * MIN_PER_THIRD
            else None,
        },
        "min_known": 3 * MIN_PER_THIRD,
    }
