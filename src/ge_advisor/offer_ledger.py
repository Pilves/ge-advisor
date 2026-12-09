"""Durable GE Bridge offer lifecycles reconstructed from consecutive slot snapshots.

Each slot's last usable observation is kept, so a logged-out or priceless snapshot in between
neither ends an offer nor loses the evidence that bounds when the next one opened. Fill deltas are
immutable. Buy deltas carry the gp paid and sell deltas the gross gp received, both from the
offer's cumulative `spent` counter, and each sell delta is paired FIFO with earlier observed buy
fills of the same item. Sold units with no earlier observed buy (bank stock) stay unpaired.
"""

import hashlib
import json
import math
import sqlite3
from collections.abc import Mapping

from ge_advisor import reference_data
from ge_advisor.engine.filters import TRADEABLE_BOND, resale_supported
from ge_advisor.engine.tax import net_proceeds, tax

BUY_STATES = frozenset({"BUYING", "BOUGHT", "CANCELLED_BUY"})
SELL_STATES = frozenset({"SELLING", "SOLD", "CANCELLED_SELL"})
FILL_TIME_QUALITY_S = 10 * 60
BUY_LIMIT_WINDOW_S = 4 * 3600
PERIOD = 300
# A card still on screen after the 60-second refresh is the same exposure; a new exposure row is
# written at most this often. Attribution accepts exposures up to 15 minutes old, so the newest
# recorded one is never more than this behind the last actual view.
EXPOSURE_INTERVAL_S = 5 * 60
# Attribution reads exposures at most an hour before an offer opened; unlinked rows older than
# this are pruned.
RECOMMENDATION_RETENTION_S = 2 * 86400
# A shown row a placed buy links to (event_offer_links.rec_id or shown_rec_id) and its exposures
# are kept this long after it was last shown, so the buy's screen can still be read (r68 R2).
LINKED_RETENTION_S = 30 * 86400
# The engine's numbers kept in a shown row's record (shown_json), where the row has them: the
# forecast a fill can be checked against (max_order.size_numbers, the handoff, the touch curve),
# the score that ranked it, why it has its size, the overnight rule's and the dip rule's own.
SHOWN_NUMBERS = (
    "expected_bought_qty",
    "E_buy",
    "E_sell",
    "buy_time_h",
    "sell_time_h",
    "cycle_h",
    "touch_rate_buy",
    "touch_rate_sell",
    "tod_ratio",
    "xvol_buy",
    "xvol_sell",
    "buy_end_at",
    "sell_start_at",
    "sell_end_at",
    "horizon_h",
    "reaction_minutes",
    "rank_ep",
    "rank_per_hold_h",
    "session_profit",
    "quantity_bound",
    "cash_per_slot",
    "score",
    "fill_frequency",
    "nights_used",
    "horizon_limit_qty",
    "depth",
    "record",
    "recovered",
    "at_ask_units",
    "day_low",
    "day_high",
    "far_under_week",
)
# When the first row recorded for the record only was shown: every shown buy row is recorded from
# then on.
SHOWN_STARTED_KEY = "shown_rows.started"

# Old exposures keep their original matching rule. For a sampled response, both the computation
# and the record time must precede the offer. Equality cannot establish order across clocks.
EXPOSURE_TIME_MS = "coalesce(e.forecast_json ->> '$.recorded_at_ms', e.shown_ts * 1000)"
EXPOSURE_BEFORE_OFFER = """
    (e.forecast_json IS NULL OR
     (e.forecast_json ->> '$.recorded_at_ms' < :forecast_cutoff_ms AND
      coalesce(e.forecast_json ->> '$.computed_at', 0) * 1000
          <= (e.forecast_json ->> '$.recorded_at_ms')))
"""


def _share(total: int, count: int, before: int, take: int) -> int:
    """gp of `take` units after the first `before` of `count` units costing `total` together.

    Cumulative rounding: the shares of consecutive takes sum exactly to `total` and are never
    negative, whatever the split.
    """

    def upto(n: int) -> int:
        return (total * n + count // 2) // count

    return upto(before + take) - upto(before)


def average_price(gross: int, qty: int) -> int:
    """Average gp per unit, rounded half up."""
    return (2 * gross + qty) // (2 * qty)


def sale_tax(gross: int, qty: int, exempt: bool) -> int:
    """GE tax on `qty` units that sold for `gross` gp together, from their average price.

    The game taxes each unit on its own price. Taxing the rounded average instead differs by less
    than 1.01 gp per unit (the average is within 0.5 gp and each floored 2% tax within 1 gp) and
    is exact when every unit executed at one price, as resting offers do.
    """
    return tax(average_price(gross, qty), exempt) * qty


def persist_recommendations(
    conn: sqlite3.Connection,
    candidates: list,
    *,
    now: int,
    mode: str,
    window_end_ts: int | None,
    shadow: Mapping | None = None,
    computed_at: int | None = None,
    recorded_at_ms: int | None = None,
) -> set[tuple[int, int]]:
    """Persist the recommendations the owner can see and when they were shown.

    Pass only rows actually visible on the page. Identical cards reuse one recommendation ID,
    while a changed quote or size starts a new version. A card refreshed within
    EXPOSURE_INTERVAL_S with unchanged limits writes nothing. Old rows no offer links to are
    pruned. `shadow`: shadow_scores.score_rows' scores by item id, stored with a card when it is
    first recorded and never updated, so a score never reads the market after its first showing.

    `now` is the existing request timestamp used for the exposure key and deduplication.
    A sampled response also freezes its computation as-of, the server's post-send clock in
    milliseconds, and the forecast at this particular exposure. Old unsampled rows stay NULL.
    Returns (item_id, rec_id) only for samples newly inserted at this request timestamp.

    numbers["shown"] (cockpit.recordable): the row's panel and the rest of its record, stored with
    SHOWN_NUMBERS as shown_json at its first showing. numbers["record_only"]: a row the attribution
    never reads (DECISIONS 189), with its panel in its fingerprint and no shadow scores, so the
    rows it reads keep their fingerprints, rec ids' order and exposures.
    """
    inserted = set()
    mode = "overnight" if mode == "overnight" else "flip_now"
    shadow = shadow or {}
    for candidate in candidates:
        if (
            not candidate.passed
            or candidate.bid is None
            or candidate.ask is None
            or candidate.qty <= 0
        ):
            continue
        numbers = candidate.numbers
        capture = numbers.get("capture")
        # Every passed candidate states the capture it assumed; never invent one.
        if type(capture) not in (int, float) or not 0 <= capture <= 1:
            continue
        capture = float(capture)
        tier = numbers.get("liquidity_tier")
        tier = tier if type(tier) is int and 1 <= tier <= 4 else None
        buy_limit = numbers.get("buy_limit")
        remaining = numbers.get("limit_remaining")
        buy_limit = buy_limit if type(buy_limit) is int and buy_limit >= 0 else None
        remaining = remaining if type(remaining) is int and remaining >= 0 else None
        # The forecast the page showed with the card, for comparing a buy with its plan later.
        sold = numbers.get("expected_completed_qty")
        sold = (
            float(sold)
            if type(sold) in (int, float) and math.isfinite(sold) and sold >= 0
            else None
        )
        identity = [
            mode,
            candidate.item_id,
            candidate.bid,
            candidate.ask,
            candidate.qty,
            tier,
            round(capture, 8),
        ]
        # The bid placement test's arm (engine/placement.py) and its reference price. A row in the
        # test is another recommendation than the same quote outside it; rows outside it keep
        # their fingerprints.
        arm = numbers.get("bid_arm")
        ref = numbers.get("bid_ref")
        arm, ref = (arm, float(ref)) if arm is not None and ref is not None else (None, None)
        if arm is not None:
            identity.append(arm)
        # The ML slot's pick (DECISIONS 182) is another recommendation than the same quote shown
        # as an engine row; engine rows keep their fingerprints.
        ml_model = numbers.get("ml_model")
        ml_model = ml_model if isinstance(ml_model, str) and ml_model else None
        if ml_model is not None:
            identity.append(["ml", ml_model])
        record_only = numbers.get("record_only") is True
        if record_only:
            identity.append(["shown", numbers["shown"]["panel"]])
        fingerprint = hashlib.sha256(
            json.dumps(identity, separators=(",", ":")).encode()
        ).hexdigest()
        # A new per-plan sale window can change the forecast while all GE order fields
        # and the frozen buy deadline stay identical. Sample the switch immediately.
        shown = numbers.get("shown")
        sell_hour = shown.get("plan_sell_hour") if isinstance(shown, Mapping) else None
        if mode == "overnight" and recorded_at_ms is not None:
            latest = conn.execute(
                f"""SELECT e.shown_ts, e.window_end_ts, e.buy_limit, e.remaining_limit,
                           e.forecast_json ->> '$.plan_sell_hour' AS sell_hour
                    FROM screener_recommendations r JOIN recommendation_exposures e USING (rec_id)
                    WHERE r.fingerprint GLOB ? AND e.shown_ts BETWEEN ? AND ?
                      AND {EXPOSURE_TIME_MS} <= ?
                    ORDER BY {EXPOSURE_TIME_MS} DESC, e.id DESC LIMIT 1""",
                (
                    fingerprint + "*",
                    now - EXPOSURE_INTERVAL_S,
                    recorded_at_ms // 1000,
                    recorded_at_ms,
                ),
            ).fetchone()
        else:
            latest = conn.execute(
                """SELECT e.shown_ts, e.window_end_ts, e.buy_limit, e.remaining_limit,
                          NULL AS sell_hour
                   FROM screener_recommendations r JOIN recommendation_exposures e USING (rec_id)
                   WHERE r.fingerprint = ? ORDER BY e.shown_ts DESC LIMIT 1""",
                (fingerprint,),
            ).fetchone()
        if (
            latest is not None
            and 0 <= now - latest["shown_ts"] < EXPOSURE_INTERVAL_S
            and sell_hour == latest["sell_hour"]
            and tuple(latest)[1:4] == (window_end_ts, buy_limit, remaining)
        ):
            continue
        if mode == "overnight" and recorded_at_ms is not None:
            # (rec_id, shown_ts) is unique to the request second. Concurrent tabs can
            # even commit after send in reverse order. Retain both window samples.
            occupied = conn.execute(
                """SELECT e.forecast_json ->> '$.plan_sell_hour' AS sell_hour
                   FROM screener_recommendations r JOIN recommendation_exposures e USING (rec_id)
                   WHERE r.fingerprint=? AND e.shown_ts=?""",
                (fingerprint, now),
            ).fetchone()
            if occupied and (
                occupied["sell_hour"] != sell_hour or (latest and latest["sell_hour"] != sell_hour)
            ):
                fingerprint += f":{recorded_at_ms}:{sell_hour}"
        shown_json = _shown_json(numbers)
        sample = None
        if recorded_at_ms is not None:
            sample = json.dumps(
                (json.loads(shown_json) if shown_json else {})
                | {
                    "computed_at": computed_at,
                    "recorded_at_ms": recorded_at_ms,
                    "expected_sold_qty": sold,
                },
                separators=(",", ":"),
            )
        scores = None if record_only else shadow.get(candidate.item_id)
        conn.execute(
            """
            INSERT INTO screener_recommendations
                (fingerprint, mode, item_id, rec_buy_price, rec_sell_price, rec_qty,
                 liquidity_tier, created_ts, last_seen_ts, window_end_ts,
                 assumed_capture_rate, buy_limit, remaining_limit, expected_sold_qty,
                 bid_arm, bid_ref, shadow_a8, shadow_a8_version, shadow_fill5,
                 shadow_fill5_version, ml_model, shown_json, record_only)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(fingerprint) DO UPDATE SET
                last_seen_ts = max(last_seen_ts, excluded.last_seen_ts),
                window_end_ts = excluded.window_end_ts,
                expected_sold_qty = coalesce(excluded.expected_sold_qty, expected_sold_qty)
            """,
            (
                fingerprint,
                mode,
                candidate.item_id,
                candidate.bid,
                candidate.ask,
                candidate.qty,
                tier,
                now,
                now,
                window_end_ts,
                capture,
                buy_limit,
                remaining,
                sold,
                arm,
                ref,
                *(
                    (scores.a8, scores.a8_version, scores.fill5, scores.fill5_version)
                    if scores is not None
                    else (None, None, None, None)
                ),
                ml_model,
                shown_json,
                1 if record_only else None,
            ),
        )
        rec_id = conn.execute(
            "SELECT rec_id FROM screener_recommendations WHERE fingerprint = ?",
            (fingerprint,),
        ).fetchone()[0]
        exposure = conn.execute(
            """
            INSERT OR IGNORE INTO recommendation_exposures
                (rec_id, shown_ts, window_end_ts, buy_limit, remaining_limit, forecast_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (rec_id, now, window_end_ts, buy_limit, remaining, sample),
        )
        if exposure.rowcount and sample is not None:
            inserted.add((candidate.item_id, rec_id))
    _prune_recommendations(conn, now - RECOMMENDATION_RETENTION_S, now - LINKED_RETENTION_S)
    return inserted


def _shown_json(numbers: Mapping) -> str | None:
    """numbers["shown"] with the row's SHOWN_NUMBERS (floats to six significant digits, which a
    forecast check needs and no more), as compact JSON; None without numbers["shown"]."""
    shown = numbers.get("shown")
    if not isinstance(shown, Mapping):
        return None
    record = {}
    for key, value in (*shown.items(), *((k, numbers.get(k)) for k in SHOWN_NUMBERS)):
        if isinstance(value, float):
            if math.isfinite(value):  # JSON has no NaN; the column's check would refuse it
                record[key] = float(f"{value:.6g}")
        elif isinstance(value, (int, str)) or (value is None and key in shown):
            record[key] = value
    return json.dumps(record, separators=(",", ":"))


def mark_shown_started(conn: sqlite3.Connection, now: int) -> None:
    """Every shown buy row is recorded from the first row recorded for the record only."""
    conn.execute(
        "INSERT OR IGNORE INTO settings (key, value_json) VALUES (?, ?)",
        (SHOWN_STARTED_KEY, json.dumps(now)),
    )


def _prune_recommendations(conn: sqlite3.Connection, cutoff: int, linked_cutoff: int) -> None:
    """Rows and exposures older than `cutoff`, except those an offer lifecycle links to (kept) and
    those a placed buy's event link names (kept until `linked_cutoff`)."""
    linked = "SELECT recommendation_id FROM offer_lifecycles WHERE recommendation_id IS NOT NULL"
    bought = (
        "SELECT rec_id FROM event_offer_links WHERE rec_id IS NOT NULL "
        "UNION SELECT shown_rec_id FROM event_offer_links WHERE shown_rec_id IS NOT NULL"
    )
    conn.execute(
        f"""
        DELETE FROM recommendation_exposures
        WHERE shown_ts < ? AND rec_id NOT IN ({linked})
          AND (shown_ts < ? OR rec_id NOT IN ({bought}))
        """,
        (cutoff, linked_cutoff),
    )
    conn.execute(
        f"""
        DELETE FROM screener_recommendations
        WHERE last_seen_ts < ? AND rec_id NOT IN ({linked})
          AND (last_seen_ts < ? OR rec_id NOT IN ({bought}))
          AND NOT EXISTS (
              SELECT 1 FROM recommendation_exposures e
              WHERE e.rec_id = screener_recommendations.rec_id
          )
        """,
        (cutoff, linked_cutoff),
    )


def process_snapshot(
    conn: sqlite3.Connection,
    current: dict,
    *,
    current_ts: int,
    received_at: int | None = None,
    cfg=None,
) -> None:
    """Diff one accepted Bridge snapshot against each slot's last usable observation, inside the
    caller's transaction. With `cfg`, each newly seen offer records its item's liquidity tier."""
    if not current.get("logged_in") or not current.get("ge_loaded"):
        return
    # A snapshot only brackets a placement. Express its lower bound on both clocks,
    # including any observed lead on the game PC. A sparse older slot observation
    # no longer has a corresponding server receipt in the single saved snapshot.
    previous_observed = {
        row["lifecycle_id"]: row["last_observed_ts"]
        for row in conn.execute(
            "SELECT lifecycle_id, last_observed_ts FROM offer_lifecycles "
            "WHERE state = 'OPEN' AND rec_window_end_ts IS NOT NULL "
            "AND window_outcome IS NULL"
        )
    }
    opened: list[tuple[int, int]] = []

    # Buy-side slots first, so a sale is paired with buy fills first seen in the same snapshot.
    observed = _observed_slots(current)
    for slot_index, new in sorted(observed.items(), key=lambda s: (_side(s[1]) == "SELL", s[0])):
        old = conn.execute(
            "SELECT observed_ts FROM offer_slot_observations WHERE slot_index = ?", (slot_index,)
        ).fetchone()
        lifecycle = conn.execute(
            "SELECT * FROM offer_lifecycles WHERE slot_index = ? AND state = 'OPEN'",
            (slot_index,),
        ).fetchone()
        new_side = _side(new)

        if lifecycle is not None and new_side is not None and _continues(lifecycle, new, new_side):
            _advance_lifecycle(conn, lifecycle, new, current_ts=current_ts)
            if new["state"].startswith("CANCELLED_"):
                complete = new["filled"] == lifecycle["total_quantity"]
                _close_lifecycle(
                    conn,
                    lifecycle["lifecycle_id"],
                    lifecycle["last_observed_ts"],
                    current_ts,
                    "FILLED" if complete else "CANCELLED",
                )
            _remember(conn, new, current_ts)
            continue

        if lifecycle is not None:
            complete = lifecycle["filled_qty"] == lifecycle["total_quantity"]
            repriced = bool(
                new_side == lifecycle["side"]
                and new["item_id"] == lifecycle["item_id"]
                and new["price"] != lifecycle["limit_price"]
            )
            _close_lifecycle(
                conn,
                lifecycle["lifecycle_id"],
                lifecycle["last_observed_ts"],
                current_ts,
                "FILLED" if complete else "REPRICED" if repriced else "CANCELLED",
                # Fills between the last observation and the change were not seen.
                fill_count_complete=complete,
            )

        if new_side is not None and not _awaiting_collection(conn, slot_index, new, new_side):
            # The slot was last seen holding something else (or empty), so this offer opened
            # after that observation.
            bounds = [
                ts
                for ts in (
                    old["observed_ts"] if old is not None else None,
                    lifecycle["last_observed_ts"] if lifecycle is not None else None,
                )
                if ts is not None and ts <= current_ts
            ]
            bracketed = bool(bounds)
            low = max(bounds) if bracketed else current_ts
            lifecycle_id = _open_lifecycle(
                conn,
                new,
                new_side,
                opened_min_ts=low,
                opened_max_ts=current_ts,
                open_quality="BRACKETED" if bracketed else "FIRST_SEEN",
            )
            opened.append((lifecycle_id, new["item_id"]))
            if bracketed and new["filled"] > 0:
                event_id = _insert_fill_event(
                    conn,
                    lifecycle_id,
                    side=new_side,
                    limit_price=new["price"],
                    qty_delta=new["filled"],
                    spent_delta=new["spent"],
                    interval_low_ts=low,
                    interval_high_ts=current_ts,
                )
                if new_side == "SELL":
                    _pair_sell_event(conn, event_id)
            if new_side == "BUY" and bracketed:
                cutoff_ms = None
                # The preceding usable observation is the earliest possible placement.
                # Its first receipt survives duplicate snapshots. A game clock demonstrably
                # ahead of either server receipt makes ordering across the two clocks unknown.
                previous = conn.execute(
                    "SELECT detected_at FROM ge_bridge_buy_slots WHERE slot=? AND source_at=?",
                    (slot_index, low),
                ).fetchone()
                if (
                    received_at is not None
                    and current_ts <= received_at
                    and previous is not None
                    and low <= previous["detected_at"]
                ):
                    cutoff_ms = low * 1000
                _attribute_recommendation(
                    conn,
                    lifecycle_id,
                    item_id=new["item_id"],
                    limit_price=new["price"],
                    quantity=new["qty"],
                    opened_min_ts=low,
                    opened_max_ts=current_ts,
                    forecast_cutoff_ms=cutoff_ms,
                )
            if new["state"].startswith("CANCELLED_"):
                _close_lifecycle(
                    conn,
                    lifecycle_id,
                    low,
                    current_ts,
                    "FILLED" if new["filled"] == new["qty"] else "CANCELLED",
                )
        _remember(conn, new, current_ts)

    if opened and cfg is not None:
        _record_tiers(conn, opened, current_ts, cfg)
    _finish_overnight_windows(
        conn,
        current,
        previous_observed=previous_observed,
        current_ts=current_ts,
    )


def _record_tiers(conn: sqlite3.Connection, opened: list[tuple[int, int]], now: int, cfg) -> None:
    from ge_advisor import calibration

    tiers = calibration.liquidity_tiers(conn, now, cfg)
    for lifecycle_id, item_id in opened:
        if item_id in tiers:
            conn.execute(
                "UPDATE offer_lifecycles SET liquidity_tier = ? WHERE lifecycle_id = ?",
                (tiers[item_id] + 1, lifecycle_id),
            )


def fill_speed_samples(
    conn: sqlite3.Connection,
    *,
    quality_width_s: int = FILL_TIME_QUALITY_S,
    since_ts: int | None = None,
) -> list[dict]:
    """Return bounded, interval-midpoint fill times suitable for Flip now calibration."""
    sql = """
        SELECT e.event_id, l.item_id, l.limit_price, l.total_quantity,
               e.qty_delta, e.interval_low_ts, e.interval_high_ts,
               e.censor_width_s,
               (e.interval_low_ts + e.interval_high_ts) / 2.0 AS midpoint_ts,
               max(0, (e.interval_low_ts + e.interval_high_ts
                   - l.opened_min_ts - l.opened_max_ts) / 2.0) AS fill_time_s
        FROM offer_fill_events e
        JOIN offer_lifecycles l ON l.lifecycle_id = e.lifecycle_id
        JOIN screener_recommendations r ON r.rec_id = l.recommendation_id
        WHERE r.mode = 'flip_now' AND l.attribution_status IN ('EXACT', 'MODIFIED')
          AND l.open_quality = 'BRACKETED' AND e.censor_width_s <= ?
          AND l.opened_max_ts - l.opened_min_ts <= ?
    """
    args: tuple = (quality_width_s, quality_width_s)
    if since_ts is not None:
        sql += " AND l.opened_max_ts >= ?"
        args += (since_ts,)
    sql += " ORDER BY e.interval_high_ts, e.event_id"
    return [dict(row) for row in conn.execute(sql, args)]


def summary(conn: sqlite3.Connection) -> dict:
    """Compact durable-history totals for the connected-offer status view."""
    row = conn.execute(
        """
        SELECT count(*) AS lifecycles,
               sum(state = 'OPEN') AS open_lifecycles,
               sum(attribution_status IN ('EXACT', 'MODIFIED')) AS matched,
               sum(attribution_status = 'MODIFIED') AS modified,
               sum(attribution_status = 'AMBIGUOUS') AS ambiguous,
               sum(price_override = 1) AS price_overrides,
               sum(quantity_override = 1) AS quantity_overrides,
               sum(window_outcome = 'EXACT') AS exact_overnight_windows
        FROM offer_lifecycles
        """
    ).fetchone()
    pairs = conn.execute(
        """
        SELECT count(*) AS pairs, coalesce(sum(quantity), 0) AS quantity,
               coalesce(sum(realised_profit_gp), 0) AS realised_profit_gp,
               coalesce(sum(realised_profit_gp IS NULL), 0) AS unpriced_pairs
        FROM (
            SELECT quantity,
                   CASE WHEN item_id != ? THEN realised_profit_gp END AS realised_profit_gp
            FROM offer_fill_pairs
        )
        """,
        (TRADEABLE_BOND,),
    ).fetchone()
    return {
        "lifecycles": row["lifecycles"] or 0,
        "open_lifecycles": row["open_lifecycles"] or 0,
        "matched": row["matched"] or 0,
        "modified": row["modified"] or 0,
        "ambiguous": row["ambiguous"] or 0,
        "price_overrides": row["price_overrides"] or 0,
        "quantity_overrides": row["quantity_overrides"] or 0,
        "exact_overnight_windows": row["exact_overnight_windows"] or 0,
        "pairs": pairs["pairs"],
        "paired_quantity": pairs["quantity"],
        "realised_profit_gp": pairs["realised_profit_gp"],
        "unpriced_pairs": pairs["unpriced_pairs"],
    }


def overnight_capture_samples(conn: sqlite3.Connection, cfg, *, now: int) -> list[dict]:
    """Return exact, price-eligible Bridge outcomes for Overnight capture calibration."""
    from ge_advisor import quality

    output = []
    rows = conn.execute(
        """
        SELECT l.*, r.item_id AS rec_item_id, r.rec_buy_price, r.rec_qty, r.mode
        FROM offer_lifecycles l
        JOIN screener_recommendations r ON r.rec_id = l.recommendation_id
        WHERE r.mode = 'overnight' AND l.side = 'BUY'
          AND l.attribution_status IN ('EXACT', 'MODIFIED')
          AND l.window_outcome = 'EXACT' AND l.window_filled_qty IS NOT NULL
          AND l.rec_liquidity_tier IS NOT NULL AND l.rec_window_end_ts IS NOT NULL
          AND l.open_quality = 'BRACKETED' AND l.counter_regressed = 0
          AND l.opened_max_ts >= ?
        ORDER BY l.opened_max_ts, l.lifecycle_id
        """,
        (max(cfg.model_epoch, now - cfg.retention_5m_days * 86400),),
    ).fetchall()
    coverage_ranges = []
    for life in rows:
        start = life["opened_min_ts"] // 300 * 300
        stop = life["rec_window_end_ts"] // 300 * 300
        if stop > start:
            coverage_ranges.append((start, stop))
    if coverage_ranges:
        coverage_start = min(start for start, _ in coverage_ranges)
        coverage_end = max(stop for _, stop in coverage_ranges)
        fetched_all = {
            row[0]
            for row in conn.execute(
                "SELECT ts FROM fetch_log WHERE endpoint='5m' AND ts >= ? AND ts < ? "
                "AND n_items > 0",
                (coverage_start, coverage_end),
            )
        }
        suspect_all = quality.suspect_buckets(
            conn, "5m", coverage_start, coverage_end, share=cfg.suspect_share
        )
    else:
        fetched_all = set()
        suspect_all = set()
    for life in rows:
        if life["rec_item_id"] != life["item_id"]:
            continue
        limit = life["rec_buy_limit"]
        remaining = life["rec_remaining_limit"]
        if limit is None or remaining is None:
            continue
        period = 300
        start = life["opened_min_ts"] // period * period
        stop = life["rec_window_end_ts"] // period * period
        if stop <= start:
            continue
        expected = tuple(range(start, stop, period))
        if not set(expected) <= fetched_all or any(ts in suspect_all for ts in expected):
            continue
        volumes = [0] * max(
            1,
            (
                life["rec_window_end_ts"]
                - (life["rec_shown_ts"] or life["opened_min_ts"])
                + BUY_LIMIT_WINDOW_S
                - 1
            )
            // BUY_LIMIT_WINDOW_S,
        )
        for bucket in conn.execute(
            "SELECT ts, avg_low, low_vol FROM bucket_5m "
            "WHERE item_id = ? AND ts >= ? AND ts < ? ORDER BY ts",
            (life["item_id"], start, stop),
        ):
            if bucket["avg_low"] is None or bucket["avg_low"] > life["limit_price"]:
                continue
            segment = min(
                len(volumes) - 1,
                max(
                    0,
                    (bucket["ts"] - (life["rec_shown_ts"] or life["opened_min_ts"]))
                    // BUY_LIMIT_WINDOW_S,
                ),
            )
            volumes[segment] += bucket["low_vol"]
        crossing = 0
        for index, volume in enumerate(volumes):
            cap = min(limit, remaining) if index == 0 else limit
            crossing += min(volume, cap)
        filled = life["window_filled_qty"]
        if crossing <= 0 or filled > crossing:
            continue
        output.append(
            {
                "lifecycle_id": life["lifecycle_id"],
                "item_id": life["item_id"],
                "tier": _band_index(life),
                "filled": filled,
                "crossing": crossing,
                "match": life["attribution_status"],
                "price_override": bool(life["price_override"]),
                "quantity_override": bool(life["quantity_override"]),
            }
        )
    return output


def resting_capture_samples(conn: sqlite3.Connection, cfg, *, now: int) -> list[dict]:
    """Fill share of crossing volume for every resting, snapshot-bracketed Bridge offer.

    Eligible: opened within a FILL_TIME_QUALITY_S bracket, not complete at its first sighting
    (an instant fill says nothing about resting capture), and not also logged in the app. The
    exposure runs from the bracket's start to the observed completion (censoring the time after
    it) or the last observation, through the 5m bucket containing that end. When that bucket is
    not closed yet, the window stops at the last closed bucket and counts only fills observed by
    then. Exposure starts at the bucket of the bracket's earliest opening, so up to ten minutes
    of volume before the offer rested may count, biasing capture low rather than high. Every
    bucket must be fetched and non-suspect. Crossing volume is the engine's: buys
    count instant-sell volume of buckets averaging at or under the limit, sells instant-buy
    volume at or over it. `tier` is the band when first seen (None: use the current band).
    """
    from ge_advisor import quality

    lifecycles = conn.execute(
        """
        SELECT * FROM offer_lifecycles
        WHERE open_quality = 'BRACKETED' AND opened_max_ts - opened_min_ts <= ?
          AND opened_max_ts >= ? AND opened_max_ts <= ?
        ORDER BY opened_max_ts, lifecycle_id
        """,
        (
            FILL_TIME_QUALITY_S,
            max(cfg.model_epoch, now - cfg.retention_5m_days * 86400),
            now,
        ),
    ).fetchall()
    windows = []
    for life in lifecycles:
        fills = conn.execute(
            "SELECT qty_delta, interval_high_ts FROM offer_fill_events WHERE lifecycle_id = ? "
            "ORDER BY interval_high_ts, event_id",
            (life["lifecycle_id"],),
        ).fetchall()
        opened = life["opened_max_ts"]
        at_open = sum(f["qty_delta"] for f in fills if f["interval_high_ts"] <= opened)
        if at_open >= life["total_quantity"]:
            continue
        end = life["last_observed_ts"]
        total = 0
        for fill in fills:
            total += fill["qty_delta"]
            if total >= life["total_quantity"]:
                end = min(end, fill["interval_high_ts"])
                break
        side = "buy" if life["side"] == "BUY" else "sell"
        start = life["opened_min_ts"] // PERIOD * PERIOD
        stop = min((end // PERIOD + 1) * PERIOD, now // PERIOD * PERIOD)
        if stop <= start:
            continue
        filled = sum(f["qty_delta"] for f in fills if f["interval_high_ts"] <= min(end, stop))
        windows.append((life, side, start, stop, filled))
    if not windows:
        return []
    first, last = min(w[2] for w in windows), max(w[3] for w in windows)
    fetched = {
        row[0]
        for row in conn.execute(
            "SELECT ts FROM fetch_log WHERE endpoint = '5m' AND ts >= ? AND ts < ? AND n_items > 0",
            (first, last),
        )
    }
    suspects = quality.suspect_buckets(conn, "5m", first, last, share=cfg.suspect_share)
    output = []
    for life, side, start, stop, filled in windows:
        expected = set(range(start, stop, PERIOD))
        if not expected <= fetched or expected & suspects:
            continue
        price = life["limit_price"]
        crossing = 0
        for avg_high, high_vol, avg_low, low_vol in conn.execute(
            "SELECT avg_high, high_vol, avg_low, low_vol FROM bucket_5m "
            "WHERE item_id = ? AND ts >= ? AND ts < ?",
            (life["item_id"], start, stop),
        ):
            if side == "buy" and avg_low is not None and avg_low <= price:
                crossing += low_vol
            elif side == "sell" and avg_high is not None and avg_high >= price:
                crossing += high_vol
        output.append(
            {
                "lifecycle_id": life["lifecycle_id"],
                "item_id": life["item_id"],
                "side": side,
                "tier": _band_index(life),
                "filled": filled,
                "crossing": crossing,
                "open": life["state"] == "OPEN",
            }
        )
    return output


def _band_index(life) -> int | None:
    tier = life["liquidity_tier"]
    return None if tier is None else tier - 1


def _side(slot: dict) -> str | None:
    if slot["state"] in BUY_STATES:
        return "BUY"
    if slot["state"] in SELL_STATES:
        return "SELL"
    return None


def _observed_slots(snapshot: dict) -> dict[int, dict]:
    """Slots whose offer this snapshot establishes, by slot index.

    The receiver accepts an occupied slot reported without a limit price. Such an offer cannot
    be fingerprinted or stored here, so like an unseen slot it proves nothing: it neither ends
    the slot's lifecycle nor replaces its last observation, and it must not reject the whole
    snapshot.
    """
    return {
        slot["slot"]: slot
        for slot in snapshot["slots"]
        if slot["seen"] and (_side(slot) is None or slot["price"] > 0)
    }


def _same_fingerprint(lifecycle, slot: dict, side: str) -> bool:
    return (
        lifecycle["side"] == side
        and lifecycle["item_id"] == slot["item_id"]
        and lifecycle["limit_price"] == slot["price"]
        and lifecycle["total_quantity"] == slot["qty"]
    )


def _continues(lifecycle, slot: dict, side: str) -> bool:
    """The slot still shows this lifecycle's offer.

    An offer's fill and spend counters never decrease, and its spend moves only with fills, so
    lower counters, or a spend change without a fill, under an identical fingerprint are a new
    offer placed after the old one was collected.
    """
    filled, spent = slot["filled"], slot["spent"]
    return (
        _same_fingerprint(lifecycle, slot, side)
        and filled >= lifecycle["last_filled"]
        and spent >= lifecycle["last_spent"]
        and (filled > lifecycle["last_filled"] or spent == lifecycle["last_spent"])
    )


def _awaiting_collection(conn: sqlite3.Connection, slot_index: int, slot: dict, side: str) -> bool:
    """A cancelled offer still waiting in its slot was already recorded and closed when first seen
    cancelled; seeing it again, even after a logout, is not a new offer."""
    if not slot["state"].startswith("CANCELLED_"):
        return False
    last = conn.execute(
        "SELECT * FROM offer_lifecycles WHERE slot_index = ? ORDER BY lifecycle_id DESC LIMIT 1",
        (slot_index,),
    ).fetchone()
    return (
        last is not None
        and last["state"] != "OPEN"
        and _same_fingerprint(last, slot, side)
        and last["last_filled"] == slot["filled"]
        and last["last_spent"] == slot["spent"]
    )


def _remember(conn: sqlite3.Connection, slot: dict, observed_ts: int) -> None:
    conn.execute(
        """
        INSERT INTO offer_slot_observations
            (slot_index, state, item_id, price, qty, filled, spent, observed_ts)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(slot_index) DO UPDATE SET
            state = excluded.state, item_id = excluded.item_id, price = excluded.price,
            qty = excluded.qty, filled = excluded.filled, spent = excluded.spent,
            observed_ts = excluded.observed_ts
        """,
        (
            slot["slot"],
            slot["state"],
            slot["item_id"],
            slot["price"],
            slot["qty"],
            slot["filled"],
            slot["spent"],
            observed_ts,
        ),
    )


def _open_lifecycle(
    conn: sqlite3.Connection,
    slot: dict,
    side: str,
    *,
    opened_min_ts: int,
    opened_max_ts: int,
    open_quality: str,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO offer_lifecycles
            (slot_index, side, item_id, limit_price, total_quantity, opened_min_ts,
             opened_max_ts, last_observed_ts, filled_qty, last_filled, last_spent,
             open_quality)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            slot["slot"],
            side,
            slot["item_id"],
            slot["price"],
            slot["qty"],
            opened_min_ts,
            opened_max_ts,
            opened_max_ts,
            slot["filled"],
            slot["filled"],
            slot["spent"],
            open_quality,
        ),
    )
    return cur.lastrowid


def _advance_lifecycle(
    conn: sqlite3.Connection,
    lifecycle,
    slot: dict,
    *,
    current_ts: int,
) -> None:
    delta = slot["filled"] - lifecycle["last_filled"]
    if delta:
        low = min(lifecycle["last_observed_ts"], current_ts)
        event_id = _insert_fill_event(
            conn,
            lifecycle["lifecycle_id"],
            side=lifecycle["side"],
            limit_price=lifecycle["limit_price"],
            qty_delta=delta,
            spent_delta=slot["spent"] - lifecycle["last_spent"],
            interval_low_ts=low,
            interval_high_ts=current_ts,
        )
        if lifecycle["side"] == "SELL":
            _pair_sell_event(conn, event_id)
    conn.execute(
        """
        UPDATE offer_lifecycles
        SET filled_qty = ?, last_filled = ?, last_spent = ?,
            last_observed_ts = max(last_observed_ts, ?)
        WHERE lifecycle_id = ?
        """,
        (slot["filled"], slot["filled"], slot["spent"], current_ts, lifecycle["lifecycle_id"]),
    )


def _insert_fill_event(
    conn: sqlite3.Connection,
    lifecycle_id: int,
    *,
    side: str,
    limit_price: int,
    qty_delta: int,
    spent_delta: int,
    interval_low_ts: int,
    interval_high_ts: int,
) -> int:
    # A buy executes at or below its limit and a sell at or above it; anything else is not this
    # delta's gp (for sells, gross proceeds before tax).
    bound = limit_price * qty_delta
    spend_known = spent_delta > 0 and (
        spent_delta <= bound if side == "BUY" else spent_delta >= bound
    )
    cur = conn.execute(
        """
        INSERT INTO offer_fill_events
            (lifecycle_id, qty_delta, spent_delta, spend_known,
             interval_low_ts, interval_high_ts, censor_width_s)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            lifecycle_id,
            qty_delta,
            spent_delta if spend_known else 0,
            int(spend_known),
            interval_low_ts,
            interval_high_ts,
            interval_high_ts - interval_low_ts,
        ),
    )
    return cur.lastrowid


def _close_lifecycle(
    conn: sqlite3.Connection,
    lifecycle_id: int,
    closed_min_ts: int,
    closed_max_ts: int,
    state: str,
    *,
    fill_count_complete: bool = True,
) -> None:
    conn.execute(
        """
        UPDATE offer_lifecycles
        SET closed_min_ts = ?, closed_max_ts = ?, state = ?,
            fill_count_complete = ?
        WHERE lifecycle_id = ? AND state = 'OPEN'
        """,
        (closed_min_ts, closed_max_ts, state, int(fill_count_complete), lifecycle_id),
    )


def _attribute_recommendation(
    conn: sqlite3.Connection,
    lifecycle_id: int,
    *,
    item_id: int,
    limit_price: int,
    quantity: int,
    opened_min_ts: int,
    opened_max_ts: int,
    forecast_cutoff_ms: int | None,
) -> None:
    exposures = conn.execute(
        f"""
        SELECT r.*, e.shown_ts, {EXPOSURE_TIME_MS} AS served_ms,
               e.window_end_ts AS exposure_window_end,
               e.buy_limit AS exposure_buy_limit,
               e.remaining_limit AS exposure_remaining_limit
        FROM recommendation_exposures e
        JOIN screener_recommendations r ON r.rec_id = e.rec_id
        WHERE r.item_id = :item AND e.shown_ts <= :stop AND {EXPOSURE_TIME_MS} >= :start * 1000
          AND r.record_only IS NULL AND {EXPOSURE_BEFORE_OFFER}
          AND NOT EXISTS (
              SELECT 1 FROM offer_lifecycles linked
              WHERE linked.recommendation_id = r.rec_id
          )
        ORDER BY served_ms DESC, r.rec_id, e.shown_ts DESC
        """,
        {
            "item": item_id,
            "stop": opened_max_ts,
            "start": opened_min_ts - 60 * 60,
            "forecast_cutoff_ms": forecast_cutoff_ms,
        },
    ).fetchall()
    eligible = {}
    for row in exposures:
        ttl = 15 * 60 if row["mode"] == "flip_now" else 60 * 60
        if row["served_ms"] < (opened_min_ts - ttl) * 1000:
            continue
        eligible.setdefault(row["rec_id"], row)
    if len(eligible) > 1:
        conn.execute(
            "UPDATE offer_lifecycles SET attribution_status='AMBIGUOUS' WHERE lifecycle_id=?",
            (lifecycle_id,),
        )
        return
    if not eligible:
        return

    row = next(iter(eligible.values()))
    rec_price, rec_qty = row["rec_buy_price"], row["rec_qty"]
    gap = abs(limit_price - rec_price)
    # Integer forms of: price within 0.5% (exact) or 3% (modified) of the recommendation, and
    # quantity within 0.5-1.25x (exact) or 0.25-2x (modified) of it.
    exact = gap * 1000 <= 5 * rec_price and 2 * quantity >= rec_qty and 4 * quantity <= 5 * rec_qty
    modified = not exact and (
        gap * 100 <= 3 * rec_price or (4 * quantity >= rec_qty and quantity <= 2 * rec_qty)
    )
    if not exact and not modified:
        return
    conn.execute(
        """
        UPDATE offer_lifecycles
        SET recommendation_id = ?, attribution_status = ?,
            rec_shown_ts = ?, rec_window_end_ts = ?, rec_liquidity_tier = ?,
            rec_capture_rate = ?,
            rec_buy_limit = ?, rec_remaining_limit = ?,
            price_override = ?, quantity_override = ?
        WHERE lifecycle_id = ?
        """,
        (
            row["rec_id"],
            "EXACT" if exact else "MODIFIED",
            row["shown_ts"],
            (
                row["exposure_window_end"]
                if row["exposure_window_end"] is not None
                else row["window_end_ts"]
            ),
            row["liquidity_tier"],
            row["assumed_capture_rate"],
            row["exposure_buy_limit"],
            row["exposure_remaining_limit"],
            int(limit_price != rec_price),
            int(quantity != rec_qty),
            lifecycle_id,
        ),
    )


def _pair_sell_event(conn: sqlite3.Connection, sell_event_id: int) -> None:
    """Pair a new sell delta FIFO with earlier observed buy fills of the item.

    A unit can be sold only if it was bought before its sell offer was listed, so a buy fill
    qualifies when it may have happened before the sell lifecycle's latest possible opening.
    Costs and proceeds are split with cumulative rounding, so every pair's share sums exactly to
    the gp spent or received.
    """
    sell = conn.execute(
        """
        SELECT e.*, l.item_id, l.limit_price, l.opened_max_ts
        FROM offer_fill_events e
        JOIN offer_lifecycles l ON l.lifecycle_id = e.lifecycle_id
        WHERE e.event_id = ? AND l.side = 'SELL'
        """,
        (sell_event_id,),
    ).fetchone()
    if sell is None:
        return
    exempt = sell["item_id"] in reference_data.load_tax_exempt()
    priced_resale = resale_supported(sell["item_id"]) is None
    sold_qty = sell["qty_delta"]
    gross = sell["spent_delta"] if sell["spend_known"] else None
    unit_tax = None if gross is None else tax(average_price(gross, sold_qty), exempt)
    floor_per_unit = net_proceeds(sell["limit_price"], exempt)
    buys = conn.execute(
        """
        SELECT e.event_id, e.qty_delta, e.spent_delta, e.spend_known,
               e.interval_low_ts, e.interval_high_ts,
               coalesce((SELECT sum(quantity) FROM offer_fill_pairs p
                         WHERE p.buy_event_id = e.event_id), 0) AS consumed
        FROM offer_fill_events e
        JOIN offer_lifecycles l ON l.lifecycle_id = e.lifecycle_id
        WHERE l.item_id = ? AND l.side = 'BUY' AND e.interval_low_ts < ?
        ORDER BY e.interval_high_ts, e.event_id
        """,
        (sell["item_id"], sell["opened_max_ts"]),
    ).fetchall()
    paired = 0
    for buy in buys:
        if paired == sold_qty:
            break
        available = buy["qty_delta"] - buy["consumed"]
        if available <= 0:
            continue
        quantity = min(available, sold_qty - paired)
        cost = (
            _share(buy["spent_delta"], buy["qty_delta"], buy["consumed"], quantity)
            if buy["spend_known"]
            else None
        )
        pair_gross = None if gross is None else _share(gross, sold_qty, paired, quantity)
        pair_tax = None if unit_tax is None else unit_tax * quantity
        profit = (
            pair_gross - pair_tax - cost
            if priced_resale and cost is not None and pair_gross is not None
            else None
        )
        floor = floor_per_unit * quantity
        roundtrip_min = max(0, sell["interval_low_ts"] - buy["interval_high_ts"])
        roundtrip_max = max(roundtrip_min, sell["interval_high_ts"] - buy["interval_low_ts"])
        conn.execute(
            """
            INSERT INTO offer_fill_pairs
                (item_id, buy_event_id, sell_event_id, quantity, buy_cost_gp,
                 sell_proceeds_floor_gp, min_after_tax_profit_gp,
                 buy_time_low_ts, buy_time_high_ts, sell_time_low_ts, sell_time_high_ts,
                 roundtrip_min_s, roundtrip_max_s, sell_gross_gp, sell_tax_gp,
                 realised_profit_gp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sell["item_id"],
                buy["event_id"],
                sell_event_id,
                quantity,
                cost,
                floor,
                floor - cost if priced_resale and cost is not None else None,
                buy["interval_low_ts"],
                buy["interval_high_ts"],
                sell["interval_low_ts"],
                sell["interval_high_ts"],
                roundtrip_min,
                roundtrip_max,
                pair_gross,
                pair_tax,
                profit,
            ),
        )
        paired += quantity


def _finish_overnight_windows(
    conn: sqlite3.Connection,
    current: dict,
    *,
    previous_observed: dict[int, int],
    current_ts: int,
) -> None:
    rows = conn.execute(
        """
        SELECT * FROM offer_lifecycles
        WHERE rec_window_end_ts IS NOT NULL AND window_outcome IS NULL
          AND attribution_status IN ('EXACT', 'MODIFIED')
          AND side = 'BUY'
        """
    ).fetchall()
    new_seen = set(_observed_slots(current))
    for row in rows:
        end = row["rec_window_end_ts"]
        if row["opened_min_ts"] > end:
            _save_window_outcome(conn, row["lifecycle_id"], "NOT_BRACKETED", None, current_ts)
            continue
        if not row["fill_count_complete"]:
            _save_window_outcome(conn, row["lifecycle_id"], "CENSORED", None, current_ts)
            continue
        # A completed/cancelled offer known to have ended before the planned cutoff has an exact
        # cumulative fill total even if the player next opens the app much later.
        if row["closed_max_ts"] is not None and row["closed_max_ts"] <= end:
            _save_window_outcome(conn, row["lifecycle_id"], "EXACT", row["filled_qty"], current_ts)
            continue
        if current_ts < end:
            continue
        previous_ts = previous_observed.get(row["lifecycle_id"])
        if previous_ts is None or previous_ts > end:
            _save_window_outcome(conn, row["lifecycle_id"], "NOT_BRACKETED", None, current_ts)
            continue
        if not (previous_ts <= end <= current_ts) or row["slot_index"] not in new_seen:
            _save_window_outcome(conn, row["lifecycle_id"], "NOT_BRACKETED", None, current_ts)
            continue
        events = conn.execute(
            "SELECT * FROM offer_fill_events WHERE lifecycle_id = ?",
            (row["lifecycle_id"],),
        ).fetchall()
        if row["counter_regressed"] or any(
            e["interval_low_ts"] < end < e["interval_high_ts"] for e in events
        ):
            _save_window_outcome(conn, row["lifecycle_id"], "CENSORED", None, current_ts)
            continue
        filled = sum(e["qty_delta"] for e in events if e["interval_high_ts"] <= end)
        _save_window_outcome(conn, row["lifecycle_id"], "EXACT", filled, current_ts)


def _save_window_outcome(
    conn: sqlite3.Connection,
    lifecycle_id: int,
    status: str,
    filled_qty: int | None,
    at: int,
) -> None:
    conn.execute(
        """
        UPDATE offer_lifecycles
        SET window_outcome = ?, window_filled_qty = ?, window_outcome_at = ?
        WHERE lifecycle_id = ? AND window_outcome IS NULL
        """,
        (status, filled_qty, at, lifecycle_id),
    )
