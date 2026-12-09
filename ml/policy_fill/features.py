"""As-of reconstruction of R22's fixed P(first fill by five minutes) on a frozen SQLite copy.

Inputs are physical placement fields (item_id, placed_ts, price, total). The database supplies
only bucket prices/volumes and public feed metadata. fetch_log stores the last fetch, its final
count and a cumulative revision count, not the original publication or intermediate vintages.
A positive successful latest fetch before placement proves that the final value was then known,
including any revisions completed by that time. A later fetch cannot prove an earlier vintage,
even if nothing changed; exclude it entirely. A bucket re-polled later can therefore become
unavailable to this conservative reconstruction on a newer archive. Fetch timestamps have only
second resolution; a same-second fetch cannot establish its order relative to placement.

The pinned model treats omitted grid slots as missing trades. The coverage counters distinguish
global feed availability from observed trade count in the model's main recent windows.
"""

import json
import math
import sqlite3
from functools import cache
from hashlib import sha256
from importlib.resources import files

from ge_advisor import fill_record, quality
from ge_advisor.config import Config
from ge_advisor.engine import shadow
from ge_advisor.engine.model import Bucket

# This is the provenance recorded in the original study and aggregate fit manifest.
FROZEN = "e2146e8dc5d4d295e49389ebac861419eba71a0b"
TABLE_VERSION = "r22-owner1117"
TABLE_SHA256 = "50003ec9c75c8a1e56a700f51295c6549e971b48873377883d7c631fa8356432"
MODEL_EPOCH = Config().model_epoch


@cache
def frozen_model():
    """Load the original LR8 coefficients from the committed offline table."""
    data = files("ml").joinpath("tables", "fill5_lr8.json").read_bytes()
    if sha256(data).hexdigest() != TABLE_SHA256:
        raise ValueError("The frozen LR8 coefficient table has changed")
    table = shadow.parse_logistic(json.loads(data))
    if table.version != TABLE_VERSION:
        raise ValueError("Unexpected frozen LR8 table version")
    return table


def _window(conn, period, starts, decision, item_id, share):
    width = 300 if period == "5m" else 3600
    first, last = max(starts[0], MODEL_EPOCH), starts[-1]
    if last < first:
        return {}, set()
    # Match quality.suspect_medians' warmup and rules while restricting the trailing-count
    # denominator itself to observations that were available at the historical decision.
    warmup = max(MODEL_EPOCH, first - 2 * quality.TRAILING_N * width)
    counts = list(
        conn.execute(
            "SELECT ts, n_items FROM fetch_log WHERE endpoint=? AND ts BETWEEN ? AND ? "
            "AND http_status=200 AND n_items>0 AND fetched_at>=ts+? AND fetched_at<? ORDER BY ts",
            (period, warmup, last, width, decision),
        )
    )
    suspect = quality.flag_suspects(counts, share)
    known = {ts for ts, _ in counts if ts >= first and ts not in suspect}
    if not known:
        return {}, known
    # Read market prices only for timestamps with an admissible source vintage.
    markers = ",".join("?" for _ in known)
    buckets = {
        ts: Bucket(ts, high, high_vol, low, low_vol)
        for ts, high, high_vol, low, low_vol in conn.execute(
            f"SELECT ts,avg_high,high_vol,avg_low,low_vol FROM bucket_{period} "
            f"WHERE item_id=? AND ts IN ({markers}) ORDER BY ts",
            (item_id, *sorted(known)),
        )
    }
    return buckets, known


def make_scorer(conn: sqlite3.Connection):
    table = frozen_model()
    share = Config().suspect_share

    def score(row):
        decision, item_id = row["placed_ts"], row["item_id"]
        price, total = row["price"], row["total"]
        if decision < MODEL_EPOCH or min(item_id, price, total) <= 0:
            raise ValueError("expected a positive placed bid at or after the model epoch")
        five_grid, hour_grid = shadow.five_starts(decision), shadow.hour_starts(decision)
        five, known_five = _window(conn, "5m", five_grid, decision, item_id, share)
        hours, known_hours = _window(conn, "1h", hour_grid, decision, item_id, share)
        market = shadow.market_features(decision, five, hours)
        bid = shadow.bid_features(decision, five, market, price, total)
        probability = shadow.probability(table, market | bid)
        pace = fill_record.pace_h(total, bid["touch12"], 12)
        return {
            "score": probability,
            "pace": pace if math.isfinite(pace) else None,
            "five_known12": len(known_five.intersection(five_grid[-12:])),
            "five_traded12": int(market["nbuck_low12"]),
            "hour_known24": len(known_hours.intersection(hour_grid[-24:])),
        }

    return score
