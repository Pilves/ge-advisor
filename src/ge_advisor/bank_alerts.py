"""Compare saved bank items with their own recent market history."""

import sqlite3
import statistics
from collections import defaultdict

from ge_advisor import bank_snapshot, quality
from ge_advisor.config import Config
from ge_advisor.engine import filters
from ge_advisor.engine.tax import net_proceeds, off_round_ask
from ge_advisor.web.trade_log import Snapshot


def find(
    conn: sqlite3.Connection, now: int, cfg: Config, snap: Snapshot
) -> tuple[dict | None, list[dict]]:
    bank = bank_snapshot.load(conn)
    if not bank or not snap.recent_ts:
        return bank, []
    quantities = {
        item["item_id"]: item["qty"]
        for item in bank["items"]
        if item["item_id"] not in (995, 13204, filters.UNTRADEABLE_BOND)
    }
    if not quantities:
        return bank, []
    recent = tuple(ts for ts in snap.recent_ts if ts >= now - 1800)
    if not recent:
        return bank, []
    ids = tuple(quantities)
    id_marks = ",".join("?" for _ in ids)
    recent_marks = ",".join("?" for _ in recent)
    current: dict[int, list[float]] = defaultdict(list)
    for item_id, price in conn.execute(
        f"SELECT item_id, avg_high FROM bucket_5m WHERE item_id IN ({id_marks}) "
        f"AND ts IN ({recent_marks}) AND avg_high > 0 AND high_vol > 0",
        (*ids, *recent),
    ):
        current[item_id].append(price)
    if not current:
        return bank, []
    ids = tuple(current)
    id_marks = ",".join("?" for _ in ids)
    start, stop = max(cfg.model_epoch, now - 7 * 86400), now - 3 * 3600
    suspects = quality.suspect_buckets(conn, "1h", start, stop, share=cfg.suspect_share)
    base: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for item_id, ts, price in conn.execute(
        f"SELECT item_id, ts, avg_high FROM bucket_1h WHERE item_id IN ({id_marks}) "
        "AND ts >= ? AND ts <= ? AND avg_high > 0 AND high_vol > 0",
        (*ids, start, stop),
    ):
        if ts not in suspects and item_id in current:
            base[item_id].append((ts, price))
    result = []
    for item_id, series in base.items():
        times = [ts for ts, _ in series]
        if len(series) < 24 or max(times) - min(times) < 48 * 3600 or max(times) < now - 6 * 3600:
            continue
        normal = statistics.median(price for _, price in series)
        observed = statistics.median(current[item_id])
        if observed < normal * 1.2:
            continue
        ask = off_round_ask(max(1, round(observed) - 1), item_id in snap.exempt)
        name = conn.execute("SELECT name FROM items WHERE item_id = ?", (item_id,)).fetchone()
        if not name:
            continue
        result.append(
            {
                "item_id": item_id,
                "name": name["name"],
                "qty": quantities[item_id],
                "ask": ask,
                "usual": normal,
                "increase": observed / normal - 1,
                "proceeds": quantities[item_id] * net_proceeds(ask, item_id in snap.exempt),
            }
        )
    result.sort(key=lambda item: item["increase"], reverse=True)
    return bank, result
