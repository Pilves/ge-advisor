"""Search and personal watch targets over already ingested prices. No extra API traffic."""

import sqlite3

from ge_advisor.config import Config
from ge_advisor.engine.filters import TRADEABLE_BOND
from ge_advisor.engine.tax import unit_profit

PRICE_MAX_AGE_S = 15 * 60
PAGE_SIZE = 60


def browse(
    conn: sqlite3.Connection,
    now: int,
    cfg: Config,
    exempt: frozenset[int],
    *,
    query: str = "",
    watched: bool = False,
    access: str = "all",
    sort: str = "name",
    page: int = 1,
) -> dict:
    # Escape LIKE metacharacters: searching for '%' should search for that character.
    pattern = "%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    clauses = ["(i.name LIKE ? ESCAPE '\\' OR CAST(i.item_id AS TEXT) = ?)"]
    args: list = [pattern, query]
    if watched:
        clauses.append("w.item_id IS NOT NULL")
    if access != "all":
        clauses.append("i.members = ?")
        args.append(int(access == "members"))
    rows = conn.execute(
        "SELECT i.item_id, i.name, i.members, i.buy_limit, l.high, l.low, l.high_time, "
        "l.low_time, l.fetched_at, w.item_id IS NOT NULL AS watched, w.target_margin "
        "FROM items i LEFT JOIN latest l USING (item_id) "
        "LEFT JOIN watchlist w USING (item_id) WHERE " + " AND ".join(clauses),
        args,
    ).fetchall()
    results = []
    for row in rows:
        item = dict(row)
        has_prices = all(item[k] is not None and item[k] > 0 for k in ("high", "low"))
        fresh = has_prices and all(
            item[k] is not None and 0 <= now - item[k] <= max_age
            for k, max_age in (
                ("high_time", PRICE_MAX_AGE_S),
                ("low_time", PRICE_MAX_AGE_S),
                ("fetched_at", 3 * cfg.latest_poll_s),
            )
        )
        margin = (
            unit_profit(item["low"], item["high"], item["item_id"] in exempt)
            if has_prices
            else None
        )
        item.update(
            fresh=bool(fresh),
            margin=margin,
            bond_conversion=item["item_id"] == TRADEABLE_BOND,
            target_hit=bool(
                fresh and item["target_margin"] is not None and margin >= item["target_margin"]
            ),
        )
        results.append(item)
    if sort == "margin":
        # Stale values must never rise to the top just because of a large old spread.
        results.sort(key=lambda r: (not r["fresh"], -(r["margin"] or 0), r["name"].casefold()))
    elif sort == "targets":
        results.sort(key=lambda r: (not r["target_hit"], r["name"].casefold()))
    else:
        results.sort(key=lambda r: r["name"].casefold())
    total = len(results)
    pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    page = min(page, pages)
    return {
        "rows": results[(page - 1) * PAGE_SIZE : page * PAGE_SIZE],
        "total": total,
        "page": page,
        "pages": pages,
        "target_hits": sum(r["target_hit"] for r in results),
        "watch_count": conn.execute("SELECT count(*) FROM watchlist").fetchone()[0],
    }
