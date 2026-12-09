"""The lead number of a buy row (r14): what it shows and the range around it.

The engine's session_profit (unit profit x whole units expected to sell this session) counts every
sold unit at the full quoted margin; its beta and alpha discount units, not price. The row shows
it scaled by the share of the quoted margin fills of the item's liquidity band keep
(`Params.retained_share_*`, R9's 0.80 / 0.69 / 0.53), and under it the range of realised ÷
session_profit that 8 in 10 picks fell in. Display only: the ranking never reads these.

Both refit from the owner's app picks (event_offer_links with the recommendation's quote): the
kept share per band from his round trips' realised ÷ quoted profit once a band has
KEPT_MIN_TRIPS of them, the range from his picks with a stored forecast once RANGE_MIN_PICKS of
them have closed their RANGE_WINDOW_S.
"""

import math
import sqlite3
import threading
from collections.abc import Sequence

from ge_advisor import db, reference_data
from ge_advisor.config import Config
from ge_advisor.engine.features import BUCKET_5M
from ge_advisor.engine.model import Params
from ge_advisor.engine.tax import net_proceeds
from ge_advisor.profit import raw_plan_profit

BANDS = ("thin", "mid", "deep")
# r14 s04: realised ÷ session_profit of the shipped engine's 2,856 replayed plan rows (touch:0.5
# fills, the sell resting 6 h, the rest then sold at instant-sell), 10% / 90% quantiles of the
# 1,424 TRAIN rows (0.001 and 1.933); 81.4% of the 1,432 TEST rows fell inside these rounded
# bounds (thin 74%, mid 81%, deep 86%).
RANGE = (0.0, 1.93)
RANGE_QUANTILES = (0.1, 0.9)
RANGE_MIN_PICKS = 100
RANGE_WINDOW_S = 6 * 3600
# Round trips of app picks in a band before his own kept share moves; it weighs as many again of
# the default.
KEPT_MIN_TRIPS = 30
MARK_MAX_AGE_S = 24 * 3600


def shown(session_profit: int, kept: float) -> int:
    return round(session_profit * kept)


def lead_range(session_profit: int, ratios: Sequence[float]) -> tuple[int, int]:
    """(low, high) gp: session_profit times each ratio, rounded outward."""
    return math.floor(session_profit * ratios[0]), math.ceil(session_profit * ratios[1])


def quantile(values: Sequence[float], q: float) -> float:
    """Linear interpolation between order statistics (numpy's default)."""
    xs = sorted(values)
    pos = q * (len(xs) - 1)
    lo = math.floor(pos)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (pos - lo)


def fit_range(pairs: Sequence[tuple[int, int]]) -> tuple[float, float] | None:
    """RANGE_QUANTILES of realised ÷ predicted from (predicted, realised) gp pairs with a positive
    prediction, or None with fewer than RANGE_MIN_PICKS of them."""
    ratios = [real / pred for pred, real in pairs if pred > 0]
    if len(ratios) < RANGE_MIN_PICKS:
        return None
    return tuple(quantile(ratios, q) for q in RANGE_QUANTILES)


def fit_kept(prior: float, trips: Sequence[tuple[int, int]]) -> float:
    """The band's kept share from (realised profit, quoted profit of the units sold) per round trip:
    the prior below KEPT_MIN_TRIPS, else the ratio of sums shrunk toward the prior with weight
    KEPT_MIN_TRIPS, within [0, 1] (never an uplift)."""
    quoted = sum(q for _, q in trips)
    if len(trips) < KEPT_MIN_TRIPS or quoted <= 0:
        return prior
    observed = sum(r for r, _ in trips) / quoted
    shrunk = (len(trips) * observed + KEPT_MIN_TRIPS * prior) / (len(trips) + KEPT_MIN_TRIPS)
    return min(1.0, max(0.0, shrunk))


def band_index(tier: object) -> int:
    """numbers["liquidity_tier"] (1-based) to an index into BANDS; mid when unknown."""
    return tier - 1 if type(tier) is int and 1 <= tier <= len(BANDS) else 1


# --- reading the owner's app picks ----------------------------------------------------------

_lock = threading.Lock()
_cached: tuple[tuple, dict] | None = None


def _picks(conn: sqlite3.Connection, now: int) -> list[dict]:
    return [
        dict(row)
        for row in conn.execute(
            """
            SELECT o.offer_id, o.item_id, o.total, o.placed_ts, o.unobserved,
                   l.rec_bid, l.rec_ask, l.rec_qty, l.expected_sold_qty, l.liquidity_tier
            FROM event_offer_links l JOIN event_offers o USING (offer_id)
            WHERE l.status = 'app' AND o.side = 'buy' AND o.placed_ts IS NOT NULL
              AND o.placed_ts <= ? AND l.rec_bid IS NOT NULL AND l.rec_ask IS NOT NULL
              AND l.rec_qty IS NOT NULL
            """,
            (now,),
        )
    ]


def original_lot_sales(conn: sqlite3.Connection, offer_id: int, until: int) -> tuple[int, int]:
    """Priced sales of original buy lots. A decanted output has a different lot and unit."""
    qty, gp = conn.execute(
        "SELECT coalesce(sum(t.qty), 0), coalesce(sum(t.profit_gp), 0) FROM event_fills b "
        "JOIN event_trips t ON t.lot_id = b.fill_id AND t.buy_offer_id = b.offer_id "
        "WHERE b.offer_id = ? AND t.profit_gp IS NOT NULL AND t.sold_ts <= ?",
        (offer_id, until),
    ).fetchone()
    return qty, gp


def window_profit(
    conn: sqlite3.Connection,
    pick: dict,
    end: int,
    now: int,
    exempt: bool,
    *,
    mark_starts: tuple[int, int] | None = None,
) -> int | None:
    """Net sale receipts plus marked original units less cost at a covered deadline.

    mark_starts describes the eligible price bucket starts (oldest exclusive, newest inclusive).
    Default to the most recent 24 hours of closed buckets.
    """
    offer_id = pick["offer_id"]
    if (
        pick["unobserved"]
        or conn.execute(
            "SELECT 1 FROM event_decant_lots WHERE buy_offer_id = ? AND ts <= ? LIMIT 1",
            (offer_id, end),
        ).fetchone()
    ):
        # Missing fills or transformed units cannot be valued from the original item's mark.
        return None
    buys = conn.execute(
        "SELECT ts, low_ts, basis, qty, gp, gp_known FROM event_fills "
        "WHERE offer_id = ? AND ts <= ?",
        (offer_id, now),
    )
    bought = cost = 0
    for ts, low, basis, qty, gp, known in buys:
        if ts <= end:
            if not known:
                return None
            bought += qty
            cost += gp
        elif basis != "exact" and (low is None or low < end):
            return None  # the fill might already have happened at the deadline
    sales = conn.execute(
        "SELECT t.sold_ts, f.low_ts, f.basis, t.qty, t.gross_gp, t.tax_gp, o.placed_ts "
        "FROM event_trips t JOIN event_fills f ON f.fill_id = t.sell_fill_id "
        "JOIN event_fills b ON b.fill_id = t.lot_id AND b.offer_id = t.buy_offer_id "
        "JOIN event_offers o ON o.offer_id = t.sell_offer_id "
        "WHERE t.buy_offer_id = ? AND t.sold_ts <= ?",
        (offer_id, now),
    )
    sold = proceeds = 0
    for ts, low, basis, qty, gross, tax_gp, placed in sales:
        if ts <= end:
            if gross is None or tax_gp is None:
                return None
            sold += qty
            proceeds += gross - tax_gp
        elif basis != "exact" and (low is None or low < end) and (placed is None or placed <= end):
            return None
    remaining = bought - sold
    if remaining:
        oldest, newest = mark_starts or (end - BUCKET_5M - MARK_MAX_AGE_S, end - BUCKET_5M)
        mark = conn.execute(
            "SELECT avg_low FROM bucket_5m WHERE item_id = ? AND ts <= ? AND ts > ? "
            "AND avg_low IS NOT NULL ORDER BY ts DESC LIMIT 1",
            (pick["item_id"], newest, oldest),
        ).fetchone()
        if mark is None:
            return None
        proceeds += remaining * net_proceeds(math.floor(mark[0]), exempt)
    return proceeds - cost


def outcomes(conn: sqlite3.Connection, now: int) -> tuple[list[list], list]:
    """From his app picks: per band, (realised, quoted) gp of each round trip so far; and
    (predicted, realised) gp of each pick with a forecast whose RANGE_WINDOW_S has closed, the
    realised counting units unsold by then at the instant-sell price after tax (picks with no
    such price are left out)."""
    exempt = reference_data.load_tax_exempt()
    trips: list[list] = [[] for _ in BANDS]
    pairs = []
    covered = conn.execute("SELECT max(covered_to) FROM ge_bridge_event_cursor").fetchone()[0]
    for p in _picks(conn, now):
        quoted = net_proceeds(p["rec_ask"], p["item_id"] in exempt) - p["rec_bid"]
        qty, gp = original_lot_sales(conn, p["offer_id"], now)
        if qty and p["liquidity_tier"] is not None:
            trips[band_index(p["liquidity_tier"])].append((gp, qty * quoted))
        end = p["placed_ts"] + RANGE_WINDOW_S
        if p["expected_sold_qty"] is None or end > min(now, covered or 0):
            continue
        predicted = raw_plan_profit(quoted, p["expected_sold_qty"], p["total"], p["rec_qty"])
        realised = window_profit(conn, p, end, now, p["item_id"] in exempt)
        if realised is not None:
            pairs.append((predicted, realised))
    return trips, pairs


def load(conn: sqlite3.Connection, now: int, cfg: Config, params: Params) -> dict:
    """{"kept": per-band shares, "range": the ratios, "range_own": whether they are his}. Kept
    until the event log grows or the minute changes."""
    global _cached
    newest = conn.execute("SELECT max(event_id) FROM ge_bridge_events").fetchone()[0]
    priors = tuple(getattr(params, f"retained_share_{b}") for b in BANDS)
    key = (str(db.account_path(cfg)), newest, now // 60, priors)
    with _lock:
        if _cached is not None and _cached[0] == key:
            return _cached[1]
        trips, pairs = outcomes(conn, now)
        kept = tuple(fit_kept(prior, t) for prior, t in zip(priors, trips, strict=True))
        own = fit_range(pairs)
        result = {"kept": kept, "range": own or RANGE, "range_own": own is not None}
        _cached = (key, result)
        return result
