"""Point-in-time features and future sell-price labels for offline half-hour forecasts.

Timestamps identify five-minute bucket starts. At a half-hour decision t the most
recent nominally published bar began at t−600. Its final archived vintage must
also have been fetched strictly before t. The bar at t−300 has closed but is
still unpublished: it is a diagnostic outcome, never a model input.

A 3% drop means the minimum *average instant-sell price* among the six future
five-minute buckets fell 3% from the reference. Market averages may be fractional.
A missing future sell print leaves the entire half-hour target unobserved.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor import quality
from ge_advisor.config import Config
from ge_advisor.engine.shadow import FIVE_KNOWN_S
from ml.snapshots import open_snapshot

BUCKET_S = 300
HORIZON_S = 1800
LOOKBACK = 12
MODEL_EPOCH = Config().model_epoch
FEATURES = [
    "log_price",
    "sell_pressure",
    "pressure_change",
    "momentum",
    "spread",
    "volatility",
    "log_sell_volume",
    "sell_volume_change",
    "past_low_ratio",
]
FEATURE_COLUMNS = ["ts", "item_id", "reference_gp", "observed_history_clean", *FEATURES]
OUTCOMES = ["realized_low_gp", "dumped", "outcome_known_ts", "first_cross_ts"]
DIAGNOSTICS = ["blind_crossed", "blind_known_ts"]


def _fetches(conn, first, last):
    # fetch_log retains only the final fetch and revision count. Consulting a
    # later fetch to reconstruct its earlier value would introduce look-ahead.
    return {
        ts: (when, count)
        for ts, when, count in conn.execute(
            "SELECT ts,fetched_at,n_items FROM fetch_log "
            "WHERE endpoint='5m' AND ts BETWEEN ? AND ? AND http_status=200 "
            "AND n_items>0 AND fetched_at>=ts+? ORDER BY ts",
            (max(first, MODEL_EPOCH), last, BUCKET_S),
        )
    }


def _usable(fetches, first, last, asof):
    # Judge quality from only the archived vintages that were available then.
    # The warmup matches the existing historical market-quality policy.
    warm = first - 2 * quality.TRAILING_N * BUCKET_S
    known = [
        (t, fetches[t][1])
        for t in range(warm, last + 1, BUCKET_S)
        if t in fetches and fetches[t][0] < asof and t + FIVE_KNOWN_S <= asof
    ]
    flagged = quality.flag_suspects(known, Config().suspect_share)
    usable = {t for t, _ in known if t not in flagged}
    return all(t in usable for t in range(first, last + 1, BUCKET_S))


def _panel(conn, first, last, *, both_sides):
    values = "avg_low,low_vol" + (",avg_high,high_vol" if both_sides else "")
    rows = pd.read_sql_query(
        f"SELECT item_id,ts,{values} FROM bucket_5m WHERE ts BETWEEN ? AND ?",
        conn,
        params=(first, last),
    )
    if rows.empty:
        return {}
    prices = rows.set_index(["item_id", "ts"]).unstack("ts")
    grid = range(first, last + 1, BUCKET_S)
    return {field: prices[field].reindex(columns=grid) for field in values.split(",")}


def _features(conn, fetches, ts):
    last = (ts - FIVE_KNOWN_S) // BUCKET_S * BUCKET_S
    first = last - (LOOKBACK - 1) * BUCKET_S
    if not _usable(fetches, first, last, ts):
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    panel = _panel(conn, first, last, both_sides=True)
    if not panel:
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    low = panel["avg_low"].where((panel["low_vol"] > 0) & (panel["avg_low"] > 0))
    high = panel["avg_high"].where((panel["high_vol"] > 0) & (panel["avg_high"] > 0))
    sell = panel["low_vol"].where(low.notna(), 0)
    buy = panel["high_vol"].where(high.notna(), 0)
    recent_sell = sell.iloc[:, -3:].sum(axis=1)
    recent_buy = buy.iloc[:, -3:].sum(axis=1)
    reference = low.iloc[:, -1]

    # Choose candidates now, before consulting target-side coverage. A 100 GP
    # floor keeps penny-tick jumps below the event threshold. Exclude a fall
    # already visible in the reference relative to the preceding hour's median.
    eligible = (
        (reference >= 100)
        & (reference * 100 > 97 * low.iloc[:, :-1].median(axis=1))
        & (low.count(axis=1) >= 8)
        & ((low.notna() & high.notna()).sum(axis=1) >= 6)
        & (low.iloc[:, -3:].count(axis=1) >= 2)
        & (recent_buy > 0)
    )
    sell_total, buy_total = sell.sum(axis=1), buy.sum(axis=1)
    pressure = recent_sell / (recent_sell + recent_buy)
    data = pd.DataFrame(
        {
            "ts": ts,
            "reference_gp": reference,
            # Metadata for the separate advance-warning cohort. Missing intervals
            # cannot establish six consecutive observed prices above the threshold.
            "observed_history_clean": (low.iloc[:, -6:] * 100)
            .gt(reference * 97, axis=0)
            .all(axis=1),
            "log_price": np.log(reference),
            "sell_pressure": pressure,
            "pressure_change": pressure - sell_total / (sell_total + buy_total),
            "momentum": np.log(reference / low.iloc[:, :6].median(axis=1)),
            "spread": np.log(high / low).median(axis=1),
            "volatility": np.log(low).diff(axis=1).abs().median(axis=1),
            "log_sell_volume": np.log1p(sell_total),
            "sell_volume_change": np.log1p(recent_sell / 3)
            - np.log1p((sell_total - recent_sell) / 9),
            "past_low_ratio": low.iloc[:, -6:].min(axis=1) / reference,
        },
    )
    return data.loc[eligible].reset_index()[FEATURE_COLUMNS]


def _outcome_time(fetches, first, last):
    grid = range(first, last + 1, BUCKET_S)
    if not all(t in fetches for t in grid):
        return None
    # Use the following second because same-second ordering is unobservable.
    when = max(last + FIVE_KNOWN_S, max(fetches[t][0] + 1 for t in grid))
    return when if _usable(fetches, first, last, when) else None


def _label(conn, fetches, ts, data):
    data = data.set_index("item_id")
    data[OUTCOMES + DIAGNOSTICS] = np.nan
    reference = data["reference_gp"]
    blind = ts - BUCKET_S
    when = _outcome_time(fetches, blind, blind)
    if when is not None:
        rows = conn.execute(
            "SELECT item_id,avg_low FROM bucket_5m WHERE ts=? AND avg_low>0 AND low_vol>0",
            (blind,),
        )
        observed = pd.Series(dict(rows), dtype=float).reindex(data.index).dropna()
        data.loc[observed.index, "blind_crossed"] = (
            observed * 100 <= reference.loc[observed.index] * 97
        ).astype(float)
        data.loc[observed.index, "blind_known_ts"] = when

    last = ts + HORIZON_S - BUCKET_S
    when = _outcome_time(fetches, ts, last)
    if when is not None and (panel := _panel(conn, ts, last, both_sides=False)):
        low = panel["avg_low"].where((panel["avg_low"] > 0) & (panel["low_vol"] > 0))
        low = low.reindex(data.index).dropna()
        if not low.empty:
            hit = (low * 100).le(reference.loc[low.index] * 97, axis=0)
            has_hit = hit.any(axis=1)
            data.loc[low.index, "realized_low_gp"] = low.min(axis=1)
            data.loc[low.index, "dumped"] = has_hit.astype(float)
            data.loc[low.index, "outcome_known_ts"] = when
            crossings = hit[has_hit]
            if not crossings.empty:
                data.loc[crossings.index, "first_cross_ts"] = crossings.idxmax(axis=1)
    return data.reset_index()


def outcomes_at(db_path: Path, ts: int, candidates: pd.DataFrame) -> pd.DataFrame:
    """Grade immutable published references without reselecting their source candidates."""
    if ts % HORIZON_S or ts < MODEL_EPOCH:
        raise ValueError("Expected a post-epoch decision on the UTC half-hour grid")
    if (
        candidates.item_id.duplicated().any()
        or not (np.isfinite(candidates.reference_gp) & (candidates.reference_gp > 0)).all()
    ):
        raise ValueError("Expected unique items with positive finite sealed references")
    records = candidates[["item_id", "reference_gp"]].copy()
    with open_snapshot(Path(db_path), market_only=True) as conn:
        first = ts - (2 * quality.TRAILING_N + 1) * BUCKET_S
        fetches = _fetches(conn, first, ts + HORIZON_S - BUCKET_S)
        return _label(conn, fetches, ts, records)[["item_id", *OUTCOMES, *DIAGNOSTICS]]


def features_at(db_path: Path, ts: int) -> pd.DataFrame:
    """Scoreable rows at an exact UTC half hour; reads only prior bars and metadata."""
    if ts % HORIZON_S:
        raise ValueError("Expected a decision timestamp on the UTC half-hour grid")
    with open_snapshot(Path(db_path), market_only=True) as conn:
        last = (ts - FIVE_KNOWN_S) // BUCKET_S * BUCKET_S
        first = last - (LOOKBACK - 1 + 2 * quality.TRAILING_N) * BUCKET_S
        return _features(conn, _fetches(conn, first, last), ts)


def make_frame(db_path: Path) -> pd.DataFrame:
    """All ex-ante eligible candidates, including open or unobservable outcomes."""
    frames = []
    with open_snapshot(Path(db_path), market_only=True) as conn:
        fetches = _fetches(conn, MODEL_EPOCH, 2**63 - 1)
        # A settled snapshot can contain a bucket eligible for a decision a few
        # minutes beyond its final ingestion. No forecast was possible yet.
        observed_until = max((at for at, _ in fetches.values()), default=0)
        # No item can qualify without its most recent scheduled sell print.
        # A candidate time here depends only on that historical bucket's presence.
        for latest in fetches:
            ts = latest + 2 * BUCKET_S
            if ts % HORIZON_S or fetches[latest][0] >= ts or ts > observed_until:
                continue
            data = _features(conn, fetches, ts)
            if not data.empty:
                frames.append(_label(conn, fetches, ts, data))
    if not frames:
        return pd.DataFrame(columns=FEATURE_COLUMNS + OUTCOMES + DIAGNOSTICS)
    return pd.concat(frames, ignore_index=True)[FEATURE_COLUMNS + OUTCOMES + DIAGNOSTICS]
