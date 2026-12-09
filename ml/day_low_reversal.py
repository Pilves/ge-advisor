"""Point-in-time hourly features for a liquid item close to its recent seller-side low."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ge_advisor.engine.shadow import HOUR_KNOWN_S
from ml import hourly_regime as hourly
from ml import price_ranges
from ml.snapshots import open_snapshot


@dataclass
class Tape:
    item_ids: np.ndarray
    prices_and_volumes: tuple
    ts: np.ndarray
    received_at: np.ndarray
    counts: np.ndarray
    sha256: str

    @classmethod
    def read(cls, market, *, end):
        data, meta = hourly.read_tape(market, pilot=False, post_end=end)
        ids, *sides, _ = data
        ts = np.arange(meta["first"], meta["last"] + hourly.HOUR, hourly.HOUR)
        received = np.zeros(len(ts), dtype=np.int64)
        counts = np.zeros_like(received)
        with open_snapshot(market, market_only=True) as conn:
            for t, f, n in conn.execute(
                "SELECT ts,fetched_at,n_items FROM fetch_log WHERE endpoint='1h' "
                "AND ts BETWEEN ? AND ? AND http_status=200 AND revised=0 ORDER BY ts",
                (int(ts[0]), int(ts[-1])),
            ):
                if t % hourly.HOUR:
                    raise ValueError("Expected whole-hour official inputs")
                i = (t - int(ts[0])) // hourly.HOUR
                received[i], counts[i] = f, n
        return cls(ids, tuple(sides), ts, received, counts, meta["snapshot_sha256"])


def candidates(tape, issue, *, observed_before=None, training_cutoff=None):
    """Return every liquid item, with its supported status and deterministic signal rank.

    For genuine predictions, both receipt and market time must precede the issue. Use
    training_cutoff only for historical *training* windows reconstructed after backfill;
    their market bars still end before their original issue and receipts precede the fit
    cutoff. observed_before can impose an earlier physical read cutoff on a prediction.
    """
    if any(
        isinstance(t, bool) or not isinstance(t, Integral)
        for t in (issue, observed_before, training_cutoff)
        if t is not None
    ):
        raise ValueError("Use integer Unix times")
    if issue is None or issue < hourly.EPOCH or issue % hourly.HOUR:
        raise ValueError("Use a post-epoch whole-hour issue")
    issue = int(issue)
    cutoff = issue if observed_before is None else min(issue, int(observed_before))
    if training_cutoff is not None:
        if observed_before is not None or training_cutoff <= issue:
            raise ValueError("Training backfill requires a later fit cutoff and no observed_before")
        cutoff = int(training_cutoff)
    # A post-issue training receipt can recover an older price, never a later market period.
    n = int(np.searchsorted(tape.ts, min(issue, cutoff) - HOUR_KNOWN_S, side="left"))
    valid = np.zeros(len(tape.ts), dtype=bool)
    valid[:n] = price_ranges.availability(
        tape.ts[:n], tape.received_at[:n], tape.counts[:n], cutoff
    )
    week = slice(int(np.searchsorted(tape.ts, issue - 7 * hourly.DAY)), n)
    liquid = price_ranges.universe(
        tape.item_ids, [x[week] for x in tape.prices_and_volumes], tape.ts[week], valid[week], issue
    )
    low, sell, high, buy = tape.prices_and_volumes
    latest = (issue - HOUR_KNOWN_S) // hourly.HOUR * hourly.HOUR
    first = int(tape.ts[0])
    stop = (latest - first) // hourly.HOUR + 1
    start = max(0, stop - 24)
    window_available = stop - start >= 18 and stop <= len(tape.ts)
    rows = []
    for j in liquid:
        row = {
            "ts": issue,
            "feature_mode": "training_backfill"
            if training_cutoff is not None
            else "issue_receipts",
            "receipts_before": cutoff,
            "item_id": int(tape.item_ids[j]),
            "supported": False,
            "near_low": False,
            "turning": False,
            "signal": False,
            "signal_rank": None,
            "last_bar": latest,
            "bar_close_age_seconds": issue - latest - hourly.HOUR,
            "funded_seller_hours": None,
        }
        rows.append(row)
        if not window_available:
            continue
        history = slice(start, stop)
        sellers = valid[history] & (sell[history, j] > 0)
        prices = np.where(sellers, low[history, j], np.nan)
        recent = prices[-3:]
        n = int(np.isfinite(prices).sum())
        row["funded_seller_hours"] = n
        last = stop - 1
        if (
            n < 18
            or not np.isfinite(recent).all()
            or not np.isfinite(high[last, j])
            or buy[last, j] <= 0
        ):
            continue
        trough, peak = float(np.nanmin(prices)), float(np.nanmax(prices))
        previous_median = float(np.nanmedian(prices[:-1]))
        latest_low, prev_low = float(recent[-1]), float(recent[-2])
        latest_high = float(high[last, j])
        seller_units, buyer_units = float(sell[last, j]), float(buy[last, j])
        headroom = previous_median / latest_low - 1.0
        near = latest_low * 100 <= trough * 102
        turn = bool(recent[-3] >= prev_low and latest_low > prev_low)
        row.update(
            supported=True,
            near_low=near,
            turning=turn,
            signal=near and turn and headroom > 0,
            reference_low=latest_low,
            reference_high=latest_high,
            day_low=trough,
            day_high=peak,
            previous_median=previous_median,
            headroom=headroom,
            prev_low=prev_low,
            one_hour_return=latest_low / prev_low - 1.0,
            distance_to_low=latest_low / trough - 1.0,
            range_position=(latest_low - trough) / (peak - trough) if peak > trough else 0.5,
            seller_units=seller_units,
            buyer_units=buyer_units,
            buyer_share=buyer_units / (buyer_units + seller_units),
            spread_fraction=latest_high / latest_low - 1.0,
            last_bar_received_at=int(tape.received_at[last]),
        )
    ranked = sorted((r for r in rows if r["signal"]), key=lambda r: (-r["headroom"], r["item_id"]))
    for rank, row in enumerate(ranked, 1):
        row["signal_rank"] = rank
    return rows
