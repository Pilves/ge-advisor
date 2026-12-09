"""Frozen public buyer-flow trajectories for expected units sold at an already posted ask."""

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral
from pathlib import Path

import numpy as np

from ge_advisor import quality
from ge_advisor.config import Config
from ge_advisor.engine.model import Bucket

CUTOFF = 1794355200  # November 11 00:00 UTC
FIT_AVAILABLE_AT = 1795144312  # November 20 03:11:52 UTC, after the asset was written
START = 1794313200  # beginning of the inspected, fixed November 10 tape
BAR = 300
WINDOW = 12
STEPS = 24
LAG = 15
EMBARGO = BAR
MIN_DONORS = 4
CFG = Config()
ASSET_SHA = "e4e38eeff95bf2061682cb8bb6ebd24f0814e5d6eb0d702f5c7436c44d9fcbe0"
ASSET = Path.home() / ".local/share/ge-advisor/ml/frozen-components/ask-20261111.npz"


def usable_clocks(conn, period, cutoff, *, receipt_before=None):
    """Trailing-only quality check. Retraining alone may use retrospective public vintages."""
    seconds = BAR if period == "5m" else 3600
    sql = (
        "SELECT ts,n_items FROM fetch_log WHERE endpoint=? AND ts>=? AND ts<=? "
        "AND ts % ?=0 AND fetched_at>=ts+? AND http_status=200 AND revised=0 AND n_items>0"
    )
    params = [period, CFG.model_epoch, cutoff, seconds, seconds]
    if receipt_before is not None:
        sql += " AND fetched_at<?"
        params.append(receipt_before)
    counts = conn.execute(sql + " ORDER BY ts", params).fetchall()
    suspect = quality.flag_suspects(counts, CFG.suspect_share)
    return {t for t, _ in counts if t not in suspect}


def prior(decision):
    last = (decision - BAR - LAG) // BAR * BAR
    return range(last - (WINDOW - 1) * BAR, last + BAR, BAR)


def funded_bars(rows, ts):
    funded = [b for b in rows if b.avg_high is not None and b.high_vol > 0]
    return funded if len(funded) >= 6 and ts - (funded[-1].ts + BAR) <= 3 * BAR else None


def inputs(conn, ts, item_id):
    window = prior(ts)
    good = usable_clocks(conn, "5m", window[-1], receipt_before=ts)
    rows = [
        Bucket(*row)
        for row in conn.execute(
            "SELECT ts,avg_high,high_vol,avg_low,low_vol FROM bucket_5m "
            "WHERE item_id=? AND ts BETWEEN ? AND ? ORDER BY ts",
            (item_id, window[0], window[-1]),
        )
        if row[0] in good
    ]
    known = [t for t in window if t in good]
    return known, rows


def train(conn):
    """Build the fixed event-time public panel. Never reads November 11 or later market bars."""
    good = usable_clocks(conn, "5m", CUTOFF - EMBARGO - LAG - BAR)
    by_item = defaultdict(dict)
    for item, ts, high, volume in conn.execute(
        "SELECT item_id,ts,avg_high,high_vol FROM bucket_5m WHERE ts>=? AND ts<=? "
        "AND avg_high IS NOT NULL AND high_vol>0 ORDER BY item_id,ts",
        (START, CUTOFF - EMBARGO - LAG - BAR),
    ):
        if ts in good:
            by_item[item][ts] = Bucket(ts, high, volume, None, 0)
    clocks = []
    for t in range((START + 1799) // 1800 * 1800, CUTOFF, 1800):
        if t + STEPS * BAR + LAG + EMBARGO >= CUTOFF:
            continue
        if set(prior(t)).issubset(good) and set(range(t, t + STEPS * BAR, BAR)).issubset(good):
            clocks.append(t)
    panels, ids, issues = [], [], []
    for item, history in sorted(by_item.items()):
        for t in clocks:
            funded = funded_bars([history[h] for h in prior(t) if h in history], t)
            if funded is None:
                continue
            anchor = funded[-1].avg_high
            volume = sum(b.high_vol for b in funded)
            path = [
                (b.avg_high / anchor, b.high_vol / volume) if (b := history.get(h)) else (0, 0)
                for h in range(t, t + STEPS * BAR, BAR)
            ]
            panels.append(path)
            ids.append(item)
            issues.append(t)
    if not panels:
        raise ValueError("No admissible historical market trajectories")
    return np.asarray(ids, dtype=np.int32), np.asarray(issues), np.asarray(panels, dtype=np.float64)


def _positive_integer(v):
    return isinstance(v, Integral) and not isinstance(v, bool) and v > 0


@dataclass(frozen=True)
class FrozenAsk:
    paths: dict

    @classmethod
    def load(cls, asset=ASSET):
        with Path(asset).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != ASSET_SHA:
                raise ValueError("Frozen ask asset differs from the registered pre-cutoff fit")
            source.seek(0)
            with np.load(source, allow_pickle=False) as data:
                ids, issues, paths = (data[k] for k in ("item_id", "issue", "paths"))
        if (
            paths.shape != (len(ids), STEPS, 2)
            or issues.shape != ids.shape
            or np.any(ids <= 0)
            or not np.isfinite(paths).all()
            or np.any(paths < 0)
            or np.any(issues < START)
            or np.any(issues + STEPS * BAR + LAG + EMBARGO >= CUTOFF)
            or len(set(zip(ids.tolist(), issues.tolist(), strict=True))) != len(ids)
            or np.any(ids[1:] < ids[:-1])
        ):
            raise ValueError("Invalid frozen donor trajectories or training cutoff")
        values, offsets, counts = np.unique(ids, return_index=True, return_counts=True)
        return cls(
            {
                int(k): paths[i : i + n]
                for k, i, n in zip(values, offsets, counts, strict=True)
                if n >= MIN_DONORS
            }
        )

    def units(
        self, ts, item_id, ask, quantity, horizon_seconds, known, bars, *, allow_retrospective=False
    ):
        """Expected units on a posted ask, using the receipt-verified inputs to scenario_units."""
        return self.scenario_units(
            ts,
            item_id,
            ask,
            quantity,
            horizon_seconds,
            known,
            bars,
            start_after_seconds=0,
            allow_retrospective=allow_retrospective,
        )

    def scenario_units(
        self,
        ts,
        item_id,
        ask,
        quantity,
        horizon_seconds,
        known,
        bars,
        *,
        start_after_seconds,
        allow_retrospective=False,
    ):
        """Estimate fixed issue-time terms in a future window of each *training* trajectory.

        `known` contains only nonempty, unrevised, non-suspect market starts with an actual
        receipt before issue. All 12 nominal starts must survive. A missing item row in one
        of these starts is quiet for this item. Historical reconstruction requires opt-in.
        A delayed window is hypothetical and has no owner-order accuracy claim.
        """
        if (
            not _supported(
                ts,
                item_id,
                ask,
                quantity,
                horizon_seconds,
                start_after_seconds,
                allow_retrospective,
            )
            or tuple(known) != tuple(prior(ts))
            or (paths := self.paths.get(item_id)) is None
            or any(b.ts not in known for b in bars)
            or any(b.ts >= c.ts for b, c in zip(bars, bars[1:], strict=False))
            or (funded := funded_bars(bars, ts)) is None
        ):
            return None
        relative_ask = ask / funded[-1].avg_high
        recent_volume = sum(b.high_vol for b in funded)
        stop = start_after_seconds + horizon_seconds
        first = start_after_seconds // BAR
        end = (stop + BAR - 1) // BAR
        selected = paths[:, first:end]
        opens = np.arange(first, end) * BAR
        exposure = (np.minimum(stop, opens + BAR) - np.maximum(start_after_seconds, opens)) / BAR
        crossed = np.where(selected[:, :, 0] >= relative_ask, selected[:, :, 1], 0.0)
        volume = (crossed * exposure).sum(axis=1) * recent_volume
        expectation = volume / 2
        above = volume > quantity
        # Uniform unobserved share U gives E[min(q,U V)] = q - q²/(2V) for V > q.
        expectation[above] = quantity * (1 - quantity / (2 * volume[above]))
        return float(np.mean(expectation))

    def predict(
        self,
        conn,
        decision_ts,
        item_id,
        ask,
        quantity,
        horizon_seconds,
        *,
        allow_retrospective=False,
    ):
        """Return expected sold units of posted stock, or None for unsupported inputs."""
        return self.predict_delayed(
            conn,
            decision_ts,
            item_id,
            ask,
            quantity,
            horizon_seconds,
            start_after_seconds=0,
            allow_retrospective=allow_retrospective,
        )

    def predict_delayed(
        self,
        conn,
        decision_ts,
        item_id,
        ask,
        quantity,
        horizon_seconds,
        *,
        start_after_seconds,
        allow_retrospective=False,
    ):
        """Use only the decision-time tape for a fixed planned quantity, ask and delay."""
        if not _supported(
            decision_ts,
            item_id,
            ask,
            quantity,
            horizon_seconds,
            start_after_seconds,
            allow_retrospective,
        ):
            return None
        known, rows = inputs(conn, decision_ts, item_id)
        return self.scenario_units(
            decision_ts,
            item_id,
            ask,
            quantity,
            horizon_seconds,
            known,
            rows,
            start_after_seconds=start_after_seconds,
            allow_retrospective=allow_retrospective,
        )


def _supported(ts, item, ask, qty, horizon, delay, retrospective):
    return (
        all(_positive_integer(v) for v in (ts, item, ask, qty, horizon))
        and ts >= CUTOFF
        and (ts >= FIT_AVAILABLE_AT or retrospective)
        and isinstance(delay, Integral)
        and not isinstance(delay, bool)
        and delay >= 0
        and horizon >= BAR
        and delay + horizon <= STEPS * BAR
    )


@lru_cache(maxsize=1)
def _installed():
    return FrozenAsk.load()


def predict(
    conn, decision_ts, item_id, ask, quantity, horizon_seconds, *, allow_retrospective=False
):
    """The approved model may abstain. Caller keeps the engine's ordinary estimate in that case."""
    if not ASSET.is_file():
        return None
    return _installed().predict(
        conn,
        decision_ts,
        item_id,
        ask,
        quantity,
        horizon_seconds,
        allow_retrospective=allow_retrospective,
    )


def predict_delayed(
    conn,
    decision_ts,
    item_id,
    ask,
    quantity,
    horizon_seconds,
    *,
    start_after_seconds,
    allow_retrospective=False,
):
    """Scenario only. The planned ask and quantity must both be known at decision_ts."""
    if not ASSET.is_file():
        return None
    return _installed().predict_delayed(
        conn,
        decision_ts,
        item_id,
        ask,
        quantity,
        horizon_seconds,
        start_after_seconds=start_after_seconds,
        allow_retrospective=allow_retrospective,
    )
