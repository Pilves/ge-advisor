"""Estimate two-sided first-fill times from official market crossings and owner observations."""

import argparse
import json
import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import accumulate
from operator import mul
from pathlib import Path
from statistics import fmean

from ge_advisor import fill_record, quality
from ge_advisor.config import Config
from ge_advisor.engine.fill import touch_volume
from ge_advisor.engine.model import Bucket
from ml.policy_fill.labels import offers
from ml.policy_fill.metrics import adjust, fit_offset
from ml.policy_fill.study import TRAIN_FREEZE
from ml.snapshots import open_snapshot
from ml.split import EMBARGO_FILL_S

STEP = 300
WIDTHS = (1, 2, 9)
HORIZONS = (300, 900, 3600)
PRICE_BANDS = ("<1K", "1K–100K", "100K–10M", "10M+")


def crossing_curve(prices, placed, quote, side):
    """Conditional interval probabilities from funded, contiguous historical observations."""
    if side not in ("buy", "sell"):
        raise ValueError("unknown offer side")
    latest = max(prices, default=0)
    if not prices or not 0 <= placed - (latest + STEP) <= 3 * STEP:
        return None
    current = prices[latest]
    risk, events, anchors = [0] * 3, [0] * 3, 0
    for start, anchor in prices.items():
        if start + 13 * STEP > placed or start + STEP not in prices:
            continue
        anchors += 1
        relative_quote = quote * anchor / current
        for step in range(1, 13):
            value = prices.get(start + step * STEP)
            if value is None:
                break
            cell = 0 if step == 1 else 1 if step <= 3 else 2
            risk[cell] += 1
            if (side == "buy" and value <= relative_quote) or (
                side == "sell" and value >= relative_quote
            ):
                events[cell] += 1
                break
    if anchors < 12 or not all(risk):
        return None
    return tuple(
        1 - (1 - (k + 0.5) / (n + 1)) ** width
        for k, n, width in zip(events, risk, WIDTHS, strict=True)
    )


def predictors(conn, row, cfg, side):
    t, item, quote = row["placed_ts"], row["item_id"], row["price"]
    first = max(cfg.model_epoch, t - 86400)
    versions = conn.execute(
        "SELECT ts,n_items FROM fetch_log WHERE endpoint='5m' AND ts>=? AND ts+300<=? "
        "AND fetched_at>=ts+300 AND fetched_at<? AND http_status=200 AND revised=0 "
        "AND n_items>0 ORDER BY ts",
        (max(cfg.model_epoch, first - 2 * quality.TRAILING_N * STEP), t, t),
    ).fetchall()
    suspects = quality.flag_suspects(versions, cfg.suspect_share)
    known = {ts for ts, _ in versions if ts >= first and ts not in suspects}
    prices, recent = {}, []
    for b in conn.execute(
        "SELECT ts,avg_high,high_vol,avg_low,low_vol FROM bucket_5m "
        "WHERE item_id=? AND ts BETWEEN ? AND ? ORDER BY ts",
        (item, first, t - STEP),
    ):
        ts, high, hv, low, lv = b
        if ts not in known:
            continue
        if t // STEP * STEP - 12 * STEP <= ts:
            recent.append(Bucket(*b))
        px, vol = (low, lv) if side == "buy" else (high, hv)
        if vol is not None and vol > 0 and px is not None and px > 0 and math.isfinite(px):
            prices[ts] = px
    buy_units, sell_units = touch_volume(recent, quote, quote)
    units = buy_units if side == "buy" else sell_units
    pace = fill_record.pace_h(row["total"], units, 12) if recent else None
    return crossing_curve(prices, t, quote, side), pace


@dataclass
class Case:
    item: int
    band: str
    labels: tuple
    hazards: tuple | None
    pace: float | None


def cohort(conn, side, cfg, *, train, test_from=None):
    cursor = conn.execute("SELECT covered_to FROM ge_bridge_event_cursor WHERE id=1").fetchone()
    if cursor is None or cursor[0] is None:
        raise ValueError("A dated owner snapshot with known coverage is required")
    through = cursor[0]
    stop = min(through, TRAIN_FREEZE) if train else through
    labelled = [
        {
            r["offer_id"]: r
            for r in offers(conn, h, side=side, as_of=TRAIN_FREEZE if train else None)
        }
        for h in HORIZONS
    ]
    cases = []
    for oid, row in labelled[0].items():
        t = row["placed_ts"]
        if t < cfg.model_epoch or t >= stop:
            continue
        if train and t > TRAIN_FREEZE - EMBARGO_FILL_S:
            continue
        if not train and t < max(TRAIN_FREEZE + EMBARGO_FILL_S, test_from or 0):
            continue
        labels = tuple(
            group[oid]["label"] if t + h <= stop else None
            for h, group in zip(HORIZONS, labelled, strict=True)
        )
        curve, pace = predictors(conn, row, cfg, side)
        band = PRICE_BANDS[bisect_right((1000, 100000, 10000000), row["price"])]
        cases.append(Case(row["item_id"], band, labels, curve, pace))
    return cases


def calibrate(cases):
    y, p = [], []
    for row in cases:
        if row.hazards is None:
            continue
        for i, label in enumerate(row.labels):
            if label is not None and (i == 0 or row.labels[i - 1] == 0):
                y.append(label)
                p.append(row.hazards[i])
    return fit_offset(y, p), len(y)


def cumulative(hazards, offset=0):
    return tuple(1 - s for s in accumulate((1 - adjust(p, offset) for p in hazards), mul))


def frequency(train, i):
    labelled = [r for r in train if r.labels[i] is not None]
    if not labelled:
        raise ValueError("training snapshot has no resolved outcomes at this horizon")
    counts = defaultdict(list)
    for row in labelled:
        counts[row.item].append(row.labels[i])
    prior = fmean(r.labels[i] for r in labelled)
    return prior, {item: (sum(ys) + 20 * prior) / (len(ys) + 20) for item, ys in counts.items()}


def statistics(pairs):
    if not pairs:
        return {"n": 0}
    observed = fmean(y for _, y in pairs)
    predicted = fmean(p for p, _ in pairs)
    return {
        "n": len(pairs),
        "observed": observed,
        "mean_prediction": predicted,
        "calibration_gap": predicted - observed,
        "brier": fmean((p - y) ** 2 for p, y in pairs),
    }


def paired_brier_bounds(comparisons):
    """Candidate minus comparator over all forecasts, allowing either outcome for unknown labels."""
    bounds = []
    for fitted, control, label in comparisons:
        outcomes = (0, 1) if label is None else (label,)
        errors = [(fitted - y) ** 2 - (control - y) ** 2 for y in outcomes]
        bounds.append((min(errors), max(errors)))
    if not bounds:
        return {"n": 0}
    return {
        "n": len(bounds),
        "lower": fmean(lo for lo, _ in bounds),
        "upper": fmean(hi for _, hi in bounds),
    }


def evaluate(train, test, engine, side):
    offset, n = calibrate(train)
    result = {
        "training_orders": len(train),
        "known_at_risk_intervals": n,
        "log_odds_offset": offset,
    }
    for i, h in enumerate(HORIZONS):
        prior, rates = frequency(train, i)
        groups = defaultdict(lambda: defaultdict(list))
        comparisons = defaultdict(list)
        for row in test:
            y = row.labels[i]
            if row.hazards is None:
                continue
            predictions = {
                "market_crossing": cumulative(row.hazards)[i],
                "calibrated": cumulative(row.hazards, offset)[i],
                "item_frequency": rates.get(row.item, prior),
            }
            if h == STEP and row.pace is not None:
                cell = fill_record.leg(engine, side, row.pace)
                if cell:
                    predictions["live_pace"] = cell["p"]
            for name, p in predictions.items():
                if name != "calibrated":
                    comparisons[name].append((predictions["calibrated"], p, y))
            if y is None:
                continue
            for band in ("all", row.band):
                for name, p in predictions.items():
                    groups[band][name].append((p, y))
        result[str(h)] = {
            "placed": len(test),
            "known_labels": sum(row.labels[i] is not None for row in test),
            "scored_without_labels": sum(
                row.hazards is not None and row.labels[i] is None for row in test
            ),
            "curves": sum(row.hazards is not None for row in test),
            "paired_brier_bounds": {
                name: paired_brier_bounds(pairs) for name, pairs in comparisons.items()
            },
            "by_band": {
                band: {name: statistics(pairs) for name, pairs in groups[band].items()}
                for band in ("all", *PRICE_BANDS)
            },
        }
    return result


def study(early, late, *, test_from=None, later_account=None):
    cfg = Config(db_path=early)
    with open_snapshot(early) as train_db, open_snapshot(late, later_account) as test_db:
        engine = fill_record.summary(
            r
            for r in fill_record.offers(train_db, TRAIN_FREEZE, cfg)
            if cfg.model_epoch <= r.placed <= TRAIN_FREEZE - EMBARGO_FILL_S
        )
        return {
            side: evaluate(
                cohort(train_db, side, cfg, train=True),
                cohort(test_db, side, cfg, train=False, test_from=test_from),
                engine,
                side,
            )
            for side in ("buy", "sell")
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("early_owner_snapshot", type=Path)
    parser.add_argument("later_owner_snapshot", type=Path)
    parser.add_argument(
        "--test-from", type=int, help="Inclusive UTC Unix time of the first test order"
    )
    parser.add_argument(
        "--later-account", type=Path, help="Named primary owner checkpoint for a split test archive"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            study(
                args.early_owner_snapshot,
                args.later_owner_snapshot,
                test_from=args.test_from,
                later_account=args.later_account,
            ),
            indent=2,
            allow_nan=False,
        )
    )
