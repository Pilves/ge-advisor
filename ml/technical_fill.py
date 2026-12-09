"""Test technical corrections to the frozen five-minute first-sale probability on owner backups."""

import argparse
import json
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from ge_advisor import fill_record, quality
from ge_advisor.config import Config
from ml import fill_time, ta_flow, ta_trend
from ml.policy_fill.labels import offers
from ml.snapshots import open_snapshot

STEP = fill_time.STEP
FREEZE = fill_time.TRAIN_FREEZE
EMBARGO = fill_time.EMBARGO_FILL_S
BASELINES = ("calibrated", "frequency", "engine_pace")


def indicators(conn, cfg, placed, item):
    """Reconstruct the last eight closed grid bars with the crossing curve's as-of quality rules."""
    first = max(cfg.model_epoch, placed - 86400)
    versions = conn.execute(
        "SELECT ts,n_items FROM fetch_log WHERE endpoint='5m' AND ts>=? AND ts+300<=? "
        "AND fetched_at>=ts+300 AND fetched_at<? AND http_status=200 AND revised=0 "
        "AND n_items>0 ORDER BY ts",
        (max(cfg.model_epoch, first - 2 * quality.TRAILING_N * STEP), placed, placed),
    ).fetchall()
    rejected = quality.flag_suspects(versions, cfg.suspect_share)
    known = {t for t, _ in versions if t not in rejected and t >= first}
    end = placed // STEP * STEP
    start = end - 12 * STEP
    high = np.full((12, 1), np.nan)
    low = high.copy()
    bought = np.zeros_like(high)
    sold = bought.copy()
    for t, hi, bv, lo, sv in conn.execute(
        "SELECT ts,avg_high,high_vol,avg_low,low_vol FROM bucket_5m "
        "WHERE item_id=? AND ts>=? AND ts<? ORDER BY ts",
        (item, start, end),
    ):
        if t in known:
            i = (t - start) // STEP
            high[i, 0], bought[i, 0], low[i, 0], sold[i, 0] = hi, bv, lo, sv
    # Both deterministic kernels describe their first side. Put buyer-side data first here.
    trend = ta_trend.features(high, bought, low, sold)
    flow = ta_flow.features(high, bought, low, sold)
    return np.array(
        [
            np.tanh(100 * np.log1p(trend["ta_sma3_8"][0])),
            flow["ta_sell_persistence"][0],
            float(trend["ta_missing8"][0]),
            flow["ta_persistence_missing"][0],
        ]
    )


def fit_correction(base, x, y):
    """Fit the four correction coefficients by regularized likelihood with a fixed offset."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    offset = logit(np.asarray(base, dtype=float))
    if x.shape != (len(y), 4) or offset.shape != y.shape or not len(y):
        raise ValueError("Training needs aligned known orders with four features each")

    def objective(beta):
        z = offset + x @ beta
        loss = np.logaddexp(0, z).sum() - y @ z + (beta @ beta) / 2
        return loss, x.T @ (expit(z) - y) + beta

    result = minimize(objective, np.zeros(4), jac=True, method="L-BFGS-B", tol=1e-10)
    if not result.success:
        raise RuntimeError(f"Technical calibration failed: {result.message}")
    return result.x


@dataclass
class Order:
    band: str
    label: int | None
    reason: str
    estimates: dict
    x: np.ndarray | None


def rows(conn, cfg, *, engine, rates, prior, offset, start, training=False):
    through = conn.execute("SELECT covered_to FROM ge_bridge_event_cursor WHERE id=1").fetchone()[0]
    end = min(through, FREEZE) if training else through
    result = []
    for row in offers(conn, STEP, side="sell", as_of=FREEZE if training else None):
        t = row["placed_ts"]
        if not max(cfg.model_epoch, start) <= t < end or (training and t > FREEZE - EMBARGO):
            continue
        label = row["label"] if t + STEP <= end else None
        reason = row["reason"] if t + STEP <= end else "immature"
        curve, pace = fill_time.predictors(conn, row, cfg, "sell")
        band = fill_time.PRICE_BANDS[bisect_right((1000, 100000, 10000000), row["price"])]
        estimates = {}
        x = None
        if curve is not None:
            estimates["calibrated"] = fill_time.cumulative(curve, offset)[0]
            estimates["frequency"] = rates.get(row["item_id"], prior)
            if pace is not None and (cell := fill_record.leg(engine, "sell", pace)) is not None:
                estimates["engine_pace"] = cell["p"]
            x = indicators(conn, cfg, t, row["item_id"])
        result.append(Order(band, label, reason, estimates, x))
    return result


def grade(orders, beta):
    known = [r for r in orders if r.x is not None]
    predictions = [
        row.estimates
        | {"technical": float(expit(logit(row.estimates["calibrated"]) + row.x @ beta))}
        for row in known
    ]
    result = {
        "placed": len(orders),
        "curve_issued": len(known),
        "no_curve": len(orders) - len(known),
        "labels_known": sum(r.label is not None for r in orders),
        "unknown_reasons_among_issued": dict(Counter(r.reason for r in known if r.label is None)),
        "missing_sma_among_issued": sum(int(r.x[2]) for r in known),
        "missing_persistence_among_issued": sum(int(r.x[3]) for r in known),
        "by_band": {},
    }
    for band in ("all", *fill_time.PRICE_BANDS):
        pairs = [
            (row, p)
            for row, p in zip(known, predictions, strict=True)
            if band == "all" or band == row.band
        ]
        result["by_band"][band] = {
            "issued": len(pairs),
            "scores": {
                name: fill_time.statistics(
                    [
                        (p[name], row.label)
                        for row, p in pairs
                        if name in p and row.label is not None
                    ]
                )
                for name in ("technical", *BASELINES)
            },
            "paired_bounds": {
                name: fill_time.paired_brier_bounds(
                    [(p["technical"], p[name], row.label) for row, p in pairs if name in p]
                )
                for name in BASELINES
            },
        }
    return result


def study(early, noon, afternoon, evening_market, evening_owner):
    cfg = Config(db_path=early)
    with open_snapshot(early) as conn:
        original = fill_time.cohort(conn, "sell", cfg, train=True)
        offset, intervals = fill_time.calibrate(original)
        prior, rates = fill_time.frequency(original, 0)
        engine = fill_record.summary(
            r
            for r in fill_record.offers(conn, FREEZE, cfg)
            if cfg.model_epoch <= r.placed <= FREEZE - EMBARGO
        )
        controls = dict(offset=offset, prior=prior, rates=rates, engine=engine)
        training = rows(conn, cfg, **controls, start=cfg.model_epoch, training=True)
        resolved = [r for r in training if r.x is not None and r.label is not None]
        beta = fit_correction(
            [r.estimates["calibrated"] for r in resolved],
            [r.x for r in resolved],
            [r.label for r in resolved],
        )
    result = {
        "training": {
            "orders": len(training),
            "original_at_risk_intervals": intervals,
            "known_with_curve": len(resolved),
            "original_offset": offset,
            "coefficients": beta.tolist(),
        }
    }
    for name, market, account, start in (
        ("morning", noon, None, FREEZE + EMBARGO),
        ("afternoon", afternoon, None, 1795098660),
        ("evening", evening_market, evening_owner, 1795111800),
    ):
        with open_snapshot(market, account) as conn:
            result[name] = grade(rows(conn, cfg, **controls, start=start), beta)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("early", "noon", "afternoon", "evening_market", "evening_owner"):
        p.add_argument(key, type=Path)
    print(json.dumps(study(**vars(p.parse_args())), indent=2, allow_nan=False))
