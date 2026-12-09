"""Pooled four-hour return regression and a dated paper ticket for a day-low reversal.

The supplied target is percentage points of after-tax exit proceeds over the passive entry
bid. Input rows come from day_low_reversal.candidates. Historical training reconstructions and
issue-time observations have different receipt cutoffs; only the latter can produce a ticket.
"""

from dataclasses import asdict, dataclass
from math import floor, isfinite, log1p
from numbers import Integral, Real

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ge_advisor.config import Config
from ge_advisor.engine.shadow import HOUR_KNOWN_S

HOUR = 3600
DAY = 86400
HORIZON = 4 * HOUR
EMBARGO = HORIZON + HOUR // 2
TRAIN_START = 1794268800  # November 10, 2026 00:00 UTC
SCHEMA = "day-low-ridge-v1"
FIT_TS = 1795046400  # November 19, 2026 00:00 UTC
MIN_ROWS = 100
MIN_DATES = 3
ALPHA = 10.0
CAPITAL = 2_500_000
EPOCH = Config().model_epoch
FEATURES = (
    "distance_to_low",
    "headroom",
    "turning",
    "spread_fraction",
    "log_seller_units",
    "log_buyer_units",
)


@dataclass(frozen=True)
class Model:
    fit_ts: int
    first_eval_ts: int
    outcome_receipts_before: int
    training_rows: int
    training_dates: int
    mean: tuple = ()
    scale: tuple = ()
    coefficients: tuple = ()
    intercept: float | None = None

    @property
    def available(self):
        return self.intercept is not None

    def as_dict(self):
        return asdict(self) | {
            "schema": SCHEMA,
            "training_start": TRAIN_START,
            "alpha": ALPHA,
            "features": FEATURES,
            "available": self.available,
            "target_unit": "after-tax percentage points",
        }


def _integer(v):
    return isinstance(v, Integral) and not isinstance(v, (bool, np.bool_))


def _number(v):
    return isinstance(v, Real) and not isinstance(v, (bool, np.bool_)) and isfinite(v)


def _hour(ts):
    return _integer(ts) and ts >= EPOCH and ts % HOUR == 0


def _identity(row):
    ts, item = row.get("ts"), row.get("item_id")
    if not _hour(ts) or not _integer(item) or item <= 0:
        raise ValueError("Expected a post-epoch hourly candidate with a positive integer item ID")
    return int(ts), int(item)


def _features(row, *, training_before=None):
    if row.get("supported") is not True:
        return None
    ts = row["ts"]
    mode, cutoff = row.get("feature_mode"), row.get("receipts_before")
    if not _integer(cutoff):
        return None
    if mode == "issue_receipts":
        if cutoff > ts:
            return None
    elif mode != "training_backfill" or training_before is None or cutoff > training_before:
        return None
    bar, receipt = row.get("last_bar"), row.get("last_bar_received_at")
    if (
        not _integer(bar)
        or bar != (ts - HOUR_KNOWN_S) // HOUR * HOUR
        or not _integer(receipt)
        or not bar + HOUR <= receipt < cutoff
    ):
        return None
    low, high, trough, headroom, sold, bought = (
        row.get(k)
        for k in (
            "reference_low",
            "reference_high",
            "day_low",
            "headroom",
            "seller_units",
            "buyer_units",
        )
    )
    if not all(_number(v) for v in (low, high, trough, headroom, sold, bought)):
        return None
    turn = row.get("turning")
    if (
        min(low, high, trough, sold, bought) <= 0
        or trough > low
        or not isinstance(turn, (bool, np.bool_))
    ):
        return None
    values = (low / trough - 1, headroom, float(turn), high / low - 1, log1p(sold), log1p(bought))
    return values if all(isfinite(v) for v in values) else None


def fit(cases, *, first_eval_ts, fit_ts=None):
    """Fit one fixed Ridge on (candidate, realized percent, physical outcome-known UTC second).

    Model fitting uses only supported rows with verified four-hour maturity and strict embargo.
    Evaluation can begin at the fit clock. No tuning, per-item effects or use of unknown targets.
    """
    fit_ts = FIT_TS if fit_ts is None else fit_ts
    if not _hour(fit_ts) or fit_ts != FIT_TS or not _hour(first_eval_ts) or first_eval_ts < fit_ts:
        raise ValueError("Expected a post-epoch hourly fit at or before first evaluation")
    before = int(fit_ts) - EMBARGO
    observations = {}
    dates = set()
    for row, target, known in cases:
        ts, item = _identity(row)
        if ts < TRAIN_START or ts + EMBARGO >= before or known is None or target is None:
            continue
        if not _integer(known) or known < ts + EMBARGO:
            raise ValueError(
                "A four-hour outcome cannot be known before the full exit window closes"
            )
        if known >= before:
            continue
        x = _features(row, training_before=before)
        if x is None:
            continue
        if not _number(target):
            raise ValueError("Expected a finite realized after-tax return in percentage points")
        if (ts, item) in observations:
            raise ValueError("Duplicate supported training clock and item")
        observations[ts, item] = x, float(target)
        dates.add(ts // DAY)
    summary = (int(fit_ts), int(first_eval_ts), before, len(observations), len(dates))
    if len(observations) < MIN_ROWS or len(dates) < MIN_DATES:
        return Model(*summary)
    design, targets = zip(*(observations[k] for k in sorted(observations)), strict=True)
    with threadpool_limits(limits=1):
        scale = StandardScaler().fit(design)
        model = Ridge(alpha=ALPHA, solver="svd").fit(scale.transform(design), targets)
    fitted = Model(
        *summary,
        tuple(map(float, scale.mean_)),
        tuple(map(float, scale.scale_)),
        tuple(map(float, model.coef_)),
        float(model.intercept_),
    )
    return from_dict(fitted.as_dict())


def from_dict(data):
    """Restore the registered fit after validating its definition, dates and numeric parameters."""
    fields = set(Model.__dataclass_fields__)
    if not isinstance(data, dict) or set(data) != fields | {
        "schema",
        "training_start",
        "alpha",
        "features",
        "available",
        "target_unit",
    }:
        raise ValueError("Unexpected day-low model schema")
    if (
        data["schema"] != SCHEMA
        or not isinstance(data["features"], (tuple, list))
        or tuple(data["features"]) != FEATURES
        or data["alpha"] != ALPHA
        or data["target_unit"] != "after-tax percentage points"
        or data["training_start"] != TRAIN_START
    ):
        raise ValueError("Frozen model specification differs")
    fit_ts, first = data["fit_ts"], data["first_eval_ts"]
    before = data["outcome_receipts_before"]
    if (
        not _integer(fit_ts)
        or fit_ts != FIT_TS
        or not _hour(first)
        or first < fit_ts
        or not _integer(before)
        or before != fit_ts - EMBARGO
    ):
        raise ValueError("Invalid frozen fit or receipt cutoff")
    rows, dates, active = data["training_rows"], data["training_dates"], data["available"]
    possible_dates = (before - EMBARGO - 1) // DAY - TRAIN_START // DAY + 1
    if (
        not _integer(rows)
        or not _integer(dates)
        or rows < 0
        or not 0 <= dates <= min(rows, possible_dates)
        or bool(rows) != bool(dates)
        or type(active) is not bool
        or active != (rows >= MIN_ROWS and dates >= MIN_DATES)
    ):
        raise ValueError("Invalid frozen training support")
    vectors = []
    for name in ("mean", "scale", "coefficients"):
        values = data[name]
        if (
            not isinstance(values, (list, tuple))
            or len(values) != (len(FEATURES) if active else 0)
            or not all(_number(x) for x in values)
        ):
            raise ValueError(f"Invalid frozen vector: {name}")
        vectors.append(tuple(map(float, values)))
    intercept = data["intercept"]
    if any(x <= 0 for x in vectors[1]) or (
        not _number(intercept) if active else intercept is not None
    ):
        raise ValueError("Invalid frozen Ridge scale or intercept")
    return Model(fit_ts, first, before, rows, dates, *vectors, intercept)


def predict(model, rows):
    """Batch scores aligned to issue-time candidates; an unsupported row receives None."""
    rows = list(rows)
    scores = [None] * len(rows)
    design, positions = [], []
    seen = set()
    for i, row in enumerate(rows):
        key = _identity(row)
        if key in seen:
            raise ValueError("Duplicate scoring clock and item")
        seen.add(key)
        if key[0] < model.first_eval_ts:
            raise ValueError("Cannot score a clock before the frozen evaluation start")
        x = _features(row)
        if model.available and x is not None:
            positions.append(i)
            design.append(x)
    if design:
        x = (np.asarray(design) - model.mean) / model.scale
        with threadpool_limits(limits=1):
            values = x @ model.coefficients + model.intercept
        for i, value in zip(positions, values, strict=True):
            if np.isfinite(value):
                scores[i] = float(value)
    return scores


def tickets(model, rows, *, issue_ts, terms=None):
    """Rank paper candidates for one clock using separately supplied dated legal entry/size.

    The caller applies the dated item or shared buy allowance when constructing terms. A missing
    limit supplies no terms. Positive scores are marks of potential return, not fill probabilities.
    """
    if not _hour(issue_ts) or issue_ts < model.first_eval_ts:
        raise ValueError("Expected an issue within the frozen hourly evaluation interval")
    rows = list(rows)
    if any(row.get("ts") != issue_ts for row in rows):
        raise ValueError("The ticket issue and candidate clocks differ")
    result = []
    for row, score in zip(rows, predict(model, rows), strict=True):
        item = int(row["item_id"])
        ref = row.get("reference_low")
        bid = floor(ref) if _number(ref) and ref >= 1 else None
        term = (terms or {}).get(item) or {}
        entry, qty = term.get("entry_gp"), term.get("quantity")
        legal = (
            _integer(entry)
            and entry == bid
            and _integer(qty)
            and 0 < int(qty) <= CAPITAL // int(entry)
        )
        signal = (
            row.get("signal") is True and row.get("near_low") is True and row.get("turning") is True
        )
        positive_signal = signal and _number(row.get("headroom")) and row["headroom"] > 0
        status = "watch"
        if score is None:
            reason = "model_or_market_inputs_unavailable"
        elif not positive_signal:
            reason = "no_day_low_reversal"
        elif score <= 0:
            reason = "nonpositive_expected_return"
        elif not legal:
            reason = "dated_order_terms_unavailable"
        else:
            status = "actionable"
            reason = "positive_estimate_on_day_low_reversal"
        result.append(
            {
                "item_id": item,
                "issue_ts": int(issue_ts),
                "exit_ts": int(issue_ts) + HORIZON,
                "exit_window_end_ts": int(issue_ts) + EMBARGO,
                "status": status,
                "reason": reason,
                "entry_gp": bid,
                "quantity": int(qty) if legal else None,
                "estimated_after_tax_return_pct": score,
                "calibrated_uncertainty": None,
                "uncertainty_status": "unavailable",
                "paper_only": True,
                "rank": None,
            }
        )
    result.sort(
        key=lambda r: (
            r["status"] != "actionable",
            r["estimated_after_tax_return_pct"] is None,
            -(r["estimated_after_tax_return_pct"] or 0),
            r["item_id"],
        )
    )
    for rank, r in enumerate(result, 1):
        if r["status"] == "actionable":
            r["rank"] = rank
            if rank > 1:
                r["status"] = "watch"
                r["reason"] = "higher_ranked_eligible_item"
    return result
