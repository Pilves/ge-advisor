"""Walk-forward ablation of fixed trend and order-flow indicators on hourly dump warnings."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ge_advisor.engine.shadow import HOUR_KNOWN_S
from ml import hourly_regime as hourly
from ml import ta_flow, ta_trend
from ml.price_ranges import FITS, availability
from ml.snapshots import open_snapshot

POLICIES = ("base", "trend", "flow", "combined", "item")
TREND = ["ta_rsi8", "ta_sma3_8", "ta_z8", "ta_missing9", "ta_missing8"]
FLOW = list(ta_flow.FEATURES)
EXTRA = {"base": [], "trend": TREND, "flow": FLOW, "combined": TREND + FLOW}
LABELS = ["label", "hit_lower", "hit_upper"]
HOUR = hourly.HOUR


def read_clock(market, meta):
    ts = np.arange(meta["first"], meta["last"] + HOUR, HOUR)
    received = np.zeros(len(ts), dtype=np.int64)
    counts = np.zeros(len(ts), dtype=np.int64)
    with open_snapshot(market, market_only=True) as db:
        for t, f, n in db.execute(
            "SELECT ts,fetched_at,n_items FROM fetch_log WHERE endpoint='1h' AND http_status=200 "
            "AND ts BETWEEN ? AND ? ORDER BY ts",
            (meta["first"], meta["last"]),
        ):
            i = (t - meta["first"]) // HOUR
            received[i], counts[i] = f, n
    return ts, received, counts


def decision(tape, meta, i, valid, graded):
    ids, *prices, _ = tape
    frame = hourly.at_decision((*tape[:-1], valid), meta, i, outcome_valid=graded)
    if frame is None:
        return None
    history = [v[i - 13 : i - 1] for v in prices]
    selected = np.searchsorted(ids, frame["item_id"].to_numpy())
    # Breadth must see the whole historical cross-section, even for a one-watch forecast.
    flow = ta_flow.features(*history)
    trend = ta_trend.features(*(v[:, selected] for v in history))
    for name in TREND:
        frame[name] = trend[name]
    for name in FLOW:
        frame[name] = flow[name][selected]
    return frame


class NoCandidateClocks(ValueError):
    """The feed cannot support any complete feature window in the interval."""


def sample(tape, meta, clock, start, stop, *, market_valid, grade_valid, at_issue=False):
    """Build a half-open decision interval using either fit-time or issue-time receipts."""
    frames = []
    for t in range(start, stop, HOUR):
        i = (t - meta["first"]) // HOUR
        if i < 13:
            continue
        valid = availability(*clock, t) if at_issue else market_valid
        frame = decision(tape, meta, i, valid, grade_valid)
        if frame is not None:
            frames.append(frame)
    if not frames:
        raise NoCandidateClocks("No supportable candidate clocks in the declared interval")
    return pd.concat(frames, ignore_index=True)


def matured(frame, fit):
    last_label_available = frame.ts + 2 * HOUR + HOUR_KNOWN_S
    return frame.loc[frame.label.notna() & (last_label_available < fit - 4 * HOUR)]


def forecast(train, test, fit):
    if (train.ts < hourly.EPOCH).any() or (test.ts < fit).any():
        raise ValueError("Invalid pre-epoch training or pre-fit evaluation")
    train = matured(train, fit)
    if train.label.nunique() != 2:
        raise ValueError("Both outcomes are needed to fit the warning model")
    result = test[["ts", "item_id", "reference_gp"]].copy()
    for name, extra in EXTRA.items():
        cols = [*hourly.BASE, *extra]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=300))
        model.fit(train[cols], train.label)
        result[name] = model.predict_proba(test[cols])[:, 1]
    add_frequency_and_watches(result, train, test, POLICIES)
    return result, {"training_complete": len(train), "training_drops": int(train.label.sum())}


def add_frequency_and_watches(result, train, test, policies):
    counts = train.groupby("item_id").label.agg(["sum", "count"])
    rate = train.label.mean()
    smoothed = (counts["sum"] + 20 * rate) / (counts["count"] + 20)
    result["item"] = test.item_id.map(smoothed).fillna(rate)
    for name in policies:
        ranked = result.sort_values(["ts", name, "item_id"], ascending=[True, False, True])
        result[name + "_watch"] = result.index.isin(ranked.drop_duplicates("ts").index)


def save(out, name, folds, frames, last_receipt, policies):
    flags = [a + "_watch" for a in policies]
    scored = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(
            columns=["ts", "item_id", "reference_gp", *policies, *flags, *LABELS, *TREND, *FLOW]
        )
    )
    picked = scored.loc[scored[flags].any(axis=1), ["ts", "item_id", "reference_gp", *flags]]
    if not scored.groupby("ts")[flags].sum().eq(1).all().all():
        raise ValueError("A policy issued multiple or missing watches")
    staged = out / (name + "-picks.csv.part")
    picked.to_csv(staged, index=False)
    staged.replace(out / (name + "-picks.csv"))
    scored.to_parquet(out / (name + "-scores.parquet"), index=False)
    if scored.empty:
        return {"clocks": 0, "candidates": 0, "complete": 0, "events": 0, "folds": folds}
    summary = hourly.metrics(scored, policies)
    summary["open_horizon_clocks"] = int(
        scored.loc[scored.ts + 3 * HOUR > last_receipt, "ts"].nunique()
    )
    summary["folds"] = folds
    return summary


def run(market, output, *, scorer=forecast, policies=POLICIES, forward_fits=()):
    if forward_fits:
        stop_after_exits = forward_fits[-1] + hourly.DAY + 5 * HOUR
        tape, meta = hourly.read_tape(market, pilot=False, post_end=stop_after_exits + HOUR)
        if meta["last_fetched"] < stop_after_exits or meta["last"] + HOUR < stop_after_exits:
            raise ValueError("The registered final six-hour exit has not elapsed on this tape")
        studies = (("daily", forward_fits, hourly.DAY),)
    else:
        tape, meta = hourly.read_tape(market, pilot=False)
        studies = (("daily", FITS, hourly.DAY), ("weekly", hourly.FOLDS, 7 * hourly.DAY))
    clock = read_clock(market, meta)
    final = availability(*clock, meta["last_fetched"] + 1)
    stop = min(meta["last"] + HOUR, meta["last_fetched"] // HOUR * HOUR) + HOUR
    output.mkdir(parents=True, exist_ok=True)
    summary = {"source": meta}
    for study, fits, width in studies:
        population = None
        if study == "weekly":
            population = sample(
                tape, meta, clock, meta["first"], stop, market_valid=final, grade_valid=final
            )
        folds, frames = {}, []
        for fit in fits:
            test_end = min(fit + width, stop)
            date = datetime.fromtimestamp(fit, UTC).date().isoformat()
            try:
                if population is None:
                    known_at_fit = availability(*clock, fit - 4 * HOUR)
                    train = sample(
                        tape,
                        meta,
                        clock,
                        meta["first"],
                        fit - 4 * HOUR,
                        market_valid=known_at_fit,
                        grade_valid=known_at_fit,
                    )
                    test = sample(
                        tape,
                        meta,
                        clock,
                        fit,
                        test_end,
                        market_valid=None,
                        grade_valid=final,
                        at_issue=True,
                    )
                else:
                    train = population.loc[population.ts < fit]
                    test = population.loc[population.ts.between(fit, test_end, inclusive="left")]
            except NoCandidateClocks:
                if not forward_fits:
                    raise
                folds[date] = {"clocks": 0, "reason": "no supportable training or issue clocks"}
                continue
            if forward_fits and matured(train, fit).label.nunique() != 2:
                folds[date] = {
                    "clocks": 0,
                    "reason": "insufficient mature training classes",
                    "unsupported_test_clocks": int(test.ts.nunique()),
                }
                continue
            scores, stats = scorer(train, test, fit)
            held = scores.join(test[LABELS + TREND + FLOW])
            folds[date] = hourly.metrics(held, policies) | stats
            frames.append(held)
            print(
                f"{study} fit {date}, {len(train)} training candidates, "
                f"{held.ts.nunique()} test clocks",
                flush=True,
            )
        summary[study] = save(output, study, folds, frames, meta["last_fetched"], policies)
    if forward_fits:
        summary["forward_picks_sha256"] = hourly.digest(output / "daily-picks.csv")
    (output / "classification.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.market, args.output)
