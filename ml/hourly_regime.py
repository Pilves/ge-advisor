"""Official hourly training pilot, with all three models evaluated only after the market change."""

import argparse
import json
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ge_advisor.config import Config
from ge_advisor.engine.shadow import HOUR_KNOWN_S
from ge_advisor.ingest import flag_suspects
from ml.official_archive import PILOT as PILOT_PURPOSE
from ml.official_archive import _meta as archive_meta
from ml.selloff_onset import FEATURES
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

HOUR = 3600
DAY = 24 * HOUR
EPOCH = Config().model_epoch
PILOT = 168
ARMS = ("post", "pooled", "regime", "item")
CALENDAR = ["day_sin", "day_cos", "week_sin", "week_cos"]
BASE = [*FEATURES, *CALENDAR]
INTERACTIONS = ["log_price", "log_sell_volume", "sell_pressure", "momentum"]
FOLDS = tuple(
    int(datetime(2026, m, d, tzinfo=UTC).timestamp())
    for m, d in (
        (10, 23),
        (10, 30),
        (11, 6),
        (11, 13),
    )
)


def read_tape(file, *, pilot, post_end=None):
    """Read the frozen study window, or post-epoch bars strictly before an explicit end."""
    lower, upper = (EPOCH - PILOT * HOUR, EPOCH) if pilot else (EPOCH, FOLDS[-1] + 7 * DAY)
    if post_end is not None:
        if pilot or type(post_end) is not int or post_end <= EPOCH or post_end % HOUR:
            raise ValueError("post_end must be a post-epoch whole hour on a post-epoch tape")
        upper = post_end
    args = (lower, upper)
    with open_snapshot(file, market_only=True) as db:
        records = db.execute(
            "SELECT ts,fetched_at,n_items,revised FROM fetch_log WHERE endpoint='1h' "
            "AND http_status=200 AND ts>=? AND ts<? ORDER BY ts",
            args,
        ).fetchall()
        if not records:
            raise ValueError("Missing official hourly responses")
        clocks = {r[0] for r in records}
        if pilot and clocks != set(range(lower, upper, HOUR)):
            raise ValueError(
                f"Training pilot is incomplete: captured {len(clocks)} of {PILOT} hours"
            )
        if pilot and archive_meta(db).get("purpose") != PILOT_PURPOSE:
            raise ValueError("Training needs the official, bounded pre-epoch pilot")
        ids = np.array(
            [
                r[0]
                for r in db.execute(
                    "SELECT DISTINCT item_id FROM bucket_1h WHERE ts>=? AND ts<? ORDER BY item_id",
                    args,
                )
            ],
            dtype=np.int64,
        )
        start = min(clocks)
        last = max(clocks)
        size = (last - start) // HOUR + 1
        # (seller price, seller volume, buyer price, buyer volume) with time-contiguous rows.
        low, sell, high, buy = (np.full((size, len(ids)), np.nan) for _ in range(4))
        bars = db.execute(
            "SELECT ts,item_id,avg_low,low_vol,avg_high,high_vol FROM bucket_1h "
            "WHERE ts>=? AND ts<?",
            args,
        )
        while batch := bars.fetchmany(30_000):
            arr = np.array([tuple(r) for r in batch], dtype=float)
            positions = (arr[:, 0].astype(np.int64) - start) // HOUR
            items = np.searchsorted(ids, arr[:, 1].astype(np.int64))
            for matrix, values in zip((low, sell, high, buy), arr.T[2:], strict=True):
                matrix[positions, items] = values
    count = [(r[0], r[2]) for r in records]
    flagged = flag_suspects(count, Config().suspect_share)
    valid = np.zeros(size, dtype=bool)
    for ts, _, n, _ in records:
        valid[(ts - start) // HOUR] = n > 0 and ts not in flagged
    for price, volume in ((low, sell), (high, buy)):
        unknown = ~np.isfinite(price) | (price <= 0) | ~np.isfinite(volume) | (volume <= 0)
        price[unknown] = np.nan
        volume[unknown] = 0
    meta = {
        "snapshot_sha256": digest(file),
        "first": start,
        "last": last,
        "captured": len(records),
        "nonempty": sum(n > 0 for _, n in count),
        "suspect": len(flagged),
        "revised": sum(r[3] > 0 for r in records),
        "item_ids": len(ids),
        "first_fetched": min(r[1] for r in records),
        "last_fetched": max(r[1] for r in records),
    }
    return (ids, low, sell, high, buy, valid), meta


def eligible(history, ids):
    low, sell, high, buy = history
    rs, rb = sell[-3:].sum(axis=0), buy[-3:].sum(axis=0)
    reference = low[-1]
    present = np.isfinite(low)
    two_sided = present & np.isfinite(high)
    candidates = np.flatnonzero(
        (reference >= 100)
        & (present.sum(axis=0) >= 8)
        & (two_sided.sum(axis=0) >= 6)
        & (present[-3:].sum(axis=0) >= 2)
        & (rb > 0)
        & (low[-6:] * 100 > reference * 97).all(axis=0)
    )
    if len(candidates):
        past = np.nanmedian(low[:-1, candidates], axis=0)
        candidates = candidates[reference[candidates] * 100 > 97 * past]
    rank = np.lexsort((ids[candidates], -np.minimum(rs[candidates], rb[candidates])))
    return candidates[rank[:256]]


def at_decision(tape, meta, index, *, outcome_valid=None):
    ids, low, sell, high, buy, valid = tape
    t = meta["first"] + index * HOUR
    start, stop = index - 13, index - 1
    # A gap before issue prevents a forecast. No future status enters this membership test.
    if start < 0 or stop > len(valid) or not valid[start:stop].all():
        return None
    seller_price, seller_units, buyer_price, buyer_units = (
        a[start:stop] for a in (low, sell, high, buy)
    )
    keep = eligible((seller_price, seller_units, buyer_price, buyer_units), ids)
    if not len(keep):
        return None
    seller_price, seller_units, buyer_price, buyer_units = (
        x[:, keep] for x in (seller_price, seller_units, buyer_price, buyer_units)
    )
    ref = seller_price[-1]
    recent_sells = seller_units[-3:].sum(axis=0)
    recent_buys = buyer_units[-3:].sum(axis=0)
    total_sells = seller_units.sum(axis=0)
    total_buys = buyer_units.sum(axis=0)
    pressure = recent_sells / (recent_sells + recent_buys)
    daily = (t % DAY) * 2 * np.pi / DAY
    weekly = (t % (7 * DAY)) * 2 * np.pi / (7 * DAY)
    frame = pd.DataFrame(
        dict(
            ts=t,
            item_id=ids[keep],
            reference_gp=ref,
            log_price=np.log(ref),
            sell_pressure=pressure,
            pressure_change=pressure - total_sells / (total_sells + total_buys),
            momentum=np.log(ref / np.nanmedian(seller_price[:6], axis=0)),
            spread=np.nanmedian(np.log(buyer_price / seller_price), axis=0),
            volatility=np.nanmedian(np.abs(np.diff(np.log(seller_price), axis=0)), axis=0),
            log_sell_volume=np.log1p(total_sells),
            sell_volume_change=np.log1p(recent_sells / 3)
            - np.log1p((total_sells - recent_sells) / 9),
            past_low_ratio=np.min(seller_price[-6:], axis=0) / ref,
            day_sin=np.sin(daily),
            day_cos=np.cos(daily),
            week_sin=np.sin(weekly),
            week_cos=np.cos(weekly),
        )
    )
    if outcome_valid is None:
        outcome_valid = valid
    observations = np.full((4, len(keep)), np.nan)
    for j, i in enumerate(range(index - 1, index + 3)):
        if 0 <= i < len(outcome_valid) and outcome_valid[i]:
            observations[j] = low[i, keep]
    frame["label"], frame["hit_lower"], frame["hit_upper"] = drop_outcomes(ref, observations)
    return frame


def drop_outcomes(ref, observations):
    """Grade the two blind and two target hours against the original seller reference."""
    known = np.isfinite(observations)
    crossed = observations * 100 <= ref * 97
    prefix_clear = (known[:2] & ~crossed[:2]).all(axis=0)
    possible = ~crossed[:2].any(axis=0) & (crossed[2:] | ~known[2:]).any(axis=0)
    definite = prefix_clear & crossed[2:].any(axis=0)
    return np.where(known.all(axis=0), definite, np.nan), definite.astype(int), possible.astype(int)


def hourly_frame(file, *, pilot):
    tape, meta = read_tape(file, pilot=pilot)
    frames = []
    last_index = len(tape[-1]) - 1
    # Include every issue clock supported by the post snapshot, even when outcomes are still open.
    end = (
        last_index - 2
        if pilot
        else min(last_index + 1, (meta["last_fetched"] - meta["first"]) // HOUR)
    )
    for index in range(13, end + 1):
        if pilot and meta["first"] + (index + 2) * HOUR + HOUR_KNOWN_S >= EPOCH:
            continue
        item_frame = at_decision(tape, meta, index)
        if item_frame is not None:
            frames.append(item_frame)
    if not frames:
        raise ValueError("No eligible clocks in the selected hourly source")
    frame = pd.concat(frames, ignore_index=True)
    frame["pre"] = int(pilot)
    return frame, meta


def design(frame, *, interact):
    x = frame[BASE].copy()
    if interact:
        x["pre"] = frame.pre.to_numpy()
        for name in INTERACTIONS:
            x["pre_" + name] = frame.pre * frame[name]
    return x


def predict_fold(post, pre, test, start):
    if (
        (test.ts < max(EPOCH, start)).any()
        or (test.ts >= start + 7 * DAY).any()
        or (post.ts < EPOCH).any()
        or (post.pre != 0).any()
        or (pre.pre != 1).any()
        or (test.pre != 0).any()
        or (pre.ts + 2 * HOUR + HOUR_KNOWN_S >= EPOCH).any()
    ):
        raise ValueError("Training and evaluation regimes overlap")
    # Includes last target hour close plus ten minutes and enforces a further four-hour embargo.
    train = post.loc[(post.ts + 2 * HOUR + HOUR_KNOWN_S < start - 4 * HOUR) & post.label.notna()]
    older = pre.loc[pre.label.notna()]
    if min(train.label.nunique(), older.label.nunique()) != 2:
        raise ValueError("Need two observed classes in each training regime")
    pooled = pd.concat([train, older], ignore_index=True)
    result = test[["ts", "item_id", "reference_gp"]].copy()
    for arm, training, interaction in (
        ("post", train, False),
        ("pooled", pooled, False),
        ("regime", pooled, True),
    ):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=300))
        with threadpool_limits(limits=1):
            model.fit(design(training, interact=interaction), training.label)
            result[arm] = model.predict_proba(design(test, interact=interaction))[:, 1]
    base = train.label.mean()
    counts = train.groupby("item_id").label.agg(["sum", "count"])
    frequency = (counts["sum"] + 20 * base) / (counts["count"] + 20)
    result["item"] = test.item_id.map(frequency).fillna(base)
    for arm in ARMS:
        ranked = result.sort_values(["ts", arm, "item_id"], ascending=[True, False, True])
        result[arm + "_watch"] = result.index.isin(ranked.drop_duplicates("ts").index)
    return result, {
        "post_rows": len(train),
        "post_hits": int(train.label.sum()),
        "pre_rows": len(older),
        "pre_hits": int(older.label.sum()),
    }


def metrics(df, policies=ARMS):
    observed = df.dropna(subset=["label"])
    bin_edges = [0, 0.01, 0.03, 0.10, 1.0000001]
    arms = {}
    for arm in policies:
        preds = observed[arm]
        picked = df.loc[df[arm + "_watch"]]
        bins = []
        for low, hi in zip(bin_edges, bin_edges[1:], strict=False):
            g = observed[preds.between(low, hi, inclusive="left")]
            bins.append(
                {
                    "lo": low,
                    "n": len(g),
                    "mean_p": None if g.empty else g[arm].mean(),
                    "mean_y": None if g.empty else g.label.mean(),
                }
            )
        arms[arm] = {
            "brier": None if preds.empty else ((preds - observed.label) ** 2).mean(),
            "mean_pred": None if preds.empty else preds.mean(),
            "complete_top": int(picked.label.count()),
            "complete_top_hits": int(picked.label.sum()),
            "top_hit_bounds": [int(picked.hit_lower.sum()), int(picked.hit_upper.sum())],
            "calibration": bins,
        }
    pair = {}
    for left, right in combinations(policies, 2):
        left_flag = df[left + "_watch"]
        right_flag = df[right + "_watch"]
        left_only = df[left_flag & ~right_flag]
        right_only = df[right_flag & ~left_flag]
        # Opposite possible completions can change both scores. On a known row both
        # choices give the same difference. These are outer bounds across overlapping hours.
        score_low = (df[left] - df.hit_lower) ** 2 - (df[right] - df.hit_lower) ** 2
        score_high = (df[left] - df.hit_upper) ** 2 - (df[right] - df.hit_upper) ** 2
        pair[left + "_minus_" + right] = {
            "all_candidate_brier_difference_bounds": [
                np.minimum(score_low, score_high).mean(),
                np.maximum(score_low, score_high).mean(),
            ],
            "shared": int((left_flag & right_flag).sum()),
            "diff_outer": [
                int(left_only.hit_lower.sum() - right_only.hit_upper.sum()),
                int(left_only.hit_upper.sum() - right_only.hit_lower.sum()),
            ],
        }
    return {
        "clocks": df.ts.nunique(),
        "candidates": len(df),
        "complete": len(observed),
        "events": int(observed.label.sum()),
        "arms": arms,
        "pairs": pair,
    }


def run(post_path, pre_path, out):
    post, post_meta = hourly_frame(post_path, pilot=False)
    pre, pre_meta = hourly_frame(pre_path, pilot=True)
    run_frames = []
    folds = {}
    for start in FOLDS:
        test = post.loc[post.ts.between(start, start + 7 * DAY, inclusive="left")]
        scores, stats = predict_fold(post, pre, test, start)
        assert all(scores.groupby("ts")[a + "_watch"].sum().eq(1).all() for a in ARMS)
        joined = scores.join(test[["label", "hit_lower", "hit_upper"]])
        folds[datetime.fromtimestamp(start, UTC).strftime("%Y-%m-%d")] = metrics(joined) | {
            "training": stats
        }
        run_frames.append(joined)
    data = pd.concat(run_frames, ignore_index=True)
    out.mkdir(exist_ok=True, parents=True)
    flags = [a + "_watch" for a in ARMS]
    staged_picks = out / "picks.csv.part"
    data.loc[data[flags].any(axis=1), ["ts", "item_id", "reference_gp", *flags]].to_csv(
        staged_picks, index=False
    )
    staged_picks.replace(out / "picks.csv")
    summary = {
        "sources": {"post": post_meta, "pre": pre_meta},
        "folds": folds,
        "pooled": metrics(data),
        "bands": {
            name: metrics(rows)
            for name, rows in data.groupby(
                np.where(data.reference_gp < 1000, "below_1k", "at_least_1k")
            )
        },
    }
    (out / "classification.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("post_market", "pre_pilot", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.post_market, args.pre_pilot, args.out)
