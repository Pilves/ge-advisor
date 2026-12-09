"""Offline interval grading for advance warnings on the five-minute sell-price chart.

Only apply to watches sealed after six observed clean history bars. Each unknown
bar may have crossed or stayed clear. This is an identification interval, not a
confidence interval. "Hit" concerns bucket means, never a seller, trade or fill.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor import quality
from ge_advisor.engine.shadow import FIVE_KNOWN_S
from ml.selloff_data import BUCKET_S, HORIZON_S, MODEL_EPOCH, _fetches, _outcome_time
from ml.selloff_onset import ID_COLUMNS, onset_forecasts, onset_labels
from ml.snapshots import open_snapshot
from ml.split import DAY

GRADE_COLUMNS = [
    "bar_states",
    "bar_sources",
    "onset_lower",
    "onset_upper",
    "first_start_min_s",
    "first_start_max_s",
    "horizon_mature",
    "grade_as_of",
]
OFFSETS = tuple(range(-BUCKET_S, HORIZON_S, BUCKET_S))


def onset_interval(states):
    """Return onset lower/upper and conditional earliest/latest first bucket starts.

    C is clear, X crosses, ? is unknown. Onset = both prefix bars clear AND
    at least one suffix bar crossing. The lower and upper evaluate that Boolean
    expression under its respective worst and best missing-bar assignments.
    Conditional on a hit, turn suffix unknowns clear up to the chosen first
    crossing. An observed crossing forces the latest possible first crossing.
    """
    if len(states) != len(OFFSETS) or set(states) - {"C", "X", "?"}:
        raise ValueError("Expected seven blind-to-final states from C, X, ?")
    prefix, suffix = states[:2], states[2:]
    if "X" in prefix or all(state == "C" for state in suffix):
        return 0, 0, None, None
    earliest = next(i for i, state in enumerate(suffix, 1) if state != "C")
    latest = suffix.index("X") + 1 if "X" in suffix else suffix.rindex("?") + 1
    return int(prefix == "CC" and "X" in suffix), 1, earliest * BUCKET_S, latest * BUCKET_S


def _bar_source(fetches, bar, as_of):
    if bar + FIVE_KNOWN_S > as_of:
        return "pending"
    if bar not in fetches:
        return "feed_gap"
    if fetches[bar][0] >= as_of:
        return "vintage_unavailable"
    return "observed" if _outcome_time(fetches, bar, bar) is not None else "suspect_feed"


def bound_watches(db_path, watches, *, as_of=None):
    """Grade unique sealed (ts, item_id, reference_gp), preserving other columns.

    Caller supplies ex-ante history-clean watches. If provided, the
    observed_history_clean flag is checked. No target-side selection is made.
    as_of is an exclusive fetch cutoff; the default includes the final snapshot
    vintage. bar_sources, ordered blind through final, distinguishes a missing
    item print from feed gaps, quality failures, revisions and open horizons.
    """
    if watches.duplicated(["ts", "item_id"]).any():
        raise ValueError("Duplicate item at a decision")
    if (
        watches[ID_COLUMNS].isna().any().any()
        or not (
            np.isfinite(watches.reference_gp)
            & (watches.reference_gp >= 100)
            & (watches.ts % HORIZON_S == 0)
            & (watches.ts >= MODEL_EPOCH)
        ).all()
    ):
        raise ValueError("Expected post-epoch half-hour watches with eligible references >=100 GP")
    if "observed_history_clean" in watches and not (
        watches.observed_history_clean.eq(True).fillna(False).all()
    ):
        raise ValueError("Expected watches with six clean observable history bars")
    watches = watches.reset_index(drop=True).copy()
    watches["ts"] = watches.ts.astype("int64")
    records = []
    with open_snapshot(Path(db_path), market_only=True) as conn:
        if as_of is None:
            as_of = conn.execute(
                "SELECT coalesce(max(fetched_at)+1,0) FROM fetch_log WHERE endpoint='5m' "
                "AND http_status=200 AND n_items>0 AND fetched_at>=ts+? AND ts>=?",
                (BUCKET_S, MODEL_EPOCH),
            ).fetchone()[0]
        if not watches.empty:
            first = int(watches.ts.min()) + OFFSETS[0] - 2 * quality.TRAILING_N * BUCKET_S
            last = int(watches.ts.max()) + OFFSETS[-1]
            fetches = _fetches(conn, first, last)
            sources = {t + offset: None for t in watches.ts.unique().tolist() for offset in OFFSETS}
            for bar in sources:
                sources[bar] = _bar_source(fetches, bar, as_of)
        for watch in watches[ID_COLUMNS].itertuples(index=False):
            states, reasons = [], []
            prices = dict(
                conn.execute(
                    "SELECT ts,avg_low FROM bucket_5m WHERE item_id=? AND ts BETWEEN ? AND ? "
                    "AND low_vol>0 AND avg_low>0",
                    (watch.item_id, watch.ts + OFFSETS[0], watch.ts + OFFSETS[-1]),
                )
            )
            for offset in OFFSETS:
                bar = watch.ts + offset
                source, state = sources[bar], "?"
                if source == "observed":
                    if bar not in prices:
                        source = "item_missing"
                    else:
                        state = "X" if 100 * prices[bar] <= 97 * watch.reference_gp else "C"
                states.append(state)
                reasons.append(source)
            pattern = "".join(states)
            mature = watch.ts + OFFSETS[-1] + FIVE_KNOWN_S <= as_of
            records.append((pattern, ",".join(reasons), *onset_interval(pattern), mature, as_of))
    grades = watches.join(pd.DataFrame(records, columns=GRADE_COLUMNS))
    grades.attrs["as_of"] = int(as_of)
    return grades


def _boundary_options(left, right):
    """Same item/bar has one unknown price at both references, preserving ordering."""
    pairs = [("C", "C"), ("X", "X")]
    if left.reference_gp < right.reference_gp:
        pairs.append(("C", "X"))
    if left.reference_gp > right.reference_gp:
        pairs.append(("X", "C"))
    return [
        (a, b)
        for a, b in pairs
        if left.bar_states[-1] in ("?", a) and right.bar_states[0] in ("?", b)
    ]


def _joint_total(graded):
    """Sharp signed count under arbitrary positive missing means.

    Consecutive half-hours on one item share only the last/next-blind bar.
    Track extrema separately for each feasible next-blind state, so conflicting
    assignments to that price cannot manufacture a larger aggregate interval.
    Distinct items and disconnected windows share no price variables. Grades
    sealed at different as_of times may use different archived revisions, so
    only link neighboring clocks graded against the same chart vintage.
    """
    total_lo = total_hi = 0
    for _, group in graded.sort_values("ts").groupby("item_id"):
        records = list(group.itertuples())
        frontier = {None: (0, 0)}
        for i, row in enumerate(records):
            next_row = records[i + 1] if i + 1 < len(records) else None
            linked = (
                next_row is not None
                and next_row.ts == row.ts + HORIZON_S
                and row.grade_as_of == next_row.grade_as_of
            )
            options = _boundary_options(row, next_row) if linked else [(None, None)]
            updated = {}
            for start, (prior_lo, prior_hi) in frontier.items():
                for end, following_start in options:
                    states = (start or row.bar_states[0]) + row.bar_states[1:-1]
                    states += end or row.bar_states[-1]
                    lo, hi, _, _ = onset_interval(states)
                    if row.sign < 0:
                        lo, hi = -hi, -lo
                    lower, upper = prior_lo + lo, prior_hi + hi
                    if following_start in updated:
                        old_lo, old_hi = updated[following_start]
                        lower, upper = min(old_lo, lower), max(old_hi, upper)
                    updated[following_start] = lower, upper
            if not updated:
                raise ValueError("Inconsistent threshold states on a shared item and bar")
            frontier = updated
        lower, upper = frontier[None]
        total_lo += lower
        total_hi += upper
    return [total_lo, total_hi]


def _arm_summary(arm):
    hits = int(arm.onset_lower.sum())
    possible = int(arm.onset_upper.sum())
    confirmed = arm[arm.onset_lower.eq(1)]
    unresolved = arm[arm.onset_lower.ne(arm.onset_upper)]
    ambiguous = Counter()
    for states in unresolved.bar_states:
        prefix, suffix = "?" in states[:2], "X" not in states[2:]
        if prefix and suffix:
            ambiguous["prefix_and_later_cross"] += 1
        elif prefix:
            ambiguous["prefix_only"] += 1
        else:
            ambiguous["later_cross_only"] += 1
    return {
        "n": len(arm),
        "definite_hits": hits,
        "definite_misses": len(arm) - possible,
        "unresolved": possible - hits,
        "unresolved_components": dict(ambiguous),
        "joint_hit_bounds": _joint_total(arm.assign(sign=1)),
        "complete_seven_bars": int((~arm.bar_states.str.contains("?", regex=False)).sum()),
        "immature_windows": int((~arm.horizon_mature.astype(bool)).sum()),
        "bar_counts": dict(Counter(x for row in arm.bar_sources for x in row.split(","))),
        "definite_hit_lead_intervals_minutes": dict(
            Counter(
                f"{int(row.first_start_min_s // 60)}-{int(row.first_start_max_s // 60)}"
                for row in confirmed.itertuples()
            )
        ),
    }


def paired_bounds(graded, model_col, baseline_col):
    """Compare exactly one watch per arm on every represented selection clock.

    Accepts bound_watches output with two Boolean flags. Shared picks cancel
    even if their outcomes are unknown. Positive delta favors the model.
    """
    for col in (model_col, baseline_col):
        if not graded[col].isin([0, 1]).all():
            raise ValueError("Expected Boolean watch flags")
    arms = [graded.loc[graded[col].eq(True)] for col in (model_col, baseline_col)]
    a, b = [arm.set_index("ts", drop=False).sort_index() for arm in arms]
    if not a.index.equals(b.index) or a.index.has_duplicates:
        raise ValueError("Need exactly one watch per arm at the same clocks")
    shared = a.item_id.eq(b.item_id)
    if not a.reference_gp[shared].equals(b.reference_gp[shared]):
        raise ValueError("Shared selection must have the same sealed reference")
    per_clock = pd.DataFrame(
        {
            "ts": a.ts,
            "model_item_id": a.item_id,
            "baseline_item_id": b.item_id,
            "gain_lower": (a.onset_lower - b.onset_upper).where(~shared, 0),
            "gain_upper": (a.onset_upper - b.onset_lower).where(~shared, 0),
        }
    )
    unmatched = pd.concat([a[~shared].assign(sign=1), b[~shared].assign(sign=-1)])
    return {
        "as_of": graded.attrs.get("as_of"),
        "clocks": len(a),
        "shared": int(shared.sum()),
        "model": _arm_summary(arms[0]),
        "baseline": _arm_summary(arms[1]),
        "paired_gain_bounds": _joint_total(unmatched.reset_index(drop=True)),
        "per_clock": per_clock.to_dict("records"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--frame", type=Path, help="Replay the frozen onset-v1 on one UTC day")
    source.add_argument("--watches", type=Path, help="Preselected CSV with IDs and two 0/1 flags")
    parser.add_argument("--cutoff", type=int, default=1795046400)
    parser.add_argument("--as-of", type=int)
    parser.add_argument("--model-col", default="onset_watch")
    parser.add_argument("--baseline-col", default="onset_baseline_watch")
    parser.add_argument(
        "--rows", type=Path, help="Optional output CSV with per-watch classifications"
    )
    args = parser.parse_args()
    if args.watches:
        watches = pd.read_csv(args.watches)
    else:
        if args.cutoff % DAY:
            parser.error("--frame requires a training cutoff at UTC midnight")
        frame = pd.read_parquet(args.frame)
        day = frame.loc[frame.ts.between(args.cutoff, args.cutoff + DAY, inclusive="left")]
        watches = onset_forecasts(frame, day, args.cutoff)
        if watches is None:
            parser.error("Insufficient frozen training support")
        complete = day[ID_COLUMNS].assign(complete_onset=onset_labels(day))
        watches = watches.merge(complete, on=ID_COLUMNS, validate="one_to_one")
    for flag in (args.model_col, args.baseline_col):
        if not watches[flag].isin([0, 1]).all():
            parser.error(f"{flag} must contain Boolean flags")
    selected = watches[watches[args.model_col].eq(1) | watches[args.baseline_col].eq(1)]
    grades = bound_watches(args.db, selected, as_of=args.as_of)
    stats = paired_bounds(grades, args.model_col, args.baseline_col)
    if args.frame:
        for label, flag in (("model", args.model_col), ("baseline", args.baseline_col)):
            known = grades[grades[flag].eq(1) & grades.complete_onset.notna()]
            stats[label]["frozen_complete_known"] = len(known)
            stats[label]["frozen_complete_hits"] = int(known.complete_onset.sum())
            stats[label]["frozen_outcomes_outside_bounds"] = int(
                (~known.complete_onset.between(known.onset_lower, known.onset_upper)).sum()
            )
    if args.rows:
        grades.to_csv(args.rows, index=False)
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
