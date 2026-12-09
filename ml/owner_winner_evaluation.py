"""Evaluate the frozen owner detector on later real bids and matched random selections."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ml.owner_winner_model import (
    GRADE_THROUGH,
    LABEL_COLUMNS,
    TEST_START,
    join_inputs,
    observable,
    score,
    supported,
)
from ml.ranker_refit_build import write_json
from ml.selloff_trial import digest

DRAWS = 9999
SEED = 20261208


def totals(part):
    gains = part.label72_gp.astype("int64")
    stake = part.bid * part.qty
    return dict(
        bids=len(part),
        large=int(part.large.sum()),
        positive=int((gains > 0).sum()),
        negative=int((gains < 0).sum()),
        zero=int((gains == 0).sum()),
        marked_gp=int(gains.sum()),
        gp_per_bid=float(gains.mean()) if len(part) else None,
        posted_gp=int(stake.sum()),
        mean_gp_per_posted_gp=float((gains / stake).mean()) if len(part) else None,
        best_gp=int(gains.max()) if len(part) else None,
    )


def random_comparison(rows, draws=DRAWS):
    """Draw uniformly within each day and stake group under the chance benchmark."""
    rng = np.random.default_rng(SEED)
    values = np.zeros((draws, 2), dtype="int64")
    movable_selected = 0
    for _, group in rows.groupby(["day", "stake_bin"], sort=True):
        k = int(group.selected.sum())
        if k == 0:
            continue
        outcomes = group[["large", "label72_gp"]].to_numpy(dtype="int64")
        if k == len(group):
            values += outcomes.sum(axis=0)
            continue
        movable_selected += k
        noise = rng.random((draws, len(group)))
        picks = np.argpartition(noise, k - 1, axis=1)[:, :k]
        values += outcomes[picks].sum(axis=1)
    result = dict(draws=draws, seed=SEED, selected_with_alternatives=movable_selected)
    observed = rows.loc[rows.selected, ["large", "label72_gp"]].sum()
    for i, name in enumerate(("large_count", "marked_gp")):
        actual = int(observed.iloc[i])
        result[name] = dict(
            observed=actual,
            random_mean=float(values[:, i].mean()),
            random_95pct=np.quantile(values[:, i], [0.025, 0.975]).tolist(),
            upper_tail_p=float((1 + (values[:, i] >= actual).sum()) / (1 + draws)),
        )
    return result


def grade(model, all_rows, start=TEST_START, through=GRADE_THROUGH, issue_stop=None):
    stop = through + 1 if issue_stop is None else issue_stop
    if not model["fit_at"] < start < stop <= through + 1:
        raise ValueError("Expected a later test window followed by its grading cutoff")
    issued = all_rows.loc[all_rows.ts.between(start, stop, inclusive="left")].copy()
    issued["probability"] = score(model, issued)
    issued["selected"] = issued.probability.ge(model["detector"]["accept_at"])
    rows = issued.loc[supported(issued, through)].copy().reset_index(drop=True)
    coverage = dict(
        test_start=start,
        issue_stop_exclusive=stop,
        grade_through=through,
        issued=len(issued),
        issuable_scores=int(observable(issued).sum()),
        signalled_at_placement=int(issued.selected.sum()),
        observed_bids_with_scores=int((issued.placed_observed & observable(issued)).sum()),
    )
    if rows.empty:
        return dict(**coverage, status="no mature supported bids", supported_bids=0)
    rows["large"] = rows.label72_gp >= model["large_win_gp"]
    rows["day"] = rows.ts // 86400
    rows["stake_bin"] = np.searchsorted(model["stake_quartiles_gp"], rows.bid * rows.qty)
    rows["stake_score"] = score(model, rows, "stake_only")
    chosen = rows.loc[rows.selected]
    stake = rows.loc[rows.stake_score >= model["stake_only"]["accept_at"]]
    no_best = rows.drop(index=chosen.label72_gp.idxmax()) if len(chosen) else rows
    daily = {
        datetime.fromtimestamp(int(day) * 86400, UTC).date().isoformat(): dict(
            all=totals(part), selected=totals(part.loc[part.selected])
        )
        for day, part in rows.groupby("day")
    }
    ap = (
        {
            name: float(average_precision_score(rows.large.astype(int), rows[key]))
            for name, key in (("detector", "probability"), ("stake_only", "stake_score"))
        }
        if rows.large.any()
        else {}
    )
    return dict(
        **coverage,
        all=totals(rows),
        selected=totals(chosen),
        other=totals(rows.loc[~rows.selected]),
        stake_only=totals(stake),
        prevalence=float(rows.large.mean()),
        average_precision=ap,
        matched_chance=random_comparison(rows),
        without_best_selected=dict(
            selected=totals(no_best.loc[no_best.selected]),
            matched_chance=random_comparison(no_best),
        ),
        daily=daily,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "orders", "features", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--start", type=int, default=TEST_START, help="First issue, Unix UTC seconds")
    p.add_argument("--issue-stop", type=int, help="Exclusive issue cutoff, Unix UTC seconds")
    p.add_argument(
        "--through",
        type=int,
        default=GRADE_THROUGH,
        help="Inclusive label cutoff, Unix UTC seconds",
    )
    args = p.parse_args()
    model = json.loads(args.model.read_text())
    rows = join_inputs(
        pd.read_parquet(args.orders, columns=LABEL_COLUMNS), pd.read_parquet(args.features)
    )
    report = grade(model, rows, args.start, args.through, args.issue_stop)
    report["sources_sha256"] = {
        name: digest(getattr(args, name)) for name in ("model", "orders", "features")
    }
    write_json(args.out, report)


if __name__ == "__main__":
    main()
