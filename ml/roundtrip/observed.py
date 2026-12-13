"""Association of entry scores with the owner's actual 72-hour marked outcomes.

Input is the canonical private parquet from ml.owner_winner_labels. Only the
original bid, timestamp, item and quantity enter the scorer. These placements
are self-selected and cannot estimate profit on unattempted trades.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from ml.ranker_refit_build import write_json
from ml.roundtrip import features, selection
from ml.roundtrip.market import DAY, Market, digest, midnight
from ml.roundtrip.quotes import FIELDS, Screen


def by_score(scores, realized):
    """Report the leading quarter by score, and rank agreement on all resolved bids."""
    n = len(scores)
    k = (n + 3) // 4
    top = np.argsort(-scores, kind="stable")[:k]
    y = realized[top]
    varying = np.ptp(scores) > 0 and np.ptp(realized) > 0
    return {
        "auc_positive": float(roc_auc_score(realized > 0, scores))
        if np.unique(realized > 0).size == 2
        else None,
        "spearman": float(spearmanr(scores, realized).statistic) if varying else None,
        "top": {
            "count": k,
            "gp": int(y.sum()),
            "mean_gp": float(y.mean()),
            "median_gp": float(np.median(y)),
            "wins": int((y > 0).sum()),
            "losses": int((y < 0).sum()),
            "without_best_gp": int(y.sum() - max(0, y.max())),
        },
    }


def match(market, terms):
    """Recover the native quote at each exact placement second, with no ledger outcomes."""
    screen = Screen(market)
    rows, indices = [], []
    for r in terms.itertuples():
        menu = screen.rows(r.ts, item_id=r.item_id)
        if menu:
            rows.append(menu[0])
            indices.append(r.Index)
    frame = pd.DataFrame.from_records(rows, columns=FIELDS)
    frame.index = indices
    exact = frame.loc[frame.bid.eq(terms.loc[indices, "bid"])]
    if not len(exact):
        return exact, len(frame), 0
    sizes = terms.loc[exact.index, "qty"].to_numpy(dtype=np.int64)
    feasible = (
        (sizes > 0)
        & (sizes <= exact.buy_limit.to_numpy())
        & (selection.native_ranks(exact, sizes, np.iinfo(np.int64).max) > 0)
    )
    return exact.loc[feasible], len(frame), len(exact)


def assess(market, model, records, start, stop, *, fills=None):
    if start < max(market.meta["reconstruct_before"], model["fit"]["cutoff"]) or start >= stop:
        raise ValueError("Use recorded receipts after the fit cutoff")
    if records.order_id.duplicated().any():
        raise ValueError("Duplicate owner bids")
    prior = (
        records.loc[records.placed_observed & (records.ts >= start) & (records.ts + 3 * DAY < stop)]
        .sort_values(["ts", "order_id"])
        .reset_index(drop=True)
    )
    stats = {"eligible_placements": len(prior), "start": start, "stop": stop}
    frame, quoted, exact = match(market, prior[["ts", "item_id", "bid", "qty"]])
    stats.update(quoted=quoted, exact_bid=exact, exact_and_sized=len(frame))
    if frame.empty:
        return {**stats, "resolved": 0}
    qty = prior.loc[frame.index, "qty"].to_numpy(dtype=np.int64)
    past = features.evidence(market, frame)
    actions = selection.evaluate(frame, past, qty, model)
    actions = selection.prioritize(market, actions, model, fills)
    cases = prior.loc[frame.index].reset_index(drop=True)
    known = cases.label72_valid & cases.label72_gp.notna()
    stats.update(resolved=int(known.sum()), items=int(cases.item_id[known].nunique()))
    if not known.any():
        return stats
    if not (cases.loc[known, "label72_horizon_ts"] == cases.loc[known, "ts"] + 3 * DAY).all():
        raise ValueError("Unexpected owner label horizon")
    y = cases.loc[known, "label72_gp"].to_numpy(dtype=np.int64)
    stats.update(actual_gp=int(y.sum()), wins=int((y > 0).sum()))
    values = actions.loc[known]
    scores = {"native": values.rule, "learned": values.priority}
    if fills:
        scores["market_only"] = values.public_priority
    for name, s in scores.items():
        stats[name] = by_score(s.to_numpy(), y)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fill-model", type=Path)
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("Choose a fresh JSON destination")
    result = assess(
        Market(args.market),
        json.loads(args.model.read_bytes()),
        pd.read_parquet(args.records),
        args.start,
        args.stop,
        fills=json.loads(args.fill_model.read_bytes()) if args.fill_model else None,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.out,
        {
            "market": digest(args.market / "manifest.json"),
            "model": digest(args.model),
            "owner_model": digest(args.fill_model) if args.fill_model else None,
            **result,
        },
    )


if __name__ == "__main__":
    main()
