"""Fit a detector of large 72-hour gains using only evidence available at bid placement."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from ml.owner_entry_features import KEY
from ml.potion_catalogue import finished_potion_ids
from ml.ranker_refit_build import write_json
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

FIT_AT = int(datetime(2026, 11, 25, 18, 5, 37, tzinfo=UTC).timestamp())
TEST_START = int(datetime(2026, 11, 26, tzinfo=UTC).timestamp())
GRADE_THROUGH = int(datetime(2026, 12, 7, 11, 53, 51, tzinfo=UTC).timestamp())
HORIZON = 72 * 3600
FEATURES = [
    "log_bid",
    "log_notional",
    "finished_potion",
    "net_margin_fraction",
    "bid_discount_fraction",
    "log_buyer_flow",
    "log_seller_flow",
    "seller_move_30m",
    "spread_fraction",
]
SCHEMA = "owner-large-win-v1"
LABEL_COLUMNS = [
    "order_id",
    *KEY,
    "placed_observed",
    "entry_known_ts",
    "label72_valid",
    "label72_gp",
    "label72_known_ts",
    "label72_horizon_ts",
]


def potion_ids(market):
    with open_snapshot(market, market_only=True) as db:
        names = dict(db.execute("SELECT item_id,name FROM items"))
    return sorted(finished_potion_ids(names))


def join_inputs(orders, features):
    if orders.order_id.isna().any() or orders.order_id.duplicated().any():
        raise ValueError("Expected distinct order IDs")
    return orders[LABEL_COLUMNS].merge(features, on=list(KEY), how="left", validate="many_to_one")


def observable(rows):
    return rows.features_ok.eq(True) & rows.latest_receipt_ts.lt(rows.ts).fillna(False)


def supported(rows, through):
    # Both the fixed horizon and actual receipt watermark must have passed.
    return (
        rows.placed_observed
        & observable(rows)
        & rows.label72_valid
        & rows.label72_gp.notna()
        & rows.label72_known_ts.le(through)
        & rows.entry_known_ts.le(through)
        & rows.label72_horizon_ts.eq(rows.ts + HORIZON)
        & rows.label72_known_ts.ge(rows.label72_horizon_ts)
    ).fillna(False)


def design(rows, potions, features):
    x = rows.assign(
        log_bid=np.log(rows.bid),
        log_notional=np.log(rows.bid) + np.log(rows.qty),
        finished_potion=rows.item_id.isin(potions).astype(float),
        log_buyer_flow=np.log1p(rows.buyer_flow_per_order),
        log_seller_flow=np.log1p(rows.seller_flow_per_order),
    )[features].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("All supported orders need finite entry features")
    return x


def fit_head(rows, potions, features, large):
    x = design(rows, potions, features)
    lower, upper = np.quantile(x, [0.01, 0.99], axis=0)
    if "finished_potion" in features:
        i = features.index("finished_potion")
        lower[i], upper[i] = 0, 1
    x = np.clip(x, lower, upper)
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    scaled = (x - center) / scale
    reg = LogisticRegression(C=0.25, solver="lbfgs", max_iter=500).fit(scaled, large)
    scores = reg.predict_proba(scaled)[:, 1]
    return dict(
        features=features,
        lower=lower.tolist(),
        upper=upper.tolist(),
        center=center.tolist(),
        scale=scale.tolist(),
        coef=reg.coef_[0].tolist(),
        intercept=float(reg.intercept_[0]),
        accept_at=float(np.quantile(scores, 0.75)),
    )


def fit(rows, potions, fit_at=FIT_AT):
    train = rows.loc[supported(rows, fit_at - 1)].copy()
    if train.empty:
        raise ValueError("No mature training bids")
    cutoff = max(1, int(np.quantile(train.label72_gp, 0.90, method="higher")))
    large = train.label72_gp.ge(cutoff).astype(int)
    if large.nunique() != 2:
        raise ValueError("Need mature examples from both outcome classes")
    return dict(
        schema=SCHEMA,
        fit_at=fit_at,
        horizon_seconds=HORIZON,
        large_win_gp=cutoff,
        potion_ids=potions,
        stake_quartiles_gp=np.quantile(train.bid * train.qty, [0.25, 0.50, 0.75]).tolist(),
        n_train=len(train),
        n_train_large=int(large.sum()),
        train_latest_placement=int(train.ts.max()),
        train_latest_label=int(train.label72_known_ts.max()),
        detector=fit_head(train, potions, FEATURES, large),
        stake_only=fit_head(train, potions, ["log_notional"], large),
    )


def score(model, rows, head_name="detector"):
    """Score a batch of proposals independently. Unsupported proposals receive NaN."""
    if model["schema"] != SCHEMA:
        raise ValueError("Incompatible owner model")
    head = model[head_name]
    result = pd.Series(np.nan, index=rows.index)
    mask = observable(rows)
    if mask.any():
        x = design(rows.loc[mask], model["potion_ids"], head["features"])
        x = (np.clip(x, head["lower"], head["upper"]) - head["center"]) / head["scale"]
        result.loc[mask] = expit(x @ head["coef"] + head["intercept"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    fit_args = modes.add_parser("fit")
    fit_args.add_argument("--orders", type=Path, required=True)
    fit_args.add_argument("--market", type=Path, required=True)
    fit_args.add_argument(
        "--fit-at", type=int, default=FIT_AT, help="Exclusive evidence cutoff, Unix UTC seconds"
    )
    score_args = modes.add_parser("score")
    score_args.add_argument("--model", type=Path, required=True)
    for sub in (fit_args, score_args):
        sub.add_argument("--features", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tape = pd.read_parquet(args.features)
    if args.mode == "fit":
        rows = join_inputs(pd.read_parquet(args.orders, columns=LABEL_COLUMNS), tape)
        model = fit(rows, potion_ids(args.market), args.fit_at)
        model["training_sources_sha256"] = {
            key: digest(getattr(args, key)) for key in ("market", "orders", "features")
        }
        write_json(args.out, model)
    else:
        model = json.loads(args.model.read_text())
        result = tape[list(KEY)].copy()
        result["score"] = score(model, tape)
        result["selected"] = result.score.ge(model["detector"]["accept_at"])
        result.to_parquet(args.out, index=False)


if __name__ == "__main__":
    main()
