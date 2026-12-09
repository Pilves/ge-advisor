"""Test technical indicators conditional on an item's learned propensity for price drops."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from ml import hourly_regime as hourly
from ml import technical_signals as ta

POLICIES = ("identity", "identity_ta", "item")
C = 0.25
FORWARD_START = int(datetime(2026, 11, 20, tzinfo=UTC).timestamp())
FORWARD_FITS = tuple(FORWARD_START + d * hourly.DAY for d in range(7))


def fit_model(train, columns):
    prevalence = train.label.mean()
    if not 0 < prevalence < 1:
        raise ValueError("The training window needs both outcomes")
    # Ridge penalties on the unscaled item log odds have curvature 1 / (C * weight**2).
    weight = 1 / np.sqrt(C * 20 * prevalence * (1 - prevalence))
    inputs = ColumnTransformer(
        [
            ("market", StandardScaler(), columns),
            ("item", OneHotEncoder(handle_unknown="ignore"), ["item_id"]),
        ],
        transformer_weights={"item": weight},
        sparse_threshold=1.0,
    )
    logistic = LogisticRegression(C=C, max_iter=500, tol=1e-7)
    model = make_pipeline(inputs, logistic).fit(train, train.label)
    if logistic.n_iter_.max() >= logistic.max_iter:
        raise ValueError("The registered item-effect model did not converge")
    return model


def forecast(train, test, fit):
    if (train.ts < hourly.EPOCH).any() or (test.ts < fit).any():
        raise ValueError("Invalid pre-epoch training or pre-fit evaluation")
    train = ta.matured(train, fit)
    result = test[["ts", "item_id", "reference_gp"]].copy()
    iterations = {}
    for name, columns in (
        ("identity", hourly.BASE),
        ("identity_ta", hourly.BASE + ta.TREND + ta.FLOW),
    ):
        model = fit_model(train, columns)
        result[name] = model.predict_proba(test)[:, 1]
        iterations[name] = int(model[-1].n_iter_.max())
    ta.add_frequency_and_watches(result, train, test, POLICIES)
    return result, {
        "training_complete": len(train),
        "training_drops": int(train.label.sum()),
        "training_items": train.item_id.nunique(),
        "unseen_test_item_rows": int((~test.item_id.isin(train.item_id)).sum()),
        "solver_iterations": iterations,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--forward",
        action="store_true",
        help="Grade only the registered November 20–26 daily holdout after its final exit",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        ta.run(
            args.market,
            args.output,
            scorer=forecast,
            policies=POLICIES,
            forward_fits=FORWARD_FITS if args.forward else (),
        )
