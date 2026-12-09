"""Worked example: try your own fill model and get an honest number for it.

    uv run --group ml python -m ml.example_own_model [--data DIR]

Copy this file, change FEATURES or `fit_predict`, and run it. Everything else (the walk-forward
folds, the embargo, the intervals) comes from ml/evaluate.py, so your model is judged exactly as
the baselines are: each day predicted by a model that only saw earlier days.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ml import evaluate as ev
from ml import split
from ml.results import newest_build

LABEL = "fill5"  # first fill within 5 min; also fill15, fill60
# Any feature column of offers.parquet (ml/README.md lists them), known when the bid was placed.
FEATURES = ["log_cross", "nbuck_low12", "pos_new_bp", "liq"]


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Fit on `train` (earlier days only) and return a probability per `test` row."""
    mean = train[FEATURES].mean()
    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(train[FEATURES].fillna(mean), train[LABEL])
    return model.predict_proba(test[FEATURES].fillna(mean))[:, 1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, help="a build folder (default: the newest)")
    data = ap.parse_args().data or newest_build()
    offers = pd.read_parquet(data / "offers.parquet")
    # only bids whose label is known: filled within 5 min, or watched 5 min without a fill
    bids = offers[offers[LABEL].notna()].reset_index(drop=True)

    mine, folds = ev.walk_forward(
        bids, fit_predict, time_col="placed_ts", embargo=split.EMBARGO_FILL_S, min_train=30
    )
    hand, _ = ev.walk_forward(
        bids,
        lambda tr, te: ev.shipped_fill_record(tr)(te),
        time_col="placed_ts",
        embargo=split.EMBARGO_FILL_S,
        min_train=30,
    )
    test = mine.notna()
    if not test.any():
        raise SystemExit("no day has 30 earlier labelled bids yet")
    print(f"{int(test.sum())} test bids on {len(folds)} day(s); training sizes "
          f"{[len(f.train) for f in folds]}\n")  # fmt: skip
    table = ev.compare_classifiers(
        bids[LABEL][test],
        {
            "shipped thirds": hand[test],
            "R22 LR8 (committed)": bids.fill5_table[test],
            "my model": mine[test],
        },
        bids.item_id[test],
        ref="shipped thirds",
    )
    print(ev.md(table))
    print("\nCalibration of my model by decile:\n")
    print(ev.md(ev.calibration(bids[LABEL][test], mine[test]).T))


if __name__ == "__main__":
    main()
