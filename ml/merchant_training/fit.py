"""Nested checkpoints in four gradient-boosted regressions. Use the original dated samples."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ml.merchant.fit import save
from ml.merchant_groups import fit
from ml.merchant_training import ROUNDS, WINDOWS
from ml.ranker_refit_build import encode
from ml.resale import model
from ml.roundtrip.fit import sample_weights
from ml.roundtrip.market import DAY, digest, midnight


def labels(folder, base, matrix):
    hashes = json.loads((folder / "labels.json").read_bytes())
    parts = []
    for name in sorted(base["sources"]["panels"]):
        source = folder / name
        if digest(source) != hashes[name]:
            raise ValueError("Unregistered training outcomes")
        day = midnight(source.stem)
        rows = pd.read_parquet(source)
        if not rows.ts.between(day, day + DAY, inclusive="left").all():
            raise ValueError("Outcome on the wrong day")
        parts.append(rows)
    history = pd.concat(parts, ignore_index=True)
    cutoff = base["fit"]["cutoff"]
    if (
        len(history) != len(matrix)
        or history.duplicated(["ts", "item_id"]).any()
        or not history.ts.is_monotonic_increasing
        or not ((history.available > history.ts) & (history.available < cutoff)).all()
        or (history.ts + base["fit"]["horizon"] >= cutoff).any()
        or not np.array_equal(sample_weights(history), matrix.weight.to_numpy())
        or not all(history[k].equals(matrix["target_" + k]) for k in model.BOUNDS)
    ):
        raise ValueError("Labels, weights or release clocks disagree with the original fit")
    return history


def sample(history, window):
    dates = (history.ts // DAY).unique()
    if window not in WINDOWS or len(dates) < window or not history.ts.is_monotonic_increasing:
        raise ValueError("Use a complete, dated and chronological panel")
    first = int(dates[-window]) * DAY
    return int(history.ts.searchsorted(first))


def train(frame, rows, meta, base, window):
    lo = sample(rows, window)
    history = rows.iloc[lo:]
    x = frame.iloc[lo:][list(model.FIELDS)].to_numpy(dtype=float)
    weights = sample_weights(history)
    heads = {}
    with threadpool_limits(limits=1):
        for name, (low, high) in model.BOUNDS.items():
            learner = HistGradientBoostingRegressor(
                loss="squared_error" if name == "occupied" else "poisson",
                max_iter=max(ROUNDS),
                learning_rate=0.075,
                max_leaf_nodes=15,
                min_samples_leaf=180,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=28,
            )
            target = history[name].to_numpy(dtype=float)
            learner.fit(x, target, sample_weight=weights)
            head = encode(learner)
            heads[name] = head
            if len(head["trees"]) != max(ROUNDS):
                raise ValueError("Trainer ended early")
            if window == 0:
                prefix = {**head, "trees": head["trees"][:110]}
                if prefix != base["heads"]["repriced"][name]:
                    raise ValueError(f"{name} differs from the original fitted trees")
            probe = x[:: max(1, len(x) // 1024)]
            for n, expected in enumerate(learner.staged_predict(probe), 1):
                if n in ROUNDS:
                    prefix = {**head, "trees": head["trees"][:n]}
                    np.testing.assert_allclose(
                        model.project(prefix, probe, name),
                        np.clip(expected, low, high),
                        rtol=1e-12,
                        atol=1e-12,
                    )
            print(window, name, len(x), len(head["trees"]), flush=True)
    return {
        "schema": "repriced-training-v1",
        "training": meta,
        "window": window,
        "dates": int((history.ts // DAY).nunique()),
        "rows": len(history),
        "first": int(history.ts.min()),
        "last_issue": int(history.ts.max()),
        "last_receipt": int(history.available.max()),
        "features": list(model.FIELDS),
        "heads": heads,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--windows", type=int, nargs="+", choices=WINDOWS, default=(0, 28, 14, 7))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    frame, meta, base = fit.read(args.matrix, args.reference)
    rows = labels(args.labels, base, frame)
    print("Verified", len(rows), "labels", flush=True)
    for window in args.windows:
        path = args.out / f"window_{window}.json"
        if path.exists():
            raise FileExistsError(path)
        result = train(frame, rows, meta, base, window)
        save(path, result)
        print(path.name, digest(path), flush=True)


if __name__ == "__main__":
    main()
