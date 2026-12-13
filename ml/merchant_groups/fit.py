"""Refit the original repriced outcome models after removing entire input groups."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ml.merchant.fit import save
from ml.merchant_groups import groups
from ml.ranker_refit_build import encode
from ml.resale import model
from ml.roundtrip.market import digest


def read(matrix, reference):
    original = json.loads(reference.read_bytes())
    model.validate(original)
    meta = json.loads(matrix.with_suffix(".json").read_bytes())
    if (
        digest(matrix) != meta["matrix"]
        or digest(reference) != meta["reference"]
        or meta["orders"] != original["fit"]["orders"]
        or meta["cutoff"] != original["fit"]["cutoff"]
    ):
        raise ValueError("The training sample does not match the reference")
    frame = pd.read_parquet(matrix)
    if (
        len(frame) != meta["orders"]
        or tuple(frame) != (*model.FIELDS, "weight", *("target_" + k for k in model.BOUNDS))
        or not np.isfinite(frame.to_numpy(dtype=float)).all()
        or not frame.weight.gt(0).all()
    ):
        raise ValueError("Invalid sample weights or predictors")
    for name, (low, high) in model.BOUNDS.items():
        if not frame["target_" + name].between(low, high).all():
            raise ValueError("Invalid target for " + name)
    return frame, meta, original


def train(frame, meta, original, mask):
    fields = groups.fields(mask)
    x = frame.loc[:, list(fields)].to_numpy(dtype=float)
    weights = frame.weight.to_numpy(dtype=float)
    heads = {}
    with threadpool_limits(limits=1):
        for name, (low, high) in model.BOUNDS.items():
            learner = HistGradientBoostingRegressor(
                loss="squared_error" if name == "occupied" else "poisson",
                max_iter=110,
                learning_rate=0.075,
                max_leaf_nodes=15,
                min_samples_leaf=180,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=28,
            )
            learner.fit(x, frame["target_" + name].to_numpy(dtype=float), sample_weight=weights)
            trees = encode(learner)
            probe = x[:: max(1, len(x) // 1024)]
            np.testing.assert_allclose(
                model.project(trees, probe, name),
                np.clip(learner.predict(probe), low, high),
                rtol=1e-12,
                atol=1e-12,
            )
            if mask == groups.ALL and trees != original["heads"]["repriced"][name]:
                raise ValueError("Full refit differs from the original " + name + " trees")
            heads[name] = trees
            print(mask, name, len(fields), len(x), flush=True)
    return dict(
        schema="repriced-groups-v1",
        mask=mask,
        groups=groups.included(mask),
        features=list(fields),
        training=meta,
        heads=heads,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--masks", nargs="+", type=int, default=list(groups.MASKS))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if len(set(args.masks)) != len(args.masks):
        parser.error("Expected distinct subsets")
    frame, meta, base = read(args.matrix, args.reference)
    for mask in args.masks:
        target = args.out / (groups.key(mask) + ".json")
        if target.exists():
            raise FileExistsError(target)
        save(target, train(frame, meta, base, mask))
        print(mask, digest(target), flush=True)


if __name__ == "__main__":
    main()
