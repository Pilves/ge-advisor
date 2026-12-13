"""Use supported, earlier proposals only. The buyer's unfinished position is the exposure."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ml.exported_trees import raw_score
from ml.ranker_refit_build import encode
from ml.resale import model as resale
from ml.revision import decision, model, pairs
from ml.roundtrip.market import digest
from ml.roundtrip.outcomes import HORIZON


def examples(reference, folder):
    resale.validate(reference)
    cutoff = reference["fit"]["cutoff"]
    panels = sorted(reference["sources"]["panels"])
    frames = []
    sources = {}
    for name in panels:
        path = folder / name
        sources[name] = digest(path)
        frame = pd.read_parquet(path)
        if tuple(frame.columns) != (*pairs.KEYS, *decision.FIELDS):
            raise ValueError("Invalid pair schema")
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if (
        data.empty
        or data.duplicated(["ts", "item_id", "scale", "sequence"]).any()
        or not (data.ts + HORIZON < cutoff).all()
        or not (data.available < cutoff).all()
        or not (data.ts < data["at"]).all()
        or not (data["at"] < data.ts + HORIZON).all()
        or not (data["at"] < data.available).all()
        or not data.scale.isin([0.5, 1.0]).all()
        or not (data.new_stake > 0).all()
        or not data.extra_hours.between(-2.25, 2.25).all()
        or not np.isfinite(data.to_numpy(float)).all()
    ):
        raise ValueError("Inconsistent action pairs or training clocks")
    return data, sources


def train(data):
    x = data[list(decision.FIELDS)].to_numpy(float)
    stake = data.new_stake.to_numpy(dtype=float)
    delta = (data.accept_gp - data.cancel_gp).to_numpy(dtype=float) / stake
    weight = np.sqrt(np.clip(stake / 1_000_000, 0.1, 10.0))
    targets = (np.maximum(delta, 0), np.maximum(-delta, 0), data.extra_hours.to_numpy(float))
    heads = {}
    with threadpool_limits(limits=1):
        for name, y in zip(model.HEADS, targets, strict=True):
            hours = name == "extra_hours"
            est = HistGradientBoostingRegressor(
                loss="squared_error" if hours else "poisson",
                max_iter=85,
                max_leaf_nodes=9,
                learning_rate=0.06,
                min_samples_leaf=100,
                l2_regularization=0.03,
                early_stopping=False,
                random_state=28,
            )
            est.fit(x, y, sample_weight=weight)
            heads[name] = encode(est)
            scores = raw_score(heads[name], x)
            np.testing.assert_allclose(
                est.predict(x), scores if hours else np.exp(scores), rtol=1e-11, atol=1e-12
            )
    take = x[:: max(1, len(x) // 1000)]
    scalar = np.array([model.values(heads, r) for r in take]).T
    np.testing.assert_allclose(scalar, np.array(model.batch(heads, take)), rtol=1e-11, atol=1e-7)
    return heads


def fit(reference, folder):
    data, sources = examples(reference, folder)
    prior = reference["fit"]
    meta = dict(
        cutoff=prior["cutoff"],
        scales=prior["scales"],
        first_issue=int(data.ts.min()),
        last_issue=int(data.ts.max()),
        last_receipt=int(data.available.max()),
        time_prices=model.PRICE_OF_TIME,
        horizon=HORIZON,
        proposals=len(data),
        paths=int((data.sequence == 1).sum()),
        items=int(data.item_id.nunique()),
        offers=len(data.drop_duplicates(["ts", "item_id"])),
        partial=int((data.bought_share > 0).sum()),
    )
    print(meta, flush=True)
    fitted = dict(
        schema=model.SCHEMA,
        features=list(decision.FIELDS),
        fit=meta,
        sources=sources,
        heads=train(data),
    )
    model.validate(fitted)
    return fitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fitted = fit(json.loads(args.reference.read_bytes()), args.pairs)
    fitted["reference"] = digest(args.reference)
    with args.out.open("x") as stream:
        json.dump(fitted, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
