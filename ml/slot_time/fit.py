"""Fit release distributions on the same exposure and clocks as the resale study."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ml.exported_trees import raw_score
from ml.merchant import fit as merchant
from ml.merchant import memory
from ml.ranker_refit_build import encode
from ml.resale import model as resale
from ml.roundtrip.fit import sample_weights
from ml.roundtrip.market import STEP, digest
from ml.roundtrip.outcomes import HORIZON
from ml.slot_time import labels, model


def read_labels(folder, panels):
    sources = {}
    blocks = []
    for name in sorted(panels):
        path = folder / name
        frame = pd.read_parquet(path)
        if tuple(frame) != (*labels.KEYS, *labels.TIMES):
            raise ValueError("Invalid release panel")
        blocks.append(frame)
        sources[name] = digest(path)
    return pd.concat(blocks, ignore_index=True), sources


def targets(frame, times, base):
    """Match the exact outcome receipts, terms and training schedules."""
    meta = base["fit"]
    same = ["ts", "item_id", "qty", "bid", "unit_profit", "available"]
    prior = frame.loc[frame.ts % HORIZON == 30].reset_index(drop=True)
    if (
        len(prior) != meta["orders"]
        or prior.ts.nunique() != meta["menus"]
        or prior.item_id.nunique() != meta["items"]
        or prior.ts.min() != meta["first_issue"]
        or prior.ts.max() != meta["last_issue"]
        or prior.available.max() != meta["last_receipt"]
        or not prior[same].equals(times[same])
        or prior.duplicated(["ts", "item_id"]).any()
        or not (prior.ts + HORIZON < meta["cutoff"]).all()
        or not ((prior.ts < prior.available) & (prior.available < meta["cutoff"])).all()
    ):
        raise ValueError("Unmatched, immature or duplicate training orders")
    return prior, times[list(labels.TIMES)].to_numpy()


def indicators(steps):
    steps = np.asarray(steps)
    if (
        steps.ndim != 2
        or steps.shape[1] != len(labels.TIMES)
        or steps.dtype.kind not in "iu"
        or not len(steps)
        or (steps < 1).any()
        or (steps > HORIZON // STEP).any()
    ):
        raise ValueError("Expected separate observed release steps")
    return steps[:, :, None] <= model.DEADLINES


def train(prior, steps, base, sources, reference):
    x = prior.loc[:, list(resale.FIELDS)].to_numpy(dtype=float)
    y = indicators(steps).mean(axis=1)
    if not np.isfinite(x).all() or len(x) != len(y):
        raise ValueError("Mismatched training features")
    weights = sample_weights(prior)
    heads = {}
    with threadpool_limits(limits=1):
        for name, response in zip(model.COLUMNS, y.T, strict=True):
            if np.ptp(response) == 0:
                heads[name] = {"base": float(response[0]), "trees": []}
            else:
                learner = HistGradientBoostingRegressor(
                    loss="squared_error",
                    max_iter=85,
                    learning_rate=0.06,
                    max_leaf_nodes=9,
                    min_samples_leaf=100,
                    l2_regularization=1.0,
                    early_stopping=False,
                    random_state=28,
                )
                learner.fit(x, response, sample_weight=weights)
                heads[name] = encode(learner)
                probe = x[:: max(1, len(x) // 1024)]
                np.testing.assert_allclose(
                    raw_score(heads[name], probe), learner.predict(probe), rtol=1e-12, atol=1e-12
                )
            print(name, len(x), float(response.mean()), flush=True)
    result = {
        "schema": model.SCHEMA,
        "features": list(resale.FIELDS),
        "step": STEP,
        "fit": base["fit"],
        "rates": y.mean(axis=0).tolist(),
        "heads": heads,
        "reference": reference,
        "sources": sources,
    }
    model.validate(result)
    return result


def error_check(estimator, base, prior, steps):
    """Test an earlier model with its own item history on the next orders."""
    keep = prior.ts.to_numpy() >= estimator["fit"]["cutoff"]
    frame = prior.loc[keep].reset_index(drop=True)
    truth = indicators(steps[keep])
    public = frame.loc[:, list(resale.FIELDS)].drop(columns=list(memory.FIELDS))
    terms = resale.estimates(base, frame, public, frame.qty.to_numpy())["repriced"]
    # Later training tables deliberately stay out of the earlier model's feature matrix.
    x = pd.concat([public, memory.lookup(base["memory"], frame.item_id)], axis=1)
    if tuple(x) != resale.FIELDS:
        raise ValueError("Inconsistent input columns")
    forecast = model.probabilities(estimator, x.to_numpy(dtype=float))
    variants = {
        "historical": np.broadcast_to(estimator["rates"], forecast.shape),
        "mean": model.deterministic(terms.hours),
        "release": forecast,
    }
    report = {
        "orders": len(frame),
        "start": int(frame.ts.min()),
        "last_receipt": int(frame.available.max()),
        "minutes": (model.DEADLINES * STEP // 60).tolist(),
        "observed": truth.mean(axis=(0, 1)).tolist(),
        "models": {},
    }
    for key, probabilities in variants.items():
        errors = (truth - probabilities[:, None, :]) ** 2
        report["models"][key] = {
            "mean": probabilities.mean(axis=0).tolist(),
            "brier": errors.mean(axis=(0, 1)).tolist(),
            "scales": errors.mean(axis=(0, 2)).tolist(),
            "overall": float(errors.mean()),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--times", type=Path, required=True)
    parser.add_argument("--panels", nargs=3, action="append", required=True)
    parser.add_argument("--check-earlier", nargs=3, type=Path, metavar=("FIT", "BASE", "REPORT"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new model destination")
    queue = json.loads(args.queue.read_bytes())
    base = json.loads(args.reference.read_bytes())
    resale.validate(base)
    if queue["sources"] != base["sources"] or queue["fit"]["cutoff"] != base["fit"]["cutoff"]:
        raise ValueError("Training sources differ")
    data = pd.concat(merchant.samples(args.market, args.panels, queue), ignore_index=True)
    data, lookup = merchant.prepare(data, queue)
    if lookup != base["memory"]:
        raise ValueError("Inconsistent model history")
    durations, sources = read_labels(args.times, queue["sources"]["panels"])
    prior, steps = targets(data, durations, base)
    del data
    if args.check_earlier:
        earlier, original, report = args.check_earlier
        fitted, ref = model.load(earlier, original)
        if (
            fitted["fit"]["cutoff"] >= base["fit"]["cutoff"]
            or not fitted["sources"].items() <= sources.items()
        ):
            raise ValueError("Expected an earlier fit on a subset of the release panels")
        scored = error_check(fitted, ref, prior, steps)
        merchant.save(report, scored)
    built = train(prior, steps, base, sources, digest(args.reference))
    merchant.save(args.out, built)


if __name__ == "__main__":
    main()
