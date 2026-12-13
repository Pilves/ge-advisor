"""Compare identical direct-value fits on standing and managed two-hour outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ml.merchant import fit as merchant
from ml.ranker_refit_build import encode
from ml.resale import labels, model
from ml.roundtrip.fit import sample_weights
from ml.roundtrip.market import digest
from ml.roundtrip.outcomes import HORIZON


def targets(data, folder, reference):
    """Authorize only the same supported, nonoverlapping terms for the two fits."""
    manifest = json.loads((folder / "labels.json").read_bytes())
    pieces = []
    for name in sorted(reference["sources"]["panels"]):
        source = folder / name
        if digest(source) != manifest.get(name):
            raise ValueError("Unregistered label panel")
        pieces.append(pd.read_parquet(source))
    truth = pd.concat(pieces, ignore_index=True)
    prior = data.loc[data.ts % HORIZON == 30].reset_index(drop=True)
    match = ["ts", "item_id", "qty", "bid", "unit_profit", "available"]
    if (
        not prior[match].equals(truth[match])
        or prior.duplicated(["ts", "item_id"]).any()
        or not (prior.ts + HORIZON < reference["fit"]["cutoff"]).all()
        or (prior.available >= reference["fit"]["cutoff"]).any()
    ):
        raise ValueError("Managed and standing tickets or publication clocks differ")
    standing = pd.DataFrame(
        {
            "gain": prior.sold,
            "damage": prior.loss,
            "occupied": prior.hours,
            "pending": prior.pending,
        }
    )
    return prior, {"resting": standing, "repriced": truth[list(model.BOUNDS)]}


def train(prior, truth, lookup, reference):
    x = prior.loc[:, list(model.FIELDS)].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Invalid training matrix")
    weights = sample_weights(prior)
    heads = {}
    for key in model.POLICIES:
        heads[key] = {}
        for name, (low, high) in model.BOUNDS.items():
            y = truth[key][name].to_numpy(dtype=float)
            if len(y) != len(x) or not np.isfinite(y).all() or (y < low).any() or (y > high).any():
                raise ValueError("Invalid resale target")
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
            with threadpool_limits(limits=1):
                learner.fit(x, y, sample_weight=weights)
                trees = encode(learner)
                probe = x[:: max(1, len(x) // 1024)]
                expected = learner.predict(probe)
            np.testing.assert_allclose(
                model.project(trees, probe, name), np.clip(expected, low, high), rtol=1e-12
            )
            heads[key][name] = trees
            print(key, name, len(y), flush=True)
    result = {
        "schema": model.SCHEMA,
        "features": list(model.FIELDS),
        "heads": heads,
        "memory": lookup,
        "sources": reference["sources"],
        "fit": {
            "cutoff": reference["fit"]["cutoff"],
            "horizon": HORIZON,
            "scales": [float(x) for x in labels.SCALES],
            "first_issue": int(prior.ts.min()),
            "last_issue": int(prior.ts.max()),
            "last_receipt": int(prior.available.max()),
            "orders": len(prior),
            "menus": int(prior.ts.nunique()),
            "items": int(prior.item_id.nunique()),
        },
    }
    model.validate(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--panels", nargs=3, action="append", required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON result")
    reference = json.loads(args.reference.read_bytes())
    source = pd.concat(
        list(merchant.samples(args.market, args.panels, reference)), ignore_index=True
    )
    expanded, lookup = merchant.prepare(source, reference)
    del source
    data, truth = targets(expanded, args.labels, reference)
    del expanded
    result = train(data, truth, lookup, reference)
    merchant.save(args.out, result)


if __name__ == "__main__":
    main()
