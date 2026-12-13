"""Fit the four repriced targets again, keeping all settings except the cutoff fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ml.merchant.fit import save
from ml.merchant_groups import fit as grouped
from ml.merchant_training.fit import labels
from ml.ranker_refit_build import encode
from ml.resale import model
from ml.roundtrip.fit import sample_weights
from ml.roundtrip.market import DAY, digest
from ml.roundtrip.outcomes import HORIZON

SCHEMA = "repriced-refresh-v1"


def train(data, truth):
    x = data.loc[:, list(model.FIELDS)].to_numpy(dtype=float)
    if len(x) != len(truth) or not np.isfinite(x).all():
        raise ValueError("Invalid training rows")
    weights = sample_weights(truth)
    heads = {}
    with threadpool_limits(limits=1):
        for name, (low, high) in model.BOUNDS.items():
            y = truth[name].to_numpy(dtype=float)
            if not np.isfinite(y).all() or (y < low).any() or (y > high).any():
                raise ValueError("Invalid " + name)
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
            learner.fit(x, y, sample_weight=weights)
            head = encode(learner)
            if len(head["trees"]) != 110:
                raise ValueError("Unexpected number of rounds")
            probe = x[:: max(1, len(x) // 1024)]
            np.testing.assert_allclose(
                model.project(head, probe, name),
                np.clip(learner.predict(probe), low, high),
                rtol=1e-12,
                atol=1e-12,
            )
            heads[name] = head
            print(name, len(x), flush=True)
    return heads


def assemble(x, targets, original, cutoff, table, provenance):
    """Use a strict issue, receipt and horizon embargo, even on the last included date."""
    earlier = original["fit"]["cutoff"]
    new = targets.ts >= earlier
    if (
        not earlier < cutoff
        or cutoff % DAY
        or len(targets) != len(x)
        or not targets.ts.is_monotonic_increasing
        or targets.duplicated(["ts", "item_id"]).any()
        or not new.any()
        or (~new).sum() != original["fit"]["orders"]
        or not (targets.ts % HORIZON == 30).all()
        or (targets.ts + HORIZON >= cutoff).any()
        or not ((targets.ts < targets.available) & (targets.available < cutoff)).all()
        or not table
    ):
        raise ValueError("Incompatible training sample or chronology")
    print("Validated", len(targets), "orders with", int(new.sum()), "new", flush=True)
    return dict(
        schema=SCHEMA,
        features=list(model.FIELDS),
        provenance=provenance,
        memory=table,
        heads=train(x, targets),
        fit=dict(
            cutoff=cutoff,
            previous=earlier,
            orders=len(targets),
            new=int(new.sum()),
            dates=int((targets.ts // DAY).nunique()),
            menus=int(targets.ts.nunique()),
            first_issue=int(targets.ts.min()),
            last_issue=int(targets.ts.max()),
            last_receipt=int(targets.available.max()),
            items=int(targets.item_id.nunique()),
            scales=original["fit"]["scales"],
            horizon=HORIZON,
        ),
    )


def refresh(matrix, training_labels, reference, extra, history):
    old, meta, original = grouped.read(matrix, reference)
    initial = labels(training_labels, original, old)
    added = pd.read_parquet(extra)
    extension = json.loads(extra.with_suffix(".json").read_bytes())
    archive = json.loads(history.read_bytes())
    cutoff = extension["cutoff"]
    lookup = archive["windows"][str(cutoff)]
    if (
        digest(extra) != extension["matrix"]
        or digest(history) != extension["history"]
        or meta["reference"] != extension["reference"]
        or original["fit"]["cutoff"] != extension["start"]
        or extension["orders"] != len(added)
        or not lookup["last_issue"] < lookup["last_receipt"] < lookup["as_of"] == cutoff
        or archive["market"] != original["sources"]["market"]
    ):
        raise ValueError("Incompatible training data or terminal table")
    new = added.filter(regex="^outcome_").rename(columns=lambda c: c.removeprefix("outcome_"))
    if tuple(new) != tuple(initial) or (new.ts < extension["start"]).any():
        raise ValueError("Invalid added targets or changed dates")
    columns = list(model.FIELDS)
    data = pd.concat([old[columns], added[columns]], ignore_index=True)
    targets = pd.concat([initial, new], ignore_index=True)
    proof = dict(**extension, previous_matrix=meta["matrix"])
    return assemble(data, targets, original, cutoff, lookup["memory"], proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("matrix", "labels", "reference", "extra", "history", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = refresh(args.matrix, args.labels, args.reference, args.extra, args.history)
    save(args.out, result)
    print(result["fit"], digest(args.out))
