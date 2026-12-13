"""Estimate changes in managed outcomes on matched price alternatives."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ml.entry_price import labels, model
from ml.exported_trees import raw_score
from ml.merchant import memory
from ml.merchant.fit import save
from ml.merchant_groups import fit as grouped
from ml.ranker_refit_build import encode
from ml.resale import model as resale
from ml.roundtrip.market import digest
from ml.roundtrip.outcomes import HORIZON


def match(matrix, source, paths, change):
    """Align the altered terms with the exact reference outcome and price."""
    if change not in (-1, 1) or len(source) != len(matrix):
        raise ValueError("Check pricing direction and reference length")
    active = labels.eligible(source.bid, source.unit_profit, change)
    baseline = source.loc[active].reset_index(drop=True)
    paired = paths.loc[paths.change == change].reset_index(drop=True)
    keys = list(labels.KEYS)
    if baseline.empty or not baseline[keys].equals(paired[keys]):
        raise ValueError("Missing or mismatched order terms in the paired sample")
    changes = {}
    for head, (low, high) in resale.BOUNDS.items():
        before = matrix.loc[active, "target_" + head].to_numpy(dtype=float)
        after = paired[head].to_numpy(dtype=float)
        if (
            not np.array_equal(before, baseline[head].to_numpy())
            or not np.isfinite(after).all()
            or (after < low).any()
            or (after > high).any()
        ):
            raise ValueError("Invalid or unmatched outcome for " + head)
        changes[head] = after - before
    return active.to_numpy(), changes


def read_inputs(matrix, reference, labels_root, responses):
    data, meta, base = grouped.read(matrix, reference)
    booked = json.loads((labels_root / "labels.json").read_bytes())
    original, pairs, hashes = [], [], {}
    for name in sorted(base["sources"]["panels"]):
        source_file = labels_root / name
        if digest(source_file) != booked.get(name):
            raise ValueError("Unregistered outcome file")
        original.append(pd.read_parquet(source_file))
        pairs.append(pd.read_parquet(responses / name))
        hashes[name] = digest(responses / name)
    prior = pd.concat(original, ignore_index=True)
    observed = pd.concat(pairs, ignore_index=True)
    cutoff = meta["cutoff"]
    if (
        len(prior) != meta["orders"]
        or prior.duplicated(["ts", "item_id"]).any()
        or not (prior.ts + HORIZON < cutoff).all()
        or not ((prior.ts < prior.available) & (prior.available < cutoff)).all()
        or tuple(observed) != labels.FIELDS
        or not observed.change.isin([-1, 1]).all()
        or observed.duplicated(["ts", "item_id", "change"]).any()
    ):
        raise ValueError("Incomplete, late or duplicated bid evidence")
    return data, prior, observed, hashes, base, meta


def train(data, prior, observed, hashes, base, meta):
    result = dict(
        schema=model.SCHEMA,
        fit=base["fit"],
        features=list(resale.FIELDS),
        reference=meta["reference"],
        matrix=meta["matrix"],
        pairs=hashes,
        heads={},
    )
    for name, direction in labels.CHANGES.items():
        rows, y = match(data, prior, observed, direction)
        x = data.loc[rows, list(resale.FIELDS)].to_numpy(dtype=float)
        weights = data.loc[rows, "weight"].to_numpy(dtype=float)
        result[name] = len(x)
        heads = {}
        with threadpool_limits(limits=1):
            for key, response in y.items():
                learner = HistGradientBoostingRegressor(
                    loss="squared_error",
                    max_iter=85,
                    learning_rate=0.06,
                    max_leaf_nodes=9,
                    min_samples_leaf=150,
                    l2_regularization=1.0,
                    early_stopping=False,
                    random_state=28,
                )
                learner.fit(x, response, sample_weight=weights)
                heads[key] = encode(learner)
                probe = x[:: max(1, len(x) // 1024)]
                np.testing.assert_allclose(
                    raw_score(heads[key], probe), learner.predict(probe), rtol=1e-12, atol=1e-12
                )
                print(name, key, len(x), float(response.mean()), flush=True)
        result["heads"][name] = heads
    model.validate(result)
    return result


def error_check(data, prior, observed, hashes, base, earlier, original):
    """Assess signed changes on subsequent orders with the earlier history frozen."""
    if (
        earlier["fit"]["cutoff"] >= base["fit"]["cutoff"]
        or not earlier["pairs"].items() <= hashes.items()
    ):
        raise ValueError("Expected an earlier fit on a strict subset of the same observations")
    result = {}
    for name, direction in labels.CHANGES.items():
        rows, targets = match(data, prior, observed, direction)
        terms = prior.loc[rows].reset_index(drop=True)
        keep = terms.ts.ge(earlier["fit"]["cutoff"]).to_numpy()
        if not keep.any():
            raise ValueError("No subsequent orders in the check interval")
        terms = terms.loc[keep].reset_index(drop=True)
        public = data.loc[rows, list(resale.FIELDS)].drop(columns=list(memory.FIELDS))
        lookup = memory.lookup(original["memory"], terms.item_id)
        evidence = pd.concat([public.loc[keep].reset_index(drop=True), lookup], axis=1)
        if tuple(evidence) != resale.FIELDS:
            raise ValueError("Training columns are out of sequence")
        x = evidence.to_numpy(dtype=float)
        heads = {}
        for k, y in targets.items():
            predicted = raw_score(earlier["heads"][name][k], x)
            change = y[keep]
            heads[k] = dict(
                unchanged_mse=float(np.mean(change**2)),
                learned_mse=float(np.mean((predicted - change) ** 2)),
                observed_mean=float(change.mean()),
                learned_mean=float(predicted.mean()),
            )
        result[name] = dict(
            orders=len(terms),
            first=int(terms.ts.min()),
            last_receipt=int(terms.available.max()),
            accuracy=heads,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--check-earlier", nargs=3, type=Path, metavar=("MODEL", "BASE", "REPORT"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new model destination")
    bundle = read_inputs(args.matrix, args.reference, args.labels, args.responses)
    if args.check_earlier:
        weights, original, report = args.check_earlier
        if report.exists():
            parser.error("Choose a new test report destination")
        earlier = model.load(weights, original)
        save(report, error_check(*bundle[:-1], *earlier))
    save(args.out, train(*bundle))


if __name__ == "__main__":
    main()
