"""Fit feature ablations on the original round-trip tickets and publication dates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ml.merchant import memory, model, signals
from ml.ranker_refit_build import encode
from ml.roundtrip import fit, outcomes
from ml.roundtrip.market import Market, digest, midnight
from ml.roundtrip.model import HEADS, bounds, project
from ml.roundtrip.model import validate as validate_reference


def samples(tape, roots, reference):
    """Recreate the exact sample of a pinned queue fit with chart evidence appended."""
    validate_reference(reference)
    signature = digest(tape / "manifest.json")
    if signature != reference["sources"]["market"]:
        raise ValueError("Different market than the reference")
    market = Market(tape)
    sources = {}
    cutoff = reference["fit"]["cutoff"]
    for folder, start, stop in roots:
        root = Path(folder)
        if json.loads((root / "quotes.json").read_bytes())["market"] != signature:
            raise ValueError("Wrong market for quote panel")
        for path, data in fit.panels(
            root, market, midnight(start), midnight(stop), cutoff, "queue"
        ):
            checksum = digest(path)
            if path.name in sources or reference["sources"]["panels"].get(path.name) != checksum:
                raise ValueError("Unregistered or duplicate training day")
            sources[path.name] = checksum
            terms = pd.read_parquet(path, columns=["ts", "item_id", "ask"])
            frame = data.merge(terms, how="left", on=["ts", "item_id"], validate="one_to_one")
            blocks = []
            for _, block in frame.groupby(frame.ts // 21600):
                chart = signals.evidence(market, block)
                blocks.append(signals.design(chart, block.qty.to_numpy()))
            yield pd.concat(
                [data.reset_index(drop=True), pd.concat(blocks, ignore_index=True)], axis=1
            )
            print(path.name, len(data), flush=True)
    if sources != reference["sources"]["panels"]:
        raise ValueError("Missing training panels")


def prepare(data, reference):
    """Reject partial samples, ambiguous columns, impossible labels and late receipts."""
    validate_reference(reference)
    meta = reference["fit"]
    if data.empty or not data.columns.is_unique:
        raise ValueError("Empty or ambiguous training matrix")
    data = data.sort_values(["ts", "item_id"]).reset_index(drop=True)
    if (
        meta["execution"] != "queue"
        or len(data) != meta["tickets"]
        or data.ts.nunique() != meta["menus"]
        or data.item_id.nunique() != meta["items"]
        or data.ts.min() != meta["first_issue"]
        or data.ts.max() != meta["last_issue"]
        or data.available.max() != meta["last_receipt"]
        or data.duplicated(["ts", "item_id"]).any()
        or not ((data.ts < data.available) & (data.available < meta["cutoff"])).all()
        or not (data.ts + outcomes.HORIZON < meta["cutoff"]).all()
        or not (data[["bid", "unit_profit", "qty"]] > 0).all().all()
        or not np.isfinite(data.to_numpy(dtype=float)).all()
        or (data[["arrive", "pending", "sales", "sold", "held", "loss"]] < 0).any().any()
        or (data.loss > data.held).any()
        or (data.hours > 2).any()
    ):
        raise ValueError("Mismatched or immature training examples")
    prior, lookup = memory.chronological(data, meta["cutoff"])
    return pd.concat([data, prior], axis=1), lookup


def train(data, lookup, reference, variant):
    """Hold weights, random seed, tree complexity and all eight targets constant."""
    fields = reference["features"] if variant == "control" else list(model.fields(variant))
    x = data[fields].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite feature matrix")
    iterations = reference["fit"]["iterations"]
    weight = fit.sample_weights(data)
    responses = fit.targets(data, "queue")
    heads = {}
    for name in HEADS:
        numerator, denominator = responses[name]
        use = denominator > 0
        target = numerator[use] / denominator[use]
        w = (weight * denominator)[use]
        learner = HistGradientBoostingRegressor(
            loss="squared_error" if name == "linger" else "poisson",
            max_iter=iterations,
            learning_rate=0.075,
            max_leaf_nodes=15,
            min_samples_leaf=180,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=28,
        )
        with threadpool_limits(limits=1):
            learner.fit(x[use], target, sample_weight=w / w.mean())
            heads[name] = encode(learner)
            probe = x[:: max(1, len(x) // 1024)]
            expected = learner.predict(probe)
        np.testing.assert_allclose(
            project(heads[name], probe, name, "queue"),
            np.clip(expected, *bounds(name, "queue")),
            rtol=1e-12,
        )
        if variant == "control" and heads[name] != reference["heads"][name]:
            raise ValueError(f"{name} did not reproduce the original model")
        print(variant, name, len(target), flush=True)
    if variant == "control":
        return reference
    result = {
        "schema": model.SCHEMA,
        "variant": variant,
        "fit": reference["fit"],
        "features": fields,
        "heads": heads,
        "memory": {} if variant == "charts" else lookup,
        "sources": reference["sources"],
    }
    model.validate(result)
    return result


def save(path, built):
    content = json.dumps(built, allow_nan=False, sort_keys=True, separators=(",", ":"))
    with path.open("x") as stream:
        stream.write(content + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--panels", nargs=3, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check-control", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    reference = json.loads(args.reference.read_bytes())
    pieces = list(samples(args.market, args.panels, reference))
    data = pd.concat(pieces, ignore_index=True)
    del pieces
    data, lookup = prepare(data, reference)
    if args.check_control:
        train(data, lookup, reference, "control")
    for variant in model.VARIANTS:
        result = train(data, lookup, reference, variant)
        save(args.out / f"{variant}.json", result)


if __name__ == "__main__":
    main()
