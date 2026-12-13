"""Fit monotone probability and markdown estimates for held positions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ml.checkin_exit import book, sample
from ml.checkin_study import charts
from ml.exported_trees import raw_score
from ml.ranker_refit_build import encode, write_json
from ml.roundtrip.market import HOUR, Market, digest

OPTIONS = dict(
    max_iter=160,
    learning_rate=0.05,
    max_leaf_nodes=15,
    min_samples_leaf=200,
    l2_regularization=1,
    early_stopping=False,
    random_state=sample.SEED,
)
SIGNS = {"sold": -1, "loss": 1}
SCHEMA = "checkin-sale-v1"


def validate_panel(data):
    """Check all price ladders. Repeated holdings are allowed only as separate examples."""
    if (
        tuple(data.columns) != sample.COLUMNS
        or not len(data)
        or not np.isfinite(data.to_numpy()).all()
    ):
        raise ValueError("Incomplete sale input")
    if not ((data.t < data.listing) & (data.listing < data.end) & (data.end < sample.CUTOFF)).all():
        raise ValueError("Training horizon exceeds its cutoff")
    if not (
        data.sold.between(0, 1) & data.loss.between(0, 1) & (data.sold + data.loss <= 1 + 1e-12)
    ).all():
        raise ValueError("Invalid sale outcome")
    same = (
        (np.diff(data.position.to_numpy()) == 0)
        & (np.diff(data.t.to_numpy()) == 0)
        & (np.diff(data.end.to_numpy()) == 0)
    )
    if (np.diff(data.price.to_numpy())[same] <= 0).any():
        raise ValueError("Unsorted price ladder")
    if (np.diff(data.sold.to_numpy())[same] > 1e-12).any() or (
        np.diff(data.loss.to_numpy())[same] < -1e-12
    ).any():
        raise ValueError("Incorrect sale target direction")
    for col, direction in zip(book.FEATURES, book.DIRECTION, strict=True):
        changes = np.diff(data[col].to_numpy())[same]
        if (changes * direction < 0).any() or (not direction and changes.any()):
            raise ValueError(f"Unexpected price dependence in {col}")
    return same


def assemble(market, folder):
    checks = hashlib.sha256()
    expected = sample.proof(market)
    frames = []
    positions = fallback = last = 0
    keep, missing = sample.supported(Market(market))
    for t, b, s in keep:
        path, source = charts.chart_files(folder, t, b, s)
        meta = json.loads(source.read_bytes())
        inputs, stats = meta["inputs"], meta["stats"]
        if (
            inputs["window"] != [t, b, s]
            or any(inputs[k] != v for k, v in expected.items())
            or meta["sha256"] != digest(path)
            or not 0 < inputs["clock"]["catalogue"] < sample.CUTOFF
            or inputs["clock"]["last"] >= t + charts.OFFSET
            or stats["listing"] != t + b * HOUR
            or not 0 < stats["latest"] < stats["listing"] + charts.OFFSET
            or stats["end"] != t + (b + s) * HOUR + charts.OFFSET
            or stats["end"] >= sample.CUTOFF
        ):
            raise ValueError(f"Invalid panel or source for {t}")
        frame = pd.read_parquet(path)
        if not (
            len(frame) == stats["rows"]
            and frame.t.eq(t).all()
            and frame.end.eq(stats["end"]).all()
            and frame.listing.eq(stats["listing"]).all()
            and frame.position.nunique() == stats["positions"]
            and np.allclose(
                frame.groupby("position").weight.sum().to_numpy(), 1, rtol=0, atol=1e-12
            )
        ):
            raise ValueError("Price ladders changed")
        checks.update(bytes.fromhex(digest(source)))
        positions += stats["positions"]
        fallback += int(inputs["clock"]["training_catalogue"])
        last = max(last, stats["latest"])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), dict(
        panels=checks.hexdigest(),
        missing=missing,
        positions=positions,
        windows=len(frames),
        last_input=last,
        training_catalogue=fallback,
    )


def fit(data, metadata):
    same = validate_panel(data)
    x = data[list(book.FEATURES)].to_numpy(dtype=float)
    weights = data.weight.to_numpy(dtype=float)
    heads = {}
    print(len(data), metadata, flush=True)
    for name, direction in SIGNS.items():
        constraint = [direction * d for d in book.DIRECTION]
        reg = HistGradientBoostingRegressor(**OPTIONS, monotonic_cst=constraint)
        reg.fit(x, data[name].to_numpy(dtype=float), sample_weight=weights)
        head = encode(reg)
        scores = raw_score(head, x)
        if not np.array_equal(reg.predict(x), scores):
            raise ValueError("Portable predictor and fitted estimator disagree")
        if (np.diff(scores)[same] * direction < -1e-10).any():
            raise ValueError("Predictions violate ladder direction")
        price_splits = sum(
            bool(book.DIRECTION[node[0]])
            for tree in head["trees"]
            for node in tree
            if len(node) > 1
        )
        if not price_splits:
            raise ValueError("No price splits in the learned price decision")
        print(name, len(head["trees"]), price_splits, "price splits", flush=True)
        heads[name] = head
    return dict(
        schema=SCHEMA,
        heads=heads,
        features=list(book.FEATURES),
        fit=dict(
            metadata,
            options=OPTIONS,
            cutoff=sample.CUTOFF,
            rows=len(data),
            last_target=int(data.end.max()),
            directions=list(book.DIRECTION),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("market", "folder", "output"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    model = fit(*assemble(args.market, args.folder))
    write_json(args.output, model)
    print(digest(args.output), flush=True)


if __name__ == "__main__":
    main()
