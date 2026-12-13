"""Refit the three conditional fractions strictly before a UTC boundary."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ml.exported_trees import raw_score
from ml.overnight import model, outcomes
from ml.overnight.menu import INPUTS, START, menu
from ml.ranker_refit_build import encode
from ml.roundtrip.market import DAY, Market, digest, midnight


def targets(labels):
    unit = np.ones(len(labels))
    bought, held, damage = (labels[k].to_numpy() for k in ("purchased", "leftover", "damage"))
    for name, numerator, exposure in zip(
        model.HEADS, (bought, held, damage), (unit, bought, held), strict=True
    ):
        if (numerator < 0).any() or (numerator > exposure + 1e-12).any():
            raise ValueError("Inconsistent conditional exposure")
        selected = exposure > 0
        yield name, selected, numerator[selected] / exposure[selected], exposure[selected]


def fit_heads(frame, labels):
    x = frame[list(INPUTS)].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not labels.index.equals(frame.index):
        raise ValueError("Invalid training rows")
    heads = {}
    with threadpool_limits(limits=1):
        for name, keep, y, weight in targets(labels):
            est = HistGradientBoostingRegressor(
                loss="poisson",
                max_iter=75,
                max_leaf_nodes=9,
                learning_rate=0.06,
                min_samples_leaf=80,
                l2_regularization=1,
                random_state=28,
                early_stopping=False,
            )
            est.fit(x[keep], y, sample_weight=weight)
            heads[name] = encode(est)
            portable = np.exp(raw_score(heads[name], x))
            np.testing.assert_allclose(est.predict(x), portable, rtol=1e-11, atol=1e-12)
    return heads


def examples(market, start, cutoff):
    frames, labels, used, skipped = [], [], [], []
    if not market.meta["reconstruct_before"] < cutoff <= market.stop:
        raise ValueError("Training must finish after reconstructed history and within the archive")
    for at in range(start + START, cutoff - outcomes.HORIZON - 30, DAY):
        _, complete, info = outcomes.window(market, at)
        if not complete.all():
            skipped.append(dict(at=at, available=info["available"]))
            continue
        frame, past = menu(market, at)
        if past["catalogue"] >= cutoff or past["latest"] >= at:
            raise ValueError("Late catalogue or feature receipt")
        frame = frame.drop_duplicates(["capital", "item_id", "bid"]).reset_index(drop=True)
        result, stats = outcomes.labels(market, at, frame, cutoff)
        if result is None:
            skipped.append(dict(at=at, available=stats["available"]))
            continue
        frames.append(frame)
        labels.append(result)
        used.append(dict(at=at, rows=len(frame), **past, **stats))
        print(at, len(frame), flush=True)
    if len(used) < 14:
        raise ValueError("Need at least fourteen complete nights")
    return pd.concat(frames, ignore_index=True), pd.concat(labels, ignore_index=True), used, skipped


def train(market, start, cutoff, source):
    frame, labels, used, skipped = examples(market, start, cutoff)
    metadata = dict(
        archive=source,
        cutoff=cutoff,
        start=start,
        captures=list(outcomes.TRAIN),
        last_issue=used[-1]["at"],
        last_receipt=max(row["last_receipt"] for row in used),
        last_catalogue=max(row["catalogue"] for row in used),
        observations=len(frame),
        nights=used,
        skipped=skipped,
        reconstructed_before=market.meta["reconstruct_before"],
    )
    fitted = dict(
        schema=model.SCHEMA, features=list(INPUTS), fit=metadata, heads=fit_heads(frame, labels)
    )
    model.validate(fitted)
    return fitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=midnight, default=midnight("2026-10-16"))
    parser.add_argument("--cutoff", type=midnight, required=True)
    args = parser.parse_args()
    fitted = train(
        Market(args.archive), args.start, args.cutoff, digest(args.archive / "manifest.json")
    )
    with args.out.open("x") as stream:
        json.dump(fitted, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
