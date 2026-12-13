"""Fit forecasts only on full, closed pairs of twelve-hour visits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ml.checkin_exit import sample
from ml.checkin_queue import train as queue
from ml.checkin_queue.paths import Archive
from ml.checkin_study.charts import OFFSET
from ml.checkin_turnover import features as f
from ml.exported_trees import raw_score
from ml.ranker_refit_build import encode, write_json
from ml.roundtrip.market import DAY, Market, digest

SCHEMA = "checkin-turnover-v1"
OPTIONS = dict(
    max_iter=96,
    max_leaf_nodes=15,
    min_samples_leaf=160,
    learning_rate=0.055,
    l2_regularization=1.5,
    random_state=28,
    early_stopping=False,
)


def dependencies():
    return {
        p.name if p.name != "features.py" else p.parent.name: p_hash
        for p, p_hash in [
            (Path(module.__file__), digest(Path(module.__file__)))
            for module in (f, f.base, f.paths, sample)
        ]
    } | {"fit": digest(Path(__file__))}


def frame(archive, offers, t, stamp):
    end = t + DAY + OFFSET
    if t < sample.START or end >= sample.CUTOFF or stamp >= sample.CUTOFF:
        raise ValueError("Unclosed label or future item list")
    snapshot = f.Snapshot.create(archive, t, offers, stamp)
    stakes = np.random.default_rng(t + sample.SEED).choice(sample.SIZES, len(offers))
    item, qty = snapshot.menu.actions(stakes)
    x = f.design(snapshot, item, qty)
    future = archive.cycle(t, 12, 12, stamp)
    if future.latest >= end:
        raise ValueError("Receipt past settlement")
    y = f.targets(snapshot, item, qty, future)
    data = pd.DataFrame(x.features, columns=f.COLUMNS)
    data[list(f.HEADS)] = y
    data["item"] = np.tile(snapshot.items[item], 2)
    data["weight"] = np.tile(queue.weights(item) / 2, 2)
    data["t"] = t
    data["end"] = end
    return data, dict(history=snapshot.latest, target=future.latest, catalogue=stamp)


def build(market, root, folder):
    token = digest(market / "manifest.json")
    archive = Archive(Market(market))
    windows, missing = sample.supported(archive.early)
    deps = dependencies()
    folder.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for t, b, s in windows:
        if (b, s) != (12, 12):
            continue
        offers, stamp, proof = queue.load_offers(root, t, 12, 12, token, True)
        path = folder / f"{t}.parquet"
        meta = path.with_suffix(".json")
        if not meta.exists():
            data, timing = frame(archive, offers, t, stamp)
            tmp = path.with_suffix(".tmp")
            data.to_parquet(tmp, index=False)
            tmp.replace(path)
            write_json(
                meta,
                dict(
                    receipt=proof,
                    times=timing,
                    source=deps,
                    file=digest(path),
                    orders=len(data),
                    items=len(offers),
                ),
            )
        record = json.loads(meta.read_bytes())
        times = record["times"]
        if (
            record["source"] != deps
            or record["file"] != digest(path)
            or record["receipt"] != proof
            or times["history"] >= t + OFFSET
            or times["target"] >= t + DAY + OFFSET
            or times["catalogue"] >= sample.CUTOFF
            or t + DAY + OFFSET >= sample.CUTOFF
        ):
            raise ValueError("Changed decision data")
        inputs[str(t)] = digest(meta)
        print(t, len(offers), record["orders"], flush=True)
    return dict(
        market=token, sources=inputs, omitted=[r for r in missing if r[1:3] == [12, 12]], code=deps
    )


def fit(folder, receipt):
    frame = pd.concat(
        [pd.read_parquet(folder / f"{t}.parquet") for t in sorted(map(int, receipt["sources"]))],
        ignore_index=True,
    )
    if (
        frame.empty
        or int(frame.end.max()) >= sample.CUTOFF
        or not np.array_equal(frame.t.to_numpy() + DAY + OFFSET, frame.end.to_numpy())
        or not np.allclose(frame.groupby(["t", "item"]).weight.sum().to_numpy(), 1)
        or not np.isfinite(frame.to_numpy()).all()
    ):
        raise ValueError("Invalid training panel")
    weights = frame.weight.to_numpy(dtype=float)
    x = frame[list(f.COLUMNS)].to_numpy(dtype=float)
    heads = {}
    for name in f.HEADS:
        y = frame[name].to_numpy(dtype=float)
        reg = HistGradientBoostingRegressor(**OPTIONS).fit(
            x, y, sample_weight=weights / weights.mean()
        )
        heads[name] = encode(reg)
        if not np.array_equal(reg.predict(x), raw_score(heads[name], x)):
            raise ValueError("Exported tree mismatch")
        print(name, len(y), float(np.average(y, weights=weights)), flush=True)
    return dict(
        schema=SCHEMA,
        features=list(f.COLUMNS),
        heads=heads,
        fit=dict(
            cutoff=sample.CUTOFF,
            last_target=int(frame.end.max()),
            options=OPTIONS,
            rows=len(x),
            pairs=round(weights.sum()),
            clocks=int(frame.t.nunique()),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("market", "root", "folder", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".receipt.json").exists():
        parser.error("Choose an unused path")
    proof = build(args.market, args.root, args.folder)
    model = fit(args.folder, proof)
    write_json(args.output, model)
    proof["model"] = digest(args.output)
    write_json(args.output.with_suffix(".receipt.json"), proof)
    print(model["fit"], len(proof["omitted"]), proof["model"])


if __name__ == "__main__":
    main()
