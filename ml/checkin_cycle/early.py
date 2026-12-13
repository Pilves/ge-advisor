"""Refit the existing three heads with a shorter October target horizon."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ge_advisor.engine import checkins, visit_rank
from ml.checkin_study import charts, train
from ml.exported_trees import raw_score
from ml.ranker_refit_build import encode, write_json
from ml.roundtrip.market import DAY, HOUR, digest, midnight

CUT = midnight("2026-10-25")
STARTS = tuple(CUT + 8 * HOUR + d * DAY for d in range(4))
MISSING = midnight("2026-11-17") + 8 * HOUR
FIRST_CATALOGUE = 1794907639


def windows():
    return sorted(
        {
            (t, b, s)
            for layout in ("twice", "lunch")
            for t, b, s in charts.schedule(train.START, CUT, layout)
            if t + HOUR * (b + s) + charts.OFFSET < CUT
        }
    )


def dataset(root, market_hash):
    prior = json.loads((root / "pair.receipt.json").read_bytes())
    proofs = {
        "engine": digest(Path(checkins.__file__)),
        "train": digest(Path(train.__file__)),
        "execution": digest(Path(train.__file__).with_name("tape.py")),
    }
    if prior["market"] != market_hash or prior["requirements"] != digest(Path(charts.__file__)):
        raise ValueError("Unexpected chart or market source")
    checks = {}
    frames = []
    for t, b, s in windows():
        end = t + HOUR * (b + s) + charts.OFFSET
        name = charts.name(t, b, s)
        f, meta = charts.chart_files(root / "training", t, b, s)
        menu, evidence = charts.chart_files(root / "charts", t, b, s)
        stamp = json.loads(evidence.read_bytes())
        if (
            prior["examples"][name] != digest(meta)
            or json.loads(meta.read_bytes())
            != dict(source=digest(evidence), algorithm=proofs, data=digest(f))
            or stamp["proof"]
            != dict(engine=proofs["engine"], tape=market_hash, source=prior["requirements"])
            or stamp["sha256"] != digest(menu)
            or stamp["window"] != [t, b, s]
            or stamp["clock"]["at"] != t
            or not stamp["clock"]["training_catalogue"]
            or stamp["clock"]["catalogue"] != FIRST_CATALOGUE
            or stamp["clock"]["last"] >= t + charts.OFFSET
        ):
            raise ValueError("Training source mismatch", name)
        data = pd.read_parquet(f)
        if data.empty or not (data.t == t).all() or not (data.end == end).all() or end >= CUT:
            raise ValueError("Dates exceed the historical cutoff")
        frames.append(data)
        checks[name] = prior["examples"][name]
    return pd.concat(frames, ignore_index=True), checks


def train_model(data):
    coordinates = data[list(checkins.FEATURES)].to_numpy(dtype=float)
    y = data[list(train.HEADS)].to_numpy(dtype=float)
    if (
        not np.isfinite(coordinates).all()
        or not np.isfinite(y).all()
        or not (data.t < data.end).all()
        or not (data.end < CUT).all()
        or not (data.t >= train.START).all()
    ):
        raise ValueError("Non-finite or incomplete training records")
    heads = {}
    for j, k in enumerate(train.HEADS):
        reg = HistGradientBoostingRegressor(**train.OPTIONS).fit(coordinates, y[:, j])
        heads[k] = encode(reg)
        if not np.array_equal(reg.predict(coordinates), raw_score(heads[k], coordinates)):
            raise ValueError("The exported scores do not match the fitted regressor")
        print(k, len(coordinates), float(y[:, j].mean()), flush=True)
    model = dict(
        schema=visit_rank.SCHEMA,
        heads=heads,
        features=list(checkins.FEATURES),
        fit=dict(
            cutoff=CUT,
            last_target=int(data.end.max()),
            dates=int((data.t // DAY).nunique()),
            windows=len(windows()),
            examples=len(data),
            options=train.OPTIONS,
        ),
    )
    visit_rank.validate(model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("market", "root", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    p = args.out
    meta = p.with_suffix(".receipt.json")
    if p.exists() or meta.exists():
        parser.error("Use an unused research output")
    token = digest(args.market / "manifest.json")
    data, checks = dataset(args.root, token)
    model = train_model(data)
    write_json(p, model)
    write_json(
        meta,
        dict(
            fit=model["fit"],
            model=digest(p),
            market=token,
            examples=checks,
            retrospective_catalogue=FIRST_CATALOGUE,
            source=digest(Path(__file__)),
        ),
    )
    print(model["fit"], digest(p), flush=True)


if __name__ == "__main__":
    main()
