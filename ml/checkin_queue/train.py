"""Fit two participation scenarios using only completed training pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ge_advisor.engine import checkins
from ml.checkin_exit import sample
from ml.checkin_queue import features as f
from ml.checkin_queue.paths import Archive
from ml.checkin_study import charts
from ml.checkin_study.train import OPTIONS
from ml.exported_trees import raw_score
from ml.ranker_refit_build import encode, write_json
from ml.roundtrip.market import DAY, HOUR, Market, digest

SCHEMA = "checkin-queue-v1"


def load_offers(root, t, b, s, token, training):
    source, receipt = charts.chart_files(root / "charts", t, b, s)
    meta = json.loads(receipt.read_bytes())
    clock = meta["clock"]
    expected = dict(
        engine=digest(Path(checkins.__file__)), tape=token, source=digest(Path(charts.__file__))
    )
    if (
        meta["proof"] != expected
        or meta["sha256"] != digest(source)
        or meta["window"] != [t, b, s]
        or clock["at"] != t
        or clock["last"] >= t + charts.OFFSET
        or clock["catalogue"] >= (sample.CUTOFF if training else t + charts.OFFSET)
        or (not training and (t < sample.CUTOFF or clock["training_catalogue"]))
    ):
        raise ValueError("Chart provenance mismatch")
    offers = [o for o in charts.load(source) if o.recipe == "quartile"]
    return offers, clock["catalogue"], digest(receipt)


def weights(items):
    if not len(items):
        raise ValueError("Empty action table")
    # Each item at one decision has one vote. Repeated quantities cannot add weight.
    return 1.0 / np.bincount(items)[items]


def table(archive, offers, stamp, t, b, s):
    end = t + (b + s) * HOUR + charts.OFFSET
    if t < sample.START or end >= sample.CUTOFF:
        raise ValueError("Incomplete training target")
    history = archive.history(t, b, s, stamp, offers)
    menu = f.Menu.create(offers, history)
    budgets = np.random.default_rng(t + sample.SEED).choice(sample.SIZES, len(offers))
    item, qty = menu.actions(budgets)
    x = f.features(menu, item, qty)
    target = archive.cycle(t, b, s, stamp)
    index = np.array([archive.columns[o.item_id] for o in offers])
    y = f.labels(menu, item, qty, target.data[index[item]])
    data = pd.DataFrame(x, columns=f.FEATURES)
    data[list(f.HEADS)] = y
    data["weight"] = weights(item)
    data["t"] = t
    data["end"] = end
    data["item"] = np.asarray([o.item_id for o in offers])[item]
    return data, dict(history=history.latest, target=target.latest, items=len(set(item)))


def proof():
    return {
        p.name: digest(p)
        for p in (Path(__file__), Path(f.__file__), Path(f.p.__file__), Path(sample.__file__))
    }


def build(market, root, out, *, first=False):
    archive = Archive(Market(market))
    token = digest(market / "manifest.json")
    windows, omitted = sample.supported(archive.early)
    out.mkdir(parents=True, exist_ok=True)
    checks = {}
    hashes = proof()
    for t, b, s in windows[:1] if first else windows:
        name = charts.name(t, b, s)
        file = out / (name + ".parquet")
        meta = file.with_suffix(".json")
        offers, stamp, control = load_offers(root, t, b, s, token, True)
        if not meta.exists():
            frame, times = table(archive, offers, stamp, t, b, s)
            tmp = file.with_suffix(".tmp")
            frame.to_parquet(tmp, index=False)
            tmp.replace(file)
            write_json(
                meta,
                dict(
                    source=control,
                    parameters=hashes,
                    file=digest(file),
                    times=times,
                    rows=len(frame),
                ),
            )
        status = json.loads(meta.read_bytes())
        if (
            status["file"] != digest(file)
            or status["source"] != control
            or status["parameters"] != hashes
            or status["times"]["history"] >= t + charts.OFFSET
            or status["times"]["target"] >= t + (b + s) * HOUR + charts.OFFSET
        ):
            raise ValueError(f"Stale training input for {name}")
        checks[name] = digest(meta)
        print(name, status["rows"], status["times"]["items"], flush=True)
    return checks, omitted


def fit(folder, checks, omitted):
    data = pd.concat(
        [pd.read_parquet(folder / (k + ".parquet")) for k in checks], ignore_index=True
    )
    x = data[list(f.FEATURES)].to_numpy(dtype=float)
    if not np.isfinite(x).all() or int(data.end.max()) >= sample.CUTOFF:
        raise ValueError("Training rows outside the permitted window")
    w = data.weight.to_numpy(dtype=float)
    n = round(w.sum())
    if n < 1 or not np.isclose(n, w.sum()) or np.min(w) <= 0:
        raise ValueError("Invalid weight")
    w = w / w.mean()
    trained = {}
    for k in f.HEADS:
        y = data[k].to_numpy(dtype=float)
        if (
            not np.isfinite(y).all()
            or y.min() < 0
            or y.max() > (1.5 if k.startswith("upside") else 1)
        ):
            raise ValueError("Bad outcome")
        reg = HistGradientBoostingRegressor(**OPTIONS).fit(x, y, sample_weight=w)
        head = encode(reg)
        scores = raw_score(head, x)
        if not np.array_equal(reg.predict(x), scores):
            raise ValueError("Portable scorer produced different predictions")
        trained[k] = head
        print(k, len(scores), float(np.average(y, weights=w)), float(scores.std()), flush=True)
    return dict(
        schema=SCHEMA,
        features=list(f.FEATURES),
        heads=trained,
        fit=dict(
            cutoff=sample.CUTOFF,
            last_target=int(data.end.max()),
            dates=int((data.t // DAY).nunique()),
            windows=len(checks),
            missing=len(omitted),
            pairs=n,
            actions=len(data),
            options=OPTIONS,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("charts_root", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new fit path")
    checks, omitted = build(args.market, args.charts_root, args.cache, first=args.probe)
    if args.probe:
        return
    content = fit(args.cache, checks, omitted)
    args.out.write_text(json.dumps(content, separators=(",", ":"), allow_nan=False) + "\n")
    write_json(
        args.out.with_suffix(".receipt.json"),
        dict(
            market=digest(args.market / "manifest.json"),
            fit=digest(args.out),
            inputs=checks,
            omitted=omitted,
        ),
    )
    print(content["fit"], digest(args.out))


if __name__ == "__main__":
    main()
