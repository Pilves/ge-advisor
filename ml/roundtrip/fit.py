"""Train a round-trip model from chronological native quote panels and complete outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ml.ranker_refit_build import encode, write_json
from ml.roundtrip import features, outcomes
from ml.roundtrip.market import DAY, Market, digest, midnight
from ml.roundtrip.model import EMPTY_HOURS, HEADS, SCHEMA, bounds, project
from ml.roundtrip.quotes import path_for, read_day


def examples(market, frame, cutoff, *, execution="cross"):
    """Draw a reproducible stack size before seeing any of the future execution data."""
    frame = frame.loc[frame.ts + outcomes.HORIZON < cutoff].sort_values(["ts", "item_id"])
    maximum = features.capacity(frame)
    frame = frame.loc[maximum >= 2].reset_index(drop=True)
    maximum = maximum[maximum >= 2]
    if not len(frame):
        return None
    # Training spans small test orders through to the engine's full volume cap.
    # Per-ticket assignment is independent of panel order, future labels and wallet size.
    key = frame.ts.to_numpy() // 300 * 1_000_003 + frame.item_id.to_numpy()
    bucket = pd.util.hash_array(key.astype("int64")) % 6
    qty = np.maximum(2, maximum // np.left_shift(1, bucket.astype(int)))
    y = outcomes.label(market, frame, qty, cutoff, execution=execution)
    if y.empty:
        return None
    x = features.design(frame, features.evidence(market, frame), qty)
    data = frame[["ts", "item_id", "bid", "unit_profit"]].assign(qty=qty)
    return pd.concat([data.loc[y.index], y, x.loc[y.index]], axis=1)


def panels(root, market, start, stop, cutoff, execution):
    if start >= stop or stop > cutoff:
        raise ValueError("Training must end at or before the fit cutoff")
    source = json.loads((root / "quotes.json").read_bytes())
    for day in range(start, stop, DAY):
        path = path_for(root, day)
        if source["stride"] not in (300, 600, 900, 1800):
            raise ValueError("Incompatible panel frequency")
        frame = read_day(path, day, source["stride"])
        if frame.empty:
            continue
        # One menu every half-hour, regardless of evaluation frequency.
        rows = examples(market, frame.loc[frame.ts.mod(1800) == 30], cutoff, execution=execution)
        if rows is not None:
            yield path, rows


def sample_weights(prior):
    """Keep clock weights equal. Limit the influence of isolated expensive trades."""
    stake = np.sqrt(prior.bid.to_numpy() * prior.qty.to_numpy())
    weight = np.minimum(stake, np.quantile(stake, 0.95))
    total = pd.Series(weight).groupby(prior.ts.to_numpy()).transform("sum").to_numpy()
    weight = weight / total
    return weight / weight.mean()


def targets(data, execution):
    """Numerator and exposure for each head. Conditional rates weight by the exposure."""
    sold, held, loss, hours = data[["sold", "held", "loss", "hours"]].to_numpy(dtype=float).T
    one = np.ones(len(data))
    arrive, pending, sales = data[["arrive", "pending", "sales"]].to_numpy(dtype=float).T
    bought = sold + held
    if (
        not np.isfinite([arrive, pending, sales]).all()
        or (arrive > 1).any()
        or (bought > arrive + 1e-10).any()
        or (sales > arrive).any()
        or (pending > arrive).any()
        or (sold > sales + 1e-10).any()
        or (held > pending + 1e-10).any()
        or (pending + sales < arrive - 1e-10).any()
        or (hours < EMPTY_HOURS[execution]).any()
    ):
        raise ValueError("Impossible conditional execution target")
    return {
        "arrive": (arrive, one),
        "purchase": (bought, arrive),
        "complete": (sold, bought),
        "inventory": (held, bought),
        "markdown": (loss, held),
        "linger": (hours - EMPTY_HOURS[execution], arrive),
        "pending": (pending, arrive),
        "sales": (sales, arrive),
    }


def train(data, cutoff, *, iterations=110, execution="cross"):
    if execution not in ("cross", "queue") or not data.columns.is_unique:
        raise ValueError("Invalid execution or training schema")
    prior = data.sort_values(["ts", "item_id"]).reset_index(drop=True)
    if (
        prior.empty
        or prior.duplicated(["ts", "item_id"]).any()
        or not (prior.ts + outcomes.HORIZON < cutoff).all()
        or not ((prior.ts < prior.available) & (prior.available < cutoff)).all()
    ):
        raise ValueError("Expected unique mature tickets published before cutoff")
    fields = list(features.FIELDS)
    if set(prior.columns) != {
        *fields,
        "arrive",
        "pending",
        "sales",
        "ts",
        "item_id",
        "bid",
        "qty",
        "unit_profit",
        "sold",
        "held",
        "loss",
        "hours",
        "available",
    }:
        raise ValueError("Expected only the registered features, terms and outcomes")
    x = prior[fields].to_numpy(dtype=float)
    y = prior[["sold", "held", "loss", "hours"]].to_numpy(dtype=float)
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or (y < 0).any()
        or not (prior[["qty", "bid", "unit_profit"]] > 0).all().all()
    ):
        raise ValueError("Invalid training matrix")
    sold, held, loss, hours = y.T
    if (
        (sold + held > 1 + 1e-10).any()
        or (loss > held).any()
        or not ((hours > 0) & (hours <= 2)).all()
    ):
        raise ValueError("Impossible round-trip target")
    weight = sample_weights(prior)
    responses = targets(prior, execution)
    heads = {}
    for name in HEADS:
        numerator, denominator = responses[name]
        selected = denominator > 0
        target = numerator[selected] / denominator[selected]
        w = (weight * denominator)[selected]
        if not len(target) or not np.any(target > 0):
            raise ValueError(f"Too little outcome variation to fit {name}")
        model = HistGradientBoostingRegressor(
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
            model.fit(x[selected], target, sample_weight=w / w.mean())
            heads[name] = encode(model)
            probe = slice(None, None, max(1, len(x) // 1024))
            sample = x[probe]
            expected = model.predict(sample)
        np.testing.assert_allclose(
            project(heads[name], sample, name, execution),
            np.clip(expected, *bounds(name, execution)),
            rtol=1e-12,
        )
        print(f"Fitted {name} on {len(target):,} examples", flush=True)

    profit = prior.unit_profit.to_numpy() * sold - prior.bid.to_numpy() * loss
    counts = prior.assign(win=profit > 0).groupby("item_id").win.agg(["sum", "count"])
    pooled = float(np.mean(profit > 0))
    frequency = (counts["sum"] + 20 * pooled) / (counts["count"] + 20)
    return {
        "schema": SCHEMA,
        "features": fields,
        "heads": heads,
        "frequency": {"0": pooled, **{str(k): float(v) for k, v in frequency.items()}},
        "fit": {
            "cutoff": cutoff,
            "tickets": len(prior),
            "menus": int(prior.ts.nunique()),
            "items": int(prior.item_id.nunique()),
            "first_issue": int(prior.ts.min()),
            "last_issue": int(prior.ts.max()),
            "last_receipt": int(prior.available.max()),
            "iterations": iterations,
            "carry_minutes": 15 if execution == "queue" else 0,
            "weight": "within-menu-capped-root-cost",
            "horizon": outcomes.HORIZON,
            "execution": execution,
            "participation_percent": list(outcomes.CAPTURES) if execution == "cross" else [50, 100],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument(
        "--panels", nargs=3, metavar=("PATH", "START", "STOP"), action="append", required=True
    )
    parser.add_argument("--cutoff", type=midnight, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execution", choices=["cross", "queue"], default="queue")
    parser.add_argument("--iterations", type=int, default=110)
    args = parser.parse_args()
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("Choose a fresh JSON destination")
    market = Market(args.market)
    signature = digest(args.market / "manifest.json")
    rows, sources = [], {}
    for folder, start, stop in args.panels:
        root = Path(folder)
        if json.loads((root / "quotes.json").read_text())["market"] != signature:
            parser.error("Panel market does not match the label source")
        for path, day in panels(
            root, market, midnight(start), midnight(stop), args.cutoff, args.execution
        ):
            rows.append(day)
            sources[path.name] = digest(path)
            print(f"{path.name}: {len(day):,} usable orders", flush=True)
    if not rows:
        parser.error("No supported training rows")
    data = pd.concat(rows, ignore_index=True)
    del rows
    result = train(data, args.cutoff, execution=args.execution, iterations=args.iterations)
    result["sources"] = {"market": signature, "panels": sources}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
