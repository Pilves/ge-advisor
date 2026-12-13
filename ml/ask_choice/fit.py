"""Fit paired changes under identical bids, public volumes and tax rules."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ml.ask_choice import response
from ml.ranker_refit_build import encode
from ml.roundtrip import advise, fit, outcomes
from ml.roundtrip.market import Market, digest, midnight

EXPOSURE = {"units": "held", "loss": "loss", "time": "hours"}


def targets(before, after):
    """Learn a recovery rate only on orders with something to recover."""
    if (
        not before.index.equals(after.index)
        or any(not before[k].equals(after[k]) for k in ("available", "arrive"))
        or not np.allclose(before.sold + before.held, after.sold + after.held, rtol=0, atol=1e-12)
    ):
        raise ValueError("Both prices must face the same purchases and receipts")
    result = {}
    for head, col in EXPOSURE.items():
        old = before[col].to_numpy() - (response.EMPTY if head == "time" else 0)
        new = after[col].to_numpy() - (response.EMPTY if head == "time" else 0)
        if not np.isfinite([old, new]).all() or (new < 0).any() or (new > old + 1e-12).any():
            raise ValueError("Lowering an ask cannot reduce sales or delay an exit on a fixed path")
        result[head] = np.maximum(0, old - new)
        result[head + "_base"] = old
    return pd.DataFrame(result)


def examples(market, frame, cutoff):
    """Relabel the exact same size on each fully observed original path."""
    f = frame.loc[frame.unit_profit > 1].reset_index(drop=True)
    if f.empty:
        return None
    alt, kept = response.alternative(f)
    other = f.assign(ask=alt, unit_profit=kept)
    outcome = outcomes.label(market, other, f.qty.to_numpy(), cutoff, execution="cross")
    if len(outcome) != len(f):
        raise ValueError("Incomplete paired support")
    x = response.design(market, f)
    y = targets(f, outcome)
    return pd.concat([f[["ts", "item_id", "qty", "bid", "available"]], x, y], axis=1)


def samples(tape, roots, reference):
    market = Market(tape)
    signature = digest(tape / "manifest.json")
    if reference["sources"]["market"] != signature or reference["fit"]["execution"] != "cross":
        raise ValueError("Use the passive training archive")
    sources = {}
    pieces = []
    count = 0
    cutoff = reference["fit"]["cutoff"]
    for folder, start, stop in roots:
        root = Path(folder)
        if json.loads((root / "quotes.json").read_bytes())["market"] != signature:
            raise ValueError("Source archive mismatch")
        for path, baseline in fit.panels(
            root, market, midnight(start), midnight(stop), cutoff, "cross"
        ):
            sha = digest(path)
            if path.name in sources or sha != reference["sources"]["panels"].get(path.name):
                raise ValueError("Duplicate or incompatible panel")
            sources[path.name] = sha
            terms = pd.read_parquet(path, columns=["ts", "item_id", "ask", "buy_limit"])
            full = baseline.merge(terms, on=["ts", "item_id"], how="left", validate="one_to_one")
            rows = examples(market, full, cutoff)
            if rows is not None:
                pieces.append(rows)
            count += len(full)
            print(path.name, len(full), 0 if rows is None else len(rows), flush=True)
    if sources != reference["sources"]["panels"] or count != reference["fit"]["tickets"]:
        raise ValueError("Partial fit")
    return (
        pd.concat(pieces, ignore_index=True).sort_values(["ts", "item_id"]).reset_index(drop=True)
    )


def train(data, reference):
    contract = reference["fit"]
    if (
        data.empty
        or data.duplicated(["ts", "item_id"]).any()
        or not ((data.ts < data.available) & (data.available < contract["cutoff"])).all()
        or not (data.ts + outcomes.HORIZON < contract["cutoff"]).all()
        or not np.isfinite(data.to_numpy(dtype=float)).all()
        or (data[["qty", "bid"]] <= 0).any().any()
    ):
        raise ValueError("Invalid training examples")
    x = data[list(response.FIELDS)].to_numpy(dtype=float)
    weights = fit.sample_weights(data)
    heads = {}
    counts = {}
    for key in response.FRACTIONS:
        denom = data[key + "_base"].to_numpy()
        chosen = denom > 0
        z = data[key].to_numpy()[chosen] / denom[chosen]
        if not chosen.any() or not (z > 0).any() or (z < 0).any() or (z > 1).any():
            raise ValueError("Invalid exposure fractions")
        w = weights[chosen] * denom[chosen]
        reg = HistGradientBoostingRegressor(
            loss="poisson",
            max_iter=contract["iterations"],
            learning_rate=0.075,
            max_leaf_nodes=15,
            min_samples_leaf=180,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=28,
        )
        with threadpool_limits(limits=1):
            reg.fit(x[chosen], z, sample_weight=w / w.mean())
            heads[key] = encode(reg)
            probe = x[:: max(1, len(x) // 1024)]
            expected = reg.predict(probe)
        np.testing.assert_allclose(
            np.exp(response.raw_score(heads[key], probe)), expected, rtol=1e-12, atol=1e-14
        )
        counts[key] = int(chosen.sum())
        print(key, counts[key], flush=True)
    keep = ("execution", "tickets", "cutoff", "horizon", "participation_percent", "iterations")
    meta = {k: contract[k] for k in keep}
    meta.update(
        eligible=len(data),
        items=int(data.item_id.nunique()),
        menus=int(data.ts.nunique()),
        support=counts,
        first_issue=int(data.ts.min()),
        last_issue=int(data.ts.max()),
        last_receipt=int(data.available.max()),
    )
    model = dict(
        schema=response.SCHEMA,
        features=list(response.FIELDS),
        reference=response.REFERENCE,
        fit=meta,
        heads=heads,
        sources=reference["sources"],
    )
    response.validate(model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--panels", nargs=3, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("Choose a fresh JSON destination")
    baseline, _ = advise.load(passive=True)
    data = samples(args.market, args.panels, baseline)
    model = train(data, baseline)
    with args.out.open("x") as f:
        json.dump(model, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print(model["fit"], digest(args.out), flush=True)


if __name__ == "__main__":
    main()
