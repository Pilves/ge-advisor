"""Learn an order's gain and downside only from closed historical login pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ge_advisor.engine import checkins as rules
from ge_advisor.engine.tax import unit_profit
from ml.checkin_study import charts
from ml.checkin_study.tape import CAPTURES, Tape
from ml.exported_trees import raw_score
from ml.ranker_refit_build import encode, write_json
from ml.roundtrip.market import HOUR, Market, digest, midnight

START = midnight("2026-10-18")
CUT = midnight("2026-11-18")
ACCOUNT = (7_200_000, 14_000_000, 28_000_000, 43_000_000, 100_000_000)
SEED = 28
HEADS = ("upside", "downside", "stock")
OPTIONS = dict(
    max_iter=96,
    max_leaf_nodes=15,
    min_samples_leaf=450,
    learning_rate=0.055,
    l2_regularization=1.5,
    random_state=SEED,
    early_stopping=False,
)


def sample(offers, t):
    """One deterministic stake per item and price style to limit repeated examples."""
    rng = np.random.default_rng(t + SEED)
    values = rng.choice(ACCOUNT, len(offers))
    result = []
    for o, c in zip(offers, values.tolist(), strict=True):
        qty = min(o.limit_qty, c // 8 // o.bid)
        if qty:
            result.append(rules.ticket(o, qty))
    return result


def labels(tape, t, b, s, tickets):
    mid = t + HOUR * b
    end = mid + HOUR * s
    if end + charts.OFFSET >= CUT:
        raise ValueError("Outcome exceeds cutoff")
    if not tickets:
        return np.zeros((0, len(HEADS)))
    from ml.roundtrip.wallet import EXEMPT

    ids = [x.item_id for x in tickets]
    ask = np.array([tape.prices(mid, x.item_id).get(x.recipe, 0) for x in tickets])
    qty = np.array([x.qty for x in tickets])
    bid = np.array([x.bid for x in tickets])
    mark = np.array([tape.mark(end, item) for item in ids])
    actual = np.array(
        [unit_profit(x.bid, int(a), x.item_id in EXEMPT) for a, x in zip(ask, tickets, strict=True)]
    )
    edge = np.array([x.net for x in tickets])
    supply = tape.volumes(t, mid, ids, bid, True)
    demand = tape.volumes(mid, end, ids, ask, False)
    sample = np.array([0, len(tickets) // 2, len(tickets) - 1])
    for j in sample:
        if supply[j] != tape.volume(t, mid, ids[j], bid[j], True, False) or demand[
            j
        ] != tape.volume(mid, end, ids[j], ask[j], False, False):
            raise ValueError("Independent flow checks disagree")
    target = np.zeros((len(ids), len(HEADS)))
    for pct, weight in zip(CAPTURES, (0.25, 0.5, 0.25), strict=True):
        bought = np.minimum(qty, supply * pct // 100)
        sold = np.minimum(bought, demand * pct // 100)
        held = bought - sold
        gp = sold * actual - held * np.maximum(0, bid - mark)
        target[:, 0] += weight * np.clip(gp / (qty * edge), 0, 1.5)
        target[:, 1] += weight * np.clip(-gp / (qty * bid), 0, 1.0)
        target[:, 2] += weight * held / qty
    return target


def build(root, market, folder, *, until=CUT):
    folder.mkdir(exist_ok=True, parents=True)
    tape = Tape(market)
    proofs = {
        k: digest(Path(v))
        for k, v in (
            ("engine", rules.__file__),
            ("train", __file__),
            ("execution", Path(__file__).with_name("tape.py")),
        )
    }
    checks = {}
    requests = {k for layout in ("twice", "lunch") for k in charts.schedule(START, CUT, layout)}
    for t, b, s in sorted(requests):
        if t >= until or t + HOUR * (b + s) + charts.OFFSET >= CUT:
            continue
        path, source = charts.chart_files(root, t, b, s)
        name = path.stem
        target = folder / path.name
        meta = target.with_suffix(".json")
        if not source.exists():
            raise ValueError(f"Chart missing {name}")
        details = json.loads(source.read_bytes())
        if (
            digest(path) != details["sha256"]
            or details["clock"]["last"] >= t + charts.OFFSET
            or details["clock"]["catalogue"] >= CUT
            or details["proof"]["engine"] != proofs["engine"]
        ):
            raise ValueError("Chart provenance mismatch")
        if not meta.exists():
            orders = sample(charts.load(path), t)
            data = pd.DataFrame([x.features for x in orders], columns=rules.FEATURES, dtype=float)
            data[list(HEADS)] = labels(tape, t, b, s, orders)
            data["t"] = t
            data["end"] = t + HOUR * (b + s) + charts.OFFSET
            tmp = target.with_suffix(".temporary")
            data.to_parquet(tmp, index=False)
            tmp.replace(target)
            print(name, len(data), flush=True)
        proof = dict(source=digest(source), algorithm=proofs, data=digest(target))
        if meta.exists():
            if json.loads(meta.read_bytes()) != proof:
                raise ValueError("Stale training rows")
        else:
            write_json(meta, proof)
        checks[name] = digest(meta)
    return checks


def fit(folder, checks):
    data = pd.concat(
        [pd.read_parquet(folder / (name + ".parquet")) for name in checks], ignore_index=True
    )
    x = data[list(rules.FEATURES)].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not (data.end < CUT).all():
        raise ValueError("Invalid feature or incomplete target")
    heads = {}
    print(len(checks), len(x), int(data.end.max()), flush=True)
    for k in HEADS:
        y = data[k].to_numpy(dtype=float)
        reg = HistGradientBoostingRegressor(**OPTIONS).fit(x, y)
        encoded = encode(reg)
        ours = raw_score(encoded, x)
        if not np.array_equal(reg.predict(x), ours):
            raise ValueError("Portable score differs from the original fitted model")
        heads[k] = encoded
        print(k, float(y.mean()), float(ours.std()), flush=True)
    return dict(
        schema="visit-return-v1",
        features=list(rules.FEATURES),
        heads=heads,
        fit=dict(
            cutoff=CUT,
            examples=len(data),
            windows=len(checks),
            last_target=int(data.end.max()),
            dates=int((data.t // 86400).nunique()),
            options=OPTIONS,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose an unused training artifact")
    folder = args.cache / "training"
    checks = build(args.cache / "charts", Market(args.market), folder)
    model = fit(folder, checks)
    args.out.write_text(json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n")
    write_json(
        args.out.with_suffix(".receipt.json"),
        dict(
            model=digest(args.out),
            examples=checks,
            market=digest(args.market / "manifest.json"),
            requirements=digest(Path(charts.__file__)),
        ),
    )
    print("sealed", digest(args.out), flush=True)


if __name__ == "__main__":
    main()
