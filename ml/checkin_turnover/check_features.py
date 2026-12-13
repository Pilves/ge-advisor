"""Reconstruct selected training rows directly from the market and order history."""

import argparse
import json
from itertools import chain
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from ml.checkin_cycle.audit import GAP, Raw, credit, require
from ml.checkin_fraction.audit import Independent
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, HOUR, STEP, digest


def compare(row, fields):
    for k, value in fields.items():
        if not isclose(value, float(row[k]), rel_tol=1e-10, abs_tol=1e-11):
            raise ValueError("Check feature", int(row.t), int(row["item"]), k, value, row[k])
    return len(fields)


def trade(reader, t, item, limit, requested, equal):
    source = reader.raw
    bid, provisional = source.prices(t, item)
    if not provisional:
        bid = 0
    ask = source.prices(t + GAP, item)[1]
    bought = min(requested, reader.available(t, item, bid, limit, "original", 100, equal))
    sold = min(bought, reader.available(t + GAP, item, ask, 0, "original", 100, equal))
    terminal = min(source.mark(t + DAY, item), bid)
    gp = sold * (credit(item, ask) - bid) + (bought - sold) * (terminal - bid)
    return gp, 1 + int(bought > 0) + int(sold < bought), int(bought > 0 and sold == bought)


def current(source, t, i, bid, ask):
    grid = source.market(t).five
    fields = {}
    for hours in (1, 6, 12):
        for side, price, sign, column, vol in (
            ("bid", bid, 1, "low", "lv"),
            ("ask", ask, -1, "high", "hv"),
        ):
            flow = []
            for stamp in range(t - HOUR * hours, t, STEP):
                k = grid.index(stamp)
                if not 0 < int(grid.seen[k]) < t + 120:
                    continue
                bar = grid.bars[k, source.market(t).index[i]]
                px, n = float(bar[column]), int(bar[vol])
                if px > 0 and n > 0:
                    flow.append(((price - px) * sign, n))
            total = max(1, sum(n for _, n in flow))
            vals = dict(
                through=sum(n for d, n in flow if d > 0) / total,
                same=sum(n for d, n in flow if d == 0) / total,
                near=sum(n for d, n in flow if abs(d) < 1) / total,
                distance=sum(n * d for d, n in flow) / total / price,
                active=len(flow) / (hours * HOUR / STEP),
            )
            fields.update({f"{side}_{k}_{hours}h": v for k, v in vals.items()})
    return fields


def check(reader, row):
    item, t, qty, equal = (int(row[k]) for k in ("item", "t", "quantity", "queue"))
    _, limit, bid, ask, cap, depth = reader.raw.menu(t)[item]
    gross = qty * (credit(item, ask) - bid)
    require(
        gross > 0 and 1 <= qty <= min(3 * limit, depth // 10) and (qty <= cap or cap == limit),
        "Ineligible training action",
    )
    gp, ticks, final = trade(reader, t, item, limit, qty, equal)
    earlier = [trade(reader, t - j * DAY, item, limit, qty, equal) for j in range(1, 15)]
    gains, times, full = zip(*earlier, strict=True)
    name = "main" if equal == 100 else "crowded"
    fields = current(reader.raw, t, item, bid, ask) | {
        "edge_value": gross,
        "net": max(-2, min(2, gp / gross)),
        "ticks": ticks,
        "complete": final,
        f"closed_{name}": mean(full),
        "complete_recent": mean(full[:3]),
        "same_weekday": mean([full[6], full[13]]),
        "past_edge": mean(gains) / gross,
        "past_ticks": mean(times),
        "last_edge": gains[0] / gross,
        "last_ticks": times[0],
        "empty": times.count(1) / 14,
        "still_listed": times.count(3) / 14,
        "positive": sum(v > 0 for v in gains) / 14,
        "negative": sum(v < 0 for v in gains) / 14,
    }
    return compare(row, fields)


def check_all(folder, root, reader):
    one, two = folder / "train-first", folder / "train-second"
    require(
        (folder / "first.json").read_bytes() == (folder / "second.json").read_bytes()
        and (folder / "first.receipt.json").read_bytes()
        == (folder / "second.receipt.json").read_bytes(),
        "Independent fits differ",
    )
    model = json.loads((folder / "first.json").read_bytes())
    proof = json.loads((folder / "first.receipt.json").read_bytes())
    sources = proof["sources"]
    require(
        proof["model"] == digest(folder / "first.json") and len(sources) == model["fit"]["clocks"],
        "Missing fits",
    )
    checks = inputs = pairs = potential = examples = 0
    for t in sorted(map(int, sources)):
        meta = one / f"{t}.json"
        name = one / f"{t}.parquet"
        m = json.loads(meta.read_bytes())
        timing = m["times"]
        require(
            digest(meta) == sources[str(t)]
            and digest(name) == m["file"]
            and digest(root / "charts" / f"{t}-12-12.json") == m["receipt"]
            and name.read_bytes() == (two / name.name).read_bytes()
            and meta.read_bytes() == (two / meta.name).read_bytes()
            and timing["history"] < t + 120
            and timing["target"] < t + DAY + 120 < model["fit"]["cutoff"]
            and timing["catalogue"] < model["fit"]["cutoff"],
            "Changed training inputs",
        )
        frame = pd.read_parquet(name)
        require(
            (frame.t == t).all()
            and (frame.end == t + DAY + 120).all()
            and len(frame) == m["orders"]
            and np.allclose(frame.groupby(["item", "queue"]).weight.sum().to_numpy(), 0.5),
            "Unequal weight or support",
        )
        inputs += len(frame)
        pairs += int(frame["item"].nunique())
        potential += m["items"]
        for level in (10, 100):
            subset = frame[frame.queue == level]
            rng = np.random.default_rng(t + level)
            positions = list(
                chain(
                    rng.choice(len(subset), 6, replace=False),
                    [subset.edge_value.to_numpy().argmax(), subset.stack_value.to_numpy().argmax()],
                )
            )
            for j in positions:
                checks += check(reader, subset.iloc[j])
                examples += 1
    require((inputs, pairs) == (model["fit"]["rows"], model["fit"]["pairs"]), "Missing receipts")
    return dict(
        model=proof["model"],
        clocks=len(sources),
        rows=inputs,
        pairs=pairs,
        screened=potential,
        fields=checks,
        examples=examples,
        code=digest(Path(__file__)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "folder"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    reader = Independent(Raw(args.work, args.root, args.extra))
    data = check_all(args.folder, args.root, reader)
    out = args.folder / "checked.json"
    if out.exists():
        require(json.loads(out.read_bytes()) == data, "Different checks")
    else:
        write_json(out, data)
    print(data)


if __name__ == "__main__":
    main()
