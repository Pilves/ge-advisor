"""Reconstruct fills, holdings, timing, GP and later completion labels."""

import argparse
import json
from collections import Counter
from pathlib import Path

from ml.checkin_cycle.audit import Raw, require
from ml.checkin_fraction.audit import Independent, confirm
from ml.checkin_headroom.audit import short_trial
from ml.checkin_turnover import rank, replay
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, digest


def label(row, forecasts):
    """Match predictions to actual orders, including the last completed return."""
    last = row["result"]
    visits = [*row["orders"], dict(fills=last["last_fills"])]
    scores = {(t, i, q): (p, r) for t, i, q, p, r in forecasts}
    require(len(scores) == len(forecasts), "Repeated probability")
    outputs = []
    for j, tick in enumerate(row["orders"]):
        for f, i, _, _, q, t, ask, _ in tick["orders"]:
            if ask is not None or t + DAY > last["t"]:
                continue
            p, b = scores.pop((t, i, q))
            bought = dict(visits[j + 1]["fills"])[f]
            sold = dict(visits[j + 2]["fills"])[f] if bought else 0
            require(
                0 <= sold <= bought <= q
                and len(p) == len(b) == 2
                and all(0 <= v <= 1 for v in p + b),
                "Invalid chance or outcome",
            )
            outputs.append(
                dict(
                    at=row["at"],
                    equal=row["equal"],
                    t=t,
                    item=i,
                    qty=q,
                    bought=bought,
                    sold=sold,
                    complete=int(bought > 0 and sold == bought),
                    main=p[0],
                    crowded=p[1],
                    main_prior=b[0],
                    crowded_prior=b[1],
                )
            )
    require(not scores, "Unresolved probability")
    return outputs


def later(row, original):
    name = f"100-{row['equal']}"
    old = next(r for r in original["rows"] if r["rate"] == name and r["policy"] == "live")
    record = next(r for r in original["records"] if r["rate"] == name and r["policy"] == "live")
    last = row["result"]
    require(
        all(
            old[k] == last[k]
            for k in (
                "gp",
                "cash",
                "basis",
                "marked",
                "realized",
                "by_item",
                "drawdown",
                "start",
                "t",
                "daily_gp",
                "visit_history",
            )
        ),
        "Unmatched ten-day history",
    )
    visits = [*row["orders"], dict(fills=last["last_fills"])]
    bids = []
    for j, tick in enumerate(row["orders"]):
        fills = dict(visits[j + 1]["fills"])
        for f, i, b, _, q, t, ask, _ in tick["orders"]:
            bids.append([t, int(ask is None), i, f, b if ask is None else ask, q, fills[f]])
    require(sorted(bids) == sorted(record["orders"]), "Unmatched ten-day orders")


def result(key, capital, row, removed):
    r = row["result"]
    cnt = r["counts"]
    gains = {int(i): n for i, n in r["by_item"].items()}
    top = min(gains, key=lambda i: (-gains[i], i))
    require(sum(gains.values()) == r["gp"], "Missing gains")
    return dict(
        key=key,
        capital=capital,
        removed=removed,
        at=row["at"],
        days=r["days"],
        method=r["mode"],
        gp=r["gp"],
        realized=r["realized"],
        cash=r["cash"],
        marked=r["marked"],
        basis=r["basis"],
        bill=r["bond"],
        covered=r["covers"] if r["days"] == 14 else None,
        hours=cnt["occupied_hours"],
        bids=cnt["bids"],
        sales=cnt["listings"],
        filled=cnt.get("filled", 0),
        extended=cnt.get("extended", 0),
        drawdown=r["drawdown"],
        top=top,
        top_gp=gains[top],
        switched=r["observed"]["step_down"],
    )


def check(name, folder, fractions, reader, old):
    file = folder / f"{name}.json"
    data = json.loads(file.read_bytes())
    capital, keys = replay.GRID[name]
    controls, receipt = replay.previous(fractions, capital, keys)
    removed = replay.concentration(controls, keys[0]) if name.startswith("remove") else None
    methods = ["auto", rank.PRIMARY] if removed else list(rank.METHODS)
    if removed:
        controls = {}
    require(
        data["removed"] == removed
        and data["capital"] == capital
        and data["methods"] == methods
        and data["keys"] == list(keys)
        and data["reference"] == receipt
        and data["name"] == name
        and data["signal"] == digest(folder / "first.json")
        and data["code"]
        == {"replay.py": digest(Path(replay.__file__)), "rank.py": digest(Path(rank.__file__))},
        "Unexpected controls or predictor",
    )
    starts = list(replay.STARTS) + ([replay.LATE] if name == "main" else [])
    expected = {(key, t, method) for t in starts for key in keys for method in methods}
    rows = []
    completions = []
    totals = Counter()
    for v in data["records"]:
        key = v["key"]
        row = v["wallet"]
        r = row["result"]
        policy = r["mode"]
        at = row["at"]
        expected.remove((key, at, policy))
        days = 10 if at == replay.LATE else 14
        scenario = replay.CASES[key]
        require(
            (row["treatment"], row["equal"], row["better"])
            == (scenario.treatment, scenario.buy, 100)
            and r["start"] == at
            and r["days"] == days,
            "Different simulation",
        )
        if policy == "auto" and not removed:
            if days == 14:
                require(row == controls.pop((key, at)), "Different 14-day control")
            else:
                later(row, old)
            totals["controls"] += 1
        if removed:
            require(
                all(o[1] != removed for tick in row["orders"] for o in tick["orders"]),
                "Removed item returned",
            )
        if r["observed"]["count"] < 10:
            verified = confirm(reader, days, capital, "all", short_trial(reader.raw, row))
        else:
            verified = confirm(reader, days, capital, policy, row)
        totals.update(verified)
        rows.append(result(key, capital, row, removed))
        if name == "main" and policy == "auto" and at in (starts[0], replay.LATE):
            completions.extend(label(row, v["predictions"]))
        else:
            require(not v["predictions"], "Unexpected completion forecasts")
    require(
        not expected
        and not controls
        and totals["controls"] == data["verified"] + (2 if name == "main" else 0),
        "Missing accounts",
    )
    return dict(
        source=digest(file),
        code=digest(Path(__file__)),
        rows=rows,
        completions=completions,
        counts=dict(totals),
        name=name,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "folder", "fractions", "previous"):
        parser.add_argument(name, type=Path)
    parser.add_argument("names", nargs="+", choices=replay.GRID)
    args = parser.parse_args()
    reader = Independent(Raw(args.work, args.root, args.extra))
    old = json.loads(args.previous.read_bytes())
    for name in args.names:
        data = check(name, args.folder, args.fractions, reader, old)
        out = args.folder / (name + ".audit.json")
        if out.exists():
            require(json.loads(out.read_bytes()) == data, "Different accounting")
        else:
            write_json(out, data)
        print(name, data["counts"], len(data["completions"]), flush=True)


if __name__ == "__main__":
    main()
