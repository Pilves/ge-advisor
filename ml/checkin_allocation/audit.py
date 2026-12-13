"""Verify the optimizer decisions and reconcile every trade to the earlier archives."""

import argparse
import json
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path
from types import SimpleNamespace

from ml.checkin_allocation import funding, rebuild, replay
from ml.checkin_cycle import replay as cycle
from ml.checkin_cycle.audit import Raw, require
from ml.checkin_fraction.audit import Independent, confirm
from ml.checkin_headroom.audit import short_trial
from ml.checkin_headroom.panel import inputs
from ml.checkin_turnover.audit import later
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, digest


def summary(capital, entry):
    row, trace = entry["wallet"], entry["trace"]
    r = row["result"]
    cnt = r["counts"]
    daily = r["daily_gp"]
    booked = [s["gp"] for s in r["visit_history"][::2]] + [r["gp"]]
    require(
        len(daily) == r["days"]
        and daily == [b - a for a, b in zip(booked, booked[1:], strict=False)]
        and sum(daily) == r["gp"] == sum(r["by_item"].values()),
        "Missing daily or item contribution",
    )
    return dict(
        capital=capital,
        rank=r["mode"],
        policy=entry["policy"],
        scenario=entry["key"],
        start=row["at"],
        days=r["days"],
        gp=r["gp"],
        realized=r["realized"],
        cash=r["cash"],
        marked=r["marked"],
        basis=r["basis"],
        bill=r["bond"] if r["days"] == 14 else None,
        covered=r["covers"] if r["days"] == 14 else None,
        drawdown=r["drawdown"],
        hours=cnt["occupied_hours"],
        bids=cnt["bids"],
        sales=cnt["listings"],
        extended=cnt.get("extended", 0),
        switched=r["observed"]["step_down"],
        visits=len(trace),
        revised=sum(x["revised"] for x in trace),
        changed=sum(x["different"] for x in trace),
        items=sum(x["items"] for x in trace),
        resized=sum(x["resized"] for x in trace),
        spending_changes=sum(x["paid"] != x["greedy"] for x in trace),
        idle=sum(t["cash"] - x["paid"] for t, x in zip(row["orders"], trace, strict=True)),
        committed=sum(x["paid"] for x in trace),
        reference=sum(x["greedy"] for x in trace),
        score=fsum(x["score"] for x in trace),
        available=fsum(x["available"] for x in trace),
        daily={str(row["at"] + j * DAY): v for j, v in enumerate(daily)},
        by_item=r["by_item"],
    )


def decisions(reader, moments, menus, models, name):
    for t, samples in sorted(moments.items()):
        args = {
            c: SimpleNamespace(bank=SimpleNamespace(pending={"capital": tick["capital"]}))
            for c, tick, gate, proof in samples
        }
        require(len(args) == len(samples), "Duplicate account on a visit")
        proposals = cycle.boards(menus[t], args, t, models)
        raw = reader.raw.menu(t)
        for c, tick, gate, proof in samples:
            rebuild.verify(proposals[c], raw, tick, c.policy, gate, proof)
        print(name, t, len(samples), flush=True)


def run(name, folder, reader, fractions, prior_ten, menus, source, models):
    path = folder / f"{name}.json"
    data = json.loads(path.read_bytes())
    capital, method, keys = replay.GRID[name]
    controls, reference = replay.previous(fractions, name)
    starts = list(replay.STARTS) + ([replay.LATE] if name == "main" else [])
    require(
        data["code"] == replay.files()
        and data["name"] == name
        and data["capital"] == capital
        and data["rank"] == method
        and data["reference"] == reference
        and data["verified"] == len(controls)
        and data["source"] == source,
        "Different programs or market archives",
    )
    expected = {
        replay.Case(key, t, method, policy)
        for t in starts
        for key in keys
        for policy in funding.POLICIES
    }
    counts = Counter()
    moments = defaultdict(list)
    rows = []
    for entry in data["records"]:
        row = entry["wallet"]
        r = row["result"]
        c = replay.Case(entry["key"], row["at"], r["mode"], entry["policy"])
        expected.remove(c)
        scenario = replay.CASES[c.key]
        days = 10 if c.at == replay.LATE else 14
        require(
            (row["treatment"], row["equal"], row["better"])
            == (scenario.treatment, scenario.buy, 100)
            and r["start"] == c.at
            and r["days"] == days,
            "Different simulation",
        )
        if c.policy == "greedy":
            if days == 14:
                require(row == controls.pop((c.key, c.at)), "Different 14-day control")
            else:
                later(row, prior_ten)
            counts["references"] += 1
        if r["observed"]["count"] < 10:
            verified = confirm(reader, days, capital, "all", short_trial(reader.raw, row))
        else:
            verified = confirm(reader, days, capital, method, row)
        counts.update(verified)
        state = r["observed"]
        for tick, check in zip(row["orders"], entry["trace"], strict=True):
            gate = state["step_down"] and tick["t"] >= state["at"]
            moments[tick["t"]].append((c, tick, gate, check))
        rows.append(summary(capital, entry))
    require(not expected and not controls, "Missing accounts")
    decisions(reader, moments, menus, models, name)
    return dict(
        name=name,
        code={q.name: digest(q) for q in (Path(__file__), Path(rebuild.__file__))},
        counts=counts,
        source=digest(path),
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "fractions", "previous", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("names", nargs="+", choices=replay.GRID)
    args = parser.parse_args()
    reader = Independent(Raw(args.work, args.root, args.extra))
    prior = json.loads(args.previous.read_bytes())
    _, menus, source, models = inputs(args.work, args.root, args.extra)
    for name in args.names:
        report = run(name, args.folder, reader, args.fractions, prior, menus, source, models)
        path = args.folder / f"{name}.audit.json"
        if path.exists():
            require(json.loads(path.read_bytes()) == report, "Changed results")
        else:
            write_json(path, report)
        print(name, report["counts"], flush=True)


if __name__ == "__main__":
    main()
