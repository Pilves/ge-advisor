"""Export the same two sales policies on the full schedule and capital grid."""

import argparse
import csv
import io
import json
from pathlib import Path

from ml.checkin_exit import execution
from ml.checkin_study.charts import schedule
from ml.checkin_study.train import ACCOUNT
from ml.roundtrip.market import DAY, HOUR, digest, midnight

LAYOUTS = ("twice", "optional", "lunch", "four")
POLICIES = ("quartile", "learned")
RATES = tuple(s.key for s in execution.SETTINGS)
FIRST = midnight("2026-11-18") + HOUR * 8
LAST = FIRST + 10 * DAY
STARTS = list(range(FIRST, LAST + 1, DAY))
PRIOR = dict(zip(ACCOUNT, ("small", "half", "rolling", "large", "hundred"), strict=True))


def original(root, extra, layout, capital):
    if layout == "twice":
        return root / (PRIOR[capital] + ".json")
    if capital == 28_000_000:
        return root / (layout + ".json")
    return extra / f"{layout}-{capital}.json"


def compact(row, layout, capital):
    start = row["start"]
    visiting = row["visit_history"]
    clocks = schedule(start - 8 * HOUR, start - 8 * HOUR + 14 * DAY, layout)
    stats = row["counts"]
    if (
        start not in STARTS
        or row["days"] != 14
        or row["t"] != start + DAY * 14
        or row["gp"] != sum(row["by_item"].values())
        or row["gp"] != sum(row["daily_gp"])
        or row["covers"] != (row["gp"] >= row["bond"] and row["cash"] >= row["bond"])
        or [a["t"] for a in visiting] != [t for t, _, _ in clocks]
        or len(visiting) != stats["visits"]
        or visiting[0]["cash"] != capital
        or visiting[0]["basis"]
    ):
        raise ValueError("Incomplete fortnight or inconsistent proceeds")
    peak = capital
    drawdown = 0
    for snapshot in [*visiting, row]:
        if (
            snapshot["cash"] + snapshot["basis"] != capital + snapshot["realized"]
            or snapshot["cash"] + snapshot["marked"] != capital + snapshot["gp"]
            or not 0 <= snapshot["marked"] <= snapshot["basis"]
            or snapshot["cash"] < 0
            or not 0 <= snapshot["slots"] <= 8
        ):
            raise ValueError("Unfunded account or mark")
        peak = max(peak, capital + snapshot["gp"])
        drawdown = max(drawdown, peak - capital - snapshot["gp"])
    if drawdown != row["drawdown"]:
        raise ValueError("Drawdown does not reconcile")
    better, equal = map(int, row["rate"].split("-"))
    return dict(
        layout=layout,
        capital=capital,
        policy=row["policy"],
        better=better,
        equal=equal,
        start=start,
        gp=row["gp"],
        realized=row["realized"],
        cash=row["cash"],
        cost=row["basis"],
        marked=row["marked"],
        drawdown=drawdown,
        bond=row["bond"],
        visits=len(visiting),
        bids=stats["bids"],
        larger=stats.get("extended", 0),
        slots=row["slots"],
    )


def export(prior, extra):
    rows = []
    seen = set()
    common = None
    bonds = {}
    for layout in LAYOUTS:
        for capital in ACCOUNT:
            path = original(prior, extra, layout, capital)
            audit = json.loads(path.with_suffix(".audit.json").read_bytes())
            raw = json.loads(path.read_bytes())
            config = raw["experiment"]
            sources = {k: v for k, v in raw["source"].items() if k != "charts"}
            if common is None:
                common = sources
            if (
                audit["input"] != digest(path)
                or audit["wallets"] != len(raw["rows"])
                or sources != common
                or config["capital"] != capital
                or config["layout"] != layout
                or config["higher"]
                or config["static"]
                or config["phase"] != "rolling"
            ):
                raise ValueError("Source, wallet or plan mismatch")
            for entry in raw["rows"]:
                if entry["policy"] not in POLICIES:
                    continue
                key = (layout, capital, entry["policy"], entry["rate"], entry["start"])
                if (
                    key in seen
                    or entry["rate"] not in RATES
                    or bonds.setdefault(entry["start"], entry["bond"]) != entry["bond"]
                ):
                    raise ValueError("Inconsistent bond or repeated wallet")
                seen.add(key)
                rows.append(compact(entry, layout, capital))
    if len(rows) != len(LAYOUTS) * len(ACCOUNT) * len(POLICIES) * len(RATES) * len(STARTS):
        raise ValueError("Incomplete calculator")
    stream = io.StringIO()
    out = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return stream.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("extra", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = export(args.prior, args.extra)
    if args.check:
        if args.output.read_bytes() != data:
            raise ValueError("Calculator inputs changed")
    else:
        with args.output.open("xb") as file:
            file.write(data)
    print(digest(args.output), len(data.splitlines()) - 1, "wallets")


if __name__ == "__main__":
    main()
