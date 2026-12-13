"""Export per-wallet summaries and matched daily outcomes for the lunch experiment."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

CASES = ("select", "later", "full", "rolling", "higher", "small", "half", "large", "hundred")
STATS = (
    "occupied_hours",
    "visits",
    "bids",
    "listings",
    "extended",
    "filled",
    "completed",
    "extra",
    "extra_active",
    "extra_retained",
    "extra_buys_collected",
    "extra_sales_collected",
    "extra_bids",
    "extra_partial",
)
FINANCES = (
    "days",
    "gp",
    "realized",
    "cash",
    "basis",
    "marked",
    "drawdown",
    "bond",
    "slots",
    "unsold",
    "saved",
    "withdrawn",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data, check):
    if check:
        if path.read_bytes() != data:
            raise ValueError(f"{path} changed")
    else:
        with path.open("xb") as file:
            file.write(data)
    return sha(path)


def key(row):
    return row["start"], row["policy"], row["rate"], row["attempted"]


def build(root, out, check):
    receipts = {}
    counts = Counter()
    accounts, days = [], []
    shared = None
    for name in CASES:
        path = root / (name + ".json")
        d = json.loads(path.read_bytes())
        direct = json.loads(path.with_suffix(".audit.json").read_bytes())
        actual = sha(path)
        tracked = {tuple(o["id"]): o for o in direct["counts"]}
        if actual != direct["input"] or len(tracked) != len(d["rows"]):
            raise ValueError("Missing or outdated audit")
        evidence = d["source"]
        receipt = {key: evidence[key] for key in ("model", "early", "later")}
        if shared is None:
            shared = receipt
        if receipt != shared:
            raise ValueError("Different market sources")
        counts.update(direct["totals"])
        receipts[name] = dict(
            input=actual,
            original=evidence["control"],
            controls=evidence["verified"],
            wallets=len(d["rows"]),
            charts=len(evidence["charts"]),
        )
        for row in d["rows"]:
            trade = tracked.pop(key(row))
            better, equal = map(int, row["rate"].split("-"))
            index = dict(
                case=name,
                capital=d["capital"],
                start=row["start"],
                policy=row["policy"],
                better=better,
                equal=equal,
                attempt=int(row["attempted"]),
            )
            first = row["first"] or {}
            accounts.append(
                dict(
                    **index,
                    **{k: row[k] for k in FINANCES},
                    **{k: row["counts"].get(k, 0) for k in STATS},
                    **{k: trade[k] for k in ("requested", "bought", "sold")},
                    covers=int(row["covers"]),
                    day14_cash=first.get("cash", 0),
                    day14_gp=first.get("gp", 0),
                    day14_price=first.get("price", 0),
                    essence=row["by_item"].get("27616", 0),
                )
            )
            for day, delta in enumerate(row["daily_gp"], 1):
                days.append(dict(**index, day=day, gp=delta))
        if tracked:
            raise ValueError("Unmatched entries")
    base = out / "merchant-checkin-lunch"
    files = {}
    for kind, data in (("wallets", accounts), ("days", days)):
        handle = io.StringIO()
        writer = csv.DictWriter(handle, fieldnames=data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
        h = save(base.with_name(base.name + "-" + kind + ".csv"), handle.getvalue().encode(), check)
        files[kind] = dict(sha256=h, rows=len(data))
    report = dict(
        studies=receipts,
        counts=counts,
        source=shared,
        files=files,
        plan=sha(base.with_name(base.name + "-protocol.md")),
        code={f.name: sha(f) for f in sorted(Path(__file__).parent.glob("*.py"))},
    )
    return save(
        base.with_name(base.name + "-audit.json"),
        (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(),
        check,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(build(args.input, args.output, args.check))


if __name__ == "__main__":
    main()
