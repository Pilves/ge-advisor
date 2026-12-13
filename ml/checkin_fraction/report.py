"""Export anonymized queue sensitivities after the individual account ledgers reconcile."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from ml.checkin_fraction import audit, replay, settlement
from ml.checkin_pilot.replay import STANDARD
from ml.roundtrip.market import DAY, digest

BASE = "merchant-checkin-fraction-"
JOBS = (
    (14, 7_200_000, "auto"),
    (14, 100_000_000, "auto"),
    *((d, 28_000_000, m) for d in (14, 45) for m in replay.METHODS),
)


def compact(data, day, capital, method):
    t = data["at"]
    row = data["result"]
    bundles = day == 45
    price = row["bills"][0]["bill"] if bundles else row["bond"]
    debit = row["paid"] if bundles else 0
    cash = row["cash"] + debit
    gate = row["observed"]["step_down"]
    success = row["successful"] if bundles else row["covers"]
    if (
        row["t"] != t + day * DAY
        or ("method" in row and row["method"] != method)
        or ("mode" in row and row["mode"] != method)
        or row["gp"] != row["realized"] + row["marked"] - row["basis"]
        or row["gp"] != cash + row["marked"] - capital
        or success != (min(cash, row["gp"]) >= price)
        or debit != (price if bundles and success else 0)
    ):
        raise ValueError("Closing balance or payment mismatch")
    return dict(
        days=day,
        capital=capital,
        method=method,
        at=t,
        better=data["better"],
        equal=data["equal"],
        treatment=data["treatment"],
        gp=row["gp"],
        cash=cash,
        basis=row["basis"],
        marked=row["marked"],
        realized=row["realized"],
        drawdown=row["drawdown"],
        switched=gate,
        bill=price,
        covered=success,
        bids=row["counts"]["bids"],
        sales=row["counts"]["listings"],
    )


def export(root, protocol):
    outputs = {}
    entries = []
    totals = Counter()
    inputs = {}
    seen = {}
    for days, capital, method in JOBS:
        tag = f"{days}-{capital}-{method}"
        p = root / (tag + ".json")
        d = json.loads(p.read_bytes())
        stamp = p.with_suffix(".audit.json")
        receipt = json.loads(stamp.read_bytes())
        expected = {
            (t, r.better, r.buy, name)
            for t in replay.periods(days, capital, method)
            for r in STANDARD
            for name in settlement.TREATMENTS
        }
        code = {k: digest(Path(__file__).with_name(k)) for k in ("settlement.py", "replay.py")}
        if (
            receipt["source"] != digest(p)
            or receipt["code"] != digest(Path(audit.__file__))
            or d["sources"]["code"] != code
            or (d["days"], d["capital"], d["method"]) != (days, capital, method)
            or receipt["counts"]["accounts"] != len(expected)
            or seen.setdefault(days, d["sources"]["charts"]) != d["sources"]["charts"]
            or seen.setdefault("models", d["sources"]["models"]) != d["sources"]["models"]
        ):
            raise ValueError("Inconsistent inputs or clock")
        for record in d["records"]:
            expected.remove(tuple(record[k] for k in ("at", "better", "equal", "treatment")))
            entries.append(compact(record, days, capital, method))
        if expected:
            raise ValueError("Incomplete coverage")
        inputs[tag] = dict(data=digest(p), audit=digest(stamp), reference=d["sources"]["control"])
        totals.update(receipt["counts"])
        totals.update(controls=d["verified"], equal=d["equal_controls"])
    if totals["controls"] != 315 or totals["equal"] != 402:
        raise ValueError("Original or equal-rate controls are missing")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=entries[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(entries)
    outputs["wallets.csv"] = stream.getvalue().encode()
    outputs["observed.csv"] = (root / "observed.csv").read_bytes()
    info = dict(
        models=seen["models"],
        inputs=inputs,
        protocol=digest(protocol),
        totals=totals,
        code={p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        exports={name: hashlib.sha256(b).hexdigest() for name, b in outputs.items()},
    )
    outputs["audit.json"] = (
        json.dumps(info, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    print("Accounts", totals["accounts"], "Bids", totals["bids"], "Sales", totals["sales"])
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    protocol = args.out / (BASE + "protocol.md")
    for suffix, data in export(args.source, protocol).items():
        target = args.out / (BASE + suffix)
        if args.check:
            if target.read_bytes() != data:
                raise ValueError("Changed file", suffix)
        else:
            with target.open("xb") as file:
                file.write(data)


if __name__ == "__main__":
    main()
