"""Publish aggregate mark, cash and sale probability checks for each wallet."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from ml.checkin_headroom.report import csv_bytes
from ml.checkin_turnover import audit, check_features, rank, replay
from ml.roundtrip.market import digest

PREFIX = "merchant-checkin-turnover-"


def assess(row):
    x = dict(row)
    x["probability"] = rank.geometric(row["main"], row["crowded"])
    x["history"] = rank.geometric(row["main_prior"], row["crowded_prior"])
    return x


def calibration(scored):
    groups = []
    for level in [10, 100]:
        for start in [replay.STARTS[0], replay.LATE, 0]:
            sub = [v for v in scored if v["equal"] == level and (not start or v["at"] == start)]
            for model in ["probability", "history"]:
                for ix in [-1, 0, 1, 2, 3, 4]:
                    g = [r for r in sub if ix == -1 or min(int(5 * r[model]), 4) == ix]
                    if not g:
                        continue
                    groups.append(
                        dict(
                            equal=level,
                            at=start,
                            score=model,
                            bin=ix,
                            count=len(g),
                            predicted=mean(v[model] for v in g),
                            actual=mean(v["complete"] for v in g),
                            brier=mean((v[model] - v["complete"]) ** 2 for v in g),
                        )
                    )
    return groups


def reports(folder, protocol):
    model = rank.read(folder / "first.json")
    inputs = json.loads((folder / "checked.json").read_bytes())
    if (
        digest(folder / "first.json") != digest(folder / "second.json")
        or inputs["model"] != digest(folder / "first.json")
        or inputs["code"] != digest(Path(check_features.__file__))
    ):
        raise ValueError("Missing or unverified fit")
    receipts = json.loads((folder / "first.receipt.json").read_bytes())
    meta = dict(
        plan=digest(protocol),
        inputs=inputs,
        training=model["fit"],
        omitted=receipts["omitted"],
        sources={},
        code={p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    )
    totals = Counter()
    ledger = []
    records = []
    for key in replay.GRID:
        path = folder / (key + ".audit.json")
        data = json.loads(path.read_bytes())
        if (
            data["name"] != key
            or data["source"] != digest(folder / (key + ".json"))
            or data["code"] != digest(Path(audit.__file__))
        ):
            raise ValueError("Unverified account")
        totals.update(data["counts"])
        meta["sources"][key] = dict(check=digest(path), replay=data["source"])
        ledger.extend(data["rows"])
        records.extend(assess(r) for r in data["completions"])
    files = {
        "wallets.csv": csv_bytes(ledger),
        "scores.csv": csv_bytes(records),
        "calibration.csv": csv_bytes(calibration(records)),
    }
    meta["counts"] = dict(totals)
    meta["files"] = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    files["audit.json"] = (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    protocol = args.out / (PREFIX + "protocol.md")
    for suffix, data in reports(args.folder, protocol).items():
        target = args.out / (PREFIX + suffix)
        if args.check:
            if target.read_bytes() != data:
                raise ValueError("Changed file", suffix)
        else:
            with target.open("xb") as file:
                file.write(data)
        print(target.name, len(data))


if __name__ == "__main__":
    main()
