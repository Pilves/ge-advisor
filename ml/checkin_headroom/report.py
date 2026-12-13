"""Publish summary tables for the certified offline comparisons."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from ml.checkin_headroom import audit, panel, picker, solve
from ml.roundtrip.market import digest

PREFIX = "merchant-checkin-headroom-"


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def export(folder, protocol):
    info = dict(
        plan=digest(protocol), program=digest(Path(__file__)), files={}, inputs={}, profiles={}
    )
    totals = Counter()
    ledger = []
    schedules = []
    for key in panel.CASES:
        receipt = folder / f"valid-{key}.json"
        proof = json.loads(receipt.read_bytes())
        if proof["source"] != digest(panel.filename(folder, key)):
            raise ValueError("Changed volume histories")
        info["profiles"][key] = proof
        for capital in panel.stakes(key):
            path = audit.path(folder, key, capital)
            v = json.loads(path.read_bytes())
            if (
                v["code"] != digest(Path(audit.__file__))
                or v["validation"] != digest(receipt)
                or v["source"] != digest(picker.path(folder, key, capital))
            ):
                raise ValueError("Changed replay or audit")
            info["inputs"][path.name] = digest(path)
            totals.update(v["counts"])
            for at in panel.STARTS:
                name = solve.bounds_file(folder, key, capital, at)
                d = json.loads(name.read_bytes())
                stamp = v["certificates"][str(at)]
                if (
                    stamp["source"] != digest(name)
                    or stamp["ceiling"] != d["upper"]
                    or stamp["gain"] != d["planned"]
                    or d["source"] != proof["source"]
                ):
                    raise ValueError("Missing or changed certificate")
                schedules.append(
                    dict(
                        key=key,
                        capital=capital,
                        at=at,
                        columns=d["columns"],
                        rows=d["rows"],
                        restricted=d["restricted"],
                        positive=len(d["multipliers"]),
                        gain=d["planned"],
                        upper=d["upper"],
                        orders=len(d["orders"]),
                        sha256=stamp["source"],
                    )
                )
            ledger.extend(v["rows"])
    info["totals"] = dict(totals)
    data = {"wallets.csv": csv_bytes(ledger), "bounds.csv": csv_bytes(schedules)}
    info["files"] = {k: hashlib.sha256(v).hexdigest() for k, v in data.items()}
    info["code"] = {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    data["audit.json"] = (json.dumps(info, indent=2, sort_keys=True) + "\n").encode()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    protocol = args.out / (PREFIX + "protocol.md")
    for suffix, data in export(args.folder, protocol).items():
        target = args.out / (PREFIX + suffix)
        if args.check:
            if target.read_bytes() != data:
                raise ValueError("Report changed", target)
        else:
            with target.open("xb") as file:
                file.write(data)
        print(target.name, len(data))


if __name__ == "__main__":
    main()
