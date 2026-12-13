"""Release audited totals, portfolio changes and item and calendar effects."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from ml.checkin_allocation import audit, opening, rebuild, replay
from ml.checkin_headroom.report import csv_bytes
from ml.checkin_receipts import check, digest, read

PREFIX = "merchant-checkin-allocation-"


def outputs(folder, protocol):
    inputs = {}
    totals = Counter()
    ledger = []
    effects = []
    for name in replay.GRID:
        path = folder / f"{name}.audit.json"
        data = read(path)
        check(
            data["name"] == name
            and data["source"] == digest(folder / (name + ".json"))
            and data["code"]
            == {p.name: digest(p) for p in (Path(audit.__file__), Path(rebuild.__file__))},
            "Changed audit",
        )
        inputs[name] = dict(source=data["source"], audit=digest(path))
        totals.update(data["counts"])
        for row in data["rows"]:
            number = len(ledger) + 1
            for kind in ("by_item", "daily"):
                for key, gp in sorted(row.pop(kind).items()):
                    effects.append(dict(wallet=number, level=kind, key=key, gp=gp))
            ledger.append(dict(wallet=number, **row))
    result = {
        "wallets.csv": csv_bytes(ledger),
        "contributions.csv": csv_bytes(effects),
        "opening.json": (folder / "first-comparable.json").read_bytes(),
    }
    doc = dict(
        plan=digest(protocol),
        inputs=inputs,
        first=opening.FIRST,
        counts=totals,
        files={k: hashlib.sha256(v).hexdigest() for k, v in result.items()},
        code={q.name: digest(q) for q in sorted(Path(__file__).parent.glob("*.py"))},
    )
    result["audit.json"] = (json.dumps(doc, sort_keys=True, indent=2) + "\n").encode()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    protocol = args.out / (PREFIX + "protocol.md")
    for name, data in outputs(args.folder, protocol).items():
        dest = args.out / (PREFIX + name)
        if args.check:
            check(dest.read_bytes() == data, "Unmatched report")
        else:
            with dest.open("xb") as file:
                file.write(data)
        print(dest.name, len(data))


if __name__ == "__main__":
    main()
