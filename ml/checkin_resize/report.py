"""Generate the order resizing tables from audited execution histories."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from ml.checkin_headroom.report import csv_bytes
from ml.checkin_resize import audit, replay
from ml.roundtrip.market import digest

PREFIX = "merchant-checkin-resize-"


def outputs(source, protocol):
    info = dict(
        plan=digest(protocol),
        program=digest(Path(__file__)),
        files={},
        code={p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    )
    totals = Counter()
    rows = []
    for name in replay.GRID:
        file = source / f"{name}.audit.json"
        result = json.loads(file.read_bytes())
        if (
            result["name"] != name
            or result["source"] != digest(source / (name + ".json"))
            or result["code"] != digest(Path(audit.__file__))
        ):
            raise ValueError("Check file changed")
        info["files"][name] = dict(audit=digest(file), orders=result["source"])
        totals.update(result["counts"])
        rows.extend(result["rows"])
    ledger = csv_bytes(rows)
    info["counts"] = dict(totals)
    info["ledger"] = hashlib.sha256(ledger).hexdigest()
    return {
        "wallets.csv": ledger,
        "audit.json": (json.dumps(info, indent=2, sort_keys=True) + "\n").encode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    protocol = args.out / (PREFIX + "protocol.md")
    for suffix, data in outputs(args.folder, protocol).items():
        target = args.out / (PREFIX + suffix)
        if args.check:
            if target.read_bytes() != data:
                raise ValueError("Unmatched report")
        else:
            with target.open("xb") as file:
                file.write(data)
        print(target.name, len(data))


if __name__ == "__main__":
    main()
