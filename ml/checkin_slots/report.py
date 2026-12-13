"""Export audited balances without raw market data or local paths."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from ml.checkin_receipts import check, digest, read

PREFIX = "merchant-checkin-slots-"


def report(folder, out):
    base = Path(__file__).parent
    counts = Counter()
    data = []
    receipts = {}
    for name in ("main", "rule", "learned", "small", "large"):
        evidence = folder / (name + ".audit.json")
        proof = read(evidence)
        path = folder / (name + ".json")
        check(
            proof["code"] == digest(base / "audit.py")
            and proof["name"] == name
            and proof["source"] == digest(path)
            and read(path)["code"] == digest(base / "replay.py"),
            "Changed evidence",
        )
        counts.update(proof["counts"])
        receipts[name] = dict(audit=digest(evidence), source=proof["source"])
        data.extend(proof["rows"])
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=data[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    ledger = text.getvalue().encode()
    meta = dict(
        plan=digest(out / (PREFIX + "protocol.md")),
        controls=digest(out / "merchant-checkin-fraction-wallets.csv"),
        accounts=hashlib.sha256(ledger).hexdigest(),
        code={f.name: digest(f) for f in sorted(base.glob("*.py"))},
        inputs=receipts,
        counts=counts,
    )
    return {
        "wallets.csv": ledger,
        "audit.json": (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, content in report(args.folder, args.out).items():
        target = args.out / (PREFIX + name)
        if args.check:
            check(target.read_bytes() == content, "Changed summary")
        else:
            with target.open("xb") as file:
                file.write(content)
        print(target.name, len(content))


if __name__ == "__main__":
    main()
