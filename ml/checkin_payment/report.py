"""Export accounting and pace figures without order or account identifiers."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from ml.checkin_headroom.report import csv_bytes
from ml.checkin_payment import audit, replay
from ml.checkin_receipts import check, digest, read

PREFIX = "merchant-checkin-payment-"


def release(folder, protocol):
    results = []
    tests = []
    inputs = {}
    counts = Counter()
    prices = {}
    for name in replay.GRID:
        path = folder / (name + ".json")
        proof = folder / (name + ".audit.json")
        doc = read(proof)
        check(doc["source"] == digest(path) and doc["audit"] == digest(audit.__file__), "Audit")
        original = read(path)
        check(not prices or prices == original["quotes"], "Quote archive changed")
        prices = original["quotes"]
        counts.update(doc["counts"])
        inputs[name] = dict(
            order_file=digest(path),
            original=original["benchmark"],
            audit=digest(proof),
        )
        for row in doc["rows"]:
            key = len(results) + 1
            for record in row.pop("tests"):
                tests.append(dict(wallet=key, **record))
            results.append(dict(wallet=key, **row))
    data = {
        "wallets.csv": csv_bytes(results),
        "observations.csv": csv_bytes(tests),
        "quotes.csv": csv_bytes(
            [
                dict(t=t, price=price, reference=reference)
                for t, (price, reference) in sorted(prices.items())
            ]
        ),
    }
    doc = dict(
        plan=digest(protocol),
        counts=counts,
        inputs=inputs,
        files={k: hashlib.sha256(v).hexdigest() for k, v in data.items()},
        code={q.name: digest(q) for q in sorted(Path(__file__).parent.glob("*.py"))},
    )
    data["audit.json"] = (json.dumps(doc, sort_keys=True, indent=2) + "\n").encode()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for suffix, payload in release(args.folder, args.out / (PREFIX + "protocol.md")).items():
        target = args.out / (PREFIX + suffix)
        if args.check:
            check(target.read_bytes() == payload, "Report changed")
        else:
            with target.open("xb") as file:
                file.write(payload)
        print(target.name, len(payload))


if __name__ == "__main__":
    main()
