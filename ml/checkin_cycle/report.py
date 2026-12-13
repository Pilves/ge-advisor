"""Publish one row per independently verified scenario and per payment deadline."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from ml.checkin_cycle import audit, early, replay
from ml.checkin_study import train
from ml.roundtrip.market import DAY, digest

PREFIX = "merchant-checkin-cycle-"
LABELS = ["capital", "at", "better", "buy", "sell", "method", "cycle"]
VALUE = [
    "t",
    "gp",
    "realized",
    "drawdown",
    "basis",
    "marked",
    "cash",
    "paid",
    "saved",
    "slots",
    "unsold",
    "successful",
]


def read(path):
    return json.loads(path.read_bytes())


def table(values):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=values[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(values)
    return stream.getvalue().encode()


def expected_cases(n):
    return {
        (t, r.better, r.buy, r.sell, method, bill)
        for t in early.STARTS
        for r in replay.choices(n)
        for method in (replay.PRIMARY, *replay.CONTROLS)
        for bill in ("bundle", "single")
    }


def export(root, protocol):
    claims = read(root / "cross.json")
    if set(claims["heads"]) != set(train.HEADS) or claims["model"] != digest(root / "early.json"):
        raise ValueError("Unconfirmed early weights")
    control = read(root / "control.json")
    if (
        len(control["rows"]) != 154
        or control["source"]["models"]["reference"]["wallets"] != 154
        or control["source"]["code"] != digest(Path(replay.__file__))
    ):
        raise ValueError("Expected the matched 14-day histories")
    wallets, payments = [], []
    totals = Counter()
    sources = {}
    common = None
    for n in train.ACCOUNT:
        p = root / f"{n}.json"
        data = read(p)
        checks = p.with_suffix(".audit.json")
        proof = read(checks)
        expected = expected_cases(n)
        source = data["source"]
        if common is None:
            common = source
        if (
            proof["source"] != digest(p)
            or proof["code"] != digest(Path(audit.__file__))
            or data["capital"] != n
            or source != common
            or source["code"] != digest(Path(replay.__file__))
            or proof["totals"]["accounts"] != len(expected)
            or proof["availability"] != claims["coverage"]
            or source["models"]["early"]["sha256"] != claims["model"]
            or source["models"]["later"] != control["source"]["models"]["later"]
            or {int(t) for t, d in source["charts"].items() if d["omitted"]}
            != {1794254400, early.MISSING}
        ):
            raise ValueError("Different simulation or source", n)
        sources[n] = dict(data=digest(p), check=digest(checks))
        totals.update(proof["totals"])
        for r in data["rows"]:
            expected.remove(audit.identity(r))
            ident = {k: r[k] for k in LABELS}
            detail = {k: r[k] for k in VALUE}
            tracker = r["observed"]
            wallets.append(
                dict(
                    **ident,
                    **detail,
                    visits=r["counts"]["visits"],
                    bids=r["counts"]["bids"],
                    switched=tracker["step_down"] if tracker else False,
                    first_requested=tracker["requested"] if tracker else 0,
                    first_sold=tracker["sold"] if tracker else 0,
                )
            )
            for bill in r["bills"]:
                payments.append(dict(**ident, **bill))
        if expected:
            raise ValueError("Some scenarios are missing")
    if len(wallets) != totals["accounts"] or len(payments) != totals["bills"]:
        raise ValueError("Missing or repeated accounts")
    coverage = []
    for t in early.STARTS:
        stop = t + 45 * DAY
        times = Counter()
        for row in claims["coverage"]:
            if t <= row["t"] < stop:
                times.update({k: v for k, v in row.items() if k != "t"})
        clocks = [v for k, v in common["charts"].items() if t <= int(k) < stop]
        if len(clocks) != 90 or sum(times.values()) != 90 * 143:
            raise ValueError("Incomplete market span")
        coverage.append(
            dict(
                at=t,
                t=stop,
                visits=len(clocks),
                projected=sum(z["projected"] for z in clocks),
                omitted=sum(z["omitted"] for z in clocks),
                **times,
            )
        )
    out = {
        label + ".csv": table(values)
        for label, values in (("wallets", wallets), ("bills", payments), ("coverage", coverage))
    }
    data = dict(
        protocol=digest(protocol),
        control=digest(root / "control.json"),
        matched=len(control["rows"]),
        inputs=sources,
        market=common["market"],
        later=common["later"],
        models=common["models"],
        totals=totals,
        sources={path.name: digest(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
        exports={name: hashlib.sha256(b).hexdigest() for name, b in out.items()},
    )
    out["audit.json"] = (
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    protocol = args.output / (PREFIX + "protocol.md")
    for label, content in export(args.source, protocol).items():
        target = args.output / (PREFIX + label)
        if args.check:
            if target.read_bytes() != content:
                raise ValueError("Different existing output", label)
        else:
            with target.open("xb") as file:
                file.write(content)
        print(label, len(content), flush=True)


if __name__ == "__main__":
    main()
