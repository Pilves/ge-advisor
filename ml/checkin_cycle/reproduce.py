"""Reproduce the supplemental menu and all early weights in numeric visit order."""

import argparse
import json
from pathlib import Path

from ml.checkin_cycle import audit, early
from ml.checkin_study import charts, train
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import HOUR, Market, digest


def verify(work, root, extra):
    market = work / "tape"
    token = digest(market / "manifest.json")
    first = Market(market)
    if min(first.catalogues) != early.FIRST_CATALOGUE:
        raise ValueError("Wrong first recorded item data")
    charts.generate(first, extra / "charts", [(early.MISSING + 12 * HOUR, 12, 12)], token)
    meta = json.loads((extra / "early.receipt.json").read_bytes())
    original = json.loads((root / "pair.receipt.json").read_bytes())["examples"]
    files = sorted(original, key=lambda x: tuple(map(int, x.split("-"))))
    checks = {}
    for key in files:
        stamp, buy, sell = map(int, key.split("-"))
        if stamp + (buy + sell) * HOUR + charts.OFFSET < early.CUT:
            proof = root / "training" / (key + ".json")
            data = proof.with_suffix(".parquet")
            if (
                digest(proof) != original[key]
                or digest(data) != json.loads(proof.read_bytes())["data"]
            ):
                raise ValueError("Unrecognised training windows")
            checks[key] = original[key]
    if checks != meta["examples"] or token != meta["market"]:
        raise ValueError("The reference used a different dataset")
    original_fit = train.fit(root / "training", checks)
    model = json.loads((extra / "early.json").read_bytes())
    if not (
        original_fit["fit"]["last_target"] == model["fit"]["last_target"] < early.CUT
        and json.loads(json.dumps(original_fit["heads"])) == model["heads"]
        and digest(extra / "early.json") == meta["model"]
    ):
        raise ValueError("The recorded training run cannot be reproduced")
    raw = audit.Raw(work, root, extra)
    coverage = audit.availability(raw)
    if [r["t"] for r in coverage if not raw.menu(r["t"])] != [1794254400, 1794902400]:
        raise ValueError("Unexpected gaps in pricing or item data")
    return dict(model=meta["model"], heads=list(original_fit["heads"]), coverage=coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "root", "extra"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = verify(args.study, args.root, args.extra)
    path = args.extra / "cross.json"
    if path.exists():
        if json.loads(path.read_bytes()) != result:
            raise ValueError("Changed early fit or receipts")
    else:
        write_json(path, result)
    print("All early regressors reproduced. Market clocks", len(result["coverage"]))


if __name__ == "__main__":
    main()
