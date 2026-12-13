"""In-sample errors for the full training set, to compare with later ticket errors."""

import argparse
from pathlib import Path

from ml.merchant_groups import fit as grouped
from ml.merchant_training import ROUNDS, diagnostics, fit, key, replay
from ml.ranker_refit_build import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh result")
    frame, meta, original = grouped.read(args.matrix, args.reference)
    rows = fit.labels(args.labels, original, frame)
    _, models, checks, samples = replay.load(args.reference, args.models)
    if samples[0]["rows"] != meta["orders"] or meta["reference"] != checks["reference"]:
        raise ValueError("Incompatible reference data")
    candidates = {key(0, n): models[key(0, n)] for n in ROUNDS}
    report = diagnostics.errors(frame, rows, candidates)
    write_json(args.out, dict(training=meta, models=checks, results=report))
    print(report["orders"], "earlier orders", flush=True)


if __name__ == "__main__":
    main()
