"""One checked training matrix per cutoff, including the original managed targets."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.merchant import fit as merchant
from ml.resale import fit, model
from ml.roundtrip.fit import sample_weights
from ml.roundtrip.market import digest


def prepare(tape, roots, queue_path, reference, labels, output):
    queue = json.loads(queue_path.read_bytes())
    original = json.loads(reference.read_bytes())
    model.validate(original)
    if (
        queue["sources"] != original["sources"]
        or queue["fit"]["cutoff"] != original["fit"]["cutoff"]
    ):
        raise ValueError("Training sources differ")
    source = pd.concat(merchant.samples(tape, roots, queue), ignore_index=True)
    data, lookup = merchant.prepare(source, queue)
    del source
    prior, truth = fit.targets(data, labels, queue)
    del data
    if lookup != original["memory"] or len(prior) != original["fit"]["orders"]:
        raise ValueError("Expected the original dated tables and order counts")
    matrix = prior.loc[:, list(model.FIELDS)].copy()
    matrix["weight"] = sample_weights(prior)
    for k in model.BOUNDS:
        matrix["target_" + k] = truth["repriced"][k].to_numpy()
    if output.suffix != ".parquet" or output.exists() or output.with_suffix(".json").exists():
        raise ValueError("Use a new parquet file")
    matrix.to_parquet(output, index=False)
    if not pd.read_parquet(output).equals(matrix):
        raise ValueError("Training matrix changed on disk")
    manifest = dict(
        reference=digest(reference),
        queue=digest(queue_path),
        matrix=digest(output),
        orders=len(matrix),
        cutoff=original["fit"]["cutoff"],
    )
    merchant.save(output.with_suffix(".json"), manifest)
    print(manifest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--panels", nargs=3, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.market, args.panels, args.queue, args.reference, args.labels, args.out)


if __name__ == "__main__":
    main()
