"""Reproduce the November 26 fit from a dated prefix of the verified December 2 inputs."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.merchant import memory
from ml.merchant.fit import save
from ml.merchant_groups import fit as grouped
from ml.merchant_refresh.fit import assemble
from ml.merchant_training.fit import labels
from ml.resale import model
from ml.roundtrip import fit
from ml.roundtrip.market import DAY, Market, digest, midnight
from ml.roundtrip.outcomes import HORIZON
from ml.roundtrip.quotes import path_for, read_day


def reconstruct(tape, roots, original, at):
    """Rebuild the table from the original standing outcomes, including the November gap."""
    market = Market(tape)
    if original["sources"]["market"] != digest(tape / "manifest.json"):
        raise ValueError("Mismatched market")
    history = []
    for day in range(at - memory.WINDOW, at, DAY):
        source = path_for(roots[0], day)
        expected = original["sources"]["panels"].get(source.name)
        if expected is None:
            if day != midnight("2026-11-17"):
                raise ValueError("Unexpected missing training date")
            continue
        matching = [p for r in roots if (p := path_for(r, day)).exists() and digest(p) == expected]
        if len(matching) != 1:
            raise ValueError("Check original quote panel")
        path = matching[0]
        manifest = json.loads((path.parent / "quotes.json").read_bytes())
        frame = read_day(path, day, manifest["stride"])
        tickets = fit.examples(market, frame.loc[frame.ts % HORIZON == 30], at, execution="queue")
        if tickets is not None:
            history.append(tickets[list(memory.INPUTS)])
    return memory.summarize(pd.concat(history, ignore_index=True), at)


def train(tape, roots, first_matrix, second_matrix, earlier, later, folder):
    nov, initial, older = grouped.read(first_matrix, earlier)
    dec, meta, terminal = grouped.read(second_matrix, later)
    early = labels(folder, older, nov)
    rows = labels(folder, terminal, dec)
    begin = midnight("2026-11-18")
    cutoff = midnight("2026-11-26")
    end = midnight("2026-12-02")
    columns = list(model.FIELDS)
    if older["fit"]["cutoff"] != begin or terminal["fit"]["cutoff"] != end:
        raise ValueError("Unexpected comparison periods")
    pd.testing.assert_frame_equal(rows.iloc[: len(early)], early, check_exact=True)
    pd.testing.assert_frame_equal(dec.iloc[: len(early)][columns], nov[columns], check_exact=True)
    del nov
    valid = (rows.ts + HORIZON < cutoff) & (rows.available < cutoff)
    orders = rows.loc[valid].reset_index(drop=True)
    design = dec.loc[valid, columns].reset_index(drop=True)
    del dec, rows
    if reconstruct(tape, roots, terminal, begin) != older["memory"]:
        raise ValueError("November 18 table differs")
    if reconstruct(tape, roots, terminal, end) != terminal["memory"]:
        raise ValueError("December 2 table differs")
    history = reconstruct(tape, roots, terminal, cutoff)
    proof = dict(
        reference=initial["reference"],
        previous_matrix=initial["matrix"],
        source=meta["matrix"],
        cutoff=cutoff,
    )
    return assemble(design, orders, older, cutoff, history, proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("tape", "early_matrix", "final_matrix", "early", "final", "labels", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--quotes", nargs="+", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = train(
        args.tape,
        args.quotes,
        args.early_matrix,
        args.final_matrix,
        args.early,
        args.final,
        args.labels,
    )
    save(args.out, result)
    print(result["fit"], digest(args.out))
