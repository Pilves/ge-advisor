"""Append only new completed training dates. Leave the older sample unchanged."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.merchant import memory, recent
from ml.merchant.fit import save
from ml.merchant_training.diagnostics import labelled
from ml.resale import model
from ml.roundtrip.market import DAY, Market, digest
from ml.roundtrip.quotes import path_for


def dated_inputs(data, rows, archive, first, stop):
    """Replace the seven fixed-cutoff priors by the strict midnight priors used in training."""
    if (
        len(data) != len(rows)
        or tuple(data) != model.FIELDS
        or not rows.ts.is_monotonic_increasing
        or rows.duplicated(["ts", "item_id"]).any()
        or not rows.ts.between(first, stop, inclusive="left").all()
        or not ((rows.ts < rows.available) & (rows.available < stop)).all()
    ):
        raise ValueError("Check the dated inputs and labels")
    tables = []
    for day, block in rows.groupby(rows.ts // DAY, sort=True):
        when = int(day * DAY)
        window = archive["windows"][str(when)]
        if not window["last_issue"] < window["last_receipt"] < when == window["as_of"]:
            raise ValueError("The item history includes an unpublished result")
        tables.append(memory.lookup(window["memory"], block.item_id))
    result = data.reset_index(drop=True).copy()
    result[list(memory.FIELDS)] = pd.concat(tables, ignore_index=True)
    return result


def extend(tape, quotes, reference, history, out):
    base = json.loads(reference.read_bytes())
    model.validate(base)
    archive = json.loads(history.read_bytes())
    first, stop = base["fit"]["cutoff"], archive["last"]
    if (
        archive["schema"] != recent.SCHEMA
        or not first == archive["first"] < stop
        or archive["windows"][str(first)]["memory"] != base["memory"]
        or not archive["market"] == base["sources"]["market"] == digest(tape / "manifest.json")
    ):
        raise ValueError("Incompatible reference or dated item tables")
    panels = {}
    for day in range(first, stop, DAY):
        path = path_for(quotes, day)
        panels[path.name] = digest(path)
        if (
            archive["panels"][path.name] != panels[path.name]
            or path.name in base["sources"]["panels"]
        ):
            raise ValueError("Mismatched or overlapping panels")
    if out.exists() or out.with_suffix(".json").exists():
        raise FileExistsError(out)
    data, rows = labelled(Market(tape), quotes, first, stop, base)
    data = dated_inputs(data, rows, archive, first, stop)
    if not (rows.ts + base["fit"]["horizon"] < stop).all():
        raise ValueError("A label has not matured")
    combined = pd.concat([data, rows.add_prefix("outcome_")], axis=1)
    combined.to_parquet(out, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(out), combined, check_exact=True)
    meta = dict(
        matrix=digest(out),
        reference=digest(reference),
        history=digest(history),
        panels=panels,
        start=first,
        cutoff=stop,
        orders=len(rows),
        last_receipt=int(rows.available.max()),
    )
    save(out.with_suffix(".json"), meta)
    print("New supported orders", len(rows), "last receipt", meta["last_receipt"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("market", "quotes", "reference", "history", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    extend(args.market, args.quotes, args.reference, args.history, args.out)
