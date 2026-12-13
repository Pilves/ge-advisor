"""Reprice every feasible planner quantity at each original training opportunity."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.merchant import memory
from ml.merchant import model as merchant
from ml.merchant.fit import save
from ml.merchant_groups import fit as grouped
from ml.merchant_stacks import CAPITAL, LIMIT, SLOTS
from ml.merchant_training.fit import labels as original_labels
from ml.resale import labels, model
from ml.roundtrip import fit, managed, selection
from ml.roundtrip.market import DAY, Market, digest, midnight
from ml.roundtrip.outcomes import HORIZON
from ml.roundtrip.quotes import FIELDS, path_for, read_day


def ladder(frame, original):
    """Map unique ascending choices to their source row and a single nearest quantity."""
    if len(frame) != len(original) or not frame.index.equals(pd.RangeIndex(len(frame))):
        raise ValueError("Expected one original quantity per ordered opportunity")
    levels, item, qty = selection.sizes(frame.assign(source=np.arange(len(frame))), CAPITAL, SLOTS)
    if levels.empty:
        raise ValueError("Empty day's choice set")
    source = levels.source.to_numpy()[item]
    original = np.asarray(original, dtype=np.int64)
    index = pd.DataFrame(dict(source=source, qty=qty))
    repeated = source[1:] == source[:-1]
    if (
        (original < 2).any()
        or (qty < 2).any()
        or (qty * frame.bid.to_numpy()[source] > LIMIT).any()
        or (np.diff(source) < 0).any()
        or (np.diff(qty)[repeated] <= 0).any()
    ):
        raise ValueError("Invalid or unordered quantity choices")
    index["level"] = index.groupby("source", sort=False).cumcount()
    gap = (index.qty - original[source]).abs()
    index["exact"] = gap == 0
    index["nearest"] = False
    # The first minimum is the smaller size in a tie.
    index.loc[gap.groupby(index.source, sort=False).idxmin(), "nearest"] = True
    if index.level.max() > 3 or (index.exact & ~index.nearest).any():
        raise ValueError("Wrong number of choices or invalid nearest match")
    return index


def recover(market, quotes, rows, cutoff):
    """Require the original labels and the matching quote panel to identify the same menu."""
    selection_rows = quotes.loc[quotes.ts % HORIZON == 30]
    reference = fit.examples(market, selection_rows, cutoff, execution="queue")
    if reference is None:
        raise ValueError("Original menu no longer supported")
    keys = ["ts", "item_id", "qty", "bid", "unit_profit", "available"]
    pd.testing.assert_frame_equal(
        rows[keys], reference[keys].reset_index(drop=True), check_exact=True
    )
    seek = ["ts", "item_id", "bid", "ask", "unit_profit"]
    frame = rows[seek].merge(selection_rows, on=seek, how="left", sort=False, validate="one_to_one")
    if frame.buy_limit.isna().any():
        raise ValueError("Selected price no longer in menu")
    return frame[list(FIELDS)]


def inputs(market, frame, rows, original, index):
    """Check all existing order features and let only size-dependent values change."""
    n = len(rows)
    source = index.source.to_numpy()
    order = np.concatenate([np.arange(n), source])
    sizes = np.concatenate([rows.qty.to_numpy(), index.qty.to_numpy()])
    _, design = merchant.inputs(market, frame, order, sizes)
    priors = original[list(memory.FIELDS)].iloc[order].reset_index(drop=True)
    design = pd.concat([design, priors], axis=1)
    if tuple(design) != model.FIELDS or not np.isfinite(design.to_numpy(dtype=float)).all():
        raise ValueError("Unexpected feature matrix")
    pd.testing.assert_frame_equal(
        design.iloc[:n], original[list(model.FIELDS)], check_exact=True, check_dtype=False
    )
    new = design.iloc[n:].reset_index(drop=True)
    matched = index.exact.to_numpy()
    pd.testing.assert_frame_equal(
        new.loc[matched].reset_index(drop=True),
        original[list(model.FIELDS)].iloc[source[matched]].reset_index(drop=True),
        check_exact=True,
        check_dtype=False,
    )
    return new


def targets(market, factory, rows, index, cutoff):
    """Recompute every outcome independently, including the original sizes that reappear."""
    source = rows.iloc[index.source].reset_index(drop=True)
    tickets = source.assign(qty=index.qty)
    pieces = []
    for _, batch in tickets.groupby(index.level, sort=True):
        result = labels.measure(market, factory, batch, cutoff)
        if len(result) != len(batch):
            raise ValueError("An offered quantity lost its outcome")
        result.index = batch.index
        pieces.append(result)
    outcomes = pd.concat(pieces).sort_index()
    terms = [*labels.TERMS, "available"]
    pd.testing.assert_frame_equal(outcomes[terms], tickets[terms], check_exact=True)
    pd.testing.assert_frame_equal(
        outcomes.loc[index.exact], source.loc[index.exact], check_exact=True
    )
    return outcomes


def prepare(tape, roots, matrix, reference, folder, start, stop, out):
    data, meta, base = grouped.read(matrix, reference)
    original = original_labels(folder, base, data)
    cutoff = meta["cutoff"]
    if (
        not start < stop <= cutoff
        or start % DAY
        or stop % DAY
        or digest(tape / "manifest.json") != base["sources"]["market"]
    ):
        raise ValueError("Use full dates in the original training archive")
    market = Market(tape)
    factory = managed.wrapper(market, cutoff)
    out.mkdir(parents=True, exist_ok=True)
    for day, indices in original.groupby(original.ts // DAY, sort=True).indices.items():
        t = int(day * DAY)
        if not start <= t < stop:
            continue
        dest = path_for(out, t)
        summary = dest.with_suffix(".json")
        expected = base["sources"]["panels"][dest.name]
        proof = dict(
            training=meta,
            source=expected,
            label=digest(folder / dest.name),
            code=digest(Path(__file__)),
            capital=CAPITAL,
            slots=SLOTS,
        )
        if summary.exists():
            saved = json.loads(summary.read_bytes())
            if saved["inputs"] != proof or saved["matrix"] != digest(dest):
                raise ValueError("A previous output has changed")
            print("Reused", dest.name, saved["orders"], flush=True)
            continue
        sources = [p for r in roots if (p := path_for(r, t)).exists() and digest(p) == expected]
        if len(sources) != 1:
            raise ValueError("Expected one matching quote panel")
        panel = sources[0]
        catalog = json.loads((panel.parent / "quotes.json").read_bytes())
        if catalog["market"] != base["sources"]["market"]:
            raise ValueError("Unmatched price archive")
        rows = original.iloc[indices].reset_index(drop=True)
        features = data.iloc[indices].reset_index(drop=True)
        frame = recover(market, read_day(panel, t, catalog["stride"]), rows, cutoff)
        index = ladder(frame, rows.qty)
        design = inputs(market, frame, rows, features, index)
        truth = targets(market, factory, rows, index, cutoff)
        flags = index[["source", "level", "exact", "nearest"]].copy()
        flags["source"] = indices[index.source.to_numpy()]
        combined = pd.concat([flags, design, truth.add_prefix("outcome_")], axis=1)
        temp = dest.with_suffix(".partial")
        combined.to_parquet(temp, index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(temp), combined, check_exact=True)
        temp.replace(dest)
        values = dict(
            inputs=proof,
            matrix=digest(dest),
            original=len(rows),
            capped=int((rows.bid * rows.qty <= LIMIT).sum()),
            available=int(index.source.nunique()),
            nearest=int(index.nearest.sum()),
            exact=int(index.exact.sum()),
            orders=len(index),
            first=int(truth.ts.min()),
            last_receipt=int(truth.available.max()),
        )
        if not values["exact"] <= values["capped"] <= values["available"] == values["nearest"]:
            raise ValueError("Unexplained missing or repeated opportunities")
        save(summary, values)
        print(dest.name, len(rows), values["exact"], len(index), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("market", "matrix", "reference", "labels", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--quotes", nargs="+", required=True, type=Path)
    parser.add_argument("--start", required=True, type=midnight)
    parser.add_argument("--stop", required=True, type=midnight)
    args = parser.parse_args()
    prepare(
        args.market,
        args.quotes,
        args.matrix,
        args.reference,
        args.labels,
        args.start,
        args.stop,
        args.out,
    )
