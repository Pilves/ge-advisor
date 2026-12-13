"""Rebuild the four outcomes using only the specified quantities from each menu."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.merchant.fit import save
from ml.merchant_groups import fit as grouped
from ml.merchant_refresh.fit import train
from ml.merchant_stacks import CAPITAL, LIMIT, POLICIES, SLOTS, prepare
from ml.merchant_training.fit import labels
from ml.resale import model
from ml.roundtrip.market import DAY, digest
from ml.roundtrip.outcomes import HORIZON

SCHEMA = "repriced-stacks-v1"


def original(matrix, reference, folder, archive):
    """Earlier fits can use the shared grid only if their full training prefix agrees."""
    data, meta, base = grouped.read(matrix, reference)
    truth = labels(folder, base, data)
    sources = json.loads(archive.with_suffix(".json").read_bytes())
    if sources != meta:
        if (
            sources["cutoff"] <= meta["cutoff"]
            or sources["orders"] <= meta["orders"]
            or digest(archive) != sources["matrix"]
        ):
            raise ValueError("Incompatible shared training archive")
        columns = [k for k in data if k != "weight"]
        shared = pd.read_parquet(archive, columns=columns).iloc[: len(data)]
        pd.testing.assert_frame_equal(data[columns], shared, check_exact=True)
    return data, truth, meta, base, sources


def inventory(grid, folder, base, sources):
    proof, counts = (
        {},
        dict.fromkeys(("original", "capped", "available", "nearest", "exact", "orders"), 0),
    )
    for name, checksum in sorted(base["sources"]["panels"].items()):
        p = grid / name
        receipt = p.with_suffix(".json")
        info = json.loads(receipt.read_bytes())
        expected = dict(
            training=sources,
            source=checksum,
            label=digest(folder / name),
            code=digest(Path(prepare.__file__)),
            capital=CAPITAL,
            slots=SLOTS,
        )
        if (
            info["inputs"] != expected
            or info["matrix"] != digest(p)
            or not base["fit"]["first_issue"]
            <= info["first"]
            < info["last_receipt"]
            < base["fit"]["cutoff"]
            or not 0
            < info["exact"]
            <= info["capped"]
            <= info["available"]
            == info["nearest"]
            <= info["original"]
            or not info["available"] <= info["orders"] <= 4 * info["available"]
        ):
            raise ValueError("Mismatched or incomplete quantity grid")
        proof[name] = digest(receipt)
        for k in counts:
            counts[k] += info[k]
    if counts["original"] != base["fit"]["orders"]:
        raise ValueError("Unaccounted training rows")
    counts["all_sizes"] = counts.pop("orders")
    return proof, counts


def validate_grid(part, data, truth, lo, hi):
    """Reconcile all price terms, support, nearest choices and overlapping labels."""
    target = part.filter(regex="^outcome_").rename(columns=lambda c: c.removeprefix("outcome_"))
    src = part.source.to_numpy()
    if (
        not len(src)
        or src.min() < lo
        or src.max() >= hi
        or not part.source.is_monotonic_increasing
        or part.duplicated(["source", "outcome_qty"]).any()
        or not target.qty.ge(2).all()
        or not (target.qty * target.bid <= LIMIT).all()
        or not (target.qty.groupby(part.source).diff().dropna() > 0).all()
        or not part.level.equals(part.groupby("source", sort=False).cumcount())
        or not part.level.between(0, 3).all()
    ):
        raise ValueError("Invalid training size or order")
    rows = truth.iloc[src].reset_index(drop=True)
    match = part.exact
    terms = ["ts", "item_id", "bid", "ask", "unit_profit", "available"]
    pd.testing.assert_frame_equal(target[terms], rows[terms], check_exact=True)
    eligible = truth.iloc[lo:hi]
    expected = eligible.index[eligible.bid * 2 <= LIMIT]
    distance = (target.qty - rows.qty).abs()
    if (
        not np.array_equal(part.source.unique(), expected)
        or not match.equals(distance.eq(0))
        or not np.array_equal(np.flatnonzero(part.nearest), distance.groupby(part.source).idxmin())
    ):
        raise ValueError("Missing feasible opportunities or inconsistent size tags")
    pd.testing.assert_frame_equal(target[match], rows[match], check_exact=True)
    fields = list(model.FIELDS)
    pd.testing.assert_frame_equal(
        part.loc[match, fields].reset_index(drop=True),
        data.iloc[src[match]][fields].reset_index(drop=True),
        check_exact=True,
        check_dtype=False,
    )
    return target


def expanded(grid, proof, counts, data, truth):
    x = np.empty((counts["all_sizes"], len(model.FIELDS)), dtype=float)
    tables, exact, nearest = [], [], []
    lo, pos = 0, 0
    for name, checksum in proof.items():
        file = grid / name
        receipt = file.with_suffix(".json")
        summary = json.loads(receipt.read_bytes())
        if digest(receipt) != checksum or digest(file) != summary["matrix"]:
            raise ValueError("Quantity grid changed")
        part = pd.read_parquet(file)
        hi = lo + summary["original"]
        result = validate_grid(part, data, truth, lo, hi)
        if (
            len(part) != summary["orders"]
            or part.exact.sum() != summary["exact"]
            or part.nearest.sum() != summary["nearest"]
            or result.available.max() != summary["last_receipt"]
            or result.ts.min() != summary["first"]
        ):
            raise ValueError("Quantity grid totals changed")
        x[pos : pos + len(part)] = part[list(model.FIELDS)].to_numpy(dtype=float)
        tables.append(result)
        exact.extend(part.source[part.exact].to_list())
        nearest.append(part.nearest.to_numpy())
        lo, pos = hi, pos + len(part)
    if lo != len(truth) or pos != len(x) or not np.isfinite(x).all():
        raise ValueError("Incomplete training sample")
    return (
        pd.DataFrame(x, columns=model.FIELDS),
        pd.concat(tables, ignore_index=True),
        np.array(exact, dtype=np.int64),
        np.flatnonzero(np.concatenate(nearest)),
    )


def verify_sample(target, cutoff, n):
    if (
        len(target) != n
        or not n
        or not target.ts.is_monotonic_increasing
        or not (target.ts % HORIZON == 30).all()
        or (target.ts + HORIZON >= cutoff).any()
        or not ((target.ts < target.available) & (target.available < cutoff)).all()
        or (target.bid <= 0).any()
        or (target.qty < 2).any()
        or (target.bid * target.qty > LIMIT).any()
        or target.duplicated(["ts", "item_id", "qty"]).any()
    ):
        raise ValueError("Invalid quantity or incomplete outcome before training cutoff")
    return dict(
        rows=n,
        menus=int(target.ts.nunique()),
        items=int(target.item_id.nunique()),
        dates=int((target.ts // DAY).nunique()),
        first=int(target.ts.min()),
        last_issue=int(target.ts.max()),
        last_receipt=int(target.available.max()),
    )


def run(matrix, reference, folder, archive, grid, out, policies):
    data, truth, meta, base, sources = original(matrix, reference, folder, archive)
    proof, counts = inventory(grid, folder, base, sources)
    all_x, all_y, exact, nearest = expanded(grid, proof, counts, data, truth)
    capped = np.flatnonzero(truth.bid * truth.qty <= LIMIT)
    print("Reconciled", counts, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for policy in policies:
        path = out / (policy + ".json")
        if path.exists():
            raise FileExistsError(path)
        if policy == "all_sizes":
            x, target = all_x, all_y
        elif policy == "nearest":
            x, target = all_x.iloc[nearest], all_y.iloc[nearest]
        else:
            rows = {"capped": capped, "exact": exact}[policy]
            x, target = data.iloc[rows], truth.iloc[rows]
        sample = verify_sample(target, meta["cutoff"], counts[policy])
        fitted = dict(
            schema=SCHEMA,
            policy=policy,
            training=meta,
            grid=proof,
            counts=counts,
            sample=sample,
            features=list(model.FIELDS),
            heads=train(x, target),
        )
        save(path, fitted)
        print(policy, sample, digest(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("matrix", "reference", "labels", "archive", "grid", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--policies", nargs="+", choices=POLICIES[1:], default=POLICIES[:0:-1])
    args = parser.parse_args()
    if len(set(args.policies)) != len(args.policies):
        parser.error("Choose distinct fits")
    run(args.matrix, args.reference, args.labels, args.archive, args.grid, args.out, args.policies)
