"""Measure cash recoverable from each final wallet under the same two-hour liquidation attempt."""

import argparse
import json
import math
from pathlib import Path

from ge_advisor import reference_data
from ge_advisor.engine.tax import net_proceeds
from ml import potion_patience_labels as labels
from ml.ranker_refit_build import write_json
from ml.selloff_execution import _records
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

STEP = 1800
DAY = 86400
WAVES = 4


def cashout(summary, trace, records, receipts, exempt):
    end = summary["valuation"]
    start_cash = trace["equity"][-1]
    if start_cash["ts"] != end or start_cash["escrow_gp"] or summary["arm"] != trace["arm"]:
        raise ValueError("Stress requires a settled wallet at the stated valuation clock")
    cash = start_cash["cash_gp"]
    remaining = {}
    basis = {}
    for key, lot in trace["stock"].items():
        item = int(key)
        if lot["units"] <= 0:
            raise ValueError("Held units must be positive")
        unit_cost, extra = divmod(lot["cost"], lot["units"])
        if extra or unit_cost <= 0:
            raise ValueError("Expected one known purchase basis per remaining item")
        basis[item] = unit_cost
        remaining[item] = lot["units"]
    cost = sum(qty * basis[i] for i, qty in remaining.items())
    if (
        cost != summary["result"]["stock_basis_gp"]
        or cash != summary["result"]["cash_gp"]
        or cash + sum(s["mark_gp"] for s in trace["stock"].values())
        != summary["result"]["ending_marked_gp"]
    ):
        raise ValueError("Private holdings do not reconcile with the funded grade")
    last = end + WAVES * STEP + 30
    attempts = 0
    for ts in range(end + 30, last, STEP):
        close = ts + STEP
        grid = range(
            (ts // labels.BUCKET_5M + 1) * labels.BUCKET_5M,
            close - labels.BUCKET_5M + 1,
            labels.BUCKET_5M,
        )
        if any(not u + labels.BUCKET_5M <= receipts.get(u, close) < close for u in grid):
            raise ValueError("Missing or late bulk receipt during a liquidation interval")
        largest = sorted(remaining, key=lambda i: (-remaining[i] * basis[i], i))[: summary["slots"]]
        for item in largest:
            attempts += 1
            for u in grid:
                bar = records.get((item, u))
                if bar is None or bar.low is None:
                    continue
                qty = min(remaining[item], bar.low.volume // 2)
                cash += qty * net_proceeds(math.floor(bar.low.price), item in exempt)
                remaining[item] -= qty
                if remaining[item] == 0:
                    del remaining[item]
                    break
    marked = unpriced = 0
    for item, qty in remaining.items():
        newest = ((last - labels.FIVE_KNOWN_S - 1) // labels.BUCKET_5M) * labels.BUCKET_5M
        for u in range(newest, last - DAY - 1, -labels.BUCKET_5M):
            bar = records.get((item, u))
            if bar and bar.low and u + labels.BUCKET_5M <= receipts.get(u, last) < last:
                mark = net_proceeds(math.floor(bar.low.price), item in exempt)
                marked += qty * min(mark, basis[item])
                break
        else:
            unpriced += qty * basis[item]
    left = sum(qty * basis[item] for item, qty in remaining.items())
    return dict(
        arm=summary["arm"],
        valuation_start=end,
        valuation_stop=last,
        initial_cash_gp=start_cash["cash_gp"],
        initial_basis_gp=cost,
        initial_items=len(basis),
        sale_attempts=attempts,
        fully_liquidated_items=len(basis) - len(remaining),
        sale_proceeds_gp=cash - start_cash["cash_gp"],
        sold_basis_gp=cost - left,
        remaining_basis_gp=left,
        remaining_mark_gp=marked,
        unpriced_basis_gp=unpriced,
        collectible_cash_gp=cash,
        ending_marked_gain_gp=cash + marked - summary["capital_gp"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("summaries", "market", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    traces = sorted(args.summaries.glob("????-??-??-*-detail.json"))
    if not traces:
        p.error("No private wallet traces")
    sources_to_preserve = {args.market.resolve()}
    for path in traces:
        sources_to_preserve.update(
            (path.resolve(), path.with_name(path.name.replace("-detail.json", ".json")).resolve())
        )
    if args.out.resolve() in sources_to_preserve:
        p.error("Choose an output path distinct from the wallet traces, grades and market")
    results = {}
    sources = {}
    exempt = reference_data.load_tax_exempt()
    with open_snapshot(args.market, market_only=True) as db:
        for path in traces:
            summary_path = path.with_name(path.name.replace("-detail.json", ".json"))
            summary = json.loads(summary_path.read_text())
            trace = json.loads(path.read_text())
            end = summary["valuation"]
            close = end + WAVES * STEP + 30
            ids = sorted(map(int, trace["stock"]))
            bars = _records(db, ids, close - DAY - labels.BUCKET_5M, close) if ids else {}
            results[summary_path.stem] = cashout(
                summary, trace, bars, labels._receipts(db, close), exempt
            )
            sources[summary_path.stem] = dict(
                summary_sha256=digest(summary_path), trace_sha256=digest(path)
            )
    write_json(
        args.out, dict(wallets=results, source_sha256=sources, market_sha256=digest(args.market))
    )


if __name__ == "__main__":
    main()
