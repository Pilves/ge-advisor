"""Paired evening replays. Every strategy starts with fresh slots, cash and allowances."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ml.overnight import model, outcomes
from ml.overnight.menu import CAPITALS, DEPTHS, SLOTS, START, menu
from ml.roundtrip.grade import contrast
from ml.roundtrip.market import DAY, HOUR, Market, digest, midnight

SUMS = (
    "orders",
    "fills",
    "sales",
    "finished",
    "bought",
    "sold",
    "held",
    "held_orders",
    "cost",
    "bought_cost",
    "basis",
    "marked",
    "realized",
    "gp",
    "occupied_s",
    "depth_1",
    "depth_3",
    "depth_5",
    "depth_8",
)


def summary(board, path, capital):
    out = path.loc[board.index]
    row = {k: int(out[k].sum()) for k in out.columns}
    row.update(
        orders=len(out),
        fills=int((out.bought > 0).sum()),
        sales=int((out.sold > 0).sum()),
        finished=int(((out.bought > 0) & (out.held == 0)).sum()),
        held_orders=int((out.held > 0).sum()),
        cost=int((board.qty * board.bid).sum()),
        bought_cost=int((out.bought * board.bid).sum()),
        cash=int(capital + row["realized"] - row["basis"]),
        by_item={str(int(i)): int(g) for i, g in zip(board.item_id, out.gp, strict=True)},
        **{f"depth_{k}": int((board.depth == k).sum()) for k in DEPTHS},
    )
    if not (
        row["cash"] + row["marked"] - capital == row["gp"] == sum(row["by_item"].values())
        and row["bought"] == row["sold"] + row["held"]
        and row["orders"] <= SLOTS
        and 0 <= row["occupied_s"] <= SLOTS * outcomes.HORIZON
        and 0 <= row["marked"] <= row["basis"] <= row["bought_cost"] <= row["cost"] <= capital
    ):
        raise ValueError("An overnight wallet failed reconciliation")
    return row


def aggregate(rows, capital):
    totals = {k: sum(r[k] for r in rows) for k in SUMS}
    items = Counter()
    for row in rows:
        items.update(row["by_item"])
    daily = [r["gp"] for r in rows]
    hours = len(rows) * SLOTS * outcomes.HORIZON // HOUR
    return dict(
        **totals,
        capital=capital,
        available_hours=hours,
        per_available=totals["gp"] / hours,
        mean_cash=sum(r["cash"] for r in rows) / len(rows),
        median_gp=float(np.median(daily)),
        worst_gp=min(daily),
        negative=sum(g < 0 for g in daily),
        by_item=dict(items),
        daily_gp=daily,
    )


def compare(accounts, capital):
    group = {k: aggregate(v, capital) for k, v in accounts.items()}
    for result in group.values():
        native = group["native"]
        delta = np.array(result["daily_gp"]) - native["daily_gp"]
        diff = contrast(result, native)
        if len(delta) < 2:
            for field in ("paired_95", "two_day_block_95"):
                diff[field] = None
        result["vs_native"] = dict(
            **diff, ties=int((delta == 0).sum()), median=float(np.median(delta))
        )
    return group


def evaluate(market, fitted, start, stop, capitals=CAPITALS):
    model.validate(fitted)
    if (
        start % DAY
        or stop % DAY
        or stop <= start
        or start < max(fitted["fit"]["cutoff"], market.meta["reconstruct_before"])
    ):
        raise ValueError("Use full post-training UTC entry dates")
    if stop - DAY + START + outcomes.HORIZON > int(market.five.seen.max()):
        raise ValueError("Market receipts have not reached the final morning")
    records = {(c, p): {a: [] for a in model.ARMS} for c in capitals for p in outcomes.TEST}
    audit = []
    for at in range(start + START, stop, DAY):
        frame, past = menu(market, at, capitals)
        if max(past["catalogue"], past["latest"]) >= at:
            raise ValueError("Lookahead in the evening screen")
        scored = model.score(fitted, frame)
        boards = {}
        for capital in capitals:
            sub = scored.loc[scored.capital == capital]
            boards[capital] = {k: model.pick(sub, k) for k in model.ARMS}
        chosen = sorted({i for group in boards.values() for b in group.values() for i in b.index})
        selected = frame.loc[chosen]
        paths, stats = outcomes.settle(market, at, selected, outcomes.TEST)
        audit.append(
            dict(
                at=at,
                candidates=len(frame),
                eligible=int((frame.depth == 5).sum()),
                **past,
                **stats,
            )
        )
        for (c, p), group in records.items():
            for arm, board in boards[c].items():
                group[arm].append(summary(board, paths[p], c))
        print(at, len(frame), stats["available"], flush=True)
    wallets = []
    for (capital, p), group in records.items():
        totals = compare(group, capital)
        for key in model.ARMS:
            wallets.append(
                dict(
                    capital=capital, participation=p, arm=key, total=totals[key], nights=group[key]
                )
            )
    return dict(start=start, stop=stop, coverage=audit, wallets=wallets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True, help="Exclusive evening date")
    args = parser.parse_args()
    fitted = json.loads(args.model.read_bytes())
    result = evaluate(Market(args.archive), fitted, args.start, args.stop)
    result["model"] = digest(args.model)
    result["archive"] = digest(args.archive / "manifest.json")
    with args.out.open("x") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
