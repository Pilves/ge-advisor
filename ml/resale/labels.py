"""Isolated two-hour order paths with repricing, using only training-period Wiki bars."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.roundtrip import fit, managed
from ml.roundtrip.market import STEP, Market, digest, midnight
from ml.roundtrip.outcomes import HORIZON
from ml.roundtrip.selection import Offer, family

SCALES = ("0.5", "1.0")
TERMS = ("ts", "item_id", "bid", "ask", "qty", "unit_profit")
TARGETS = ("gain", "damage", "occupied", "pending", "lifted", "overrun", "uncapped")


def one(factory, market, order, issue, edge, scale):
    """Allow one additional stake as room to raise the bid on this isolated order.

    This allowance is for generating training examples only. Evaluated wallets must
    pay for any reprice from their own remaining free cash.
    """
    if scale not in SCALES:
        raise ValueError("The calibrated evaluation setting is excluded from fitting")
    wallet = factory(2 * order.cost, 1, scale)
    wallet.place(issue, [order])
    end = issue + HORIZON
    for ts in range(issue + STEP, end + STEP, STEP):
        wallet.advance(market, ts, final=ts == end)
        if not wallet.account.open:
            break
    book = wallet.account
    (ticket,) = [*book.open.values(), *book.closed]
    state = wallet.equity(market, ts)
    # Sale net of the cost of the units actually sold. Residual holdings never gain.
    realized = ticket.proceeds - ticket.spent + ticket.held_cost
    damage = max(0, -realized) + ticket.held_cost - state["marked"]
    if (
        state["gp"] != max(0, realized) - damage
        or not 0 <= ticket.sold <= ticket.bought <= order.qty
        or not STEP <= wallet.occupied <= HORIZON
    ):
        raise ValueError("Single-order custody failed")
    return (
        min(max(0, realized), edge * ticket.sold) / (order.qty * edge),
        damage / order.cost,
        wallet.occupied / 3600,
        int(ticket.held > 0),
        int(ticket.raises > 0),
        max(0, ticket.spent - ticket.bought * order.bid) / order.cost,
        state["gp"],
    )


def measure(market, factory, frame, cutoff):
    """One deterministic stack per item at the first menu of each two-hour block."""
    data = frame.loc[frame.ts % HORIZON == 30, [*TERMS, "available"]].reset_index(drop=True)
    if data.empty:
        return pd.DataFrame(columns=[*TERMS, "available", *TARGETS])
    if (
        data.duplicated(["ts", "item_id"]).any()
        or not (data.ts + HORIZON < cutoff).all()
        or not ((data.ts < data.available) & (data.available < cutoff)).all()
        or (data[["bid", "ask", "unit_profit", "qty"]] <= 0).any().any()
    ):
        raise ValueError("Use unique, supported training orders before the cutoff")
    idx = market.five.index(data.ts.to_numpy())[:, None] + np.arange(HORIZON // STEP)
    if idx.min() < 0 or idx.max() >= len(market.five.seen):
        raise ValueError("Training window outside the archive")
    receipts = market.five.seen[idx]
    if (receipts <= 0).any() or not np.array_equal(receipts.max(axis=1), data.available):
        raise ValueError("Missing or mismatched outcome receipts")
    outcomes = []
    for r in data.itertuples(index=False):
        offer = Offer(r.item_id, family(r.item_id), r.bid, r.ask, r.qty, r.qty)
        paths = [one(factory, market, offer, r.ts, r.unit_profit, k) for k in SCALES]
        outcomes.append(np.mean(paths, axis=0))
    return pd.concat([data, pd.DataFrame(outcomes, columns=TARGETS)], axis=1)


def generate(tape, roots, reference, out):
    if reference["sources"]["market"] != digest(tape / "manifest.json"):
        raise ValueError("Use the original training market")
    market = Market(tape)
    cutoff = reference["fit"]["cutoff"]
    factory = managed.wrapper(market, cutoff)
    sources = {}
    out.mkdir(parents=True, exist_ok=False)
    for folder, start, stop in roots:
        root = Path(folder)
        if (
            json.loads((root / "quotes.json").read_bytes())["market"]
            != reference["sources"]["market"]
        ):
            raise ValueError("Quote market mismatch")
        for path, data in fit.panels(
            root, market, midnight(start), midnight(stop), cutoff, "queue"
        ):
            checksum = digest(path)
            if path.name in sources or reference["sources"]["panels"].get(path.name) != checksum:
                raise ValueError("Unregistered training panel")
            terms = pd.read_parquet(path, columns=["ts", "item_id", "ask"])
            frame = data.merge(terms, how="left", on=["ts", "item_id"], validate="one_to_one")
            result = measure(market, factory, frame, cutoff)
            target = out / path.name
            result.to_parquet(target, index=False)
            sources[path.name] = digest(target)
            print(path.name, len(result), flush=True)
    if set(sources) != set(reference["sources"]["panels"]):
        raise ValueError("Repricing labels require every reference training day")
    (out / "labels.json").write_text(json.dumps(sources, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--panels", nargs=3, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate(args.market, args.panels, json.loads(args.reference.read_bytes()), args.out)


if __name__ == "__main__":
    main()
