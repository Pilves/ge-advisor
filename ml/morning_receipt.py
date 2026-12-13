"""Record simulated overnight buys and proposed asks before the next sale window.

The existing study already locked the decision rule. This receipt also fixes the
actual item prices and quantities. It never calls settlement or uses closing marks.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from ml.morning_exit import pricing, receipt_check, replay
from ml.morning_exit.clock import BUY, DECIDE, GRACE, PRIMARY, START
from ml.morning_exit.tape import night
from ml.overnight import model, outcomes
from ml.roundtrip.market import STEP, Market, digest, midnight
from ml.roundtrip.wallet import EXEMPT

EVENING = midnight("2026-12-12") + START
FREEZE = "dcb869ba1fc7f9c49b519bf009cf092579d294195f9032efb5ff42556a55c910"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(data):
    return (
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def fingerprint(data):
    return hashlib.sha256(encode(data)).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load():
    source = Path("research/r35/merchant-morning-freeze.json")
    require(digest(source) == FREEZE, "Invalid decision registration")
    pinned = read(source)
    for k, h in pinned["files"].items():
        require(digest(Path(k)) == h, "Changed morning study")
    a = Path("ml/artifacts/overnight-20261202.json")
    b = Path("ml/artifacts/morning-exit-20261202.json")
    require(
        digest(a) == pinned["evening_model"] and digest(b) == pinned["models"]["final"]["model"],
        "Changed decision weights",
    )
    weights = read(b)
    pricing.validate(weights)
    require(weights["decision"] == pinned["models"]["final"]["decision"], "Changed switches")
    return read(a), weights


def selection(market, at, evening):
    frame, scored, past = replay.issue(market, at, evening)
    boards = {
        (capital, arm): model.pick(scored.loc[scored.capital == capital], arm)
        for capital in replay.CAPITALS
        for arm in replay.ARMS
    }
    picked = []
    for (capital, arm), board in boards.items():
        terms = [[int(x.item_id), int(x.bid), int(x.qty), int(x.ask)] for x in board.itertuples()]
        require(len(terms) <= 8 and sum(b * q for _, b, q, _ in terms) <= capital, "Unfunded board")
        picked.append(dict(capital=capital, board=arm, orders=terms))
    require(past["catalogue"] < at and past["latest"] < at, "Used future data for the evening")
    return dict(at=at, clock=past, boards=picked), frame, boards


def prices(market, at, frame, boards, weights):
    public = night(market, at, frame.item_id.unique())
    require(
        public.receipts.max(initial=0) < at + DECIDE
        and public.starts.max(initial=0) < at + DECIDE - STEP
        and public.marks is None,
        "Late public input",
    )
    offers = frame.loc[sorted({i for board in boards.values() for i in board.index})]
    policies = (*replay.RULES, *replay.PREDICTED)
    listings = []
    shortened = []
    for rate in outcomes.TEST:
        units = replay.purchases(market, at, offers, rate)
        table, levels, _ = replay.decisions(offers, units, public, frame, {"primary": weights})
        require(tuple(levels) == policies, "Missing a policy")
        asks = np.column_stack(
            [table.asks[np.arange(len(offers)), choices] for choices in levels.values()]
        )
        for (capital, arm), board in boards.items():
            idx = offers.index.get_indexer(board.index)
            require((idx >= 0).all(), "Lost an evening ticket")
            quantity = units[idx]
            if len(board):
                pricing.checked_board(weights, board, quantity, public, frame)
            rows = []
            for pos, j in enumerate(idx):
                o = offers.iloc[j]
                q = int(quantity[pos])
                require(0 <= q <= int(o.qty), "Invalid purchases")
                prices = list(map(int, asks[j])) if q else []
                require(not prices or prices[0] == int(o.ask), "Changed evening ask")
                rows.append(dict(item=int(o.item_id), bought=q, asks=prices))
            listings.append(dict(capital=capital, board=arm, rate=rate, rows=rows))
            if (capital, rate) == PRIMARY and len(board):
                fewer = replay.purchases(receipt_check.earlier(market, at), at, board, rate)
                require((fewer <= quantity).all(), "Incorrect shorter window")
                alt = pricing.quote(weights, board, fewer, public, frame, EXEMPT)
                checks = []
                for x in alt.itertuples():
                    checks.append(
                        dict(
                            item=int(x.item_id),
                            bought=int(x.bought),
                            asks=[int(x.planned_ask), int(x.default_ask), int(x.ask)]
                            if x.bought
                            else [],
                        )
                    )
                shortened.append(dict(board=arm, rows=checks))
    grid = market.five
    first = grid.index(at)
    seen = grid.seen[first : first + BUY]
    ok = (seen > 0) & (seen < at + STEP * (np.arange(BUY) + 1) + GRACE)
    return dict(
        visible=int((public.starts >= at).sum()),
        latest_public=int(public.receipts.max(initial=0)),
        purchase_bars=int(ok.sum()),
        latest_purchase=int(seen[ok].max(initial=0)),
        policies=list(policies),
        cases=listings,
        short=shortened,
    )


def clock(at, kind, now):
    if kind == "entry":
        require(
            at <= now < at + DECIDE, "This retrospective board must be fixed before the morning"
        )
    elif kind == "asks":
        require(at + DECIDE + GRACE <= now < at + DECIDE + STEP, "Outside the return issue window")
    else:
        raise ValueError("Unknown receipt type")


def write(path, record):
    data = encode(record)
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    require(path.read_bytes() == data, "Receipt write failed")
    print(path.name, len(data), digest(path), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("entry", "asks"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--expect")
    parser.add_argument("--rehearsal", type=midnight)
    args = parser.parse_args()
    dry = args.rehearsal is not None
    at = args.rehearsal + START if dry else EVENING
    if not dry:
        clock(at, args.kind, time.time())
    else:
        require(at < EVENING, "Use a historical date for rehearsal")
    if args.output.exists():
        parser.error("Provide a fresh output file")
    evening, weights = load()
    market = Market(args.archive)
    if not dry:
        require(
            int(market.five.seen.max()) < at + DECIDE + STEP
            and int(market.hour.seen.max()) < at + DECIDE + STEP,
            "Price file already contains sale data",
        )
    selection_data, frame, boards = selection(market, at, evening)
    common = dict(
        paper_only=True,
        rehearsal=dry,
        at=at,
        decision=at + DECIDE,
        first_sale=at + DECIDE + STEP,
        freeze=FREEZE,
        code=digest(Path(__file__)),
        archive=digest(args.archive / "manifest.json"),
        selection=fingerprint(selection_data),
        kind=args.kind,
    )
    if args.kind == "entry":
        common.update(board_record=selection_data)
        print(
            "Reconstructed evening boards",
            len(boards),
            "orders",
            sum(len(x) for x in boards.values()),
        )
    else:
        require(
            args.previous and digest(args.previous) == args.expect, "Missing the earlier receipt"
        )
        prior = read(args.previous)
        require(
            prior["kind"] == "entry"
            and prior["board_record"] == selection_data
            and all(
                prior[k] == common[k]
                for k in (
                    "selection",
                    "at",
                    "decision",
                    "first_sale",
                    "freeze",
                    "code",
                    "rehearsal",
                )
            ),
            "Different evening bids or program",
        )
        result = prices(market, at, frame, boards, weights)
        common.update(previous=args.expect, quotes=result)
        print(
            "Cases",
            len(result["cases"]),
            "policies",
            len(result["policies"]),
            "bars",
            result["purchase_bars"],
            "visible",
            result["visible"],
        )
    common["issued"] = int(time.time())
    if not dry:
        clock(at, args.kind, time.time())
    write(args.output, common)
    if not dry:
        clock(at, args.kind, time.time())


if __name__ == "__main__":
    main()
