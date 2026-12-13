"""Inspect all four scores on a paper board before combining them."""

import argparse
import json
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ge_advisor.engine.tax import unit_profit
from ml.merchant import registry
from ml.merchant_agreement import LENGTHS, POLICIES, replay
from ml.merchant_training.__main__ import RECEIPT as TRAINING
from ml.merchant_training.__main__ import ROOT
from ml.merchant_training.replay import CAPITAL, SLOTS
from ml.roundtrip import selection
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import HOUR, Market, digest, last_observation
from ml.roundtrip.quotes import FIELDS, STALE, Screen
from ml.roundtrip.wallet import EXEMPT

RECEIPT = TRAINING.with_name("merchant-agreement-freeze.json")


def load():
    proof = json.loads(RECEIPT.read_bytes())
    base, models, hashes, sample = replay.load(registry.ROOT / "resale.json", ROOT)
    if (
        proof["models"] != hashes
        or proof["sample"] != sample
        or hashes["reference"] != registry.RESALE
        or proof["training_freeze_sha256"] != digest(TRAINING)
        or proof["rankings"] != list(POLICIES)
        or any(
            digest(TRAINING.parents[2] / name) != checksum
            for name, checksum in proof["files"].items()
        )
    ):
        raise ValueError("Check receipt, comparison code and fitted sample")
    return base, models


def board(market, at, variant, base, models):
    """Same 100M GP comparison as in the study, assuming eight unused slots."""
    if variant not in POLICIES or at < max(
        base["fit"]["cutoff"], market.meta["reconstruct_before"]
    ):
        raise ValueError("Use a registered policy and a decision after training")
    known = market.five.known(at, 6 * HOUR)
    if not len(known) or at - market.five.start - int(known[-1]) * market.five.step > STALE:
        raise ValueError("Stale prices")
    stamp, catalogue = market.catalogue(at)
    last = int(market.five.seen[known[-1]])
    if max(last, stamp) >= at:
        raise ValueError("Price or catalogue arrived after the decision")
    names = {k: v for k, v, *_ in catalogue}
    frame = pd.DataFrame.from_records(Screen(market).rows(at), columns=FIELDS)
    scores = replay.table(market, frame, base, models)
    chosen = selection.choices(scores, CAPITAL, SLOTS, frozenset(), {}, variant)
    orders = []
    for i, remaining in chosen:
        row = scores.iloc[i]
        item = int(row.item_id)
        bid, ask, qty = int(row.bid), int(row.ask), int(row.qty)
        margin = unit_profit(bid, ask, item in EXEMPT)
        if margin < 1 or margin != row.unit_profit or qty > remaining:
            raise ValueError("Implausible prices or size")
        orders.append(
            dict(
                item_id=item,
                name=names[item],
                bid=bid,
                ask=ask,
                qty=qty,
                cost=qty * bid,
                remaining_limit=remaining,
                unit_profit=margin,
                ranking_score=float(row[variant]),
                rates={k: float(row[k]) for k in LENGTHS},
            )
        )
    return dict(
        at=datetime.fromtimestamp(at, UTC).isoformat(),
        variant=variant,
        market_receipt=last,
        catalogue_receipt=stamp,
        capital=CAPITAL,
        slots=SLOTS,
        committed=sum(v["cost"] for v in orders),
        picks=orders,
        paper_only=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path, help="read-only market backup or archive")
    parser.add_argument("--at", required=True, help="time with UTC offset, or latest")
    parser.add_argument("--variant", choices=POLICIES, required=True)
    args = parser.parse_args()
    try:
        at = last_observation(args.market) if args.at == "latest" else instant(args.at)
        if at > int(time.time()):
            raise ValueError("Expected a time already observed")
        market = Market(args.market, as_of=at if args.market.is_file() else None)
        result = board(market, at, args.variant, *load())
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
