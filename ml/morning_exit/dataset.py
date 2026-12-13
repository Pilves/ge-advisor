"""One training example per distinct candidate ask on every filled position.

Keep the exact candidate margin separate from the evening margin input. Verify the
after-tax profit of every row against the original integer arithmetic.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor.engine.tax import net_proceeds
from ml.morning_exit import features, sale
from ml.morning_exit.clock import SETTLE, START, TRAIN_CAPTURES
from ml.morning_exit.tape import night
from ml.overnight import menu as evening
from ml.overnight import outcomes
from ml.roundtrip.market import DAY, Market, digest, midnight
from ml.roundtrip.wallet import EXEMPT

FIRST_EVENING = midnight("2026-10-16") + START
OUTCOMES = ("sold", "held", "realized", "loss", "gp", "occupied_s")


def exempt_mask(item_ids):
    return np.isin(
        np.asarray(item_ids, dtype=np.int64), np.fromiter(EXEMPT, dtype=np.int64, count=len(EXEMPT))
    )


def engine_margin(ask, bid, exempt):
    """(net proceeds - bid) / bid from the engine's own scalar tax, one candidate at a time."""
    return np.array(
        [
            (net_proceeds(int(a), bool(e)) - int(b)) / int(b)
            for a, b, e in zip(ask, bid, exempt, strict=True)
        ]
    )


def check(frame, plan_margin, exempt):
    """Refuse a table whose margins or labels are not exactly what the plan defines."""
    exact = engine_margin(frame.ask, frame.offer_bid, exempt)
    if not np.array_equal(frame.ask_margin.to_numpy(), exact):
        raise ValueError("A candidate margin differs from the engine's tax")
    if not np.array_equal(frame.margin.to_numpy(), plan_margin):
        raise ValueError("The evening plan's margin input was not preserved")
    cost = (frame.bought * frame.offer_bid).to_numpy()
    value = frame.ask_margin.to_numpy() * frame.s.to_numpy() - frame.m.to_numpy()
    if np.abs(value - frame.gp.to_numpy() / cost).max(initial=0.0) > 1e-12:
        raise ValueError("Marked GP per GP of cost is not margin x sold share - markdown share")


def table(bars, menu, captures):
    """Long table for one evening: (offer, participation, level) with inputs and outcomes."""
    offers = menu.drop_duplicates(["capital", "item_id", "bid"])
    st = features.state(bars)
    pieces = []
    for capture in captures:
        planned = sale.control(bars, offers, capture)
        keep = (planned.bought > 0).to_numpy()
        if not keep.any():
            continue
        held = offers.loc[keep]
        bought = planned.bought.to_numpy()[keep]
        free = exempt_mask(held.item_id)
        grid = features.build(held, bought, bars, menu, EXEMPT, st)
        out = sale.morning(
            bars, held.item_id.to_numpy(), held.bid.to_numpy(), bought, grid.asks, free, capture
        )
        for field in ("sold", "held", "gp", "occupied_s"):
            if not (out[field][:, 0] == planned[field].to_numpy()[keep]).all():
                raise ValueError(f"The planned ask no longer reproduces the control ({field})")
        n, levels = grid.asks.shape
        offer_bid = held.bid.to_numpy(dtype=np.int64)
        cost = (bought * offer_bid)[:, None]
        data = dict(
            at=np.full(n * levels, bars.at, dtype=np.int64),
            row=np.repeat(held.index.to_numpy(dtype=np.int64), levels),
            capital=np.repeat(held.capital.to_numpy(dtype=np.int64), levels),
            offer_depth=np.repeat(held.depth.to_numpy(dtype=np.int8), levels),
            item_id=np.repeat(held.item_id.to_numpy(dtype=np.int64), levels),
            capture=np.full(n * levels, capture, dtype=np.int8),
            level=np.tile(np.arange(levels, dtype=np.int8), n),
            native_pick=np.repeat(held.native_pick.to_numpy(dtype=bool), levels),
            offer_bid=np.repeat(offer_bid, levels),
            bought=np.repeat(bought, levels),
            ask=grid.asks.ravel(),
            valid=grid.valid.ravel(),
            distinct=grid.distinct.ravel(),
            ask_margin=grid.margin.ravel(),
            **{k: out[k].ravel() for k in OUTCOMES},
            s=(out["sold"] / bought[:, None]).ravel(),
            m=(out["loss"] / cost).ravel(),
        )
        x = grid.x.reshape(n * levels, -1).astype(np.float32)
        inputs = {name: x[:, j] for j, name in enumerate(grid.names)}
        if set(data) & set(inputs):
            raise ValueError("A table field shares its name with a model input")
        frame = pd.DataFrame({**data, **inputs})
        check(
            frame,
            np.repeat(held.margin.to_numpy(dtype=np.float32), levels),
            np.repeat(free, levels),
        )
        pieces.append(frame)
    if not pieces:
        raise ValueError("A training evening has no filled positions")
    return pd.concat(pieces, ignore_index=True)


def complete_evenings(inputs, cutoff, cache):
    """Rebuild the original evening menu and attach outcomes only when the night has ended."""
    market = Market(inputs / "tape")
    if cutoff % DAY or not market.start <= FIRST_EVENING < cutoff <= market.stop:
        raise ValueError("Use full training dates available in the archive")
    cache.mkdir(parents=True, exist_ok=True)
    identity = dict(
        archive=digest(inputs / "tape" / "manifest.json"),
        sources={
            p.name: digest(p)
            for p in Path(__file__).parent.glob("*.py")
            if p.stem in {"clock", "dataset", "features", "ladder", "sale", "tape"}
        },
    )
    used, skipped = [], []
    for at in range(FIRST_EVENING, cutoff - SETTLE, DAY):
        frame, clock = evening.menu(market, at)
        _, available, stats = outcomes.window(market, at)
        info = dict(
            at=at,
            catalogue=clock["catalogue"],
            catalogue_after_evening=clock["catalogue"] >= at,
            latest_hourly_receipt=clock["latest"],
            available=stats["available"],
            last_receipt=stats["last_receipt"],
            complete_at=stats["complete_at"],
        )
        if (
            clock["latest"] >= at
            or clock["catalogue"] >= cutoff
            or stats["last_receipt"] >= cutoff
            or stats["complete_at"] >= cutoff
        ):
            raise ValueError("Offer, catalogue or settlement exceeds its receipt deadline")
        if not available.all():
            skipped.append(dict(info, reason="late or missing five-minute bars"))
        elif frame.empty:
            skipped.append(dict(info, reason="empty menu"))
        else:
            used.append(info)
            build(market, cache, at, frame, identity)
    return used, skipped


def build(market, cache, at, frame, identity):
    """Bind the price rows to the actual tape, menu, code and training participation rates."""
    target = cache / f"rows-{at}-train.parquet"
    receipt = target.with_suffix(".json")
    proof = dict(**identity, at=at, captures=list(TRAIN_CAPTURES), menu=digest_frame(frame))
    if receipt.exists():
        if json.loads(receipt.read_bytes()) != dict(**proof, rows=digest(target)):
            raise ValueError("Different inputs for a cached training evening")
        return
    bars = night(market, at, frame.item_id.unique(), settle=True)
    data = table(bars, frame, TRAIN_CAPTURES)
    tmp = target.with_suffix(".partial")
    data.to_parquet(tmp, index=False)
    tmp.replace(target)
    with receipt.open("x") as stream:
        json.dump(dict(**proof, rows=digest(target)), stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


def digest_frame(frame):
    import hashlib

    return hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    ).hexdigest()
