"""Price and volume evidence available before placing a particular bid and stack."""

import numpy as np
import pandas as pd

from ge_advisor.engine import max_order
from ml.roundtrip.liquidity import accessible, pressure, queue
from ml.roundtrip.market import STEP

# No item ID, proposal rank, time-series index or future support flag enters the model.
STATIC = (
    "quote_join",
    "persistent_share",
    "sigma",
    "z",
    "vol_ratio",
    "spread_ratio",
    "tod_ratio",
)
FLOW = (
    "E_buy_rank",
    "E_sell_rank",
    "E_buy",
    "E_sell",
    "hourly_buy_vol",
    "hourly_sell_vol",
)


def capacity(frame):
    """The same maximum size as max_order.water_fill, before wallet-specific allowances."""
    sold = np.floor(
        max_order.ALPHA
        * np.minimum.reduce(
            [
                frame.buy_limit.to_numpy(),
                max_order.BETA * frame.E_buy.to_numpy(),
                frame.E_sell.to_numpy(),
            ]
        )
    ).astype(np.int64)
    return np.minimum(frame.buy_limit.to_numpy(), sold * max_order.MAX_ORDER_PER_SOLD_UNIT)


def history(market, frame, length):
    """Most recent nominal intervals. Missing or late prints carry zero volume.

    The receipt mask applies to both price and volume, even in a retroactive checkpoint.
    A bucket containing the decision is never part of a history window.
    """
    t = frame.ts.to_numpy(dtype=np.int64)
    idx = market.five.index(t)[:, None] - np.arange(length, 0, -1)
    if idx.min() < 0 or idx.max() >= len(market.five.seen):
        raise ValueError("Insufficient history for this decision")
    items = np.fromiter((market.index[i] for i in frame.item_id), dtype=np.int64)
    seen = market.five.seen[idx]
    prior = market.five.bars[idx, items[:, None]]
    valid = (seen > 0) & (seen < t[:, None])
    prior[~valid] = np.zeros((), dtype=prior.dtype)
    return prior, valid


def _side(price, volume, quote, direction, prefix):
    """Positive distance means better execution for this order, on either side."""
    traded = volume > 0
    q = quote[:, None]
    gap = (q - price) * direction
    at = traded & (gap >= 0)
    depth = np.where(at, volume, 0)
    last = np.maximum(0, traded.shape[1] - 1 - np.argmax(traded[:, ::-1], axis=1))
    row = np.arange(len(traded))
    newest = gap[row, last]
    x = {
        "age": np.where(traded.any(axis=1), traded.shape[1] - 1 - last, traded.shape[1]),
        "gap_ticks": newest,
        "gap_bps": newest * 1e4 / quote,
        "last_vol": np.log1p(volume[row, last]),
    }
    for k in (3, 12, 72):
        window = slice(-k, None)
        v, level = volume[:, window], depth[:, window]
        total = v.sum(axis=1)
        valid = traded[:, window]
        spread = gap[:, window] / q
        # A giant isolated trade gives little evidence of a repeatable price.
        x[f"hits{k}"] = at[:, window].sum(axis=1)
        x[f"prints{k}"] = valid.sum(axis=1)
        x[f"share{k}"] = level.sum(axis=1) / np.maximum(1, total)
        x[f"depth{k}"] = np.log1p(level.sum(axis=1) - level.max(axis=1))
        x[f"gap{k}"] = (spread * v).sum(axis=1) / np.maximum(1, total)
        if k == 12:
            x["concentration"] = v.max(axis=1) / np.maximum(1, total)
            x["move"] = np.sqrt(
                ((spread**2) * valid).sum(axis=1) / np.maximum(1, valid.sum(axis=1))
            )
    x.update(pressure(price, volume, quote, direction == 1))
    return {f"{prefix}_{name}": val for name, val in x.items()}, depth


def _repeatability(bars, frame):
    """Measure recurring near-quote flow and the downside in units of quoted profit."""
    pairs, stats = [], {}
    for side, term, p, v in (("buy", "bid", "low", "lv"), ("sell", "ask", "high", "hv")):
        limit = frame[term].to_numpy()
        flow = accessible(bars[p], bars[v], limit, side == "buy")
        ahead = queue(bars[p], bars[v], limit, side == "buy", flow)
        # Midpoint of the two training participation scales. Count whole units
        # and pay the current queue once in each independent half-hour test.
        capture = np.where(limit < 1000, 0.375, 0.75)
        eligible = np.floor(flow * capture[:, None])
        block = eligible.reshape(len(frame), 12, 6)
        part = block[:, :, :2] if side == "buy" else block[:, :, 3:]
        depth = np.maximum(0, part.sum(axis=2) - np.floor(ahead * capture)[:, None])
        pairs.append(depth)
        n = (depth > 0).sum(axis=1)
        stats.update(
            {
                f"{side}_eligible": np.log1p(eligible[:, -12:].sum(axis=1)),
                f"{side}_buckets": (eligible[:, -12:] > 0).sum(axis=1),
                f"{side}_opportunities": n,
                f"{side}_busy": (depth[:, -4:] > 0).sum(axis=1),
                f"{side}_intensity": np.log1p(depth.sum(axis=1) / np.maximum(1, n)),
                f"{side}_repeat": np.log1p(depth.sum(axis=1) - depth.max(axis=1)),
                f"{side}_same": ((bars[p][:, -12:] == limit[:, None]) & (bars[v][:, -12:] > 0)).sum(
                    axis=1
                ),
            }
        )
    paired = np.minimum(*pairs)
    stats["liquid_pairs"] = (paired > 0).sum(axis=1)
    stats["active_pairs"] = (paired[:, -4:] > 0).sum(axis=1)
    stats["repeat_pairs"] = np.log1p(paired.sum(axis=1) - paired.max(axis=1))
    move = (frame.bid.to_numpy()[:, None] - bars["low"]) / frame.unit_profit.to_numpy()[:, None]
    for k in (6, 24, 72):
        hits = bars["lv"][:, -k:] > 0
        risk = np.where(hits, move[:, -k:], 0)
        n = np.maximum(1, hits.sum(axis=1))
        stats[f"under{k}"] = (risk > 1).sum(axis=1) / n
        stats[f"down{k}"] = np.arcsinh(np.maximum(risk, 0).sum(axis=1) / n)
    return stats


def evidence(market, frame):
    """One feature row per quote, reusable across stack sizes."""
    bars, valid = history(market, frame, 72)
    bid, ask = frame.bid.to_numpy(), frame.ask.to_numpy()
    buy, supply = _side(bars["low"], bars["lv"], bid, 1, "buy")
    sell, demand = _side(bars["high"], bars["hv"], ask, -1, "sell")
    # Twelve disjoint half-hour tests of these exact terms. A low has to precede a high.
    # This measures *sequential* support for the spread, not two independent totals.
    before = supply.reshape(len(frame), -1, 6)[:, :, :2].sum(axis=2)
    after = demand.reshape(len(frame), -1, 6)[:, :, 3:].sum(axis=2)
    paired = np.minimum(before, after)
    margin = frame.unit_profit.to_numpy() / bid
    x = {
        **{k: frame[k].to_numpy() for k in STATIC},
        "log_price": np.log1p(bid),
        "log_limit": np.log1p(frame.buy_limit.to_numpy()),
        "margin": margin,
        "edge_over_sigma": margin / frame.sigma.to_numpy(),
        "discount": (frame.base_mid.to_numpy() - bid) / frame.sigma_mid.to_numpy(),
        "historical_spread": frame.base_spread.to_numpy() / bid,
        "historical_depth": np.log1p(frame.base_hourly_vol.to_numpy()),
        "exit_loss": frame.exit_loss_per_unit.to_numpy() / bid,
        "phase": (frame.ts.to_numpy() // STEP) % 288,
        "weekend": ((frame.ts.to_numpy() // 86400 + 3) % 7 >= 5).astype(int),
        "coverage": valid.sum(axis=1),
        **buy,
        **sell,
        "paired": (paired > 0).sum(axis=1),
        "paired_depth": np.log1p(paired.sum(axis=1) - paired.max(axis=1)),
        "recent_pairs": (paired[:, -4:] > 0).sum(axis=1),
    }
    x.update(_repeatability(bars, frame))
    return pd.DataFrame(x).fillna(0.0)


def design(frame, prior, qty):
    """Build the same action-specific matrix at fit, replay and recommendation time."""
    qty = np.asarray(qty)
    if (
        qty.shape != (len(frame),)
        or len(prior) != len(frame)
        or qty.dtype.kind not in "iu"
        or (qty <= 0).any()
    ):
        raise ValueError("Expected one positive integer quantity and evidence vector per quote")
    qty = qty.astype(np.int64, copy=False)
    expected = set(FIELDS[: FIELDS.index("log_qty")])
    expected.update(FIELDS[FIELDS.index("buy_eligible") : FIELDS.index("per_buy_repeat")])
    if not prior.columns.is_unique or set(prior) != expected:
        raise ValueError("Wrong evidence schema")
    x = {
        "log_qty": np.log1p(qty),
        "limit_fraction": qty / frame.buy_limit.to_numpy(),
        **{f"relative_{col}": np.log1p(frame[col].to_numpy() / qty) for col in FLOW},
        "relative_pairs": np.log1p(np.expm1(prior.paired_depth.to_numpy()) / qty),
        **{
            f"relative_{col}": np.log1p(np.expm1(prior[col].to_numpy()) / qty)
            for col in ("buy_regular", "sell_regular", "buy_recent", "sell_recent")
        },
    }
    x.update({f"per_{k}": np.log1p(np.expm1(prior[k].to_numpy()) / qty) for k in PER_STACK})
    x["log_cost"] = np.log1p(qty * frame.bid.to_numpy())
    x["log_claim"] = np.log1p(qty * frame.unit_profit.to_numpy())
    return pd.concat([prior.reset_index(drop=True), pd.DataFrame(x)], axis=1).loc[:, list(FIELDS)]


# Explicit allowlist for both model fitting and scoring. Targets and identifiers cannot
# become predictors through a new column accidentally appearing in a training panel.
_BASE = (
    *STATIC,
    "log_price",
    "log_limit",
    "margin",
    "edge_over_sigma",
    "discount",
    "historical_spread",
    "historical_depth",
    "exit_loss",
    "phase",
    "weekend",
    "coverage",
    *(
        f"{side}_{name}"
        for side in ("buy", "sell")
        for name in (
            "age",
            "gap_ticks",
            "gap_bps",
            "last_vol",
            "hits3",
            "prints3",
            "share3",
            "depth3",
            "gap3",
            "hits12",
            "prints12",
            "share12",
            "depth12",
            "gap12",
            "concentration",
            "move",
            "hits72",
            "prints72",
            "share72",
            "depth72",
            "gap72",
            "queue",
            "pace",
            "regular",
            "recent",
            "pace6h",
            "trades",
            "acceleration",
        )
    ),
    "paired",
    "paired_depth",
    "recent_pairs",
    "log_qty",
    "limit_fraction",
    *(
        f"relative_{col}"
        for col in (*FLOW, "pairs", "buy_regular", "sell_regular", "buy_recent", "sell_recent")
    ),
)

PER_STACK = (
    *(f"{side}_{k}" for side in ("buy", "sell") for k in ("repeat", "eligible", "intensity")),
    "repeat_pairs",
)
FIELDS = (
    *_BASE,
    *(
        f"{side}_{k}"
        for side in ("buy", "sell")
        for k in ("eligible", "buckets", "opportunities", "busy", "intensity", "repeat", "same")
    ),
    "liquid_pairs",
    "active_pairs",
    "repeat_pairs",
    *(f"{k}{n}" for n in (6, 24, 72) for k in ("under", "down")),
    *(f"per_{k}" for k in PER_STACK),
    "log_cost",
    "log_claim",
)
