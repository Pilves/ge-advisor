"""Estimate how much inventory, loss and slot time a cheaper sale can recover."""

import numpy as np
import pandas as pd

from ge_advisor.engine.tax import TAX_CAP, TAX_RATE_PERCENT
from ml.exported_trees import raw_score
from ml.roundtrip import advise, features, outcomes
from ml.roundtrip.model import EMPTY_HOURS
from ml.roundtrip.wallet import EXEMPT

SCHEMA = "paired-ask-v1"
REFERENCE = advise.PINS["roundtrip-passive-20261202.json"]
FRACTIONS = ("units", "loss", "time")
EMPTY = EMPTY_HOURS["cross"]
WINDOWS = (3, 12, 72)
MEASURES = ("supply", "original", "extra", "frequency", "concentration", "gap", "quiet")
FIELDS = (
    "price",
    "fraction",
    "retained",
    "log_qty",
    "allowance",
    "seen",
    "low_then_extra",
    "low_then_full",
    "first_extra",
    "last_extra",
    *(f"{name}_{n}" for n in WINDOWS for name in MEASURES),
)


def alternative(frame):
    """Minimum integer ask keeping half the net margin, rounded up.

    Below the cap, net(p) = ceil(p * (100 - tax) / 100). At the cap the
    alternative inverse is simply target + cap. The cheaper inverse wins.
    """
    bid, ask, edge = (frame[k].to_numpy(dtype=np.int64) for k in ("bid", "ask", "unit_profit"))
    exempt = frame.item_id.isin(EXEMPT).to_numpy()
    if (
        (bid <= 0).any()
        or (edge <= 0).any()
        or not np.array_equal(outcomes.net(ask, exempt) - bid, edge)
    ):
        raise ValueError("Invalid original after-tax margin")
    retained = (edge + 1) // 2
    target = bid + retained
    uncapped = (target - 1) * 100 // (100 - TAX_RATE_PERCENT) + 1
    lower = np.where(exempt, target, np.minimum(uncapped, target + TAX_CAP))
    lower = np.where(edge > 1, lower, ask)
    if (lower > ask).any() or not np.array_equal(outcomes.net(lower, exempt), target):
        raise ValueError("Failed to price the smaller margin")
    return lower, retained


def design(market, frame):
    """Relative depth at both asks and activity between them, known before issue."""
    price, kept = alternative(frame)
    bid, ask, edge, qty = (frame[k].to_numpy() for k in ("bid", "ask", "unit_profit", "qty"))
    if (qty <= 0).any() or qty.dtype.kind not in "iu" or (qty > frame.buy_limit.to_numpy()).any():
        raise ValueError("Expected feasible whole units")
    bars, seen = features.history(market, frame, 72)
    high = bars["high"]
    supply = np.where(bars["low"] <= bid[:, None], bars["lv"], 0)
    full = np.where(high >= ask[:, None], bars["hv"], 0)
    extra = np.where((high >= price[:, None]) & (high < ask[:, None]), bars["hv"], 0)
    # Disjoint half hours. Require supply first and leave one bar for reaction.
    entry = supply.reshape(len(frame), 12, 6)[:, :, :2].sum(axis=2)
    entry = np.where(seen.reshape(len(frame), 12, 6).all(axis=2), entry, 0)

    def later(demand):
        exit_volume = demand.reshape(len(frame), 12, 6)[:, :, 3:].sum(axis=2)
        return np.log1p(np.minimum(entry, exit_volume).sum(axis=1) / qty)

    present = extra > 0
    d = dict(
        price=np.log1p(bid),
        fraction=edge / bid,
        retained=kept / edge,
        log_qty=np.log1p(qty),
        allowance=qty / frame.buy_limit.to_numpy(),
        seen=seen.sum(axis=1),
        low_then_extra=later(extra),
        low_then_full=later(full),
        first_extra=np.where(present.any(axis=1), present.argmax(axis=1), 72),
        last_extra=np.where(present.any(axis=1), present[:, ::-1].argmax(axis=1), 72),
    )
    for n in WINDOWS:
        h = slice(-n, None)
        for key, vol in (("supply", supply), ("original", full), ("extra", extra)):
            d[f"{key}_{n}"] = np.log1p(vol[:, h].sum(axis=1) / qty)
        add = extra[:, h]
        d[f"frequency_{n}"] = (add > 0).sum(axis=1)
        d[f"concentration_{n}"] = add.max(axis=1) / np.maximum(1, add.sum(axis=1))
        trade = bars["hv"][:, h] > 0
        distance = (high[:, h] - price[:, None]) / edge[:, None]
        d[f"gap_{n}"] = np.arcsinh(
            np.where(trade, distance, 0).sum(axis=1) / np.maximum(1, trade.sum(axis=1))
        )
        d[f"quiet_{n}"] = (seen[:, h] & ~trade).sum(axis=1)
    result = pd.DataFrame(d)
    if tuple(result) != FIELDS or not np.isfinite(result.to_numpy()).all():
        raise ValueError("Invalid paired price inputs")
    return result


def validate(model):
    fit = model.get("fit", {})
    if (
        model.get("schema") != SCHEMA
        or model.get("features") != list(FIELDS)
        or model.get("reference") != REFERENCE
        or set(model.get("heads", {})) != set(FRACTIONS)
        or not 0 < fit.get("eligible", 0) <= fit.get("tickets", 0)
        or fit.get("horizon") != outcomes.HORIZON
        or fit.get("execution") != "cross"
        or fit.get("participation_percent") != list(outcomes.CAPTURES)
        or not 0 < fit.get("last_issue", 0) < fit.get("cutoff", 0) - outcomes.HORIZON
        or not fit["last_issue"] < fit.get("last_receipt", 0) < fit["cutoff"]
    ):
        raise ValueError("Incompatible paired ask estimator")


def fractions(model, market, frame):
    validate(model)
    if (frame.ts < max(model["fit"]["cutoff"], market.meta["reconstruct_before"])).any():
        raise ValueError("Cannot predict before fitting and receipt recording")
    x = design(market, frame).to_numpy(dtype=float)
    return {k: np.exp(np.minimum(raw_score(model["heads"][k], x), 0.0)) for k in FRACTIONS}


def evaluate(actions, response):
    """Keep projected purchases fixed. Charge for the concession on all units sold."""
    if set(response) != set(FRACTIONS) or any(
        p.shape != (len(actions),) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
        for p in response.values()
    ):
        raise ValueError("Invalid price response")
    lower, kept = alternative(actions)
    original = actions.ask.to_numpy()
    sold, held, markdown, hours, bid, qty = (
        actions[k].to_numpy() for k in ("sold", "held", "markdown", "hours", "bid", "qty")
    )
    residue = held * (1 - response["units"])
    damage = np.minimum(residue, held * markdown * (1 - response["loss"]))
    profit = qty * ((sold + held - residue) * kept - damage * bid)
    shorter = np.maximum(
        EMPTY + (hours - EMPTY) * (1 - response["time"]), EMPTY + (2 - EMPTY) * residue
    )
    if not np.isfinite([profit, shorter]).all() or (shorter > hours + 1e-10).any():
        raise ValueError("Inconsistent original forecast or projected duration")
    changed = lower < original
    gain = np.where(changed, profit, actions.gp.to_numpy())
    duration = np.where(changed, shorter, hours)
    rate = np.where(changed, gain / duration, actions.rate.to_numpy())
    choose = changed & (rate > actions.rate.to_numpy())
    return pd.DataFrame(
        dict(
            lower=lower,
            lower_gp=gain,
            lower_hours=duration,
            lower_rate=rate,
            chosen_ask=np.where(choose, lower, original),
            joint=np.maximum(rate, actions.rate.to_numpy()),
        )
    )


def extend(model, market, actions):
    """One alternative per offered stack. Equal-cost dominated exits can be discarded."""
    validate(model)
    if (
        not actions.empty
        and (actions.ts < max(model["fit"]["cutoff"], market.meta["reconstruct_before"])).any()
    ):
        raise ValueError("Cannot predict before fitting and receipt recording")
    if actions.empty:
        return actions.copy()
    actions = actions.reset_index(drop=True)
    mask = actions.unit_profit.to_numpy() > 1
    parts = {k: np.zeros(len(actions)) for k in FRACTIONS}
    if mask.any():
        for key, value in fractions(model, market, actions.loc[mask]).items():
            parts[key][mask] = value
    return pd.concat([actions, evaluate(actions, parts)], axis=1)
