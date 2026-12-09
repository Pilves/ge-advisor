"""Clock-balanced ridge reranking for the engine's own funded, one-slot menu."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from ge_advisor.config import Config
from ge_advisor.engine.shadow import BUCKET_5M, FIVE_KNOWN_S, HOUR

DAY = 24 * HOUR
EPOCH = Config().model_epoch
FEATURES = ("bid", "funded_gp", "positive_spread_gp", "rank_ep", "qty")
TICKET = ("ts", "rank", "item_id", "bid", "ask", "qty", "rank_ep", "unit_profit")
OUTCOME = ("realized_matched_gp", "occupied_minutes", "label_available_at")


@dataclass
class NativePickModel:
    fit_ts: int
    scale: np.ndarray
    coef: np.ndarray
    gp_per_minute: float | None
    enabled: bool
    diagnostics: dict


def _frame(rows, fields):
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=fields)
    missing = set(fields) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return frame.loc[:, list(fields)].apply(pd.to_numeric, errors="coerce")


def _differences(menu):
    """The caller supplies native order and the engine's after-tax unit profit."""
    if not np.isfinite(menu[list(TICKET)].to_numpy(dtype=float)).all():
        return None
    if not np.array_equal(menu["rank"], np.arange(1, 1 + len(menu))) or len(menu) > 5:
        return None
    if menu.item_id.duplicated().any() or (menu.item_id <= 0).any():
        return None
    if (menu.bid <= 0).any() or (menu.ask <= menu.bid).any() or (menu.qty <= 0).any():
        return None
    bid, qty = menu.bid.to_numpy(dtype=float), menu.qty.to_numpy(dtype=float)
    funded = qty * bid
    if (funded > 2_500_000).any():
        return None
    raw = np.column_stack(
        (bid, funded, qty * np.maximum(menu.unit_profit, 0), np.maximum(menu.rank_ep, 0), qty)
    )
    logged = np.log1p(raw)
    return logged - logged[0]


def fit(rows, fit_ts):
    """Fit on whole earlier menus. Supply a row even for an unavailable ticket outcome.

    label_available_at is the last actual receipt among all expected primary market
    responses, or missing if any is unsupported. Nominal maturity is checked separately.
    Only a complete menu contributes to the native hurdle, scaling, or coefficients.
    """
    if not isinstance(fit_ts, Integral) or fit_ts <= EPOCH or fit_ts % DAY:
        raise ValueError("fit_ts must be a post-epoch UTC midnight")
    fit_ts = int(fit_ts)
    cutoff = fit_ts - BUCKET_5M
    history = _frame(rows, (*TICKET, *OUTCOME))
    history = history.loc[(history.ts >= EPOCH) & (history.ts < fit_ts) & (history.ts % HOUR == 0)]
    menus = history.groupby("ts", sort=True)
    design, gains, minutes, weights = [], [], [], []
    native_gp = native_minutes = 0.0
    informative = 0
    for ts, group in menus:
        if len(group) < 2 or ts + 2 * HOUR + FIVE_KNOWN_S - BUCKET_5M >= cutoff:
            continue
        menu = group.sort_values("rank", kind="stable")
        labels = menu[list(OUTCOME)].to_numpy(dtype=float)
        if not np.isfinite(labels).all():
            continue
        gp, occupied, arrived = labels.T
        if (arrived < ts + 2 * HOUR).any() or (arrived >= cutoff).any() or (occupied < 0).any():
            continue
        differences = _differences(menu)
        if differences is None:
            continue
        alternatives = differences[1:]
        informative += int(np.any(alternatives != 0))
        native_gp += gp[0]
        native_minutes += occupied[0]
        design.append(alternatives)
        gains.append(gp[1:] - gp[0])
        minutes.append(occupied[1:] - occupied[0])
        weights.append(np.full(len(alternatives), 1 / len(alternatives)))

    g = native_gp / native_minutes if native_minutes > 0 else None
    scale = np.ones(len(FEATURES))
    coef = np.zeros(len(FEATURES))
    enabled = informative >= 12 and g is not None
    if design:
        x = np.concatenate(design)
        w = np.concatenate(weights)
        rms = np.sqrt(np.average(x**2, weights=w, axis=0))
        scale = np.where(rms == 0, 1.0, rms)
        if enabled:
            z = x / scale
            y = np.concatenate(gains) - g * np.concatenate(minutes)
            coef = np.linalg.solve(
                z.T @ (w[:, None] * z) + 10 * np.eye(len(FEATURES)), z.T @ (w * y)
            )
    diagnostics = {
        "fit_ts": fit_ts,
        "label_receipts_before": cutoff,
        "earlier_menus": menus.ngroups,
        "complete_menus": len(design),
        "informative_menus": informative,
        "training_alternatives": sum(map(len, design)),
        "native_matched_gp": native_gp,
        "native_occupied_minutes": native_minutes,
        "native_gp_per_minute": g,
        "enabled": enabled,
    }
    return NativePickModel(fit_ts, scale, coef, g, enabled, diagnostics)


def select(model, menu):
    """Score one menu from the fit's UTC date. Unscored alternatives have null deltas."""
    menu = _frame(menu, TICKET).sort_values("rank", kind="stable")
    native = menu.loc[menu["rank"] == 1]
    if len(native) != 1 or menu.ts.nunique(dropna=False) != 1:
        raise ValueError("Selection requires a single issue clock and one native rank 1")
    ts = native.ts.iloc[0]
    if not model.fit_ts <= ts < model.fit_ts + DAY or ts % HOUR:
        raise ValueError("Menu must be on the UTC date of the fit at a whole hour")
    # A missing predictor can still leave an executable native fallback.
    if _differences(native.assign(rank_ep=0, unit_profit=0)) is None:
        raise ValueError("Native ticket must be executable")
    index = 0
    reason = "model"
    deltas = [0.0 if rank == 1 else None for rank in menu["rank"]]
    differences = _differences(menu)
    if differences is None:
        reason = "invalid_menu"
    elif len(menu) == 1:
        reason = "native_only"
    elif not model.enabled:
        reason = "insufficient_training"
    else:
        scores = (differences / model.scale) @ model.coef
        deltas = scores.tolist()
        index = int(np.argmax(scores))
    chosen = menu.iloc[index] if reason == "model" else native.iloc[0]
    return {
        "ts": int(ts),
        "item_id": int(chosen.item_id),
        "rank": int(chosen["rank"]),
        "delta_gp": float(deltas[index]) if reason == "model" else 0.0,
        "fallback": reason != "model",
        "reason": reason,
        "deltas": deltas,
    }
