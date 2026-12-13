"""Fair term-by-term controls for the formula study. Paper planning never imports this."""

import numpy as np
import pandas as pd

from ml.merchant import model as merchant
from ml.merchant_groups import placements
from ml.merchant_rules import POLICIES, SLOTS, formula
from ml.resale import model as resale
from ml.roundtrip import features, observed, selection
from ml.roundtrip.market import DAY

CONTROLS = ("native", "public", "repriced")


def frequency(model):
    table = {int(k): p for k, p in model["frequency"].items()}
    if 0 not in table or not np.isfinite(list(table.values())).all():
        raise ValueError("Missing prior success frequencies")
    return table


def attach(actions, controls):
    if actions.empty and controls.empty:
        return pd.DataFrame(columns=["ts"])
    terms = list(formula.TERMS)
    pd.testing.assert_frame_equal(
        actions[terms], controls[terms], check_exact=True, check_dtype=False
    )
    if not np.array_equal(actions.same_sizes, controls.rule):
        raise ValueError("The original sizing control changed")
    for policy in ("public", "repriced"):
        actions[policy] = controls[policy].to_numpy(dtype=float)
    actions["filtered"] = np.where(actions["repeat"] > 0, actions.repriced, 0)
    return actions


def learned(market, frame, index, qty, public, repriced):
    """Use public forecasts before any personal caps or optional inventory-time adjustment."""
    if frame.empty:
        return pd.DataFrame(columns=["ts"])
    cutoff = max(
        public["fit"]["cutoff"], repriced["fit"]["cutoff"], market.meta["reconstruct_before"]
    )
    if frame.ts.min() < cutoff:
        raise ValueError("Evidence precedes training cutoff or recorded history")
    prior = features.evidence(market, frame)
    controls = selection.evaluate(frame.iloc[index], prior.iloc[index], qty, public)
    orders, design = merchant.inputs(market, frame, index, qty)
    controls["public"] = controls.rate
    controls["repriced"] = resale.estimates(repriced, orders, design, qty)["repriced"].score
    return controls


def direct(market, frame, capital, public, repriced):
    if frame.empty:
        return pd.DataFrame(columns=["ts"])
    raw, index, qty = selection.sizes(frame, capital, SLOTS)
    actions = formula.ranked(market, frame, capital)
    return attach(actions, learned(market, raw, index, qty, public, repriced))


def positives(values, realized):
    subset = realized[values > 0]
    return dict(
        count=len(subset),
        gp=int(subset.sum()),
        wins=int((subset > 0).sum()),
        losses=int((subset < 0).sum()),
        without_best_gp=int(subset.sum() - subset.max(initial=0)),
    )


def owner(market, records, public, repriced, start, stop):
    """Apply the exact quantity to every method. Only then consult 72-hour results."""
    if records.order_id.duplicated().any() or start >= stop:
        raise ValueError("Expected distinct placements")
    prior = (
        records.loc[records.placed_observed & (records.ts >= start) & (records.ts + 3 * DAY < stop)]
        .sort_values(["ts", "order_id"])
        .reset_index(drop=True)
    )
    terms = prior[["ts", "item_id", "bid", "qty"]]
    frame, quoted, exact = observed.match(market, terms)
    stats = dict(eligible=len(terms), quoted=quoted, exact_bid=exact, matched=len(frame))
    if frame.empty:
        return {**stats, "resolved": 0}
    qty = terms.loc[frame.index, "qty"].to_numpy(dtype=np.int64)
    index = np.arange(len(qty))
    rules = formula.evaluate(market, frame, index, qty)
    actions = attach(rules, learned(market, frame, index, qty, public, repriced))
    actions["native"] = actions.same_sizes
    freq = frequency(public)
    actions["frequency"] = actions.item_id.map(freq).fillna(freq[0])
    cases = prior.loc[frame.index].reset_index(drop=True)
    known = (
        cases.label72_valid
        & cases.label72_gp.notna()
        & cases.label72_known_ts.lt(stop).fillna(False)
    ).astype(bool)
    if not cases.label72_horizon_ts[known].eq(cases.ts[known] + 3 * DAY).all():
        raise ValueError("Unexpected placement horizon")
    realized = cases.label72_gp[known].to_numpy(dtype=np.int64)
    if not len(realized):
        return {**stats, "resolved": 0}
    rank = {k: actions[k][known].to_numpy(dtype=float) for k in POLICIES}
    scores = placements.summarize(realized, rank)
    top = (len(realized) + 3) // 4
    idx = {k: np.argsort(-v, kind="stable")[:top] for k, v in rank.items()}
    for key, values in rank.items():
        scores[key]["positive"] = positives(values, realized)
        scores[key]["top_positive"] = positives(values[idx[key]], realized[idx[key]])
        scores[key]["shared_with_repriced"] = len(set(idx[key]) & set(idx["repriced"]))
        threshold = values[idx[key][-1]]
        ties = values == threshold
        picked = (values[idx[key]] == threshold).sum()
        scores[key]["cut_ties"] = int(ties.sum() - picked)
        earlier = realized[values > threshold].sum()
        contenders = np.sort(realized[ties])
        scores[key]["tied_range"] = [
            int(earlier + contenders[:picked].sum()),
            int(earlier + contenders[-picked:].sum()),
        ]
    return dict(
        **stats,
        resolved=len(realized),
        items=int(cases.item_id[known].nunique()),
        actual_gp=int(realized.sum()),
        wins=int((realized > 0).sum()),
        scores=scores,
    )
