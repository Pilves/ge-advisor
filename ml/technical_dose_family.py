"""Evaluate documented interchangeable potion doses as advance drop predictors."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from ge_advisor.reference_data import load_item_families
from ml import hourly_regime as hourly
from ml import technical_item_effects as identity
from ml import technical_signals as ta
from ml.price_ranges import FITS, availability

MAPPING_AVAILABLE = int(datetime(2026, 11, 18, 18, 39, 35, tzinfo=UTC).timestamp())
MAPPING_HASH = "4b0b057d736940472fa2f61370de120a1d8f7c6f5f3dcfa9791a38fb1ba20969"
FEATURES = ["dose_parity", "peer_momentum"]
POLICIES = ("parent", "family", "item")


def dated_families(cutoff):
    if cutoff <= MAPPING_AVAILABLE:
        return ()
    source = files("ge_advisor.data").joinpath("item_families.json").read_bytes()
    if hashlib.sha256(source).hexdigest() != MAPPING_HASH:
        raise ValueError("The study requires the registered dose catalogue")
    return tuple(f for f in load_item_families() if f.kind == "dose" and f.reversible)


def features(rows, tape, first, families):
    """Use only the last four admissible hours for receipts already validated by ta.sample."""
    ids, low, sell, high, buy, _ = tape
    cols = {int(i): j for j, i in enumerate(ids)}
    item_ids = rows.item_id.to_numpy()
    ts = rows.ts.to_numpy()
    latest = (ts - first) // hourly.HOUR - 2
    if len(latest) and (latest.min() < 3 or latest.max() >= len(low)):
        raise ValueError("Family predictors require four trailing closed bars")
    result = pd.DataFrame(
        dict(dose_mapped=False, dose_supported=False, dose_parity=0.0, peer_momentum=0.0),
        index=rows.index,
    )
    for family in families:
        variants = [v for v in family.items if v.item_id in cols]
        if len(variants) < 1:
            continue
        index = np.array([cols[v.item_id] for v in variants])
        doses = np.array([v.doses for v in variants])
        bought = high[:, index]
        sold = low[:, index]
        funded = (bought > 0) & (sold > 0) & (buy[:, index] > 0) & (sell[:, index] > 0)
        mid = (
            np.log(np.where(funded, bought, np.nan)) + np.log(np.where(funded, sold, np.nan))
        ) / 2
        log_unit = mid - np.log(doses)
        for focal, variant in enumerate(variants):
            mask = item_ids == variant.item_id
            result.loc[mask, "dose_mapped"] = True
            if not mask.any() or len(variants) < 3:
                continue
            times = latest[mask]
            peer = funded[times].copy()
            for lag in (1, 2, 3):
                peer &= funded[times - lag]
            peer[:, focal] = False
            supported = funded[times, focal] & (peer.sum(axis=1) >= 2)
            if not supported.any():
                continue
            at = times[supported]
            valid = peer[supported]
            prices = log_unit[at]
            typical = np.nanmedian(np.where(valid, prices, np.nan), axis=1)
            changes = np.nanmedian(np.where(valid, prices - log_unit[at - 3], np.nan), axis=1)
            idx = rows.index[mask][supported]
            result.loc[idx, "dose_supported"] = True
            result.loc[idx, "dose_parity"] = np.tanh(10 * (prices[:, focal] - typical))
            result.loc[idx, "peer_momentum"] = np.tanh(10 * changes)
    return result


def fit_adjustment(offset, x, y):
    """A fixed log odds offset and two coefficients with C=0.25, without an intercept."""
    if len(y) == 0:
        return np.zeros(2)
    offset, x, y = np.asarray(offset), np.asarray(x), np.asarray(y)
    if x.shape != (len(y), 2) or offset.shape != y.shape:
        raise ValueError("Misaligned family training inputs")

    def objective(beta):
        z = offset + x @ beta
        loss = np.logaddexp(0, z).sum() - y @ z + 2 * (beta @ beta)
        return loss, x.T @ (expit(z) - y) + 4 * beta

    fit = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B", tol=1e-10)
    if not fit.success:
        raise ArithmeticError(f"Family calibration failed: {fit.message}")
    return fit.x


def rank(rows):
    for policy in POLICIES:
        ranked = rows.sort_values(["ts", policy, "item_id"], ascending=[True, False, True])
        rows[policy + "_watch"] = rows.index.isin(ranked.drop_duplicates("ts").index)
    return rows


def save_scope(frame, out, scope):
    ranked = rank(frame.copy())
    flags = [a + "_watch" for a in POLICIES]
    picks = ranked.loc[ranked[flags].any(axis=1), ["ts", "item_id", "reference_gp", *flags]]
    # The unchanged four-arm economics runner accepts the anchored study's column names.
    picks.rename(
        columns={"parent_watch": "identity_watch", "family_watch": "identity_ta_watch"}
    ).to_csv(out / f"{scope}-picks.csv", index=False)
    return hourly.metrics(ranked, POLICIES)


def run(market, out):
    tape, meta = hourly.read_tape(market, pilot=False)
    clock = ta.read_clock(market, meta)
    final = availability(*clock, meta["last_fetched"] + 1)
    stop = (
        min(meta["last"] + hourly.HOUR, meta["last_fetched"] // hourly.HOUR * hourly.HOUR)
        + hourly.HOUR
    )
    out.mkdir(parents=True, exist_ok=True)
    report = {"source": meta, "mapping_sha256": MAPPING_HASH, "folds": {}}
    for fit in FITS:
        cutoff = fit - 4 * hourly.HOUR
        families = dated_families(cutoff)
        known = availability(*clock, cutoff)
        train = ta.sample(
            tape, meta, clock, meta["first"], cutoff, market_valid=known, grade_valid=known
        )
        train = ta.matured(train, fit)
        test = ta.sample(
            tape,
            meta,
            clock,
            fit,
            min(fit + hourly.DAY, stop),
            market_valid=None,
            grade_valid=final,
            at_issue=True,
        )
        parent = identity.fit_model(train, hourly.BASE + ta.TREND + ta.FLOW)
        train_x = features(train, tape, meta["first"], families)
        known_family = train_x.dose_supported
        beta = np.zeros(2)
        if known_family.any():
            beta = fit_adjustment(
                parent.decision_function(train.loc[known_family]),
                train_x.loc[known_family, FEATURES],
                train.loc[known_family, "label"],
            )
        result = test[["ts", "item_id", "reference_gp", *ta.LABELS]].copy()
        result = result.join(features(test, tape, meta["first"], families))
        result["parent"] = parent.predict_proba(test)[:, 1]
        result["family"] = result.parent
        here = result.dose_supported
        result.loc[here, "family"] = expit(
            logit(result.loc[here, "parent"]) + result.loc[here, FEATURES] @ beta
        )
        ta.add_frequency_and_watches(result, train, test, POLICIES)
        date = datetime.fromtimestamp(fit, UTC).date().isoformat()
        result.to_parquet(out / f"{date}-scores.parquet", index=False)
        diagnostics = {
            "families_known": len(families),
            "training": len(train),
            "training_mapped": int(train_x.dose_mapped.sum()),
            "training_supported": int(known_family.sum()),
            "training_supported_events": int(train.loc[known_family, "label"].sum()),
            "beta": beta.tolist(),
            "test_mapped": int(result.dose_mapped.sum()),
            "test_supported": int(here.sum()),
            "supported_distinct_items": int(result.loc[here, "item_id"].nunique()),
            "supported_distinct_families": sum(
                result.loc[here, "item_id"].isin(v.item_id for v in f.items).any().item()
                for f in families
            ),
            "all": save_scope(result, out, date + "-all"),
        }
        if here.any():
            diagnostics["supported"] = save_scope(result.loc[here], out, date + "-supported")
        report["folds"][date] = diagnostics
        print(date, "family scoring complete", flush=True)
    (out / "classification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.market, args.out)
