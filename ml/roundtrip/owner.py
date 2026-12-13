"""Estimate first fills within ten minutes from an explicitly supplied owner's trade log.

A sell probability describes a sell posted now. It cannot be multiplied by a buy
probability to obtain a round-trip probability, since the future sale market is unknown.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ge_advisor.engine.tax import TAX_RATE_PERCENT
from ml.policy_fill.labels import offers
from ml.roundtrip.features import history
from ml.roundtrip.market import Market, midnight
from ml.snapshots import open_snapshot

HORIZON = 600
SIDES = ("buy", "sell")


def placement_features(market, frame, side):
    """Use only the posted terms and receipts preceding the placement second."""
    if side not in SIDES or not (frame[["price", "qty"]] > 0).all().all():
        raise ValueError("Invalid order terms")
    bars, valid = history(market, frame, 72)
    direction = 1 if side == "buy" else -1
    price = bars["low" if side == "buy" else "high"]
    volume = bars["lv" if side == "buy" else "hv"]
    other = bars["hv" if side == "buy" else "lv"]
    limit = frame.price.to_numpy()
    qty = frame.qty.to_numpy()
    age = np.argmax(volume[:, ::-1] > 0, axis=1)
    latest = price[np.arange(len(limit)), price.shape[1] - 1 - age]
    gap = direction * (limit - latest)
    scale = np.maximum(1, limit / 1000)
    hourly = volume[:, -12:].sum(axis=1)
    supported = (hourly > 0) & (valid[:, -12:].sum(axis=1) >= 10)
    x = {
        "gap": np.arcsinh(gap / scale),
        "join": (gap == 0).astype(float),
        "near": np.clip(gap / scale, -1, 1),
        "log_price": np.log1p(limit),
        "log_q": np.log1p(qty),
        "size": np.log1p(hourly / qty),
        "share": np.log((1 + hourly) / (1 + other[:, -12:].sum(axis=1))),
        "age": age.clip(0, 6),
    }
    for k in (3, 12, 72):
        p, v = price[:, -k:], volume[:, -k:]
        distance = direction * (limit[:, None] - p) / scale[:, None]
        # Smooth the hard crossing rule. Nearby volume still informs queue competition.
        weight = 0.5 + np.arctan(distance / 2) / np.pi
        x[f"at{k}"] = np.log1p((weight * v).sum(axis=1))
        x[f"avg{k}"] = np.arcsinh((distance * v).sum(axis=1) / np.maximum(1, v.sum(axis=1)))
        x[f"near{k}"] = ((distance >= -1) & (v > 0)).mean(axis=1)
    if side == "buy":
        # A one-GP step can consume the whole margin. A print at that tick may
        # represent a long queue. Scale continuously by one tick / unfloored tax.
        relative = np.maximum(0, np.log(100 / (TAX_RATE_PERCENT * limit)))
        x["tick_queue"] = relative * np.clip(1 - gap, 0, 1)
    return pd.DataFrame(x).clip(-20, 20), supported


def fit_head(x, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if len(np.unique(y)) != 2:
        raise ValueError("Both resolved fills and misses are required")
    # First fit ordinary orders. Estimate a single regularized log-odds correction
    # for the large-tick tail without shifting the other coefficients.
    ordinary = x.drop(columns="tick_queue", errors="ignore")
    scaling = StandardScaler().fit(ordinary)
    scaled = scaling.transform(ordinary)
    model = LogisticRegression(C=0.1, max_iter=500).fit(scaled, y)
    weights = model.coef_[0] / scaling.scale_
    bias = float(model.intercept_[0] - scaling.mean_ @ weights)
    expected = model.decision_function(scaled)
    tail = {}
    if "tick_queue" in x:
        z = x.tick_queue.to_numpy()
        delta = 0.0
        # Newton updates for binomial log loss with a unit Gaussian prior.
        for _ in range(25):
            p = expit(expected + delta * z)
            gradient = z @ (p - np.asarray(y)) + delta
            step = gradient / ((z * z) @ (p * (1 - p)) + 1)
            delta -= step
            if abs(step) < 1e-10:
                break
        expected = expected + delta * z
        weights = np.append(weights, delta)
        tail = {"tick_orders": int((z > 0).sum()), "tick_hits": int(np.asarray(y)[z > 0].sum())}
    head = {
        "features": list(x.columns),
        "bias": bias,
        "weights": weights.tolist(),
        "count": len(y),
        "hits": int(y.sum()),
        **tail,
    }
    np.testing.assert_allclose(predict(head, x), expit(expected), atol=1e-12)
    return head


def predict(head, x):
    if head["features"] != list(x.columns) or not np.isfinite(x.to_numpy()).all():
        raise ValueError("Invalid placement features")
    return expit(head["bias"] + x.to_numpy(dtype=float) @ head["weights"])


def cap_arrivals(actions, probabilities, supported):
    """Keep the conditional fill size and sale path, reduce only arrival probability.

    An empty bid still takes ten minutes. Unsupported estimates leave the public
    forecast alone. Neither a sell submitted now nor a future sale enters this step.
    """
    p = actions.p_buy.to_numpy()
    if (
        probabilities.shape != p.shape
        or supported.shape != p.shape
        or not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError("Invalid owner probabilities")
    owner = np.where(supported, probabilities, p)
    factor = np.minimum(1, np.divide(owner, p, where=p > 0, out=np.ones_like(p, dtype=float)))
    result = actions.copy()
    result["market_p_buy"] = p
    result["public"] = actions.rate
    result["owner_p_buy"] = np.where(supported, probabilities, np.nan)
    for col in ("sold", "held", "p_buy", "p_sale", "p_pending", "p_closed", "gp"):
        result[col] = actions[col].to_numpy() * factor
    empty = HORIZON / 3600
    result["hours"] = empty + (actions.hours.to_numpy() - empty) * factor
    result["rate"] = result.gp / result.hours
    return result


def personalize(market, actions, fits):
    if fits["horizon"] != HORIZON or (actions.ts < fits["cutoff"]).any():
        raise ValueError("Unsupported owner model or future training cutoff")
    terms = actions[["ts", "item_id", "qty", "bid"]].rename(columns={"bid": "price"})
    x, valid = placement_features(market, terms, "buy")
    return cap_arrivals(actions, predict(fits["heads"]["buy"], x), valid)


def extract(market, snapshot, account, side, start, stop, *, frozen):
    """Keep unknown outcomes separate. An early fit needs a physically early snapshot."""
    with open_snapshot(snapshot, account) as db:
        raw = list(offers(db, HORIZON, as_of=stop if frozen else None, side=side))
    frame = pd.DataFrame(raw).rename(columns={"placed_ts": "ts", "total": "qty"})
    if frame.empty:
        if not frozen:
            return None
        raise ValueError("No account observations")
    if frame.skipped_feed.any():
        raise ValueError("Cannot fit or grade on an account feed with skipped lines")
    frame = frame.loc[
        (frame.ts >= start)
        & (frame.ts + HORIZON < stop)
        & frame.item_id.isin(market.ids)
        & (frame.price > 0)
        & (frame.qty > 0)
    ].reset_index(drop=True)
    if frame.empty:
        if not frozen:
            return None
        raise ValueError("No mature placements in the requested period")
    x, valid = placement_features(market, frame, side)
    return frame, x, valid


def compare(train, test, probabilities, *, market_forecast=None):
    """Brier difference with item-block resampling and worst-case missing-label bounds."""
    from sklearn.metrics import roc_auc_score

    labels = test.label.to_numpy(dtype=float)
    known = np.isfinite(labels)
    counts = train.groupby("item_id").label.agg(["sum", "count"])
    mean = train.label.mean()
    rate = (counts["sum"] + 10 * mean) / (counts["count"] + 10)
    reference = test.item_id.map(rate).fillna(mean).to_numpy()
    if market_forecast is not None:
        reference = np.asarray(market_forecast, dtype=float)
    if (
        probabilities.shape != labels.shape
        or reference.shape != labels.shape
        or not np.isfinite(reference).all()
        or ((reference < 0) | (reference > 1)).any()
        or not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError("Invalid placement probabilities")
    if not known.any():
        return {"supported": len(labels), "resolved": 0}

    def grade(p):
        auc = None
        if len(np.unique(labels[known])) == 2:
            auc = float(roc_auc_score(labels[known], p[known]))
        return {
            "mean": float(p[known].mean()),
            "brier": float(np.mean((p[known] - labels[known]) ** 2)),
            "auc": auc,
        }

    def delta(y):
        return (probabilities - y) ** 2 - (reference - y) ** 2

    error = delta(labels)[known]
    items = test.item_id.to_numpy()[known]
    _, clusters = np.unique(items, return_inverse=True)
    size, losses = np.bincount(clusters), np.bincount(clusters, weights=error)
    draws = np.random.default_rng(28).integers(len(size), size=(5000, len(size)))
    diffs = losses[draws].sum(axis=1) / size[draws].sum(axis=1)
    return {
        "supported": len(labels),
        "resolved": int(known.sum()),
        "items": len(size),
        "hits": int(labels[known].sum()),
        "model": grade(probabilities),
        "frequency" if market_forecast is None else "market_only": grade(reference),
        "pooled": grade(np.full(len(test), mean)),
        "brier_delta": float(error.mean()),
        "paired_95": np.quantile(diffs, [0.025, 0.975]).tolist(),
        "including_unknown_bounds": [
            float((error.sum() + extreme(delta(0), delta(1))[~known].sum()) / len(labels))
            for extreme in (np.minimum, np.maximum)
        ],
    }


def matched_arrivals(market, model, fits, train, test):
    """Compare the combined entry model with the public model on actual matching buys."""
    from ml.roundtrip import features, selection
    from ml.roundtrip.observed import match

    terms = test[["ts", "item_id", "price", "qty"]].rename(columns={"price": "bid"})
    frame, quoted, exact = match(market, terms)
    stats = {"quoted": quoted, "exact_bid": exact, "eligible": len(frame)}
    matched = test.loc[frame.index]
    if frame.empty or not matched.label.notna().any():
        return {**stats, "resolved": 0}
    prior = features.evidence(market, frame)
    qty = matched.qty.to_numpy(dtype=np.int64)
    orders = selection.evaluate(frame, prior, qty, model)
    scored = selection.prioritize(market, orders, model, fits)
    return {
        **stats,
        **compare(train, matched, scored.p_buy.to_numpy(), market_forecast=scored.market_p_buy),
    }


def run(market, snapshot, early, later, start, cutoff, stop, *, strategy=None):
    if not market.meta["reconstruct_before"] <= start < cutoff or (
        later is not None and (stop is None or cutoff >= stop)
    ):
        raise ValueError("Use chronological dates with recorded receipts")
    result = {"cutoff": cutoff, "horizon": HORIZON, "heads": {}}
    report = {"start": start, "cutoff": cutoff, "stop": stop}
    for side in SIDES:
        f, x, valid = extract(market, snapshot, early, side, start, cutoff, frozen=True)
        keep = valid & f.label.notna()
        head = fit_head(x.loc[keep], f.label.loc[keep])
        result["heads"][side] = head
        if later is None:
            continue
        sample = extract(market, snapshot, later, side, cutoff, stop, frozen=False)
        if sample is None:
            report[side] = {
                "training": head["count"],
                "placements": 0,
                "supported": 0,
                "resolved": 0,
            }
            continue
        g, x, valid = sample
        report[side] = {
            "training": head["count"],
            "placements": len(g),
            "unknown_reasons": g.loc[valid & g.label.isna(), "reason"].value_counts().to_dict(),
            **compare(f.loc[keep], g.loc[valid], predict(head, x.loc[valid])),
        }
        if side == "buy" and strategy is not None:
            report["matched_buys"] = matched_arrivals(
                market, strategy, result, f.loc[keep], g.loc[valid]
            )
    return result, report


def main():
    from ml.ranker_refit_build import write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--market-db", required=True, type=Path)
    parser.add_argument("--train-account", required=True, type=Path)
    parser.add_argument("--test-account", type=Path)
    parser.add_argument("--start", required=True, type=midnight)
    parser.add_argument("--cutoff", required=True, type=midnight)
    parser.add_argument("--stop", type=midnight)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--strategy", type=Path, help="grade the combined arrival probability")
    args = parser.parse_args()
    grade = (args.test_account, args.stop, args.report)
    if any(grade) and not all(grade):
        parser.error("Supply --test-account, --stop and --report together for evaluation")
    if args.strategy and not args.test_account:
        parser.error("A strategy comparison requires held-out placements")
    outputs = [p.resolve() for p in (args.model, args.report) if p]
    if len(outputs) != len(set(outputs)) or any(p.exists() or p.suffix != ".json" for p in outputs):
        parser.error("Choose distinct new JSON files")
    result, report = run(
        Market(args.market),
        args.market_db,
        args.train_account,
        args.test_account,
        args.start,
        args.cutoff,
        args.stop,
        strategy=json.loads(args.strategy.read_bytes()) if args.strategy else None,
    )
    for dest in outputs:
        dest.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.model, result)
    if args.report:
        write_json(args.report, report)


if __name__ == "__main__":
    main()
