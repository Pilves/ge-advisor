"""Fit the registered cutoff once and compare the model with native stress and item frequency."""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ge_advisor.engine.shadow import HOUR_KNOWN_S
from ml.frozen_drop import ARTIFACT, CUTOFF, FEATURES, HOUR, SCHEMA, feature_block
from ml.hourly_regime import DAY, read_tape
from ml.native_forward_run import check_file
from ml.native_menu_learning import MARKET_SHA
from ml.price_ranges import FITS, availability
from ml.replay_session_engine import run as replay
from ml.selloff_trial import digest
from ml.technical_signals import read_clock


def labeled(tape, i, known, outcomes):
    ids, low, sell, high, buy, _ = tape
    if i < 7 or i > len(known) or not known[i - 7 : i - 1].all():
        return None
    index, x = feature_block(*(a[i - 7 : i - 1] for a in (low, sell, high, buy)))
    ref = low[i - 2, index]
    y = np.full(len(index), np.nan)
    if i + 1 < len(outcomes) and outcomes[i : i + 2].all():
        prices = low[i : i + 2, index]
        complete = np.isfinite(prices).all(axis=0)
        y[complete] = (prices[:, complete] * 100 <= ref[complete] * 97).any(axis=0)
    return ids[index], x, ref, y


def fit(market):
    check_file(market, MARKET_SHA)
    tape, m = read_tape(market, pilot=False, post_end=CUTOFF)
    ts, receipts, _ = read_clock(market, m)
    known = tape[-1]
    features, labels, items, times = [], [], [], []
    for i, t in enumerate(ts):
        if t + HOUR + HOUR_KNOWN_S + 4 * HOUR >= CUTOFF:
            break
        part = labeled(tape, i, known, known)
        if part is None:
            continue
        ids, x, _, y = part
        ok = np.isfinite(y)
        if ok.any():
            times.append(int(t))
            features.append(x[ok])
            items.append(ids[ok])
            labels.append(y[ok])
    x = np.concatenate(features)
    y = np.concatenate(labels)
    with threadpool_limits(limits=1):
        scaler = StandardScaler().fit(x)
        model = LogisticRegression(C=0.25, max_iter=300).fit(scaler.transform(x), y)
    w = model.coef_[0] / scaler.scale_
    counts = (
        pd.DataFrame({"item": np.concatenate(items), "y": y})
        .groupby("item")
        .y.agg(["sum", "count"])
    )
    rate = float(y.mean())
    freq = (counts["sum"] + 20 * rate) / (counts["count"] + 20)
    return (
        {
            "schema": SCHEMA,
            "cutoff": CUTOFF,
            "features": list(FEATURES),
            "weights": w.tolist(),
            "intercept": float(model.intercept_[0] - scaler.mean_ @ w),
            "first_issue": min(times),
            "last_issue": max(times),
            "last_label_publication": max(times) + HOUR + HOUR_KNOWN_S,
            "market_sha256": m["snapshot_sha256"],
            "train_rows": len(y),
            "hits": int(y.sum()),
            "training_clocks": len(times),
            "training_items": len(counts),
            "first_actual_receipt": m["first_fetched"],
            "last_actual_receipt": m["last_fetched"],
            "hourly_buckets_received_before_cutoff": int(
                ((receipts > 0) & (receipts < CUTOFF)).sum()
            ),
            "provenance": "official market-time reconstruction",
        },
        freq,
        rate,
    )


def stress_rows(manifest, scratch):
    check_file(manifest, "903aeed6ce3d4c0a6a4d7966752a69406b4f3ca34281fd22e9c2e6cfe91ae1dc")
    doc = json.loads(manifest.read_text())
    clocks = [r["ts"] for r in doc["clocks"] if FITS[0] <= r["ts"] < FITS[1] + DAY]
    reference = manifest.with_name("native-candidates.csv")
    if digest(reference) != doc["candidates_sha256"]:
        raise ValueError("Changed reference menu")
    with reference.open() as f:
        supported = {(int(r["ts"]), int(r["item_id"])) for r in csv.DictReader(f)}
    result = []

    def collect(row, ranked, params, ctx):
        for c in ranked:
            key = row["ts"], c.item_id
            if key in supported:
                result.append((*key, c.numbers.get("stress_exit"), c.bid, c.ask))

    def resolve(p):
        return manifest.parent.parent / Path(p).relative_to("..")

    for source, sha in doc["source_sha256"].items():
        check_file(resolve(source), sha)
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        replay(
            clocks,
            resolve(doc["market"]),
            [resolve(p) for p in doc["catalogues"]],
            Path(d),
            on_screen=collect,
        )
    frame = pd.DataFrame(result, columns=["ts", "item_id", "stress_exit", "bid", "ask"])
    actual = pd.read_csv(reference)[["ts", "item_id", "bid", "ask"]]
    expected = actual[actual.ts.isin(clocks)]
    match = frame.merge(expected, on=["ts", "item_id", "bid", "ask"], validate="one_to_one")
    if len(match) != len(expected):
        raise ValueError("Native price terms or menu differ from the archived reference")
    return frame


def evaluate(market, native, model, freq, rate):
    tape, m = read_tape(market, pilot=False, post_end=FITS[1] + DAY)
    clock = read_clock(market, m)
    rows = []
    for t in native.ts.unique():
        i = (t - m["first"]) // HOUR
        part = labeled(tape, i, availability(*clock, t), tape[-1])
        if part is None:
            continue
        ids, x, ref, y = part
        logit = x @ model["weights"] + model["intercept"]
        rows.append(
            pd.DataFrame(
                dict(
                    ts=t,
                    item_id=ids,
                    ref=ref,
                    y=y,
                    learned=np.exp(-np.logaddexp(0, -logit)),
                    frequency=freq.reindex(ids, fill_value=rate).to_numpy(),
                )
            )
        )
    joined = native.merge(pd.concat(rows), how="left", on=["ts", "item_id"], validate="one_to_one")
    joined["severity"] = 1 - joined.stress_exit / joined.ref
    results = []
    for day in FITS:
        dated = joined.loc[joined.ts.between(day, day + DAY - 1)]
        issued = dated.dropna(subset=["learned", "frequency", "severity"])
        matched = issued.dropna(subset=["y"])
        record = {
            "day": pd.to_datetime(day, unit="s", utc=True).strftime("%Y-%m-%d"),
            "menu_rows": len(dated),
            "supported": len(issued),
            "labeled": len(matched),
            "clock_count": int(matched.ts.nunique()),
            "events": int(matched.y.sum()),
            "event_rate": float(matched.y.mean()),
            "metrics": {},
        }
        for arm in ("learned", "frequency", "severity"):
            selected = issued.sort_values(
                ["ts", arm, "item_id"], ascending=[True, False, True]
            ).drop_duplicates("ts")
            metrics = {
                "alerts": len(selected),
                "known_alerts": int(selected.y.notna().sum()),
                "hits": int(selected.y.sum()),
            }
            if arm != "severity":
                metrics.update(
                    brier=float(((matched[arm] - matched.y) ** 2).mean()),
                    mean_probability=float(matched[arm].mean()),
                )
            record["metrics"][arm] = metrics
        results.append(record)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("market", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--artifact", type=Path, default=ARTIFACT)
    args = p.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    model, freq, rate = fit(args.market)
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(model, indent=2, allow_nan=False) + "\n"
    if args.artifact.exists() and args.artifact.read_text() != body:
        raise ValueError("A different frozen fit already exists at this destination")
    if not args.artifact.exists():
        with args.artifact.open("x") as output:
            output.write(body)
    native = stress_rows(args.manifest, args.scratch)
    native.to_csv(args.scratch / "native-stress.csv", index=False)
    results = evaluate(args.market, native, model, freq, rate)
    report = {
        "artifact_sha256": digest(args.artifact),
        "market_sha256": digest(args.market),
        "native_manifest_sha256": digest(args.manifest),
        "dates": results,
    }
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
