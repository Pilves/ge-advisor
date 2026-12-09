"""Fit and serialize the two predeclared time cuts of the original native warm ranker."""

import argparse
import fcntl
import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ml import native_menu_learning as learning
from ml import warm_start as warm
from ml.ranker_refit import DAYS, FORMAT, Ranker, features
from ml.selloff_trial import digest

ROOT = Path.home() / ".local/share/ge-advisor/dev/research/r35"
MARKET = Path("ta-study/preissue/market-2221.db")
CATALOGUE = Path("ta-study/catalogue-1117.db")
PROTOCOL = Path(__file__).resolve().parents[1] / "research/r35/ranker-refit-protocol.md"
SOURCE_AUDIT_SHA = "9cf5c15dbe67bf336dc63e7f905bb79050b89c6132b2310324d95f720a380709"
MAPPING_RECEIVED = warm.END + 9 * 3600 + 27 * 60 + 19


class EvidenceError(ValueError):
    """A registered completeness, provenance or cutoff requirement failed."""


def utc(t):
    return datetime.fromtimestamp(t, UTC).isoformat(timespec="seconds")


def write_json(path, data):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(data, out, sort_keys=True, allow_nan=False, indent=2)
            out.write("\n")
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def checked_file(path, expected):
    if digest(path) != expected:
        raise EvidenceError(f"Snapshot changed: {path.name}")


def encode(estimator):
    trees = []
    for (predictor,) in estimator._predictors:
        tree = []
        for row in predictor.nodes:
            if row["is_leaf"]:
                tree.append([float(row["value"])])
            else:
                tree.append(
                    [
                        int(row["feature_idx"]),
                        float(row["num_threshold"]),
                        int(row["left"]),
                        int(row["right"]),
                    ]
                )
        trees.append(tree)
    return {"base": float(estimator._baseline_prediction[0, 0]), "trees": trees}


def publish(root, phase, tape, menus, provenance):
    day = DAYS[phase]
    if any(t + 7200 >= day - 7200 for t in menus):
        raise EvidenceError("Ticket supplied outside the registered decision horizon")
    est, audit = learning.fit(tape, menus, day)
    if (
        est is None
        or len(audit["training_dates"]) < 4
        or audit["latest_label_receipt"] >= day - 7200
    ):
        raise EvidenceError(f"Insufficient dated evidence for {phase}: {audit}")
    weights = encode(est)
    portable = Ranker(weights, {})
    vectors = []
    for t in sorted(menus):
        for row in menus[t]:
            x = features(row)
            if x != learning.design(row):
                raise EvidenceError("Portable feature design differs from registered estimator")
            vectors.append(x)
    scores = np.array(portable.predict(vectors))
    delta = np.abs(est.predict(vectors) - scores)
    if not np.array_equal(delta, np.zeros_like(delta)):
        raise EvidenceError("Portable export differs from original sklearn predictions")
    target = root / "ranker-refit/artifacts" / phase
    data = (json.dumps(weights, separators=(",", ":"), allow_nan=False) + "\n").encode()
    model_sha = hashlib.sha256(data).hexdigest()
    manifest = {
        "format": FORMAT,
        "phase": phase,
        "fit_day": day,
        "fit_day_utc": utc(day),
        "fitted_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "label_cutoff_exclusive": day - 7200,
        "label_cutoff_utc": utc(day - 7200),
        "latest_possible_hourly_issue": day - 18000,
        "ranker_sha256": model_sha,
        "protocol_sha256": digest(PROTOCOL),
        "observations_retrieved_after_cutoff": phase == "validation",
        "synthetic_issue_vintages_used": True,
        "signature": "score(original_native_candidate) -> after-tax GP per occupied hour",
        "label": "60 * realized_matched_gp / occupied_minutes; residual units at acquisition cost",
        "weight": "occupied_minutes / menu_count_at_issue",
        "hyperparameters": est.get_params(),
        "training": audit,
        "score_parity": {
            "native_ticket_vectors": len(vectors),
            "maximum_absolute_difference": float(delta.max()),
        },
        "sources": provenance,
    }
    return publish_weights(target, data, manifest)


def publish_weights(target, data, manifest):
    """Publish one complete bundle under a lock and never replace a frozen model."""
    if hashlib.sha256(data).hexdigest() != manifest["ranker_sha256"]:
        raise EvidenceError("Exported bytes differ from the fit receipt")
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / f".{target.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            old = json.loads((target / "manifest.json").read_bytes())
            if {**old, "fitted_utc": manifest["fitted_utc"]} != manifest or (
                target / "ranker.json"
            ).read_bytes() != data:
                raise EvidenceError("Published weights and provenance are immutable")
            return old
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            staged.mkdir()
            (staged / "ranker.json").write_bytes(data)
            write_json(staged / "manifest.json", manifest)
            if target.name == "validation":
                write_json(
                    staged / "pin.json",
                    {
                        "ranker_sha256": digest(staged / "ranker.json"),
                        "manifest_sha256": digest(staged / "manifest.json"),
                    },
                )
            staged.rename(target)
    return manifest


def sealed(root):
    market = root / MARKET
    source_audit = root / "screen-warm-start/source-audit.json"
    checked_file(market, warm.MARKET_SHA)
    checked_file(root / CATALOGUE, warm.MAP_SHA)
    checked_file(source_audit, SOURCE_AUDIT_SHA)
    manifest, proxy = warm.load_proxy(root / "historical-menu-audit/training", check=False)
    native, observed = learning.all_menus(
        root / "pick-study/native-candidates.csv", root / "pick-study/native-clocks.json"
    )
    cutoff = DAYS["sealed"] - 7200
    observed = {t: m for t, m in observed.items() if warm.END <= t and t + 7200 < cutoff}
    tape = warm.TrainingTape(proxy, observed, market)
    coverage = {r["ts"]: r for r in manifest["clocks"]}
    if any(
        tape.queue_receipts[t] != coverage[t]["actual_trail_last_receipt"]
        or tape.outcome_receipts[t] != coverage[t]["actual_target_last_receipt"]
        for t in proxy
    ):
        raise EvidenceError("Historic proxy receipts differ from registered generator")
    provenance = {
        "market_sha256": warm.MARKET_SHA,
        "static_catalogue_sha256": warm.MAP_SHA,
        "static_catalogue_actual_receipt_utc": utc(MAPPING_RECEIVED),
        "historical_crosscheck_sha256": SOURCE_AUDIT_SHA,
        "proxy_menu_sha256": manifest["candidates_sha256"],
        "native_menu_sha256": native["candidates_sha256"],
        "proxy_menus": len(proxy),
        "proxy_rows": sum(map(len, proxy.values())),
        "native_candidate_menus": len(observed),
        "native_candidate_rows": sum(map(len, observed.values())),
        "newest_candidate_issue_utc": utc(max(observed)),
        "latest_actual_proxy_queue_or_label_utc": utc(max(tape.last_known.values())),
        "proxy_publication_lag_seconds": {"5m": 315, "1h": 4200},
        "caveat": (
            "Nov10–16 decisions use the Nov17 static mapping and modeled publication lags. "
            "Proxy outcomes had physical receipts by the fit cutoff. Later native menus use "
            "physical source receipts."
        ),
    }
    return publish(root, "sealed", tape, {**proxy, **observed}, provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(json.dumps(sealed(parser.parse_args().root), indent=2))
