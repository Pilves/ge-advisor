"""Fit the two registered rankers on the same frozen shown offers and placement scenarios."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from ml import native_menu_learning
from ml.october_wallet_fit import CUTOFF, FIRST, data_bytes, hash_bytes, publish
from ml.ranker_refit import FORMAT, Ranker
from ml.ranker_refit_build import encode
from ml.selloff_trial import digest

PROTOCOL = Path(__file__).resolve().parents[1] / "research/r35/timed-picker-protocol.md"
PROTOCOL_SHA = "be54c94f20f8a2738cf4546c35e7f3d9f1a231378db57207b4cd8d1f5599b175"
TRAIN_MANIFEST = "9c0ffb4f61d6b27d504e2d0f382c49711f22d85651f001c00bab6b70c0b140f2"
SCORER = "53e67cfd35311a9b2c85102506d459d845eca15c"
DELAYS = (0, 120)
HORIZON = 7200
SHOWN = ("shown_ts", "item_id", "rank", "bid", "ask", "qty", "features")
ARMS = {
    "static": ("legacy_matched_gp", "legacy_occupied_seconds"),
    "timed": ("target_gp", "occupied_seconds"),
}


def key(row):
    return row["shown_ts"], row["placed_ts"], row["item_id"]


def validate_observation(row, issue, cutoff):
    if any(row[k] != issue[k] for k in SHOWN) or row["placed_ts"] != issue["placed_ts"]:
        raise ValueError("Settlement changed the shown offer")
    deadline = row["placed_ts"] + HORIZON
    if row["horizon_end_ts"] != deadline or not (
        deadline < cutoff and row["placed_ts"] <= row["known_at"] < cutoff
    ):
        raise ValueError("An outcome was not fully observable before the training cutoff")
    if row["target_gp"] != row["proceeds_gp"] - row["spent_gp"] + row["marked_value_gp"]:
        raise ValueError("Timed target fails cash and inventory accounting")
    if not (0 <= row["marked_value_gp"] <= row["residual_cost_gp"] <= row["spent_gp"]):
        raise ValueError("Residual valuation outside purchase cost")
    if row["censored"] and row["occupied_seconds"] != HORIZON:
        raise ValueError("A censored order must carry its whole observed slot time")
    for gp, seconds in ARMS.values():
        if (
            type(row[gp]) is not int
            or type(row[seconds]) is not int
            or not 0 < row[seconds] <= HORIZON
        ):
            raise ValueError("Invalid profit or occupied time")


def training_rows(issue_rows, label_rows, unsupported_groups, cutoff):
    """Collapse both delay scenarios into one weighted observation per displayed offer."""
    shown = defaultdict(lambda: defaultdict(dict))
    issues = {}
    for q in issue_rows:
        t, placed, item = k = key(q)
        v = q["features"]
        if (
            k in issues
            or placed - t not in DELAYS
            or len(v) != 10
            or not all(map(math.isfinite, v))
            or min(q["bid"], q["qty"], q["rank"], item) <= 0
        ):
            raise ValueError("Invalid or duplicate issued ticket")
        shown[t][placed - t][item] = q
        issues[k] = q
    missing_groups = {(g["shown_ts"], g["placed_ts"]): g for g in unsupported_groups}
    if len(missing_groups) != len(unsupported_groups):
        raise ValueError("Duplicate excluded group")
    labelled = {}
    for row in label_rows:
        k = key(row)
        if k not in issues or k in labelled or k[:2] in missing_groups:
            raise ValueError("Unexpected, duplicated or excluded label")
        validate_observation(row, issues[k], cutoff)
        labelled[k] = row
    used_missing = set()
    training = []
    dropped = []
    for t, placements in sorted(shown.items()):
        if set(placements) != set(DELAYS):
            raise ValueError("Shown menu lacks a registered placement scenario")
        first, later = (placements[d] for d in DELAYS)
        if set(first) != set(later) or len(first) != 5:
            raise ValueError("Both placements must contain the same five displayed offers")
        ordered = sorted(first.values(), key=lambda r: r["rank"])
        if [q["rank"] for q in ordered] != list(range(1, len(first) + 1)):
            raise ValueError("Non-contiguous displayed ranks")
        complete = True
        for d, pool in placements.items():
            g = (t, t + d)
            if g in missing_groups:
                if missing_groups[g]["ticket_count"] != len(pool):
                    raise ValueError("Excluded group has the wrong size")
                used_missing.add(g)
                complete = False
            for item, q in pool.items():
                if any(q[f] != first[item][f] for f in SHOWN):
                    raise ValueError("Future placement changed shown terms or features")
                if g not in missing_groups and (*g, item) not in labelled:
                    raise ValueError("A supported menu silently lost an outcome")
        if not complete:
            dropped.append(t)
            continue
        for q in ordered:
            item = q["item_id"]
            scenarios = [labelled[t, t + d, item] for d in DELAYS]
            obs = {
                "shown_ts": t,
                "item_id": item,
                "features": q["features"],
                "rank": q["rank"],
                "scenario_knowledge": max(s["known_at"] for s in scenarios),
                "censored_scenarios": sum(int(s["censored"]) for s in scenarios),
            }
            for arm, (gp, seconds) in ARMS.items():
                total_time = sum(s[seconds] for s in scenarios)
                obs[arm] = {
                    "gp_per_hour": 3600 * sum(s[gp] for s in scenarios) / total_time,
                    "weight": total_time / (len(scenarios) * 60 * len(ordered)),
                }
            training.append(obs)
    if used_missing != set(missing_groups):
        raise ValueError("Labeler excluded a menu it was never asked to settle")
    return training, dropped


def fit(issues_path, labels_path, source_manifest, output):
    if digest(PROTOCOL) != PROTOCOL_SHA or digest(source_manifest) != TRAIN_MANIFEST:
        raise ValueError("Training protocol or physical source manifest differs")
    source = json.loads(source_manifest.read_bytes())
    ib, lb = issues_path.read_bytes(), labels_path.read_bytes()
    issues, labels = json.loads(ib), json.loads(lb)
    issue_sha, label_sha = hash_bytes(ib), hash_bytes(lb)
    im, lm = issues["metadata"], labels["metadata"]
    if (
        im["training_manifest_sha256"] != TRAIN_MANIFEST
        or im["catalogue_sha256"] != source["catalogue_sha256"]
        or any(
            meta["market_sha256"] != source["market_sha256"] or meta["cutoff_exclusive"] != CUTOFF
            for meta in (im, lm)
        )
        or lm["tickets_sha256"] != issue_sha
        or lm["scorer_revision"] != SCORER
        or source["cutoff_exclusive"] != CUTOFF
    ):
        raise ValueError("Issued and labelled data must name the same registered source and cutoff")
    if any(
        not FIRST <= q["shown_ts"] < CUTOFF or q["shown_ts"] % 3600 != 30 for q in issues["rows"]
    ):
        raise ValueError("Tickets outside registered training hours")
    rows, dropped = training_rows(
        issues["rows"], labels["rows"], labels["unsupported_groups"], CUTOFF
    )
    clocks = {q["shown_ts"] for q in rows}
    if len(rows) < 500 or len(clocks) < 12 or len({t // 86400 for t in clocks}) < 4:
        raise ValueError("Insufficient distinct displayed tickets, menus or UTC dates")
    features = [q["features"] for q in rows]
    files = {}
    parity = {}
    learn_seconds = {}
    for arm in ARMS:
        start = monotonic()
        model = native_menu_learning.fit_warm_regressor(
            features, [q[arm]["gp_per_hour"] for q in rows], [q[arm]["weight"] for q in rows]
        )
        payload = encode(model)
        encoded = Ranker(payload, {})
        with threadpool_limits(limits=1):
            native = model.predict(features)
        portable = encoded.predict(features)
        if not np.array_equal(native, portable) or not np.all(np.isfinite(native)):
            raise ValueError("Portable model failed exact prediction parity")
        parity[arm] = {"rows": len(rows), "max_absolute_error": 0}
        files[arm + ".json"] = data_bytes(payload)
        learn_seconds[arm] = round(monotonic() - start, 3)
    manifest = {
        "format": FORMAT,
        "protocol_sha256": PROTOCOL_SHA,
        "market_sha256": source["market_sha256"],
        "catalogue_sha256": source["catalogue_sha256"],
        "training_manifest_sha256": TRAIN_MANIFEST,
        "issues_sha256": issue_sha,
        "labels_sha256": label_sha,
        "scorer_revision": SCORER,
        "weights_sha256": {a: hash_bytes(files[a + ".json"]) for a in ARMS},
        "cohort_sha256": hash_bytes(data_bytes(rows)),
        "cutoff_exclusive": CUTOFF,
        "latest_label_receipt": max(q["scenario_knowledge"] for q in rows),
        "shown_menus": len(clocks),
        "unique_tickets": len(rows),
        "placement_scenarios": len(DELAYS) * len(rows),
        "censored_scenarios": sum(q["censored_scenarios"] for q in rows),
        "excluded_menu_times": dropped,
        "delays_seconds": list(DELAYS),
        "parity": parity,
        "stage_seconds": learn_seconds,
    }
    files["manifest.json"] = data_bytes(manifest)
    return publish(output, files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issues", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = fit(args.issues, args.labels, args.training_manifest, args.output)
    print(
        json.dumps(
            {"unique_tickets": result["unique_tickets"], "weights_sha256": result["weights_sha256"]}
        )
    )


if __name__ == "__main__":
    main()
