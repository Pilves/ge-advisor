"""Reconcile the registered four-account funded-slate comparison."""

import argparse
import json
from pathlib import Path

from ml.funded_slate_inputs import AREA, BOUNDS, PHASE, PROTOCOL_SHA
from ml.native_vintages import file_hash, save_json
from ml.october_wallet import CAPITAL, FILLS, SCORER_REV, SLOTS, checked_metrics, contrast, require

ARMS = ("engine", "frequency", "warm", "slate")
START = BOUNDS.fit_day
END = BOUNDS.score_end - 1800


def raw_wallet(touch):
    m = touch["metrics"]
    checked_metrics(m, start=START, end=END)
    path, sale, left = (touch[k] for k in ("path", "sale", "left"))
    orders = path["orders"]
    require(
        m["orders"] == len(orders)
        and m["orders_without_fill"] == sum(not o["bought"] for o in orders)
        and m["bought_units"] == sum(o["bought"] for o in orders)
        and m["occupied_slot_hours"] == sum(o["occupied_minutes"] for o in orders) / 60,
        "Funded order counts or occupancy do not reconcile",
    )
    require(
        m["sale_proceeds_gp"]
        == sale["net_proceeds_gp"]
        == sum(o["units"] * o["net_unit_gp"] for o in sale["orders"])
        and m["cash_before_sale_gp"] == path["cash_gp"]
        and m["stock_cost_before_sale_gp"] == sum(v["cost_gp"] for v in path["stock"].values())
        and m["left_units"] == left["units"] == sum(sale["unpriced_units_by_item"].values())
        and m["left_cost_gp"] == left["cost_gp"]
        and m["left_lower_of_cost_or_closing_gp"] == left["lower_of_cost_or_closing_gp"]
        and m["left_closing_instant_sell_gp"] == left["closing_instant_sell_gp"],
        "Orders, closing sale, cash or inventory differ from their summary",
    )
    rate = m["primary_per_available_slot_hour"]
    return {**m, "reaches_50000": rate >= 50_000, "reaches_100000": rate >= 100_000}


def verify_first_change(warm, candidate, diagnostics):
    """Until the first actual switch these two accounts must have an identical history."""
    changed = diagnostics["changed_item_sets"]
    require(diagnostics["singleton_changed"] == 0, "A singleton changed its pick")
    require(diagnostics["strict_score_improvements"] == changed, "Changes lack strict improvement")
    first = diagnostics["first_changed_ts"]
    if not changed:
        require(first is None and warm == candidate, "Wallet diverged without a changed pick")
        return None
    require(isinstance(first, int) and START <= first < END, "First switch outside scoring window")
    pair = [touch["path"]["decisions"] for touch in (warm, candidate)]
    require(
        [d for d in pair[0] if d["ts"] < first] == [d for d in pair[1] if d["ts"] < first],
        "Accounts diverged before the first changed selection",
    )
    rows = [[d for d in decisions if d["ts"] == first] for decisions in pair]
    require(all(len(r) == 1 for r in rows), "First switch must occur in both account paths")
    a, b = (r[0] for r in rows)
    require(
        (a["cash_gp"], a["free_slots"], a["stale"]) == (b["cash_gp"], b["free_slots"], b["stale"])
        and not a["stale"]
        and a["free_slots"] >= 2
        and set(a["accepted"]) != set(b["accepted"])
        and len(set(a["accepted"]) - set(b["accepted"])) == 1
        and len(set(b["accepted"]) - set(a["accepted"])) == 1,
        "First switch is not a single substitution from the identical funded state",
    )
    return {
        "ts": first,
        "cash_gp": a["cash_gp"],
        "free_slots": a["free_slots"],
        "warm": a["accepted"],
        "slate": b["accepted"],
    }


def summarize(area):
    blobs = {}
    metrics = {}
    diagnostics = {}
    fingerprints = {}
    source = json.loads((area / "score/manifest.json").read_bytes())
    fit = json.loads((area / "fit/manifest.json").read_bytes())
    expected = {
        "phase": PHASE,
        "start": START,
        "end": END,
        "cutoff_exclusive": BOUNDS.cutoff,
        "protocol_sha256": PROTOCOL_SHA,
        "scorer_revision": SCORER_REV,
        "opening_gp": CAPITAL,
        "slots": SLOTS,
        "offers": "engine",
        "schedule": "always",
        "receipt_mode": "auto",
        "market_sha256": source["market_sha256"],
        "source_manifest_sha256": file_hash(area / "score/manifest.json"),
        "train_market_sha256": fit["train_market_sha256"],
        "train_manifest_sha256": file_hash(area / "train/manifest.json"),
        "source_receipts_sha256": source["receipt_bytes_sha256"],
        "fit_manifest_sha256": file_hash(area / "fit/manifest.json"),
        "asset_sha256": {k: file_hash(area / f"fit/{k}.json") for k in ("warm", "frequency")},
        "catalogue_sha256": source["catalogue_sha256"],
        "adapter_sha256": file_hash(Path(__file__).with_name("funded_slate_score.py")),
        "policy_sha256": file_hash(Path(__file__).with_name("funded_slate_policy.py")),
        "base_adapter_sha256": file_hash(Path(__file__).with_name("october_wallet_score.py")),
        "modeled_publication_seconds": {"5m": 315, "1h": 3630},
        "participation": list(FILLS),
    }
    require(source["closing"]["all_six_qualified"], "Missing common closing-sale evidence")
    for arm in ARMS:
        path = area / f"{arm}.json"
        digest = file_hash(path)
        require(
            digest == path.with_suffix(".json.sha256").read_text().strip(), "Wallet SHA differs"
        )
        fingerprints[arm] = digest
        data = json.loads(path.read_bytes())
        ident = data["identity"].copy()
        require(
            ident.pop("arm") == arm and all(ident[k] == v for k, v in expected.items()),
            "Wallet policy, inputs or scoring contract differ",
        )
        missing = data["meta"]["missing_or_suspect_buckets"]
        require(
            not set(missing).intersection(range(END, END + 1800, 300)),
            "Market coverage missing during closing sale",
        )
        if arm == ARMS[0]:
            common, gaps = ident, missing
        else:
            require(ident == common and missing == gaps, "Different arm sources or metadata")
        touches = data["touches"]
        require(set(touches) == set(FILLS), "Missing fill scenario")
        metrics[arm] = {fill: raw_wallet(touches[fill]) for fill in FILLS}
        diagnostics[arm] = {}
        for fill in FILLS:
            diag = data["diagnostics"][fill]
            decisions = touches[fill]["path"]["decisions"]
            require(
                diag["decisions"] == len(decisions)
                and diag["multiple_free_slot_decisions"]
                == sum(row["free_slots"] >= 2 for row in decisions),
                "Decision counts differ",
            )
            diagnostics[arm][fill] = {
                k: v for k, v in diag.items() if not isinstance(v, (dict, list))
            }
        if arm in ("warm", "slate"):
            blobs[arm] = touches
    first = {
        f: verify_first_change(blobs["warm"][f], blobs["slate"][f], diagnostics["slate"][f])
        for f in FILLS
    }
    comparisons = {
        arm: contrast(metrics["slate"], metrics[arm], all_positive_key="all_four_days_positive")
        for arm in ("engine", "frequency", "warm")
    }
    return {
        "identity": common,
        "wallets_sha256": fingerprints,
        "missing_or_suspect_buckets": gaps,
        "metrics": metrics,
        "diagnostics": diagnostics,
        "first_substitution": first,
        "slate_vs": comparisons,
        "passes_all": all(item["passes"] for item in comparisons.values()),
    }


def publish(area=AREA):
    result = summarize(area)
    output = area / "results.json"
    if output.exists():
        require(json.loads(output.read_bytes()) == result, "Prior verified result differs")
    else:
        save_json(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area", type=Path, default=AREA)
    args = parser.parse_args()
    publish(args.area)
