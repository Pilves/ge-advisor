import hashlib
import json
from pathlib import Path

import pytest

from ml import funded_slate_results as study


def decision(t, picks, free=8):
    return {"ts": t, "cash_gp": 100_000_000, "free_slots": free, "stale": False, "accepted": picks}


def touch(rate=3000):
    total = rate * 768
    daily = {
        str(t): {
            "hours": 24,
            "primary_gain_gp": rate * 192,
            "mtm_gain_gp": rate * 192,
            "primary_per_available_slot_hour": rate,
            "mtm_per_available_slot_hour": rate,
        }
        for t in range(study.START, study.END, 86400)
    }
    m = {
        "available_slot_hours": 768,
        "daily": daily,
        "primary_gp": total,
        "mtm_gp": total,
        "primary_per_available_slot_hour": rate,
        "mtm_per_available_slot_hour": rate,
        "occupied_slot_hours": 2,
        "primary_per_occupied_slot_hour": total / 2,
        "orders": 1,
        "orders_without_fill": 0,
        "bought_units": 9,
        "cash_before_sale_gp": study.CAPITAL + total - 35,
        "sale_proceeds_gp": 20,
        "after_sale_cash_gp": study.CAPITAL + total - 15,
        "stock_cost_before_sale_gp": 25,
        "left_units": 1,
        "left_cost_gp": 15,
        "left_lower_of_cost_or_closing_gp": 15,
        "left_closing_instant_sell_gp": 15,
    }
    return {
        "metrics": m,
        "path": {
            "orders": [{"occupied_minutes": 120, "bought": 9}],
            "decisions": [decision(study.START + 30, [1, 2])],
            "cash_gp": m["cash_before_sale_gp"],
            "stock": {"4": {"cost_gp": 25}},
        },
        "left": {
            "units": 1,
            "cost_gp": 15,
            "lower_of_cost_or_closing_gp": 15,
            "closing_instant_sell_gp": 15,
        },
        "sale": {
            "net_proceeds_gp": 20,
            "orders": [{"units": 2, "net_unit_gp": 10}],
            "unpriced_units_by_item": {"4": 1},
        },
    }


def test_reconcile_wallet_with_each_account_day():
    assert study.raw_wallet(touch())["primary_per_available_slot_hour"] == 3000
    for value in ("qty", "missing_day", "occupancy", "terminal"):
        v = touch()
        if value == "qty":
            v["path"]["orders"][0]["bought"] += 1
        elif value == "missing_day":
            v["metrics"]["daily"].pop(str(study.START))
        elif value == "occupancy":
            v["path"]["orders"][0]["occupied_minutes"] += 5
        else:
            v["sale"]["orders"][0]["net_unit_gp"] -= 1
        with pytest.raises(ValueError):
            study.raw_wallet(v)


def test_switch_must_explain_the_first_changed_decision():
    a, b = touch(), touch()
    t = study.START + 1830
    diag = {
        "changed_item_sets": 1,
        "strict_score_improvements": 1,
        "singleton_changed": 0,
        "first_changed_ts": t,
    }
    a["path"]["decisions"].append(decision(t, [2, 3]))
    b["path"]["decisions"].append(decision(t, [1, 3]))
    assert study.verify_first_change(a, b, diag)["free_slots"] == 8
    b["path"]["decisions"][1]["stale"] = True
    with pytest.raises(ValueError, match="substitution"):
        study.verify_first_change(a, b, diag)
    b["path"]["decisions"][1]["stale"] = False
    b["path"]["decisions"][0]["accepted"] = [6, 8]
    with pytest.raises(ValueError, match="diverged"):
        study.verify_first_change(a, b, diag)
    b = touch()
    with pytest.raises(ValueError, match="without"):
        study.verify_first_change(
            a,
            b,
            {
                **diag,
                "first_changed_ts": None,
                "strict_score_improvements": 0,
                "changed_item_sets": 0,
            },
        )


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_joint_comparison_requires_same_verified_inputs(tmp_path):
    src, train, fit = (tmp_path / s for s in ("score", "train", "fit"))
    for d in (src, train, fit):
        d.mkdir()
    hashes = {k: write(fit / (k + ".json"), {"asset": k}) for k in ("warm", "frequency")}
    training = write(train / "manifest.json", {"phase": "train"})
    fit_sha = write(fit / "manifest.json", {"train_market_sha256": "b" * 64})
    src_sha = write(
        src / "manifest.json",
        {
            "market_sha256": "a" * 64,
            "catalogue_sha256": "d" * 64,
            "receipt_bytes_sha256": "c" * 64,
            "closing": {"all_six_qualified": True},
        },
    )
    ident = {
        "start": study.START,
        "end": study.END,
        "phase": study.PHASE,
        "cutoff_exclusive": study.BOUNDS.cutoff,
        "scorer_revision": study.SCORER_REV,
        "protocol_sha256": study.PROTOCOL_SHA,
        "opening_gp": study.CAPITAL,
        "slots": 8,
        "schedule": "always",
        "offers": "engine",
        "receipt_mode": "auto",
        "market_sha256": "a" * 64,
        "train_market_sha256": "b" * 64,
        "source_receipts_sha256": "c" * 64,
        "catalogue_sha256": "d" * 64,
        "source_manifest_sha256": src_sha,
        "train_manifest_sha256": training,
        "fit_manifest_sha256": fit_sha,
        "asset_sha256": hashes,
        "adapter_sha256": study.file_hash(Path(study.__file__).with_name("funded_slate_score.py")),
        "policy_sha256": study.file_hash(Path(study.__file__).with_name("funded_slate_policy.py")),
        "base_adapter_sha256": study.file_hash(
            Path(study.__file__).with_name("october_wallet_score.py")
        ),
        "modeled_publication_seconds": {"5m": 315, "1h": 3630},
        "participation": list(study.FILLS),
    }
    for arm in study.ARMS:
        report = {
            "identity": {**ident, "arm": arm},
            "touches": {f: touch() for f in study.FILLS},
            "meta": {"missing_or_suspect_buckets": []},
            "diagnostics": {
                f: {
                    "decisions": 1,
                    "multiple_free_slot_decisions": 1,
                    "changed_item_sets": 0,
                    "singleton_changed": 0,
                    "strict_score_improvements": 0,
                    "first_changed_ts": None,
                }
                for f in study.FILLS
            },
        }
        path = tmp_path / (arm + ".json")
        path.with_suffix(".json.sha256").write_text(write(path, report))
    result = study.publish(tmp_path)
    assert not result["passes_all"]
    assert result["first_substitution"] == {"half": None, "full": None}
    assert not result["slate_vs"]["warm"]["fills"]["half"]["primary"]["all_four_days_positive"]
    # An intact arm from a different source is not a valid comparator.
    report["identity"]["fit_manifest_sha256"] = "e" * 64
    path.with_suffix(".json.sha256").write_text(write(path, report))
    with pytest.raises(ValueError, match="contract"):
        study.summarize(tmp_path)
