import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from ml import october_wallet as wallet


def result(arm, rate):
    dates = range(wallet.START, wallet.END, wallet.DAY)
    hours = wallet.SLOTS * 24 * 5
    cash = wallet.CAPITAL + rate * hours - 120
    metrics = {
        "daily": {
            str(t): {
                "hours": 24,
                "primary_gain_gp": rate * 192,
                "mtm_gain_gp": rate * 192 + 10,
                "primary_per_available_slot_hour": rate,
                "mtm_per_available_slot_hour": rate + 10 / 192,
            }
            for t in dates
        },
        "available_slot_hours": hours,
        "occupied_slot_hours": hours * 0.5,
        "primary_gp": rate * hours,
        "primary_per_available_slot_hour": rate,
        "primary_per_occupied_slot_hour": 2 * rate,
        "mtm_gp": rate * hours + 50,
        "mtm_per_available_slot_hour": rate + 50 / hours,
        "cash_before_sale_gp": cash - 48,
        "sale_proceeds_gp": 48,
        "after_sale_cash_gp": cash,
        "left_units": 2,
        "left_cost_gp": 120,
        "left_lower_of_cost_or_closing_gp": 120,
        "left_closing_instant_sell_gp": 170,
    }
    digests = (
        "market_sha256",
        "train_market_sha256",
        "train_manifest_sha256",
        "source_receipts_sha256",
        "source_manifest_sha256",
        "fit_manifest_sha256",
        "catalogue_sha256",
        "engine_tree_sha256",
        "adapter_sha256",
        "scorer_tree_sha256",
        "scorer_ml_tree_sha256",
        "scorer_code_sha256",
    )
    identity = {
        "closing": {
            "starts": list(range(wallet.END, wallet.END + 1800, 300)),
            "qualified_starts": list(range(wallet.END, wallet.END + 1800, 300)),
            "all_six_qualified": True,
        },
        "modeled_publication_seconds": {"5m": 315, "1h": 3630},
        "phase": "october-development",
        "cutoff_exclusive": wallet.START - 7200,
        "arm": arm,
        "start": wallet.START,
        "end": wallet.END,
        "slots": 8,
        "opening_gp": wallet.CAPITAL,
        "protocol_sha256": wallet.PROTOCOL_SHA,
        "scorer_revision": wallet.SCORER_REV,
        "receipt_mode": "auto",
        "offers": "engine",
        "schedule": "always",
        "participation": ["half", "full"],
        "asset_sha256": {a: "9" * 64 for a in wallet.ARMS if a != "engine"},
        **{k: "0" * 64 for k in digests},
    }
    return {
        "identity": identity,
        "touches": {k: {"metrics": metrics} for k in wallet.FILLS},
        "meta": {"missing_or_suspect_buckets": [wallet.START + 900]},
    }


def save(path, data):
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    path.with_suffix(".json.sha256").write_text(hashlib.sha256(raw).hexdigest() + "\n")


@pytest.fixture
def paths(tmp_path):
    arms = {}
    for a, rate in zip(wallet.ARMS, (4000, 2500, 7000, 55000), strict=True):
        arms[a] = tmp_path / (a + ".json")
        save(arms[a], result(a, rate))
    return arms


def test_funded_results_report_both_marks_and_both_baselines(paths):
    out = wallet.summarize(paths)
    assert out["marked_passes_both_controls"]
    c = out["comparisons"]["marked_vs_engine"]["fills"]["half"]
    assert c["primary"]["all_five_days_positive"]
    assert c["mtm"]["mean_minus_two_se"] == pytest.approx(51000)
    assert c["closing_cash_difference_gp"] == 51000 * 960
    assert out["arms"]["marked"]["half"]["reaches_50k"]
    assert not out["arms"]["marked"]["half"]["reaches_100k"]
    assert out["comparisons"]["marked_vs_warm"]["passes"]


def test_terminal_cash_gate_can_fail_even_when_marked_values_win():
    def arm(rate):
        return {f: result("warm", rate)["touches"][f]["metrics"] for f in wallet.FILLS}

    a, b = arm(7000), arm(6500)
    for metrics in a.values():
        # Put cash into equally valued leftover stock, leaving the economic gain intact.
        for field in ("cash_before_sale_gp", "after_sale_cash_gp"):
            metrics[field] -= 600_000
        for field in (
            "left_cost_gp",
            "left_lower_of_cost_or_closing_gp",
            "left_closing_instant_sell_gp",
        ):
            metrics[field] += 600_000
        wallet.checked_metrics(metrics)
    comparison = wallet.contrast(a, b)
    assert not comparison["passes"]
    assert comparison["checks"]["primary_half_positive"]
    assert not comparison["checks"]["cash_half"]


@pytest.mark.parametrize(
    "problem", ["missing", "unsealed", "input", "model", "date", "cash", "hours"]
)
def test_invalid_or_mixed_wallets_cannot_be_published(paths, problem):
    path = paths["marked"]
    if problem == "missing":
        del paths["warm"]
    elif problem == "unsealed":
        path.write_bytes(path.read_bytes() + b" ")
    else:
        data = json.loads(path.read_bytes())
        m = data["touches"]["half"]["metrics"]
        if problem == "input":
            data["identity"]["train_market_sha256"] = "f" * 64
        elif problem == "model":
            data["identity"]["asset_sha256"]["warm"] = "a" * 64
        elif problem == "date":
            del m["daily"][str(wallet.START)]
        elif problem == "cash":
            m["sale_proceeds_gp"] += 1
        else:
            m["available_slot_hours"] += 4
        save(path, data)
    with pytest.raises(ValueError):
        wallet.summarize(paths)


def test_transient_codes_retry_only_temporary_failures():
    assert wallet.transient(subprocess.CalledProcessError(75, ["source"]))
    assert not wallet.transient(subprocess.CalledProcessError(1, ["fit"]))
    assert not wallet.transient(ValueError("wrong evidence"))


def test_command_isolates_official_scorer_imports(tmp_path, monkeypatch):
    seen = {}

    class Process:
        pid = 15

        def __init__(self, argv, **kwargs):
            seen.update(argv=argv, cwd=kwargs["cwd"])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(wallet.subprocess, "Popen", Process)
    wallet.command(tmp_path, "test", ["ml.october_wallet_score", "--arm", "warm"])
    assert seen["argv"][1:3] == ["-I", "-B"]
    assert Path(seen["argv"][3]) == wallet.BASE / "ml/october_wallet_score.py"
    assert seen["cwd"] == wallet.BASE
    assert wallet.read(tmp_path / "status.json")["pid"] == 15
