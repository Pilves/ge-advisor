import hashlib

import pytest

from ge_advisor.config import Config

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import technical_forward_decision as gate  # noqa: E402


def reports(losses=(0.10,) * 5 + (0.30,) * 2, n_observed=(10,) * 7):
    fingerprint = hashlib.sha256(b"synthetic selections").hexdigest()
    clocks = list(range(gate.FORWARD_FIRST, gate.FORWARD_STOP, gate.DAY))
    folds, econ_folds, support = {}, {}, {}
    for i, (day, loss, count) in enumerate(zip(gate.DATES, losses, n_observed, strict=True), 1):
        key = "fold_" + str(i)
        support[key] = 1
        econ_folds[key] = {"start": day, "forecast_clocks": 1}
        folds[day] = {
            "clocks": 1,
            "complete": count,
            "candidates": count + 1,
            "arms": {"identity": {"brier": 0.20}, "identity_ta": {"brier": loss}},
        }
    weighted = sum(n * v for n, v in zip(n_observed, losses, strict=True)) / sum(n_observed)
    daily = {
        "open_horizon_clocks": 0,
        "clocks": 7,
        "complete": sum(n_observed),
        "candidates": sum(n_observed) + 7,
        "folds": folds,
        "arms": {"identity": {"brier": 0.20}, "identity_ta": {"brier": weighted}},
    }
    primary = {
        "fold_support": support,
        "common_clocks": clocks,
        "arms": {
            arm: {
                "opportunities": 7,
                "matched_gp": 1000 + (arm == gate.CANDIDATE),
                "occupied_minutes": 1000,
            }
            for arm in (gate.CANDIDATE, *gate.CONTROLS)
        },
        "pairs": {
            gate.CANDIDATE + "-" + arm: {"n": 7, "wealth_delta_per_reserved_bounds": [1.0, 5.0]}
            for arm in gate.CONTROLS
        },
    }
    return (
        {
            "forward_picks_sha256": fingerprint,
            "source": {
                "first": Config().model_epoch,
                "last": gate.FORWARD_EXIT - 3600,
                "last_fetched": gate.FORWARD_EXIT,
            },
            "daily": daily,
        },
        {
            "forward_picks_sha256": fingerprint,
            "folds": econ_folds,
            "forecast_opportunities": 7,
            "last_usable_execution_bucket": gate.FORWARD_EXIT - gate.BUCKET_S,
            "scenarios": {gate.PRIMARY: {"all_four": primary}},
        },
    )


def test_five_winning_dates_and_strict_economics_qualify():
    assert gate.decision(*reports())["status"] == "eligible_for_trading_evaluation"


@pytest.mark.parametrize(
    ("losses", "sizes", "failed"),
    [
        ((0.1,) * 4 + (0.2,) * 3, (10,) * 7, "lower_brier_on_at_least_five_dates"),
        ((0.1,) * 5 + (0.3,) * 2, (1,) * 5 + (100,) * 2, "lower_pooled_brier"),
    ],
)
def test_brier_wins_and_pooled_direction_are_separate(losses, sizes, failed):
    result = gate.decision(*reports(losses, sizes))
    assert result["status"] == "criteria_not_met"
    assert not result["checks"][failed]


@pytest.mark.parametrize("control", gate.CONTROLS)
@pytest.mark.parametrize("metric", ["wealth", "gp"])
def test_each_control_must_be_beaten_strictly_under_both_economic_metrics(control, metric):
    classifier, economics = reports()
    primary = economics["scenarios"][gate.PRIMARY]["all_four"]
    if metric == "wealth":
        primary["pairs"][gate.CANDIDATE + "-" + control]["wealth_delta_per_reserved_bounds"] = [
            0,
            999,
        ]
    else:
        # Candidate earns more absolute GP, but both rates are equal.
        primary["arms"][control].update(matched_gp=1001 * 2, occupied_minutes=2000)
    result = gate.decision(classifier, economics)
    assert result["status"] == "criteria_not_met"
    assert list(result["checks"].values()).count(False) == 1


@pytest.mark.parametrize(
    "defect",
    [
        "digest",
        "old",
        "open",
        "missing_date",
        "no_labels",
        "no_matched",
        "wrong_pair",
        "null",
        "inconsistent",
        "mixed",
        "pre_epoch",
        "early_hourly",
    ],
)
def test_incomplete_or_mismatched_input_cannot_pass(defect):
    classifier, economics = reports()
    p = economics["scenarios"][gate.PRIMARY]["all_four"]
    if defect == "digest":
        economics["forward_picks_sha256"] = "0" * 64
    elif defect == "old":
        economics["last_usable_execution_bucket"] -= 300
    elif defect == "early_hourly":
        classifier["source"]["last_fetched"] -= 1
    elif defect == "pre_epoch":
        classifier["source"]["first"] -= 3600
    elif defect == "open":
        classifier["daily"]["open_horizon_clocks"] = 1
    elif defect == "missing_date":
        del classifier["daily"]["folds"][gate.DATES[4]]
    elif defect == "no_labels":
        classifier["daily"]["folds"][gate.DATES[0]]["complete"] = 0
    elif defect == "no_matched":
        p["common_clocks"].pop()
    elif defect == "wrong_pair":
        p["pairs"]["identity_ta-engine"]["n"] = 3
    elif defect == "null":
        classifier["daily"]["arms"]["identity_ta"]["brier"] = None
    elif defect == "inconsistent":
        classifier["daily"]["arms"]["identity"]["brier"] = 0.5
    elif defect == "mixed":
        economics["folds"]["fold_1"]["forecast_clocks"] = 2
    assert gate.decision(classifier, economics)["status"] == "incomplete"


def test_cli_returns_json_for_missing_evidence(tmp_path, monkeypatch, capsys):
    import json
    import sys

    monkeypatch.setattr(sys, "argv", ["decision", str(tmp_path / "missing.json"), "unused"])
    assert gate.main() == 2
    assert json.loads(capsys.readouterr().out)["status"] == "incomplete"
