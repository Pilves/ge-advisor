"""Apply the registered item-effect decision to the two November 20–26 replay reports."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from ge_advisor.config import Config
from ml.hourly_regime_economics import (
    BUCKET_S,
    DAY,
    FORWARD_EXIT,
    FORWARD_FIRST,
    FORWARD_STOP,
    date,
)

DATES = [date(ts) for ts in range(FORWARD_FIRST, FORWARD_STOP, DAY)]
CANDIDATE = "identity_ta"
CONTROLS = ("identity", "item", "engine")
PRIMARY = "bid3-exit6-touch0.5"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numeric(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def brier(report):
    values = {arm: numeric(report["arms"][arm]["brier"]) for arm in ("identity", CANDIDATE)}
    require(all(0 <= loss <= 1 for loss in values.values()), "Invalid Brier loss")
    return values


def evaluate(classification, economics):
    fingerprint = classification["forward_picks_sha256"]
    require(
        re.fullmatch("[0-9a-f]{64}", fingerprint)
        and fingerprint == economics["forward_picks_sha256"],
        "The reports must grade the same forward picks",
    )
    source = classification["source"]
    require(source["first"] >= Config().model_epoch, "Expected post-epoch training data")
    require(
        all(type(source[k]) is int for k in ("first", "last", "last_fetched"))
        and type(economics["last_usable_execution_bucket"]) is int
        and source["last_fetched"] >= FORWARD_EXIT
        and source["last"] + 3600 >= FORWARD_EXIT
        and economics["last_usable_execution_bucket"] >= FORWARD_EXIT - BUCKET_S,
        "The final six-hour exit has not matured in both reports",
    )
    daily = classification["daily"]
    folds = daily["folds"]
    support = economics["folds"]
    common = economics["scenarios"][PRIMARY]["all_four"]
    clocks = common["common_clocks"]
    require(set(folds) == set(DATES) and len(support) == len(DATES), "Expected all seven UTC dates")
    require(
        clocks == sorted(set(clocks))
        and all(
            type(t) is int and t % 3600 == 0 and FORWARD_FIRST <= t < FORWARD_STOP for t in clocks
        ),
        "Invalid matched forward issue hours",
    )
    clock_days = Counter(date(t) for t in clocks)
    by_day = {}
    for i, day in enumerate(DATES, 1):
        fold = folds[day]
        key = "fold_" + str(i)
        issued = fold["clocks"]
        require(
            type(issued) is int
            and all(type(fold[k]) is int for k in ("complete", "candidates"))
            and support[key]["start"] == day
            and support[key]["forecast_clocks"] == issued
            and 0 < clock_days[day] <= issued <= 24
            and common["fold_support"][key] == clock_days[day]
            and 0 < fold["complete"] <= fold["candidates"],
            f"Missing or inconsistent labeled or economic support for {day}",
        )
        by_day[day] = {
            "issued": issued,
            "matched": clock_days[day],
            "candidates": fold["candidates"],
            "complete_labels": fold["complete"],
            "brier": brier(fold),
        }
    require(
        daily["open_horizon_clocks"] == 0
        and sum(f["clocks"] for f in folds.values())
        == daily["clocks"]
        == economics["forecast_opportunities"]
        and sum(f["complete"] for f in folds.values()) == daily["complete"]
        and sum(f["candidates"] for f in folds.values()) == daily["candidates"],
        "Incomplete or inconsistent pooled classification or issue counts",
    )

    # Compare ratios using the exact GP and integer occupied minutes, even if displayed rates tie.
    arms = common["arms"]
    for arm in (CANDIDATE, *CONTROLS):
        ticket = arms[arm]
        require(
            ticket["opportunities"] == len(clocks)
            and type(ticket["matched_gp"]) is int
            and type(ticket["occupied_minutes"]) is int
            and 0 < ticket["occupied_minutes"] <= len(clocks) * 6 * 60,
            f"Missing comparable occupied exposure for {arm}",
        )
    aggregate = brier(daily)
    for arm, pooled in aggregate.items():
        weighted = (
            math.fsum(folds[day]["complete"] * cell["brier"][arm] for day, cell in by_day.items())
            / daily["complete"]
        )
        require(
            math.isclose(pooled, weighted, rel_tol=1e-12, abs_tol=1e-15),
            f"Inconsistent pooled Brier for {arm}",
        )
    winning_dates = [
        day for day, cell in by_day.items() if cell["brier"][CANDIDATE] < cell["brier"]["identity"]
    ]
    checks = {
        "lower_brier_on_at_least_five_dates": len(winning_dates) >= 5,
        "lower_pooled_brier": aggregate[CANDIDATE] < aggregate["identity"],
    }
    candidate = arms[CANDIDATE]
    differences = {}
    for control in CONTROLS:
        other = arms[control]
        pair = common["pairs"][CANDIDATE + "-" + control]
        lower, upper = map(numeric, pair["wealth_delta_per_reserved_bounds"])
        require(
            pair["n"] == len(clocks) and lower <= upper, f"Invalid paired bounds versus {control}"
        )
        checks["higher_gp_per_occupied_hour_vs_" + control] = (
            candidate["matched_gp"] * other["occupied_minutes"]
            > other["matched_gp"] * candidate["occupied_minutes"]
        )
        checks["positive_worst_case_wealth_vs_" + control] = lower > 0
        differences[control] = [lower, upper]
    return {
        "status": "eligible_for_trading_evaluation" if all(checks.values()) else "criteria_not_met",
        "forward_picks_sha256": fingerprint,
        "checks": checks,
        "by_day": by_day,
        "brier_winning_dates": winning_dates,
        "pooled_brier": aggregate,
        "matched_clocks": len(clocks),
        "gp_per_occupied_hour": {
            arm: 60 * arms[arm]["matched_gp"] / arms[arm]["occupied_minutes"]
            for arm in (CANDIDATE, *CONTROLS)
        },
        "paired_wealth_difference_per_reserved_hour_bounds": differences,
    }


def decision(classification, economics):
    try:
        return evaluate(classification, economics)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return {"status": "incomplete", "reason": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classification", type=Path)
    parser.add_argument("economics", type=Path)
    args = parser.parse_args()
    try:
        result = decision(
            json.loads(args.classification.read_text()), json.loads(args.economics.read_text())
        )
    except (OSError, ValueError) as exc:
        result = {"status": "incomplete", "reason": str(exc)}
    print(json.dumps(result, indent=2, allow_nan=False))
    return {"eligible_for_trading_evaluation": 0, "criteria_not_met": 1, "incomplete": 2}[
        result["status"]
    ]


if __name__ == "__main__":
    raise SystemExit(main())
