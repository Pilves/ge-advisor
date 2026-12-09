"""Grade a whole-stack resale forecast on the frozen, post-embargo native development menus."""

import argparse
import json
import math
from functools import partial
from pathlib import Path

from ml import native_bankroll as bank
from ml import native_pick_replay as native
from ml.policy_fill.study import TRAIN_FREEZE
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot
from ml.stack_completion_study import TEST_START, fit_early

# The registered report binds both the original market and the complete native-clock export.
ORIGINAL_ECONOMICS = "8ac1705fb7aca41b68b8b921c705df8b5d9fb8f826e177a5f08702b034e7d005"
PROTOCOL = "6ea26f4a6c45f902ea3f7e9a910b7aab503e3ff5"


def select(menu, probability):
    """Apply the frozen transfer assumption to an unchanged funded, rank-ordered menu."""
    if not menu or [r["rank"] for r in menu] != list(range(1, len(menu) + 1)):
        raise ValueError("Expected native alternatives in their original rank order")
    entries = []
    for row in menu:
        p = probability(row["ts"], row["item_id"], row["ask"], row["qty"])
        if p is not None and not (math.isfinite(p) and 0 <= p <= 1):
            raise ValueError("Invalid sale-and-clear probability")
        entries.append(
            {
                "rank": row["rank"],
                "item_id": row["item_id"],
                "probability": p,
                "score": None if p is None else max(0.0, row["rank_ep"]) * p,
            }
        )
    fallback = any(e["score"] is None for e in entries)
    winner = entries[0] if fallback else max(entries, key=lambda e: e["score"])
    return {
        "item_id": winner["item_id"],
        "rank": winner["rank"],
        "fallback": fallback,
        "alternatives": entries,
    }


def eligible_clocks(clocks):
    return [t for t in clocks if t >= TEST_START]


def run(early, market, candidates, clocks, evaluation):
    """Fit once on the early checkpoint. Settle selected tickets only after all picks are fixed."""
    report_file, choices_file = (evaluation / k for k in ("economics.json", "choices.json"))
    if digest(report_file) != ORIGINAL_ECONOMICS:
        raise ValueError("Expected the registered native development economics")
    original = json.loads(report_file.read_bytes())
    picks_sha = digest(choices_file)
    primary, all_clocks = bank.checked_clocks(original, picks_sha, forward=False)
    old_picks = json.loads(choices_file.read_bytes())
    manifest, menus = native.load_menus(candidates, clocks)
    market_sha, early_sha = digest(market), digest(early)
    if (
        manifest["candidates_sha256"] != original["candidates_sha256"]
        or manifest["manifest_sha256"] != original["clocks_sha256"]
        or market_sha != original["source_sha256"]
        or early_sha != manifest["source_sha256"]["../dev.db"]
    ):
        raise ValueError("Use the exact registered early, market, candidate and clock inputs")
    cohort = eligible_clocks(all_clocks)
    if not cohort or any(len(menus[t]) != 5 for t in all_clocks):
        raise ValueError("Expected the full five funded alternatives on the frozen native clocks")
    bundle = fit_early(early)
    with open_snapshot(market, market_only=True) as conn:
        probability = partial(bundle.full_probability, conn)
        selections = {t: select(menus[t], probability) for t in cohort}

    tape = native.ExecutionTape(market, {t: menus[t] for t in all_clocks})
    cutoff = tape.latest + 1
    known = tape.known(cutoff)
    original_samples, samples, detail = [], [], []
    for t in all_clocks:
        settled, status = tape.outcomes(t, menus[t], native.SCENARIOS[0], known, cutoff)
        if status != "scored" or len(settled) != len(menus[t]):
            raise ValueError("A frozen development menu cannot be settled")
        by_item = {row["item_id"]: row for row in settled}
        old = {a: by_item[old_picks[str(t)][a]] for a in native.ARMS}
        if old["engine"]["item_id"] != menus[t][0]["item_id"]:
            raise ValueError("Frozen engine control differs from first native rank")
        original_samples.append(old)
        if t not in selections:
            continue
        choice = selections[t]
        sample = dict(old, model=by_item[choice["item_id"]])
        samples.append(sample)
        detail.append(
            {
                "ts": t,
                "selection": choice,
                "orders": {
                    arm: {k: row[k] for k in ("item_id", "rank", "bid", "ask", "qty")}
                    for arm, row in sample.items()
                },
            }
        )
    if any(primary[k] != v for k, v in native.comparison(original_samples, 2).items()):
        raise ValueError("Development ticket outcomes differ from the frozen native replay")

    independent = native.comparison(samples, 2)
    accounts = {arm: bank.fund([s[arm] for s in samples]) for arm in native.ARMS}

    def wins(arm, control, gain):
        a, b = arm["occupied_minutes"], control["occupied_minutes"]
        return a > 0 and b > 0 and arm[gain] * b > control[gain] * a

    return {
        "protocol": PROTOCOL,
        "study": "retrospective_development",
        "model_arm": "native rank_ep times two-hour whole-stack sale-and-clear probability",
        "transfer_assumption": (
            "The hypothetical sale is priced at bid issue. "
            "Its actual resale can only start after the bid fills."
        ),
        "execution": {"bid_minutes": 30, "exit_hours": 2, "touch_credit": 0.5},
        "sources": {
            "early_sha256": early_sha,
            "market_sha256": market_sha,
            "candidate_sha256": manifest["candidates_sha256"],
            "clocks_sha256": manifest["manifest_sha256"],
            "native_choices_sha256": picks_sha,
            "native_economics_sha256": ORIGINAL_ECONOMICS,
        },
        "training_counts": bundle.diagnostics,
        "training_checkpoint_at": TRAIN_FREEZE,
        "eligible_from": TEST_START,
        "frozen_clock_ids": all_clocks,
        "pre_embargo_clock_ids": [t for t in all_clocks if t < TEST_START],
        "eligible_clock_ids": cohort,
        "utc_dates": sorted({native.utc_date(t) for t in cohort}),
        "menu_fallbacks": sum(c["fallback"] for c in selections.values()),
        "changed_from_engine": sum(c["rank"] != 1 for c in selections.values()),
        "independent": independent,
        "one_account": accounts,
        "economics_conditions": {
            "changed_a_native_pick": any(c["rank"] != 1 for c in selections.values()),
            "beats_both_independent": all(
                wins(independent["arms"]["model"], independent["arms"][b], "matched_gp")
                for b in ("engine", "frequency")
            ),
            "beats_both_one_account": all(
                wins(accounts["model"], accounts[b], "gain_at_cost_gp")
                for b in ("engine", "frequency")
            ),
        },
        "eligible_clocks": detail,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("early", "market", "candidates", "clocks", "evaluation", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = run(args.early, args.market, args.candidates, args.clocks, args.evaluation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
