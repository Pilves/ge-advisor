"""Give the engine an equal vote with the frozen learned ranker on its development cohort."""

import argparse
import json
import math
from pathlib import Path

from threadpoolctl import threadpool_limits

from ml import native_bankroll, native_pick_model
from ml import native_pick_replay as replay
from ml.hourly_regime_economics import paired, stats
from ml.selloff_trial import digest

ARMS = (*replay.ARMS, "consensus", "full_fill")
FIRE_RUNE = 554


def choose(menu, prediction):
    """Return the lowest sum of engine and learned ranks, breaking both ties by engine order."""
    if [r["rank"] for r in menu] != list(range(1, len(menu) + 1)) or not menu:
        raise ValueError("Expected a native shortlist in rank order")
    if prediction["fallback"]:
        return menu[0]
    scores = prediction["deltas"]
    if len(scores) != len(menu) or not all(math.isfinite(s) for s in scores):
        raise ValueError("Expected one finite learned advantage per funded ticket")
    ordered = sorted(range(len(menu)), key=lambda j: -scores[j])
    ranks = {j: position for position, j in enumerate(ordered, 1)}
    index = min(range(len(menu)), key=lambda j: (menu[j]["rank"] + ranks[j], j))
    return menu[index]


def daily_model(fit, menus, tape):
    cutoff = fit - replay.BUCKET_S
    known = tape.known(cutoff)
    training = []
    for t, menu in menus.items():
        if t + 2 * replay.HOUR < cutoff:
            rows, _ = tape.outcomes(t, menu, replay.SCENARIOS[0], known, cutoff)
            training.extend(rows)
    return native_pick_model.fit(training, fit)


def independent(samples):
    return {arm: stats([s[arm] for s in samples], 2, exact_minutes=True) for arm in ARMS}


def run(market, candidates, manifest_file, development):
    reference = json.loads((development / "economics.json").read_bytes())
    choices_file = development / "choices.json"
    chosen = json.loads(choices_file.read_bytes())
    primary, clocks = native_bankroll.checked_clocks(reference, digest(choices_file), forward=False)
    manifest, menus = replay.load_menus(candidates, manifest_file)
    hashes = {
        "source_sha256": digest(market),
        "clocks_sha256": manifest["manifest_sha256"],
        "candidates_sha256": manifest["candidates_sha256"],
    }
    if any(reference[k] != value for k, value in hashes.items()):
        raise ValueError("Candidate, clock or market inputs differ from the original replay")
    tape = replay.ExecutionTape(market, menus)
    fits = {t // replay.DAY * replay.DAY for t in clocks}
    models = {fit: daily_model(fit, menus, tape) for fit in sorted(fits)}
    final = tape.known(tape.latest + 1)
    samples, picks = [], {}
    for t in clocks:
        menu = menus[t]
        original = chosen[str(t)]
        pred = native_pick_model.select(models[t // replay.DAY * replay.DAY], menu)
        if pred["item_id"] != original["model"] or pred["fallback"] != original["model_fallback"]:
            raise ValueError("Reconstructed model differs from the published pick")
        consensus = choose(menu, pred)["item_id"]
        full_fill = max(menu, key=lambda r: r["qty"] * r["unit_profit"])
        ids = {arm: original[arm] for arm in replay.ARMS}
        ids.update(consensus=consensus, full_fill=full_fill["item_id"])
        outcomes, status = tape.outcomes(t, menu, replay.SCENARIOS[0], final, tape.latest + 1)
        if status != "scored":
            raise ValueError("A frozen comparable hour failed to settle")
        by_item = {o["item_id"]: o for o in outcomes}
        samples.append({arm: by_item[item] for arm, item in ids.items()})
        picks[t] = ids
    if any(primary[k] != v for k, v in replay.comparison(samples, 2).items()):
        raise ValueError("Baseline GP, slot time or paired bounds changed")
    accounts = {arm: native_bankroll.fund([s[arm] for s in samples]) for arm in ARMS}
    pooled = independent(samples)
    switches = sum(s["consensus"]["item_id"] != s["engine"]["item_id"] for s in samples)
    no_fire = [
        s
        for s in samples
        if all(s[a]["item_id"] != FIRE_RUNE for a in ("engine", "model", "consensus"))
    ]

    def better_on_both(control):
        policy, other = accounts["consensus"], accounts[control]
        funded = (
            policy["gain_at_cost_gp"] * other["occupied_minutes"]
            > other["gain_at_cost_gp"] * policy["occupied_minutes"]
        )
        policy, other = pooled["consensus"], pooled[control]
        return (
            funded
            and policy["matched_gp"] * other["occupied_minutes"]
            > other["matched_gp"] * policy["occupied_minutes"]
        )

    return {
        **hashes,
        "cohort": "retrospective_development",
        "clocks": len(samples),
        "picks": picks,
        "changed_engine_picks": switches,
        "ready_for_independent_test": bool(switches)
        and all(better_on_both(a) for a in ("engine", "frequency")),
        "full_fill_control": {
            "changed_engine_picks": sum(
                s["full_fill"]["item_id"] != s["engine"]["item_id"] for s in samples
            ),
            "independent_units": {
                a: {
                    field: sum(s[a][field] for s in samples)
                    for field in ("qty", "bought", "sold_at_ask", "liquidated", "inventory")
                }
                for a in ("engine", "full_fill")
            },
        },
        "independent": pooled,
        "account": accounts,
        "pairs": {arm: paired(samples, "consensus", arm, 2) for arm in replay.ARMS},
        "exclude_fire_runes": {"clocks": len(no_fire), "independent": independent(no_fire)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("market", "candidates", "manifest", "development", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        report = run(args.market, args.candidates, args.manifest, args.development)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
