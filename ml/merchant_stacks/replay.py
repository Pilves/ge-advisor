"""Use the same menus and managed accounts for each quantity training sample."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.merchant_groups import groups
from ml.merchant_groups import replay as grouped
from ml.merchant_stacks import CAPITAL, POLICIES, SLOTS
from ml.merchant_training import REFERENCE, diagnostics
from ml.ranker_refit_build import write_json
from ml.resale import model
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import Market, digest


def load(reference, folder):
    base = json.loads(reference.read_bytes())
    model.validate(base)
    checks = {"reference": digest(reference)}
    fields = list(model.FIELDS)
    models = {"original": dict(features=fields, heads=base["heads"]["repriced"])}
    original = base["fit"]
    samples = {
        "original": dict(
            rows=original["orders"],
            menus=original["menus"],
            items=original["items"],
            dates=len(base["sources"]["panels"]),
            first=original["first_issue"],
            last_issue=original["last_issue"],
            last_receipt=original["last_receipt"],
        )
    }
    shared = None
    for policy in POLICIES[1:]:
        path = folder / (policy + ".json")
        payload = json.loads(path.read_bytes())
        checks[path.name] = digest(path)
        heads, sample = payload["heads"], payload["sample"]
        counts, meta, grid = payload["counts"], payload["training"], payload["grid"]
        if shared is None:
            shared = counts, meta, grid
        if (
            payload["policy"] != policy
            or payload["schema"] != "repriced-stacks-v1"
            or payload["features"] != fields
            or shared != (counts, meta, grid)
            or set(grid) != set(base["sources"]["panels"])
            or meta["reference"] != checks["reference"]
            or meta["cutoff"] != original["cutoff"]
            or meta["orders"] != original["orders"]
            or counts["original"] != original["orders"]
            or not 0
            < counts["exact"]
            <= counts["capped"]
            <= counts["available"]
            == counts["nearest"]
            <= counts["original"]
            or not counts["nearest"] <= counts["all_sizes"] <= 4 * counts["nearest"]
            or sample["rows"] != counts[policy]
            or not original["first_issue"]
            <= sample["first"]
            <= sample["last_issue"]
            <= original["last_issue"]
            or not sample["last_issue"] < sample["last_receipt"] <= original["last_receipt"]
            or not 0 < sample["menus"] <= original["menus"]
            or not 0 < sample["items"] <= original["items"]
            or not 0 < sample["dates"] <= len(grid)
            or set(heads) != set(model.BOUNDS)
            or any(len(h["trees"]) != 110 for h in heads.values())
        ):
            raise ValueError("Incompatible quantity model or training sample")
        samples[policy] = sample
        models[policy] = dict(features=fields, heads=heads)
    return base, models, checks, samples


def run(tape, quotes, start, stop, base, models, checks, samples, scales):
    # The group replay names policies by integer position. Pass every fitted
    # feature explicitly. Five positions never trigger its 32-way pool.
    if (
        tuple(models) != POLICIES
        or (CAPITAL, SLOTS) != (grouped.CAPITAL, grouped.SLOTS)
        or any(m["features"] != list(model.FIELDS) for m in models.values())
        or models["original"]["heads"] != base["heads"]["repriced"]
    ):
        raise ValueError("Expected matched fits on the full feature set")
    fitted = dict(enumerate(models.values()))
    record = grouped.run(tape, quotes, start, stop, base, fitted, checks, scales)
    names = {groups.key(i): p for i, p in enumerate(POLICIES)}
    for session in record["sessions"]:
        for mode, paths in session["results"].items():
            if set(paths) != set(names):
                raise ValueError("Unexpected policies")
            session["results"][mode] = {names[k]: v for k, v in paths.items()}
    return {**record, "samples": samples}


def owner(tape, records, start, stop, base, models, checks, samples):
    market = Market(tape)
    if (
        not max(base["fit"]["cutoff"], market.meta["reconstruct_before"])
        <= start
        < stop
        <= market.stop
    ):
        raise ValueError("Use records observed after training")
    # Reuse the exact owner matching and native comparison. This also verifies
    # that the original model and the direct estimator give identical scores.
    choices = {REFERENCE if p == "original" else p: v for p, v in models.items()}
    results = diagnostics.owner(market, pd.read_parquet(records), base, choices, start, stop)
    if "scores" in results:
        scores = results["scores"]
        scores["original"] = scores.pop(REFERENCE)
    return dict(
        market=digest(tape / "manifest.json"),
        models=checks,
        samples=samples,
        start=start,
        stop=stop,
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--start", type=instant, required=True)
    parser.add_argument("--stop", type=instant, required=True)
    parser.add_argument("--out", type=Path, required=True)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--quotes", type=Path)
    task.add_argument("--records", type=Path)
    parser.add_argument("--scales", nargs="+", choices=("g0b", "0.5", "1.0"), default=["g0b"])
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON result")
    fits = load(args.reference, args.models)
    if args.records:
        output = owner(args.market, args.records, args.start, args.stop, *fits)
    else:
        output = run(args.market, args.quotes, args.start, args.stop, *fits, args.scales)
    write_json(args.out, output)
