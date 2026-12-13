"""Generate paired predictions for the existing model, each addition and both together."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.merchant import model, recent
from ml.roundtrip import features, selection
from ml.roundtrip import model as base
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest, midnight
from ml.roundtrip.quotes import path_for, read_day

ARMS = (
    "native",
    "priority",
    "public_priority",
    "public",
    *model.VARIANTS,
    "combined_market",
    "combined_plain",
    "blend",
)
KEYS = ("ts", "item_id", "family", "buy_limit", "bid", "ask", "unit_profit", "qty", "cost")


def policies(assets):
    keys = ARMS
    if "recent" in assets:
        keys += ("memory_market", "recent", "recent_market")
    if "resale" in assets:
        from ml.resale.model import POLICIES

        return keys + POLICIES
    return keys


def read_models(reference, fills, folder, *, resale=None, updates=None):
    original = json.loads(reference.read_bytes())
    owner = json.loads(fills.read_bytes())
    base.validate(original)
    refits = {}
    files = {"reference": digest(reference), "owner": digest(fills)}
    for variant in model.VARIANTS:
        path = folder / f"{variant}.json"
        files[variant] = digest(path)
        v = json.loads(path.read_bytes())
        model.validate(v)
        if (
            v["variant"] != variant
            or v["fit"] != original["fit"]
            or v["sources"] != original["sources"]
        ):
            raise ValueError("Mismatched refit")
        refits[variant] = v
    if refits["combined"]["memory"] != refits["memory"]["memory"]:
        raise ValueError("Historical lookups differ")
    if resale is not None:
        from ml.resale import model as resale_model

        extra = json.loads(resale.read_bytes())
        resale_model.validate(extra)
        if (
            extra["fit"]["cutoff"] != original["fit"]["cutoff"]
            or extra["memory"] != refits["combined"]["memory"]
            or extra["sources"] != original["sources"]
        ):
            raise ValueError("Incompatible repricing model")
        refits["resale"] = extra
        files["resale"] = digest(resale)
    if updates is not None:
        table = json.loads(updates.read_bytes())
        cutoff = original["fit"]["cutoff"]
        if (
            table["market"] != original["sources"]["market"]
            or table["first"] != cutoff
            or recent.select(table, cutoff)["memory"] != refits["memory"]["memory"]
        ):
            raise ValueError("The first chronological update must reproduce the training prior")
        refits["recent"] = table
        files["recent"] = digest(updates)
    return (original, owner, refits), files


def forecasts(market, models, frame, indices, qty):
    """Apply identical personal purchase caps and holding time charges to all refits."""
    original, fills, refits = models
    base.validate(original)
    issue, design = model.inputs(market, frame, indices, qty)
    if (issue.ts < max(original["fit"]["cutoff"], market.meta["reconstruct_before"])).any():
        raise ValueError("Use recorded evidence from after training")
    x = design[list(features.FIELDS)].to_numpy(dtype=float)
    y = pd.DataFrame({k: base.project(original["heads"][k], x, k, "queue") for k in base.HEADS})
    old = model.actions(market, original, issue, base.combine(y, qty, "queue"), qty, fills)
    results = {"priority": old}
    for key in model.VARIANTS:
        variant = refits[key]
        forecast = model.predict(variant, issue, design, qty)
        results[key] = model.actions(market, variant, issue, forecast, qty, fills)
    if "recent" in refits and fills is not None:
        forecast = recent.predict(refits["recent"], refits["memory"], issue, design, qty)
        updated = model.actions(market, refits["memory"], issue, forecast, qty, fills)
        old["recent"] = updated.priority
        old["recent_market"] = updated.public_priority
    if "resale" in refits:
        from ml.resale.model import estimates

        # Extend only the score table. The two direct-value alternatives are
        # deliberately excluded from the four-model forecast average.
        for key, estimates_for_key in estimates(refits["resale"], issue, design, qty).items():
            old[key] = estimates_for_key.score
    return results


def scores(predictions):
    """Retain the original ordering as a paired control and pool equal-weight moments."""
    old = predictions["priority"]
    result = old[[*KEYS, "rule", "priority", "public_priority", "public"]].copy()
    for key in model.VARIANTS:
        result[key] = predictions[key].priority
    result["combined_market"] = predictions["combined"].public_priority
    result["combined_plain"] = predictions["combined"].public
    gp = sum(a.gp for a in predictions.values())
    duration = sum(a.hours + 0.25 * a.p_pending for a in predictions.values())
    result["blend"] = gp / duration
    if "recent" in old:
        result["memory_market"] = predictions["memory"].public_priority
        result[["recent", "recent_market"]] = old[["recent", "recent_market"]]
    if "resting" in old:
        result[["resting", "repriced"]] = old[["resting", "repriced"]]
    return result


def shared(market, models, frame, budgets, slots):
    """Evaluate an identical order once even when several budgets admit that size."""
    if not budgets or len(budgets) != len(set(budgets)):
        raise ValueError("Choose distinct budgets")
    raw, _, _ = selection.sizes(frame, max(budgets), slots)
    if raw.empty:
        return {}
    keys = ["ts", "item_id"]
    indexes = pd.MultiIndex.from_frame(raw[keys])
    terms = {}
    for capital in budgets:
        rows, indices, qty = selection.sizes(raw, capital, slots)
        if rows.empty:
            continue
        position = indexes.get_indexer(pd.MultiIndex.from_frame(rows[keys]))
        if (position < 0).any():
            raise ValueError("Inconsistent quote menus")
        terms[capital] = pd.DataFrame({"position": position[indices], "qty": qty})
    union = pd.concat(terms.values(), ignore_index=True).drop_duplicates(ignore_index=True)
    table = scores(forecasts(market, models, raw, union.position.to_numpy(), union.qty.to_numpy()))
    choices = pd.MultiIndex.from_frame(union)
    output = {}
    for capital, requests in terms.items():
        loc = choices.get_indexer(pd.MultiIndex.from_frame(requests))
        if (loc < 0).any():
            raise ValueError("Missing position")
        output[capital] = table.iloc[loc].reset_index(drop=True)
    return output


def day_scores(market, models, frame, budgets, slots):
    frames = {money: [] for money in budgets}
    for _, piece in frame.groupby(frame.ts // (2 * HOUR)):
        for money, actions in shared(market, models, piece, budgets, slots).items():
            frames[money].append(actions)
    return {
        money: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["ts"])
        for money, parts in frames.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--fills", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--updates", type=Path, help="frozen daily history updates")
    parser.add_argument("--resale", type=Path, help="additional direct-value experiment")
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", required=True)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    models, files = read_models(
        args.reference, args.fills, args.models, resale=args.resale, updates=args.updates
    )
    market = Market(args.market)
    signature = digest(args.market / "manifest.json")
    if json.loads((args.quotes / "quotes.json").read_bytes()) != {
        "market": signature,
        "stride": STEP,
    }:
        parser.error("Use recorded panels from this market")
    if (
        not max(models[0]["fit"]["cutoff"], models[1]["cutoff"], market.meta["reconstruct_before"])
        <= args.start
        < args.stop
        <= market.stop
    ):
        parser.error("Use a dated test period after model fitting")
    for day in range(args.start, args.stop, DAY):
        source = path_for(args.quotes, day)
        menu = read_day(source, day, STEP)
        scores_by_budget = day_scores(market, models, menu, args.budgets, args.slots)
        for money, wallet in scores_by_budget.items():
            dest = path_for(args.out / str(money), day)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() or dest.with_suffix(".json").exists():
                parser.error("Use a fresh destination")
            wallet.to_parquet(dest, index=False)
            meta = {
                "models": files,
                "market": signature,
                "quotes": digest(source),
                "capital": money,
                "slots": args.slots,
                "scores": digest(dest),
            }
            dest.with_suffix(".json").write_text(json.dumps(meta, sort_keys=True) + "\n")
            print(dest.name, money, len(wallet), flush=True)


if __name__ == "__main__":
    main()
