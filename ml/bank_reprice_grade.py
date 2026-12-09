"""Reconcile banked pricing wallets and grade their paired portfolio differences by item."""

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from ml.ranker_refit_build import write_json
from ml.selloff_trial import digest

ARMS = ("recent_flow", "flow_price", "learned_price")
DATES = ("2026-11-29", "2026-12-03", "2026-12-05")
MODEL = "9ce137989d0e70f5aca91bee9a0ce2a9a21c799735afa4345b4315a83f3c4cab"
MARKET = "0f916fa9f9b99d559d970b3464fe45908ab0e60c601b3554359ccd3b0bf37f88"
ORIGINAL_CASHOUT = "e7b10b51a23d1d25f98513f35298b3bffa708db3bc911327f323e397347f8d0e"


def grade_wallet(summary, trace):
    gain = Counter()
    held = Counter()
    basis = Counter()
    originals = {}
    counts = Counter()
    potion_items = {}
    potion = Counter()
    cash = summary["capital_gp"]
    for order in trace["orders"]:
        item = order["item_id"]
        if potion_items.setdefault(item, order["potion"]) != order["potion"]:
            raise ValueError("An item's dated potion classification changed during the wallet")
        bid, ask = order["bid"], order["ask"]
        sold, proceeds = order["sold"], order["proceeds"]
        if "origin_ts" in order:
            lot = (order["origin_ts"], item)
            original_bid, original_ask = originals[lot]
            if bid != original_bid or order.get("original_ask", ask) != original_ask:
                raise ValueError("A relist changed its original reference price or basis")
            if summary["arm"] != "recent_flow" and "original_ask" not in order:
                raise ValueError("A price decision is missing its original ask")
            direction = (
                "raised" if ask > original_ask else "lowered" if ask < original_ask else "same"
            )
            counts[direction] += 1
            if order["potion"]:
                potion["relist_attempts"] += 1
                potion["repriced_attempts"] += ask != original_ask
        else:
            originals[order["ts"], item] = (bid, ask)
            bought = order["bought"]
            if order["potion"]:
                potion["new_bids"] += 1
                potion["new_bids_filled"] += bought > 0
            cash -= bought * bid
            held[item] += bought
            basis[item] += bought * bid
        cash += proceeds
        gain[item] += proceeds - sold * bid
        held[item] -= sold
        basis[item] -= sold * bid
    stock = {int(i): s for i, s in trace["stock"].items()}
    if {i: q for i, q in held.items() if q} != {i: s["units"] for i, s in stock.items()} or {
        i: gp for i, gp in basis.items() if gp
    } != {i: s["cost"] for i, s in stock.items()}:
        raise ValueError("Remaining units or acquisition cost disagree with the order ledger")
    for item, s in stock.items():
        gain[item] += s["mark_gp"] - s["cost"]
    marked = cash + sum(s["mark_gp"] for s in stock.values())
    result = summary["result"]
    if (
        cash != result["cash_gp"]
        or marked != result["ending_marked_gp"]
        or gain.total() != result["marked_gain_gp"]
        or counts.total() != result["relist_attempts"]
    ):
        raise ValueError("Terminal cash, wealth or relist count failed reconciliation")
    potion["marked_gp"] = sum(gp for item, gp in gain.items() if potion_items[item])
    return (
        gain,
        {key: counts[key] for key in ("raised", "same", "lowered")},
        {
            key: potion[key]
            for key in (
                "new_bids",
                "new_bids_filled",
                "relist_attempts",
                "repriced_attempts",
                "marked_gp",
            )
        },
    )


def compare(left, right):
    delta = left.copy()
    delta.subtract(right)
    top = min(delta, key=lambda i: (-delta[i], i))
    return dict(
        marked_difference_gp=delta.total(),
        most_favorable_item_id=top,
        most_favorable_item_gp=delta[top],
        difference_excluding_most_favorable_item_gp=delta.total() - delta[top],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("summaries", "cashout", "original-cashout", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    inputs = {args.cashout.resolve(), args.original_cashout.resolve()}
    for day in DATES:
        for arm in ARMS:
            for suffix in (".json", "-detail.json"):
                inputs.add((args.summaries / f"{day}-{arm}{suffix}").resolve())
    if args.out.resolve() in inputs:
        parser.error("Choose an output path distinct from the source traces and grades")
    cashout = json.loads(args.cashout.read_text())
    original = json.loads(args.original_cashout.read_text())
    keys = {f"{day}-{arm}" for day in DATES for arm in ARMS}
    if (
        set(cashout["wallets"]) != keys
        or set(cashout["source_sha256"]) != keys
        or cashout["market_sha256"] != MARKET
        or digest(args.original_cashout) != ORIGINAL_CASHOUT
    ):
        raise ValueError(
            "Expected exactly the registered nine wallets, market and archived controls"
        )
    windows = {}
    accumulated = {arm: Counter() for arm in ARMS}
    cashout_gain = Counter()
    cashout_cash = Counter()
    parity = []
    for day in DATES:
        start = int(datetime.fromisoformat(day + "T00:00:00+00:00").timestamp())
        stop = start + 48 * 3600
        final = stop + 8 * 3600
        arms, item_gain = {}, {}
        for arm in ARMS:
            key = f"{day}-{arm}"
            summary_path = args.summaries / (key + ".json")
            detail_path = args.summaries / (key + "-detail.json")
            summary = json.loads(summary_path.read_text())
            trace = json.loads(detail_path.read_text())
            stress = cashout["wallets"][key]
            if (
                summary["arm"] != arm
                or trace["arm"] != arm
                or (summary["issue_start"], summary["issue_stop"], summary["valuation"])
                != (start, stop, final)
                or (stress["arm"], stress["valuation_start"], stress["valuation_stop"])
                != (arm, final, final + 2 * 3600 + 30)
                or (summary["capital_gp"], summary["slots"], summary["issue_clocks"])
                != (100_000_000, 8, 96)
                or summary["market_sha256"] != MARKET
                or summary["model_sha256"] != (MODEL if arm == "learned_price" else None)
                or cashout["source_sha256"][key]
                != {"summary_sha256": digest(summary_path), "trace_sha256": digest(detail_path)}
            ):
                raise ValueError(f"{key} source disagreement")
            if arm == "recent_flow" and day in DATES[1:]:
                if any(cashout[k][key] != original[k][key] for k in ("source_sha256", "wallets")):
                    raise ValueError(f"{key} differs from its earlier control")
                parity.append(key)
            item_gain[arm], directions, potion = grade_wallet(summary, trace)
            accumulated[arm].update(item_gain[arm])
            cashout_gain[arm] += stress["ending_marked_gain_gp"]
            cashout_cash[arm] += stress["collectible_cash_gp"]
            arms[arm] = dict(
                result=summary["result"], relist_ask=directions, potion=potion, cashout=stress
            )
        windows[day] = dict(
            arms=arms,
            flow_minus_original=compare(item_gain["flow_price"], item_gain["recent_flow"]),
            learned_minus={
                arm: compare(item_gain["learned_price"], item_gain[arm]) for arm in ARMS[:2]
            },
        )
    combined = {
        arm: compare(accumulated["learned_price"], accumulated[arm])
        | {
            "cashout_marked_difference_gp": cashout_gain["learned_price"] - cashout_gain[arm],
            "collectible_cash_difference_gp": cashout_cash["learned_price"] - cashout_cash[arm],
        }
        for arm in ARMS[:2]
    }
    primary = windows[DATES[0]]["learned_minus"]
    write_json(
        args.out,
        dict(
            windows=windows,
            combined_learned_minus=combined,
            combined_flow_minus_original=compare(
                accumulated["flow_price"], accumulated["recent_flow"]
            ),
            primary_date=DATES[0],
            advance_to_prospective_paper=all(
                primary[arm]["marked_difference_gp"] > 0
                and combined[arm]["marked_difference_gp"] > 0
                and combined[arm]["cashout_marked_difference_gp"] > 0
                for arm in ARMS[:2]
            ),
            exact_prior_control_matches=parity,
            market_sha256=cashout["market_sha256"],
            model_sha256=MODEL,
            source_sha256=cashout["source_sha256"],
            cashout_sha256=digest(args.cashout),
            original_cashout_sha256=digest(args.original_cashout),
        ),
    )


if __name__ == "__main__":
    main()
