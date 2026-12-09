"""Compare one general four-hour rebound signal with ordinary engine picks on a common tape."""

import argparse
import json
from collections import Counter
from math import floor
from pathlib import Path

from ge_advisor import reference_data
from ml import day_low_execution as execution
from ml import day_low_ranker as ranker
from ml import day_low_reversal as reversal
from ml.native_bankroll import fund
from ml.native_pick_replay import HOUR, load_menus
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

FIT = ranker.FIT_TS
TRAIN_START = ranker.TRAIN_START
GAP = execution.HOLD + execution.WINDOW
ARMS = ("model", "headroom", "frequency", "engine")
CATALOGUE_SHA = "42cd64a8130cb5bf27a73b2a4b1c383fb8ffde774473b4236beb872426dd75e9"
MARKET_SHA = "0a91565809ba085e96b3a5e7cd0204555daf9fad6075843910860a0df344f7dd"


def train(hourly, outcomes):
    cutoff = FIT - GAP
    cases = []
    counts, positives = Counter(), Counter()
    for issue in range(TRAIN_START, cutoff - GAP, HOUR):
        for row in reversal.candidates(hourly, issue, training_cutoff=cutoff):
            if not row["supported"]:
                continue
            target = outcomes.exit_target(
                issue, row["item_id"], floor(row["reference_low"]), cutoff
            )
            if target is None:
                continue
            value, available = target
            cases.append((row, value, available))
            counts[row["item_id"]] += 1
            positives[row["item_id"]] += int(value > 0)
    pooled = positives.total() / counts.total() if counts else None
    rates = {i: (positives[i] + 20 * pooled) / (count + 20) for i, count in counts.items()}
    return ranker.fit(cases, first_eval_ts=FIT, fit_ts=FIT), rates, pooled


def order_terms(rows, catalogue):
    terms = {}
    for r in rows:
        i = r["item_id"]
        if r["supported"] and i in catalogue:
            bid, qty = execution.terms(r["reference_low"], catalogue[i]["limit"])
            if qty:
                terms[i] = {"entry_gp": bid, "quantity": qty}
    return terms


def select(hourly, issue, model, rates, pooled, catalogue, menu):
    rows = reversal.candidates(hourly, issue)
    terms = order_terms(rows, catalogue)
    tickets = ranker.tickets(model, rows, issue_ts=issue, terms=terms)
    action = next((t for t in tickets if t["status"] == "actionable"), None)
    pool = [r for r in rows if r["signal"] and r["item_id"] in terms]
    picks = dict.fromkeys(ARMS)
    if action:
        picks["model"] = action["item_id"]
    if pool:
        picks["headroom"] = min(pool, key=lambda r: r["signal_rank"])["item_id"]
        if pooled is not None:
            picks["frequency"] = min(
                pool, key=lambda r: (-rates.get(r["item_id"], pooled), r["item_id"])
            )["item_id"]
    quotes = {a: (i, terms[i]["entry_gp"], terms[i]["quantity"]) for a, i in picks.items() if i}
    if menu:
        first = menu[0]
        quotes["engine"] = first["item_id"], first["bid"], first["qty"]
    return {
        "ts": issue,
        "liquid": len(rows),
        "supported": sum(r["supported"] for r in rows),
        "near_low": sum(r["near_low"] for r in rows),
        "confirmed": sum(r["signal"] for r in rows),
        "fundable_confirmed": len(pool),
        "positive_tickets": sum(t["rank"] is not None for t in tickets),
        "paper_ticket": dict(action, item_name=catalogue[action["item_id"]]["name"])
        if action
        else None,
        "quotes": quotes,
    }


def summarize(clocks, *, policies=ARMS):
    common = [c for c in clocks if c["coverage"] == "complete"]
    arms = {}
    for arm in policies:
        orders = [c["outcomes"][arm] for c in common if arm in c["outcomes"]]
        booked = [
            dict(
                o,
                occupied_minutes=o["reserved_minutes"],
                sold_at_ask=0,
                liquidated=o["sold"],
                uncertain_active_buckets=0,
            )
            for o in orders
        ]
        account = fund(booked, max_reserved_minutes=GAP // 60)
        accepted = {r["ts"] for r in account.pop("ledger") if r["event"] == "accepted"}
        gp = sum(r["realized_matched_gp"] for r in orders)
        minutes = sum(r["reserved_minutes"] for r in orders)
        total_offer = sum(r["offer_minutes"] for r in orders)
        active_offer = sum(r["offer_minutes"] for r in orders if r["ts"] in accepted)
        arms[arm] = {
            "abstained": len(common) - len(orders),
            "independent": {
                "tickets": len(orders),
                "entered": sum(r["bought"] > 0 for r in orders),
                "missed": sum(r["bought"] == 0 for r in orders),
                "profitable": sum(r["realized_matched_gp"] > 0 for r in orders),
                "losses": sum(r["realized_matched_gp"] < 0 for r in orders),
                "gain_at_cost_gp": gp,
                "liquid_change_gp": sum(r["net_cash_flow_gp"] for r in orders),
                "inventory_at_cost_gp": sum(r["inventory_at_cost_gp"] for r in orders),
                "reserved_minutes": minutes,
                "offer_minutes": total_offer,
                "gp_per_reserved_hour": 60 * gp / minutes if minutes else None,
            },
            "one_account": {
                **account,
                "offer_minutes": active_offer,
                "gp_per_active_offer_hour": 60 * account["gain_at_cost_gp"] / active_offer
                if active_offer
                else None,
            },
        }
    return {"complete_clocks": len(common), "by_arm": arms}


def run(market, catalogue_file, candidates, clocks_file):
    if digest(market) != MARKET_SHA:
        raise ValueError("Use the registered 22:21Z public market checkpoint")
    manifest, menus = load_menus(candidates, clocks_file)
    sources = manifest["source_sha256"]
    if (
        sources.get(manifest["market"]) != MARKET_SHA
        or digest(catalogue_file) != CATALOGUE_SHA
        or CATALOGUE_SHA not in sources.values()
    ):
        raise ValueError("Market and catalogue must match the registered native source hashes")
    with open_snapshot(catalogue_file, market_only=True) as c:
        catalogue = {
            i: {"limit": limit, "name": name}
            for i, limit, name, stamp in c.execute(
                "SELECT item_id,buy_limit,name,updated_at FROM items"
            )
            if stamp is not None and stamp < FIT
        }
    groups = {
        i: group.group_id
        for group in reference_data.load_buy_limit_groups()
        for i in group.item_ids
    }
    hourly = reversal.Tape.read(market, end=FIT + 24 * HOUR)
    grid = [c["ts"] for c in manifest["clocks"] if FIT <= c["ts"] <= FIT + 22 * HOUR]
    if grid != list(range(FIT, FIT + 23 * HOUR, HOUR)):
        raise ValueError("Native comparison requires all 23 registered clocks")
    with open_snapshot(market, market_only=True) as c:
        latest = c.execute("SELECT max(fetched_at) FROM fetch_log").fetchone()[0]
        outcomes = execution.SwingTape(c, latest + 1)
        model, rates, pooled = train(hourly, outcomes)
        results = []
        for t in grid:
            selected = select(hourly, t, model, rates, pooled, catalogue, menus.get(t, []))
            # Global coverage does not depend on an item's tape or the model issuing a pick.
            coverage = outcomes.coverage(t)
            complete = coverage["available_at"] is not None
            by_arm = {}
            for arm, (item, bid, qty) in selected["quotes"].items():
                r = outcomes.settle(t, item, bid, qty)
                if (r["status"] == "scored") != complete or r["qty"] != qty:
                    raise ValueError("Inconsistent funding or common outcome coverage")
                if r["status"] == "scored":
                    native = menus[t][0] if arm == "engine" else None
                    limit = native["buy_limit"] if native else catalogue[item]["limit"]
                    by_arm[arm] = dict(r, buy_limit=limit, buy_limit_group=groups.get(item))
            results.append(
                dict(
                    selected,
                    outcomes=by_arm,
                    coverage="complete" if complete else "unknown",
                    missing_entry=coverage["missing_entry_bars"],
                    missing_exit=coverage["missing_exit_bars"],
                )
            )
    return {
        "study": "four_hour_rebound_development",
        "sources": {
            "market_sha256": MARKET_SHA,
            "catalogue_sha256": digest(catalogue_file),
            "clock_sha256": manifest["manifest_sha256"],
            "menus_sha256": manifest["candidates_sha256"],
        },
        "model": model.as_dict(),
        "frequency_pooled": pooled,
        "frequency_rates": rates,
        "frequency_items": len(rates),
        "all_clocks": summarize(results),
        "model_issued_clocks": summarize([r for r in results if "model" in r["quotes"]]),
        "clocks": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("market", "catalogue", "candidates", "clocks", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    result = run(args.market, args.catalogue, args.candidates, args.clocks)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
