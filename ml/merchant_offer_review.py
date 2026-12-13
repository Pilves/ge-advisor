"""Explain the exact offers in a sealed paper comparison and reconcile each item's GP."""

import argparse
import json
import math
from dataclasses import asdict, fields
from pathlib import Path

import pandas as pd

from ge_advisor.engine.tax import unit_profit
from ml.merchant import compare, forward
from ml.roundtrip import grade, managed, selection
from ml.roundtrip.market import STEP, Market, digest
from ml.roundtrip.outcomes import HORIZON
from ml.roundtrip.quotes import FIELDS, Screen
from ml.roundtrip.wallet import EXEMPT


def score_change(original, charts, memory, combined):
    """Average each feature group's score change over both orders of adding it."""
    if not all(math.isfinite(x) for x in (original, charts, memory, combined)):
        raise ValueError("Nonfinite ranking score")
    chart = ((charts - original) + (combined - memory)) / 2
    history = ((memory - original) + (combined - charts)) / 2
    if not math.isclose(chart + history, combined - original, abs_tol=1e-8):
        raise ValueError("Invalid change in ranking score")
    return dict(
        personal=original,
        charts=charts,
        memory=memory,
        combined=combined,
        chart_effect=chart,
        history_effect=history,
    )


def terms(paper):
    return paper["item_id"], paper["qty"], paper["bid"], paper["ask"]


def explain(market, at, models, picks):
    """Recreate all selections at the issue clock, before looking at any outcomes."""
    names = {i: name for i, name, *_ in market.catalogue(at)[1]}
    capital, slots = forward.CAPITAL, forward.SLOTS
    frame = pd.DataFrame.from_records(Screen(market).rows(at), columns=FIELDS)
    ranked = compare.day_scores(market, models, frame, [capital], slots)[capital]
    if set(picks) != set(compare.policies(models[2])):
        raise ValueError("Incomplete set of recorded policies")
    wanted = {terms(o) for orders in picks.values() for o in orders}
    scores = {}
    for offer in ranked.itertuples():
        key = offer.item_id, offer.qty, offer.bid, offer.ask
        if key in wanted:
            if key in scores:
                raise ValueError("Duplicate candidate terms")
            scores[key] = score_change(offer.priority, offer.charts, offer.memory, offer.combined)
    result = {}
    for rule, orders in picks.items():
        if rule == "native":
            predicted = selection.baseline(frame, capital, slots, set(), {})
        else:
            predicted = selection.choose(ranked, capital, slots, set(), {}, rule)
        if orders != [asdict(o) for o in predicted]:
            raise ValueError(f"Recorded terms failed to reproduce for {rule}")
        group = []
        for offer in orders:
            key = terms(offer)
            item, qty, bid, ask = key
            if key not in scores and rule != "native":
                raise ValueError("Missing a selected ranking score")
            margin = unit_profit(bid, ask, item in EXEMPT)
            if qty < 1 or qty > offer["remaining"] or margin <= 0:
                raise ValueError("Invalid issued quantity or margin")
            group.append(
                dict(
                    **offer,
                    name=names[item],
                    cost=bid * qty,
                    unit_profit=margin,
                    scores=scores.get(key),
                )
            )
        result[rule] = group
    return result


def line(quoted, position, net):
    """Reconcile the marked value with the actual payments of one simulated order."""
    if terms(quoted) != (position.item_id, position.qty, position.bid, position.ask):
        raise ValueError("The settled offer differs from the issued one")
    realized = position.proceeds - position.spent + position.held_cost
    inventory = net - position.proceeds + position.spent
    if not (
        0 <= position.sold <= position.bought <= position.qty
        and 0 <= inventory <= position.held_cost
        and (position.bought > position.sold or position.held_cost == 0)
    ):
        raise ValueError("Invalid simulated sale or inventory")
    return dict(
        **quoted,
        bought=position.bought,
        sold=position.sold,
        spent=position.spent,
        proceeds=position.proceeds,
        raises=position.raises,
        held_cost=position.held_cost,
        marked=inventory,
        realized=realized,
        gp=net,
    )


def settle(market, at, picks, settled):
    """Reproduce the issued account exactly before reporting its individual outcomes."""
    end = at + HORIZON
    factory = managed.wrapper(market, end)
    if set(picks) != set(settled):
        raise ValueError("Inconsistent policies in the recorded result")
    results = {}
    keys = [field.name for field in fields(selection.Offer)]
    for rule, offers in picks.items():
        paper = factory(forward.CAPITAL, forward.SLOTS, "g0b")
        paper.place(
            at,
            [selection.Offer(**{k: row[k] for k in keys}) for row in offers],
        )
        for ts in range(at + STEP, end + STEP, STEP):
            paper.advance(market, ts + 30)
            paper.equity(market, ts + 30)
        gains = paper.equity(market, end + 30)["by_item"]
        balance = grade.single_session(paper, market, at, end)
        if balance != settled[rule]:
            raise ValueError(f"Two-hour balance differs for {rule}")
        tickets = [*paper.account.open.values(), *paper.account.closed]
        items = {t.item_id: t for t in tickets}
        if len(offers) != len(tickets) or len(tickets) != len(items):
            raise ValueError("Missing or repeated positions")
        rows = [line(row, items[row["item_id"]], gains.get(row["item_id"], 0)) for row in offers]
        if (
            sum(x["gp"] for x in rows) != balance["gp"]
            or sum(x["realized"] for x in rows) != balance["realized"]
            or sum(x["marked"] for x in rows) != balance["marked"]
            or sum(x["held_cost"] for x in rows) != balance["basis"]
            or sum(x["spent"] for x in rows) != balance["bought_gp"]
            or sum(x["bought"] > 0 for x in rows) != balance["filled_bids"]
        ):
            raise ValueError("Item accounting does not match the recorded board")
        results[rule] = rows
    return results


def review(snapshot, tape, issue, result, sha256):
    if digest(issue) != sha256:
        raise ValueError("Unexpected issue digest")
    source = json.loads(issue.read_bytes())
    totals = json.loads(result.read_bytes())
    archive = digest(tape / "manifest.json")
    models, pins = forward.bundled()
    at = source["at"]
    if (
        source["models"] != pins
        or source["snapshot"] != digest(snapshot)
        or source["capital"] != forward.CAPITAL
        or source["slots"] != forward.SLOTS
        or not source["inputs_through"] <= source["generated_at"] < at
        or totals["start"] != at
        or totals["end"] != at + HORIZON
        or totals["market"] != archive
        or totals["receipt"] != sha256
    ):
        raise ValueError("Clock, original backup, market or settlement does not match")
    prior = explain(Market(snapshot, as_of=at), at, models, source["picks"])
    market = Market(tape)
    if source["snapshot"] not in market.meta["sources"]:
        raise ValueError("Original observations missing from settlement archive")
    rows = settle(market, at, prior, totals["results"])
    return dict(
        start=at,
        end=at + HORIZON,
        receipt=sha256,
        settlement=digest(result),
        market=archive,
        orders=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--market", type=Path, required=True)
    parser.add_argument("--issued", type=Path, required=True)
    parser.add_argument("--settled", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new report destination")
    report = review(args.snapshot, args.market, args.issued, args.settled, args.sha256)
    body = json.dumps(report, allow_nan=False, sort_keys=True, indent=2)
    with args.out.open("x") as stream:
        stream.write(body + "\n")


if __name__ == "__main__":
    main()
