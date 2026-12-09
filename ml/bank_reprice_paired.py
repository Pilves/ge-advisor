"""Price-only comparison on the relist attempts selected by the original buyer-flow wallet."""

import argparse
import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from ge_advisor import reference_data
from ge_advisor.engine.shadow import FIVE_KNOWN_S
from ge_advisor.engine.tax import net_proceeds
from ml.bank_relist_price import choose_price
from ml.bank_relist_training import STEP, WIDTH, whole_bars
from ml.potion_patience_labels import _receipts
from ml.ranker_refit_build import write_json
from ml.selloff_execution import _records
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

MODES = ("original", "flow_price", "learned_price")
SHARES = (10, 50, 100)


def available(item, ts, tape, receipts):
    latest = (ts - FIVE_KNOWN_S - 1) // WIDTH * WIDTH
    prior = {}
    for u in range(latest - 23 * WIDTH, latest + WIDTH, WIDTH):
        bar = tape.get((item, u))
        if bar is not None and u + WIDTH <= receipts.get(u, ts) < ts:
            prior[item, u] = bar
    return prior


def sell_units(qty, ask, share, bars):
    return min(qty, sum(high.volume * share // 100 for high in bars if high.price >= ask))


def sell(qty, ask, share, bars, exempt):
    units = sell_units(qty, ask, share, bars)
    return units, units * net_proceeds(ask, exempt)


def paired(trace, db, model, exempt_ids):
    if trace["arm"] != "recent_flow":
        raise ValueError("A common original-price recent-flow trace is required")
    start = trace["equity"][0]["ts"]
    end = trace["equity"][-1]["ts"]
    rows = [r for r in trace["orders"] if "origin_ts" in r]
    ids = sorted({o["item_id"] for o in rows})
    tape = _records(db, ids, start - 25 * WIDTH, end) if ids else {}
    receipts = _receipts(db, end)
    diagnostics = Counter()
    changes = {mode: Counter() for mode in MODES}
    totals = {share: {mode: Counter() for mode in MODES} for share in SHARES}
    contributions = {share: {"original": Counter(), "flow_price": Counter()} for share in SHARES}
    for r in rows:
        item, ts, ask, qty, bid = (r[key] for key in ("item_id", "ts", "ask", "qty", "bid"))
        exempt = item in exempt_ids
        if ask != r.get("original_ask", ask) or qty <= 0:
            raise ValueError("Expected an issued original ask with positive stock")
        at = ts + STEP
        grid = whole_bars(ts, at)
        if any(u not in receipts for u in grid):
            raise ValueError("Missing execution evidence for an archived baseline fill")
        bars = [tape[item, u].high for u in grid if (item, u) in tape and tape[item, u].high]
        if sell(qty, ask, 50, bars, exempt) != (r["sold"], r["proceeds"]):
            raise ValueError("Baseline units or after-tax proceeds differ from the funded wallet")
        diagnostics["exact_baseline_replays"] += 1
        prior = available(item, ts, tape, receipts)
        prices = {
            mode: choose_price(mode, model, ts, item, bid, ask, qty, prior, receipts, exempt)
            for mode in MODES
        }
        if prices["original"] != ask:
            raise ValueError("Fixed-price control changed the original ask")
        for mode, price in prices.items():
            direction = "raised" if price > ask else "lowered" if price < ask else "kept"
            changes[mode][direction] += 1
        terminal = available(item, at, tape, receipts)
        latest = next((bar.low for bar in reversed(terminal.values()) if bar.low), None)
        if latest is None:
            diagnostics["unpriced_at_attempt_expiry"] += 1
            continue
        mark = min(bid, net_proceeds(math.floor(latest.price), exempt))
        for share, modes in totals.items():
            fixed_u, fixed_cash = sell(qty, ask, share, bars, exempt)
            baseline = fixed_cash - fixed_u * mark
            gains = {}
            for mode, price in prices.items():
                units, cash = sell(qty, price, share, bars, exempt)
                gain = cash - units * mark
                gains[mode] = gain
                delta = gain - baseline
                modes[mode].update(
                    attempts=1,
                    attempts_with_sales=int(units > 0),
                    fully_sold=int(units == qty),
                    cash_proceeds_gp=cash,
                    gp_over_common_mark=gain,
                    gp_vs_original=delta,
                    gains=int(delta > 0),
                    losses=int(delta < 0),
                    ties=int(delta == 0),
                )
            for control, by_item in contributions[share].items():
                by_item[item] += gains["learned_price"] - gains[control]
    for share, controls in contributions.items():
        stats = totals[share]["learned_price"]
        for control, by_item in controls.items():
            total = by_item.total()
            best = max(by_item.values(), default=0)
            stats["gp_vs_" + control] = total
            stats["gp_vs_" + control + "_without_best_item"] = total - max(0, best)
    return dict(
        start=start,
        offered=len(rows),
        diagnostics=diagnostics,
        quote_changes=changes,
        participation_pct=totals,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, nargs="+", required=True)
    for name in ("model", "market", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() in {p.resolve() for p in (args.market, args.model, *args.traces)}:
        parser.error("Choose an output path distinct from the inputs")
    model = json.loads(args.model.read_text())
    windows = {}
    hashes = {}
    with open_snapshot(args.market, market_only=True) as db:
        exempt = reference_data.load_tax_exempt()
        for path in args.traces:
            result = paired(json.loads(path.read_text()), db, model, exempt)
            name = datetime.fromtimestamp(result["start"], UTC).date().isoformat()
            if name in windows:
                raise ValueError("Two input wallet traces cover the same issue date")
            windows[name] = result
            hashes[name] = digest(path)
    write_json(
        args.out,
        dict(
            windows=windows,
            model_sha256=digest(args.model),
            market_sha256=digest(args.market),
            trace_sha256=hashes,
        ),
    )


if __name__ == "__main__":
    main()
