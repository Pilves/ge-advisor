"""Walk-forward, duration-weighted prediction of after-tax GP on dated executable quotes."""

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ge_advisor import reference_data
from ml import day_low_study as swing
from ml import native_pick_replay as native
from ml.day_low_execution import SwingTape
from ml.day_low_reversal import Tape, candidates
from ml.native_bankroll import fund, optional_int
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

FITS = (swing.FIT - native.DAY, swing.FIT)
ARMS = ("learned", "learned_rebound", "frequency", "engine_swing")


def design(row, terms):
    bid, qty = terms["entry_gp"], terms["quantity"]
    return (
        row["distance_to_low"],
        row["headroom"],
        float(row["turning"]),
        row["spread_fraction"],
        math.log1p(row["seller_units"]),
        math.log1p(row["buyer_units"]),
        math.log(bid),
        math.log(qty),
        math.log1p(row["seller_units"] / qty),
    )


@dataclass
class Fitted:
    clock: int
    model: HistGradientBoostingRegressor | None
    frequency: dict
    pooled: float | None
    audit: dict


def train(hourly, con, catalogue, clock):
    cutoff = clock - swing.GAP
    tape = SwingTape(con, cutoff)
    features, profit, minutes = [], [], []
    counts, wins, per_date = Counter(), Counter(), Counter()
    latest = None
    for t in range(swing.TRAIN_START, cutoff - swing.GAP, native.HOUR):
        if tape.coverage(t)["available_at"] is None:
            continue
        rows = candidates(hourly, t, training_cutoff=cutoff)
        terms = swing.order_terms(rows, catalogue)
        for row in rows:
            i = row["item_id"]
            if i not in terms:
                continue
            o = tape.settle(t, i, terms[i]["entry_gp"], terms[i]["quantity"])
            if not o["available_at"] < cutoff or row["receipts_before"] != cutoff:
                raise ValueError("Training window exceeds registered cutoff")
            latest = max(latest or 0, o["available_at"])
            features.append(design(row, terms[i]))
            profit.append(o["realized_matched_gp"])
            minutes.append(o["reserved_minutes"])
            counts[i] += 1
            wins[i] += int(profit[-1] > 0)
            per_date[native.utc_date(t)] += 1
    n = len(features)
    pooled = sum(wins.values()) / n if n else None
    rates = {i: (wins[i] + 20 * pooled) / (count + 20) for i, count in counts.items()}
    model = None
    if n >= 100 and len(per_date) >= 3:
        model = HistGradientBoostingRegressor(
            max_iter=40,
            learning_rate=0.1,
            max_leaf_nodes=7,
            min_samples_leaf=100,
            early_stopping=False,
            random_state=35,
        )
        weights = np.asarray(minutes, dtype=float)
        with threadpool_limits(limits=1):
            model.fit(features, 60 * np.asarray(profit) / weights, sample_weight=weights)
    return Fitted(
        clock,
        model,
        rates,
        pooled,
        {
            "rows": n,
            "training_rows_by_day": dict(per_date),
            "cutoff": cutoff,
            "latest_required_receipt": latest,
            "positive_trades": sum(wins.values()),
            "trained": model is not None,
        },
    )


def choices(rows, catalogue, fitted, issue):
    if not fitted.clock <= issue < fitted.clock + native.DAY or any(
        r["ts"] != issue or r["feature_mode"] != "issue_receipts" or r["receipts_before"] > issue
        for r in rows
    ):
        raise ValueError("Evaluation requires issue-time observations from the frozen fit date")
    terms = swing.order_terms(rows, catalogue)
    pool = sorted((r for r in rows if r["item_id"] in terms), key=lambda r: r["item_id"])
    picks, quotes = {}, {}
    if pool and fitted.pooled is not None:
        freq = max(pool, key=lambda r: fitted.frequency.get(r["item_id"], fitted.pooled))
        quotes["frequency"] = freq["item_id"]
    if pool and fitted.model is not None:
        with threadpool_limits(limits=1):
            scores = fitted.model.predict([design(r, terms[r["item_id"]]) for r in pool])
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite expected GP rate")
        for r, score in zip(pool, scores, strict=True):
            if score <= 0:
                continue
            for arm in ("learned", "learned_rebound") if r["signal"] else ("learned",):
                if arm not in picks or score > picks[arm]:
                    picks[arm] = float(score)
                    quotes[arm] = r["item_id"]
    return (
        {a: (i, terms[i]["entry_gp"], terms[i]["quantity"]) for a, i in quotes.items()},
        picks,
        len(pool),
    )


def run(market, catalogue_file, csv, clock_file):
    manifest, menus = native.load_menus(csv, clock_file)
    if (
        digest(market) != swing.MARKET_SHA
        or digest(catalogue_file) != swing.CATALOGUE_SHA
        or manifest["source_sha256"].get(manifest["market"]) != swing.MARKET_SHA
    ):
        raise ValueError("Wrong study inputs")
    with open_snapshot(catalogue_file, market_only=True) as con:
        catalogue = {
            i: {"limit": limit}
            for i, limit, stamp in con.execute("SELECT item_id,buy_limit,updated_at FROM items")
            if stamp is not None and stamp < FITS[0] - swing.GAP
        }
    groups = {i: g.group_id for g in reference_data.load_buy_limit_groups() for i in g.item_ids}
    grid = [r["ts"] for r in manifest["clocks"] if FITS[0] <= r["ts"] < FITS[1] + native.DAY]
    if grid != list(range(FITS[0], FITS[1] + 23 * native.HOUR, native.HOUR)):
        raise ValueError("Registered evaluation clocks differ")
    hourly = Tape.read(market, end=FITS[1] + native.DAY)
    fast = native.ExecutionTape(market, menus)
    known = fast.known(fast.latest + 1)
    clocks, fast_orders, fits = [], [], {}
    with open_snapshot(market, market_only=True) as con:
        tape = SwingTape(con, fast.latest + 1)
        for fit in FITS:
            trained = train(hourly, con, catalogue, fit)
            fits[native.utc_date(fit)] = trained.audit
            for t in (t for t in grid if fit <= t < fit + native.DAY):
                rows = candidates(hourly, t)
                quotes, scores, size = choices(rows, catalogue, trained, t)
                first = menus[t][0] if t in menus else None
                if first:
                    quotes["engine_swing"] = (first["item_id"], first["bid"], first["qty"])
                # No selection or execution can determine whether a clock is counted.
                gaps = tape.coverage(t)
                native_bars = sum(u in known for u in range(t, t + 2 * native.HOUR, 300))
                complete = gaps["available_at"] is not None and native_bars == 24
                outcomes = {}
                if complete:
                    for arm, (i, bid, qty) in quotes.items():
                        order = tape.settle(t, i, bid, qty)
                        if order["status"] != "scored" or order["qty"] != qty:
                            raise ValueError("Quote differs during settlement")
                        limit = (
                            first["buy_limit"] if arm == "engine_swing" else catalogue[i]["limit"]
                        )
                        outcomes[arm] = dict(
                            order, buy_limit=optional_int(limit), buy_limit_group=groups.get(i)
                        )
                    if first:
                        orders, status = fast.outcomes(
                            t, [first], native.SCENARIOS[0], known, fast.latest + 1
                        )
                        if status != "scored" or orders[0]["label_available_at"] is None:
                            raise ValueError("Canonical native execution failed on a common clock")
                        fast_orders.extend(orders)
                clocks.append(
                    {
                        "ts": t,
                        "pool": size,
                        "quotes": quotes,
                        "estimated_rates": scores,
                        "coverage": "complete" if complete else "unknown",
                        "swing_coverage": gaps,
                        "native_bars": native_bars,
                        "outcomes": outcomes,
                    }
                )
    common = swing.summarize(clocks, policies=ARMS)
    normal = fund(fast_orders)
    normal.pop("ledger")
    normal_stats = native.stats(fast_orders, 2, exact_minutes=True)
    learned = common["by_arm"]["learned"]

    def rates(row):
        return (
            row["independent"]["gp_per_reserved_hour"],
            row["one_account"]["gp_per_occupied_hour_at_cost"],
            row["one_account"]["gp_per_occupied_hour_at_zero"],
        )

    controls = {a: rates(common["by_arm"][a]) for a in ("engine_swing", "frequency")}
    controls["normal_engine"] = (
        normal_stats["matched_per_occupied"],
        normal["gp_per_occupied_hour_at_cost"],
        normal["gp_per_occupied_hour_at_zero"],
    )
    model_rates = rates(learned)
    guard = {
        a: all(
            x is not None and y is not None and x > y for x, y in zip(model_rates, rs, strict=True)
        )
        for a, rs in controls.items()
    }
    days = learned["one_account"]["days_by_issue"]
    guard["profitable_on_both_dates"] = all(
        days.get(native.utc_date(fit), {}).get("gain_at_cost_gp", 0) > 0 for fit in FITS
    )
    return {
        "market": swing.MARKET_SHA,
        "catalogue": swing.CATALOGUE_SHA,
        "candidates_sha256": manifest["candidates_sha256"],
        "clocks_sha256": manifest["manifest_sha256"],
        "fits": fits,
        "comparisons": common,
        "normal_engine": {"one_account": normal, "independent": normal_stats},
        "criteria": guard,
        "development_gate": all(guard.values()),
        "clocks": clocks,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("market", "catalogue", "candidates", "clocks", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    result = run(args.market, args.catalogue, args.candidates, args.clocks)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
