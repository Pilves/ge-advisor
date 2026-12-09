"""Train on full dated native menus, then select among original two-hour executable quotes."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ge_advisor.engine.tax import net_proceeds
from ge_advisor.reference_data import load_tax_exempt
from ml import native_bankroll as bank
from ml import native_pick_replay as replay
from ml.day_low_study import MARKET_SHA
from ml.selloff_trial import digest

ARMS = ("engine", "frequency", "learned_five", "learned_all", "frequency_all")
PRIMARY, ALL = "learned_five", "learned_all"
NATIVE_SHA = "46b7b707adc0acaf0cd6d8fee1d6faba3052910cfa4047d6111433d31431fb92"


def picks_digest(choices):
    pairs = sorted((int(t), int(item)) for t, item in choices.items())
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def design(o):
    qty = o["qty"]
    return (
        math.log1p(o["bid"]),
        math.log1p(qty * o["bid"]),
        math.log1p(qty * max(0, o["unit_profit"])),
        math.log1p(max(0, o["rank_ep"])),
        math.log1p(o["e_buy_rank"] / qty),
        math.log1p(o["e_sell_rank"] / qty),
        math.log1p(o["touch_rate_buy"] / qty),
        math.log1p(o["touch_rate_sell"] / qty),
        o["margin_fraction"],
        math.log1p(o["vol_ratio"]),
    )


def all_menus(csv, clock_file):
    m, short = replay.load_menus(csv, clock_file)
    if m["candidates_sha256"] != NATIVE_SHA or m["top_k"] is not None:
        raise ValueError("Expected the original complete native-menu export")
    frame = pd.read_csv(csv).sort_values(["ts", "rank"])
    menus = {int(t): group.to_dict("records") for t, group in frame.groupby("ts")}
    exempt = load_tax_exempt()
    for clock in m["clocks"]:
        ts = clock["ts"]
        menu = menus.get(ts, [])
        if (
            len(menu) != clock["exported"]
            or [r["rank"] for r in menu] != list(range(1, len(menu) + 1))
            or len({r["item_id"] for r in menu}) != len(menu)
        ):
            raise ValueError("Incomplete or duplicate native menu")
        fields = ("rank", "item_id", "bid", "ask", "qty", "rank_ep")
        for a, b in zip(menu[:5], short.get(ts, []), strict=True):
            if any(a[k] != b[k] for k in fields):
                raise ValueError("Frozen shortlist differs")
        for row in menu:
            qty, bid, ask = row["qty"], row["bid"], row["ask"]
            if (
                min(qty, bid) <= 0
                or ask <= bid
                or qty * bid > 2_500_000
                or qty > row["limit_remaining"]
                or row["unit_profit"] != net_proceeds(ask, row["item_id"] in exempt) - bid
                or not np.isfinite(design(row)).all()
            ):
                raise ValueError("Invalid full-menu order or input")
    return m, menus


def fit_warm_regressor(x, y, weights):
    """Fit the fixed ten-feature warm model to precomputed targets and observation weights."""
    reg = HistGradientBoostingRegressor(
        max_iter=40,
        learning_rate=0.1,
        max_leaf_nodes=7,
        min_samples_leaf=100,
        early_stopping=False,
        random_state=35,
    )
    with threadpool_limits(limits=1):
        reg.fit(x, y, sample_weight=weights)
    return reg


def fit(tape, menus, day):
    cutoff = day - 2 * replay.HOUR
    known = tape.known(cutoff)
    x, y, weights = [], [], []
    dates = set()
    used = 0
    latest = None
    uncertain = 0
    for t, menu in sorted(menus.items()):
        if t + 2 * replay.HOUR >= cutoff:
            continue
        orders, status = tape.outcomes(t, menu, replay.SCENARIOS[0], known, cutoff)
        if (
            status != "scored"
            or len(orders) != len(menu)
            or not all(
                o["label_available_at"] is not None and o["label_available_at"] < cutoff
                for o in orders
            )
        ):
            continue
        used += 1
        dates.add(replay.utc_date(t))
        for o in orders:
            minutes = o["occupied_minutes"]
            if not 0 < minutes <= 120:
                raise ValueError("A two-hour execution must occupy between 1 and 120 minutes")
            latest = max(latest or 0, o["label_available_at"])
            x.append(design(o))
            y.append(60 * o["realized_matched_gp"] / minutes)
            weights.append(minutes / len(orders))
            uncertain += int(o["uncertain_active_buckets"] > 0)
    reg = None
    if used >= 12 and len(y) >= 500:
        reg = fit_warm_regressor(x, y, weights)
    return reg, {
        "menus": used,
        "training_dates": sorted(dates),
        "tickets": len(y),
        "uncertain_item_execution": uncertain,
        "cutoff": cutoff,
        "latest_label_receipt": latest,
        "enabled": reg is not None,
    }


def select(reg, menu):
    if not menu or [r["rank"] for r in menu] != list(range(1, len(menu) + 1)):
        raise ValueError("Expected the original contiguous native ranks")
    if reg is None:
        return menu[0], menu[0]
    with threadpool_limits(limits=1):
        scores = reg.predict([design(row) for row in menu])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite forecast")

    def pick(s):
        idx = int(np.argmax(s))
        return menu[idx] if s[idx] > 0 else menu[0]

    return pick(scores[:5]), pick(scores)


def funded_difference(samples, arms, actions):
    """Allocate the exact difference in two pooled rates across funded issue cohorts."""
    engine = arms["engine"]["one_account"]
    learned = arms[PRIMARY]["one_account"]
    engine_gp, engine_minutes = engine["gain_at_cost_gp"], engine["occupied_minutes"]
    model_minutes = learned["occupied_minutes"]
    if not engine_minutes or not model_minutes:
        return None
    cells = defaultdict(Counter)
    for sample in samples:
        ts = sample["engine"]["ts"]
        ours, theirs = actions[PRIMARY][ts], actions["engine"][ts]
        if ours != "accepted" and theirs != "accepted":
            continue
        group = (
            "both" if ours == theirs else "learned_only" if ours == "accepted" else "engine_only"
        )
        cell = cells[group]
        cell["issues"] += 1
        for arm, action, sign in ((PRIMARY, ours, 1), ("engine", theirs, -1)):
            if action == "accepted":
                order = sample[arm]
                cell["gp_difference"] += sign * order["realized_matched_gp"]
                cell["minute_difference"] += sign * order["occupied_minutes"]
            else:
                cell["other_account_skipped_" + action] += 1
    for cell in cells.values():
        # The native average rate is the hurdle on every marginal occupied minute.
        cell["rate_numerator"] = (
            engine_minutes * cell["gp_difference"] - engine_gp * cell["minute_difference"]
        )
        cell["contribution_gp_per_hour"] = (
            60 * cell["rate_numerator"] / (engine_minutes * model_minutes)
        )
    if (
        sum(c["rate_numerator"] for c in cells.values())
        != engine_minutes * learned["gain_at_cost_gp"] - engine_gp * model_minutes
    ):
        raise ValueError("Funded-rate decomposition fails reconciliation")
    return dict(cells)


def summarize(samples):
    out, actions = {}, {}
    for a in ARMS:
        orders = [s[a] for s in samples]
        account = bank.fund(orders)
        actions[a] = {
            event["ts"]: event["event"]
            for event in account.pop("ledger")
            if event["event"] != "released"
        }
        out[a] = {
            "one_account": account,
            "independent": replay.stats(orders, 2, exact_minutes=True),
        }
    return out, funded_difference(samples, out, actions)


def evaluate(market, csv, clock_file, reference):
    manifest, menus = all_menus(csv, clock_file)
    recorded = json.loads((reference / "choices.json").read_bytes())
    prior = json.loads((reference / "economics.json").read_bytes())
    primary, clocks = bank.checked_clocks(prior, digest(reference / "choices.json"), False)
    if (
        digest(market) != MARKET_SHA
        or prior["source_sha256"] != MARKET_SHA
        or prior["clocks_sha256"] != manifest["manifest_sha256"]
        or prior["candidates_sha256"] != NATIVE_SHA
    ):
        raise ValueError("Expected registered development sources")
    tape = replay.ExecutionTape(market, menus)
    days = sorted({t // replay.DAY * replay.DAY for t in clocks})
    fitted = {d: fit(tape, menus, d) for d in days}
    frequency = replay.past_drop_rates(market, days)
    future = tape.known(tape.latest + 1)
    choices = {}
    for t in clocks:
        day = t // replay.DAY * replay.DAY
        menu = menus[t]
        reg, _ = fitted[day]
        top, wide = select(reg, menu)
        n, pooled, rates = frequency[day]
        if not n:
            raise ValueError("No common historical frequency baseline")

        menu_rates = {r["item_id"]: rates.get(r["item_id"], pooled) for r in menu}

        old = recorded[str(t)]
        if old["engine"] != menu[0]["item_id"] or old["frequency"] != max(
            (r["item_id"] for r in menu[:5]), key=menu_rates.__getitem__
        ):
            raise ValueError("Frozen native or frequency comparator differs")
        choices[t] = dict(
            engine=old["engine"],
            frequency=old["frequency"],
            learned_five=top["item_id"],
            learned_all=wide["item_id"],
            frequency_all=max(menu_rates, key=menu_rates.__getitem__),
            model=old["model"],
        )
    scenarios, pairs, contribution = {}, {}, {}
    for scenario in replay.SCENARIOS[:2]:
        samples = []
        for t in clocks:
            selected = set(choices[t].values())
            rows = [r for r in menus[t] if r["item_id"] in selected]
            outcomes, status = tape.outcomes(t, rows, scenario, future, tape.latest + 1)
            if status != "scored" or len(outcomes) != len(selected):
                raise ValueError("Registered decision cannot be graded")
            by_item = {o["item_id"]: o for o in outcomes}
            samples.append({a: by_item[i] for a, i in choices[t].items()})
        if scenario == replay.SCENARIOS[0] and any(
            primary[k] != v for k, v in replay.comparison(samples, 2).items()
        ):
            raise ValueError("Original primary comparison differs")
        scenarios[str(scenario[2])], contribution[str(scenario[2])] = summarize(samples)
        pairs[str(scenario[2])] = {
            a: replay.paired(samples, PRIMARY, a, 2) for a in ("engine", "frequency")
        }

    def change_days(arm):
        return sorted({replay.utc_date(t) for t, p in choices.items() if p[arm] != p["engine"]})

    criteria = {}
    for touch, arms in scenarios.items():
        learned = arms[PRIMARY]
        for baseline in ("engine", "frequency"):
            other = arms[baseline]
            criteria[f"{touch}_independent_vs_{baseline}"] = (
                learned["independent"]["matched_gp"] * other["independent"]["occupied_minutes"]
                > other["independent"]["matched_gp"] * learned["independent"]["occupied_minutes"]
            )
            criteria[f"{touch}_single_account_vs_{baseline}"] = (
                learned["one_account"]["gp_per_occupied_hour_at_cost"]
                > other["one_account"]["gp_per_occupied_hour_at_cost"]
            )
            if touch == "0.5":
                criteria[f"cash_only_vs_{baseline}"] = (
                    learned["one_account"]["gp_per_occupied_hour_at_zero"]
                    > other["one_account"]["gp_per_occupied_hour_at_zero"]
                )
    criteria["two_switch_dates"] = len(change_days(PRIMARY)) >= 2
    return {
        "market_sha256": MARKET_SHA,
        "candidates_sha256": NATIVE_SHA,
        "clocks_sha256": manifest["manifest_sha256"],
        "fits": {replay.utc_date(d): audit for d, (_, audit) in fitted.items()},
        "common_clocks": len(clocks),
        "choices": choices,
        "neutral_primary_picks_sha256": picks_digest({t: p[PRIMARY] for t, p in choices.items()}),
        "switch_dates": {a: change_days(a) for a in (PRIMARY, ALL)},
        "scenarios": scenarios,
        "paired_primary": pairs,
        "funded_difference_by_issue": contribution,
        "criteria": criteria,
        "development_gate": all(criteria.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("market", "candidates", "clocks", "reference", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    result = evaluate(args.market, args.candidates, args.clocks, args.reference)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
