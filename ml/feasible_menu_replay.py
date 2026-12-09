"""Choose a fully fundable quote on each evolving paper account before simulating its trade."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ml import native_bankroll as bank
from ml import native_menu_learning as learning
from ml import native_pick_replay as replay
from ml.selloff_trial import digest


def account_path(menus, choose, settle, *, first_only=False, capital=2_500_000):
    """Select from dated feasible quotes, then request the chosen order’s outcome."""
    cash = capital
    pending = None
    debits = defaultdict(list)
    executed, decisions = [], []
    retained = 0

    def release(o):
        nonlocal cash, retained
        cash += o["qty"] * o["bid"] + o["net_cash_flow_gp"]
        retained += o["inventory"] * o["bid"]
        group = bank.optional_int(o.get("buy_limit_group"))
        key = ("item", o["item_id"]) if group is None else ("group", group)
        if o["bought"]:
            expires = o["ts"] + min(30, o["occupied_minutes"]) * 60 + 4 * 3600
            debits[key].append((expires, o["bought"]))

    for ts, menu in sorted(menus.items()):
        if pending and pending["ts"] + 60 * pending["occupied_minutes"] <= ts:
            release(pending)
            pending = None
        decision = {"ts": ts, "liquid_gp": cash, "retained_at_cost_gp": retained}
        decisions.append(decision)
        if pending:
            decision["action"] = "busy"
            continue
        if not menu:
            decision["action"] = "no_menu"
            continue
        if [r["rank"] for r in menu] != list(range(1, len(menu) + 1)):
            raise ValueError("Expected the complete native menu in original order")
        feasible = []
        for r in menu:
            group = bank.optional_int(r.get("buy_limit_group"))
            key = ("item", r["item_id"]) if group is None else ("group", group)
            cap = bank.optional_int(r["buy_limit"])
            remaining = cap - sum(q for end, q in debits[key] if end > ts) if cap is not None else 0
            legal = r["qty"] <= remaining and 0 < r["qty"] and r["bid"] > 0
            affordable = r["qty"] * r["bid"] <= cash
            if r["rank"] == 1:
                decision["first_status"] = (
                    "cash" if not affordable else "limit" if not legal else "feasible"
                )
            if legal and affordable:
                feasible.append(r)
        decision["feasible_count"] = len(feasible)
        decision["first_feasible_rank"] = feasible[0]["rank"] if feasible else None
        if first_only and decision["first_status"] != "feasible":
            decision["action"] = decision["first_status"]
            continue
        if not feasible:
            decision["action"] = "no_feasible_quote"
            continue
        allowed = feasible[:1] if first_only else feasible
        selected = choose(ts, allowed)
        if not any(selected is r for r in allowed):
            raise ValueError("Selection must return a quote from the feasible set")
        raw = settle(ts, selected)
        if (
            any(raw[k] != selected[k] for k in ("item_id", "qty", "bid", "ask"))
            or raw["ts"] != ts
            or raw["status"] != "order"
        ):
            raise ValueError("Settlement differs from the selected quote")
        pending = raw
        cash -= raw["qty"] * raw["bid"]
        executed.append(raw)
        decision.update(action="accepted", rank=selected["rank"], item_id=selected["item_id"])
    if pending:
        release(pending)
    account = bank.fund(executed, capital=capital)
    if (
        account["accepted"] != len(executed)
        or account["ending_cash_gp"] != cash
        or account["inventory_at_cost_gp"] != retained
    ):
        raise ValueError("Rolling execution failed independent bankroll reconciliation")
    return {
        "one_account": account,
        "decisions": decisions,
        "status_counts": dict(Counter(d["action"] for d in decisions)),
    }


def ordinary(ts, eligible):
    return eligible[0]


def run(market, csv, clocks_file, reference):
    manifest, all_menus = learning.all_menus(csv, clocks_file)
    raw = json.loads((reference / "economics.json").read_bytes())
    saved = json.loads((reference / "choices.json").read_bytes())
    _, clocks = bank.checked_clocks(raw, digest(reference / "choices.json"), False)
    if digest(market) != learning.MARKET_SHA or raw["clocks_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("Unregistered replay sources")
    menus = {ts: all_menus[ts] for ts in clocks}
    tape = replay.ExecutionTape(market, all_menus)
    known = tape.known(tape.latest + 1)
    days = sorted({t // replay.DAY * replay.DAY for t in clocks})
    fitted = {d: learning.fit(tape, all_menus, d)[0] for d in days}
    rates = replay.past_drop_rates(market, days)

    def ml(ts, eligible):
        # Preserve the native order of the surviving quote and flow features.
        shortlist = eligible[:5]
        renumbered = [dict(r, rank=i + 1) for i, r in enumerate(shortlist)]
        best, _ = learning.select(fitted[ts // replay.DAY * replay.DAY], renumbered)
        return shortlist[best["rank"] - 1]

    def freq(ts, eligible):
        n, pooled, historical = rates[ts // replay.DAY * replay.DAY]
        if not n:
            raise ValueError("Missing dated frequency rule")
        return max(eligible[:5], key=lambda r: historical.get(r["item_id"], pooled))

    for ts, menu in menus.items():
        if (
            menu[0]["item_id"] != saved[str(ts)]["engine"]
            or freq(ts, menu)["item_id"] != saved[str(ts)]["frequency"]
        ):
            raise ValueError("Frozen comparators differ")
    # Confirm the frozen model's neutral choices before allowing account paths to diverge.
    independent_file = (
        Path(__file__).resolve().parents[1] / "research/r35/native-menu-learning.json"
    )
    published = json.loads(independent_file.read_bytes())
    neutral = {ts: ml(ts, menu)["item_id"] for ts, menu in menus.items()}
    if learning.picks_digest(neutral) != published["neutral_primary_picks_sha256"]:
        raise ValueError("Neutral trained choices changed")
    scenarios = {}
    for scenario in replay.SCENARIOS[:2]:
        outcomes = {}

        def settle(ts, row, scenario=scenario, outcomes=outcomes):
            key = (ts, row["item_id"])
            if key not in outcomes:
                orders, status = tape.outcomes(ts, [row], scenario, known, tape.latest + 1)
                if status != "scored" or len(orders) != 1:
                    raise ValueError("Registered ticket could not settle")
                outcomes[key] = orders[0]
            return outcomes[key]

        paths = {
            arm: account_path(menus, select, settle, first_only=arm == "engine_wait")
            for arm, select in (
                ("engine_wait", ordinary),
                ("engine_feasible", ordinary),
                ("ml_feasible", ml),
                ("frequency_feasible", freq),
            )
        }
        expected = published["scenarios"][str(scenario[2])]["engine"]["one_account"]
        wait = paths["engine_wait"]
        for k in (
            "ending_cash_gp",
            "inventory_at_cost_gp",
            "gain_at_cost_gp",
            "occupied_minutes",
            "accepted",
        ):
            if wait["one_account"][k] != expected[k]:
                raise ValueError("Rank-one-or-wait differs from registered path")
        if scenario == replay.SCENARIOS[0]:
            skips = [d for d in wait["decisions"] if d["action"] in ("cash", "limit")]
            if (
                len(skips) != 25
                or sum(d["feasible_count"] > 0 for d in skips) != 25
                or sum(d["first_feasible_rank"] <= 5 for d in skips) != 19
            ):
                raise ValueError("Independent eligibility audits differ")
        scenarios[str(scenario[2])] = paths
    criteria = {}
    for touch, paths in scenarios.items():
        ml_account = paths["ml_feasible"]["one_account"]
        for control in ("engine_feasible", "frequency_feasible"):
            for key in ("gp_per_occupied_hour_at_cost", "gp_per_occupied_hour_at_zero"):
                criteria[f"{touch}_{control}_{key}"] = (
                    ml_account[key] > paths[control]["one_account"][key]
                )
        criteria[f"{touch}_profitable_dates"] = all(
            ml_account["days_by_issue"].get(replay.utc_date(d), {}).get("gain_at_cost_gp", 0) > 0
            for d in days
        )
        # Compare rankings on the ML account's own feasible menu.
        switches = {
            replay.utc_date(d["ts"])
            for d in paths["ml_feasible"]["decisions"]
            if d["action"] == "accepted" and d["rank"] != d["first_feasible_rank"]
        }
        criteria[f"{touch}_two_changed_dates"] = len(switches) >= 2
    return {
        "market_sha256": learning.MARKET_SHA,
        "candidate_sha256": learning.NATIVE_SHA,
        "clocks_sha256": manifest["manifest_sha256"],
        "common_clocks": len(clocks),
        "scenarios": scenarios,
        "criteria": criteria,
        "development_gate": all(criteria.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("market", "candidates", "clocks", "reference", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    report = run(args.market, args.candidates, args.clocks, args.reference)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
