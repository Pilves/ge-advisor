"""Grade the registered warm one-slot policy on untouched hourly native screens."""

import argparse
import json
import pickle
import tempfile
import time
from pathlib import Path

from threadpoolctl import threadpool_limits

from ml import feasible_menu_forward as funded
from ml import native_candidates as native
from ml import native_forward_run as custody
from ml import native_menu_learning as learning
from ml import native_pick_replay as replay
from ml import native_vintages as archive_tools
from ml import slot_targets
from ml import state_screen_forward as state
from ml.replay_session_engine import run as replay_engine

START = archive_tools.FIRST_ISSUE + 3 * replay.HOUR
ISSUES = range(START, funded.END, replay.HOUR)
CONTROLS = ("engine", "frequency", "cold")
ARMS = (*CONTROLS, "warm")
LARGE_CAPITAL = 100_000_000
LARGE_PROTOCOL = "7f67f6be4a6a7d8669e2ddb228cac84caaa735a481f5d28fb0a5d83425db0778"
WEIGHTS = {
    "warm.pkl": "3183f9f2d500c3e7f02249500c877223a26dd472d1e88ea720c1859f71955191",
    "cold-frequency.pkl": "5718672098f30dc8cba54014ccf37978205c7f1217b3d3e5aac3fe12ee9c56aa",
}


def releasable(order, ts, receipts):
    if order is None:
        return False
    release = order["ts"] + 60 * order["occupied_minutes"]
    return release <= ts and all(
        receipts[bucket] < ts for bucket in range(order["ts"] + 300, release, 300)
    )


def weights(directory):
    for name, sha in WEIGHTS.items():
        custody.check_file(directory / name, sha)
    with (directory / "cold-frequency.pkl").open("rb") as src:
        cold, _, _ = pickle.load(src)
    with (directory / "warm.pkl").open("rb") as src:
        warm = pickle.load(src)
    return {"cold": cold[state.FIT_DAY], "warm": warm[state.FIT_DAY]}


def terminal_sale(account, orders, tape, known):
    # The one-slot rule gives every order an exclusive slot. At most the last order can
    # still be tying it up. Its occupancy also blocks the sale of earlier inventory.
    last = orders[-1] if orders else None
    blocked = {
        ts
        for ts in range(funded.TERMINAL, funded.TERMINAL + 1800, 300)
        if last and not releasable(last, ts, known)
    }
    sales = funded.liquidation(account, tape, known.keys() - blocked)
    sales["orders"] = [r for r in sales["orders"] if r["ts"] not in blocked]
    sales["additional_occupied_minutes"] = 5 * len(sales["orders"])
    sales["blocked_slot_buckets"] = sorted(blocked)
    return sales


def economics(accounts, terminal_tape, known):
    scenarios, gates, paths = {}, {}, {}
    for touch in state.TOUCHES:
        key = str(touch)
        arms = {a: accounts[touch, a].finish() for a in ARMS}
        paths[key] = arms
        summary = {}
        for name, path in arms.items():
            account = path["account"]
            sell = terminal_sale(account, accounts[touch, name].orders, terminal_tape, known)
            offers = slot_targets.released_tickets(account)
            summary[name] = {
                "rate": slot_targets.calendar_summary(offers, START, funded.TERMINAL),
                "elapsed_windows": slot_targets.elapsed_windows(offers, START, funded.TERMINAL),
                "terminal_sale": sell,
                "cash_after_sale": account["ending_cash_gp"] + sell["net_proceeds_gp"],
            }
        model = arms["warm"]["account"]
        comparisons = {}
        for name in CONTROLS:
            benchmark = arms[name]["account"]
            delta = funded.paired_rate(model, benchmark)
            delta["shared_recovery_bounds_gp"] = funded.wealth_stress(model, benchmark)
            gap = delta["difference_gp_per_hour"]
            gates[key, name, "occupied_rate"] = gap is not None and gap > 0
            gates[key, name, "total_gain"] = model["gain_at_cost_gp"] > benchmark["gain_at_cost_gp"]
            gates[key, name, "cash_after_sale"] = (
                summary["warm"]["cash_after_sale"] > summary[name]["cash_after_sale"]
            )
            if touch == 0.5:
                gates[key, name, "day_block"] = gap is not None and gap > 2 * delta["day_block_se"]
                gates[key, name, "worst_shared_recovery"] = (
                    delta["shared_recovery_bounds_gp"][0] > 0
                )
            comparisons[name] = delta
        if touch == 0.5:
            changes = {
                replay.utc_date(d["ts"])
                for d in arms["warm"]["decisions"]
                if d.get("chosen_rank", 0) > 1
            }
            gates[key, "warm", "active_on_four_dates"] = len(changes) >= 4
        scenarios[key] = {"arms": summary, "comparisons": comparisons}
    return {
        "decision": "owner_validation_only" if all(gates.values()) else "missed",
        "criteria": {"/".join(k): val for k, val in gates.items()},
        "scenarios": scenarios,
        "paths": paths,
    }


def grade(market, catalogues, available, captured, models, scratch, *, opening_cash=state.CAPITAL):
    tape = replay.ExecutionTape(market, {START: []})
    cutoff = min(captured, tape.latest) + 1
    known = tape.known(cutoff)
    rates = replay.past_drop_rates(market, funded.DAYS)
    missing = [t for t in range(START, funded.TERMINAL + 1800, 300) if t not in known]
    coverage = {
        "scheduled_issues": len(ISSUES),
        "calendar_hours": (funded.TERMINAL - START) // 3600,
        "missing_buckets": missing,
        "frequency_training_counts": {t: r[0] for t, r in rates.items()},
    }
    if missing or any(not rates[t][0] for t in funded.DAYS):
        return {**coverage, "decision": "incomplete", "reason": "Global tape or frequency coverage"}
    accounts = {
        (k, a): state.PaperAccount(f"warm-{k}-{a}", opening_cash=opening_cash)
        for k in state.TOUCHES
        for a in ARMS
    }

    def process(row, ranked, params, ctx):
        ts = row["ts"]
        if row["status"] not in ("order", "abstained"):
            return
        neutral = native.alternatives(row, ranked, params, ctx, 5)
        selected, cache = {}, {}
        for (touch, arm), account in accounts.items():
            if releasable(account.pending, ts, known):
                account.release(ts, known)
            decision = {
                "ts": ts,
                "cash_gp": account.cash,
                "stock_cost_gp": sum(s["cost_gp"] for s in account.stock.values()),
            }
            account.decisions.append(decision)
            if account.pending is not None:
                decision["action"] = "busy"
                continue
            menu = account.menu(ctx, params, neutral, scratch, cache)
            if not menu:
                decision["action"] = "abstain"
                continue
            if arm in models:
                offer, _ = learning.select(models[arm], menu)
            else:
                offer = state.choose(arm, menu, None, rates[ts - ts % replay.DAY])
            selected[touch, arm] = offer
            decision.update(
                action="accepted",
                chosen_rank=offer["rank"],
                choice={k: offer[k] for k in native.TERMS},
                menu=[{k: r[k] for k in native.TERMS} for r in menu],
            )
        if selected:
            unique = {r["item_id"]: r for r in selected.values()}
            receipt_tape = replay.ExecutionTape(market, {ts: list(unique.values())})
            for (touch, arm), offer in selected.items():
                orders, status = receipt_tape.outcomes(ts, [offer], (30, 2, touch), known, cutoff)
                if (
                    status != "scored"
                    or len(orders) != 1
                    or orders[0]["label_available_at"] is None
                ):
                    raise ValueError("Missing submitted-order execution")
                accounts[touch, arm].accept(offer, orders[0])

    rows = replay_engine(
        ISSUES,
        market,
        catalogues,
        scratch,
        on_screen=process,
        include_market_catalogue=False,
        catalogue_available_at=available,
    )
    if [r["ts"] for r in rows] != list(ISSUES):
        raise ValueError("Missing scheduled decisions")
    invalid = [r for r in rows if r["status"] not in ("order", "abstained")]
    if invalid:
        return {**coverage, "decision": "incomplete", "unsupported_issues": invalid}
    for account in accounts.values():
        account.release(2**62, {}, record=False)
    items = {i for account in accounts.values() for i in account.stock}
    terminal = replay.ExecutionTape(market, {funded.TERMINAL: [{"item_id": i} for i in items]})
    return {**coverage, "native_issues": rows, **economics(accounts, terminal, known)}


def run(archive, baseline, source_root, models_dir, output, *, opening_cash=state.CAPITAL):
    if time.time() < archive_tools.STOP:
        raise ValueError("Grading awaits the November 27 terminal capture")
    market, catalogues, available, spec = custody.inputs(archive, baseline, source_root)
    models = weights(models_dir)
    spec["weight_sha256"] = WEIGHTS
    if opening_cash != state.CAPITAL:
        if opening_cash != LARGE_CAPITAL:
            raise ValueError("Expected one of the two registered opening balances")
        protocol = (
            Path(__file__).resolve().parents[1] / "research/r35/one-slot-100m-forward-protocol.md"
        )
        custody.check_file(protocol, LARGE_PROTOCOL)
        spec.update(opening_cash_gp=opening_cash, protocol_sha256=LARGE_PROTOCOL)
    if output.exists():
        old = custody.read_json(output / "run.json")
        if old["inputs"] != spec:
            raise ValueError("Completed result has different inputs")
        custody.check_file(output / "economics.json", old["economics_sha256"])
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp, threadpool_limits(limits=1):
        scratch = Path(temp)
        captured = custody.read_json(archive / "outcome/source.json")["outcome_archived_at"]
        result = grade(
            market, catalogues, available, captured, models, scratch, opening_cash=opening_cash
        )
        for filename, sha in spec["source_sha256"].items():
            custody.check_file(Path(filename), sha)
        custody.check_file(archive / "outcome/source.json", spec["outcome_marker_sha256"])
        fresh = scratch / "result"
        fresh.mkdir()
        archive_tools.save_json(fresh / "economics.json", result)
        archive_tools.save_json(
            fresh / "run.json",
            {"inputs": spec, "economics_sha256": archive_tools.file_hash(fresh / "economics.json")},
        )
        fresh.rename(output)
        archive_tools.sync_dir(output.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "baseline", "source-root", "models-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--opening-cash", type=int, choices=(state.CAPITAL, LARGE_CAPITAL), default=state.CAPITAL
    )
    args = parser.parse_args()
    try:
        run(
            args.archive,
            args.baseline,
            args.source_root,
            args.models_dir,
            args.output,
            opening_cash=args.opening_cash,
        )
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"Warm forward evaluation unavailable: {exc}\n")
    print(json.dumps({"result": str(args.output)}))
