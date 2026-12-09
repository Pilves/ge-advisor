"""Replay one frozen owner-quantity rerank on the funded November 19 development accounts."""

import argparse
import json
import math
import tempfile
from functools import cache, partial
from pathlib import Path

from threadpoolctl import threadpool_limits

from ml import feasible_menu_forward as valuation
from ml import native_candidates as native
from ml import native_forward_run as custody
from ml import native_pick_replay as replay
from ml import state_screen_forward as state
from ml.replay_session_engine import run as replay_engine
from ml.snapshots import open_snapshot

DAY = state.FIT_DAY
ISSUES = range(DAY + 8 * 3600, DAY + 21 * 3600, 3600)
TERMINAL = ISSUES[-1] + 7200
ARMS = ("engine", "frequency", "quantity")
PROTOCOL_SHA = "0fab05d7b5cb18e71e414939f053a3a0b072ef5ffa76379e29c493fd9880a4b0"
TERMINAL_MARKER_SHA = "59be2b2ee3ce36e97e2cb3ba84da225874683cd2515fb8d9cb463ef41c9208f3"


def quantity_pick(menu, predict):
    """Score a funded menu at the decision clock, preserving native tie order and fallback."""
    if not 0 < len(menu) <= 5 or [r["rank"] for r in menu] != list(range(1, len(menu) + 1)):
        raise ValueError("Expected the ordered first five funded native alternatives")
    scores = []
    for r in menu:
        prediction = predict(r["ts"], r["item_id"], r["ask"], r["qty"]) if predict else None
        fraction = prediction["model"] if prediction is not None else None
        score = None
        if fraction is not None:
            if not (0 <= fraction <= 1 and math.isfinite(r["rank_ep"]) and r["rank_ep"] >= 0):
                raise ValueError("Invalid owner fraction or native expected GP")
            score = math.floor(r["rank_ep"] * (1 + fraction) / 2 + 0.5)
        scores.append({"rank": r["rank"], "fraction": fraction, "adjusted_gp": score})
    complete = all(s["adjusted_gp"] is not None for s in scores)
    winner = max(scores, key=lambda s: s["adjusted_gp"]) if complete else scores[0]
    return menu[winner["rank"] - 1], {"supported": complete, "scores": scores}


def terms(row):
    return {k: row[k] for k in ("rank", *native.TERMS)}


def account_paths(market, catalogues, reference, menus, fit, frequency, scratch):
    accounts = {(t, a): state.PaperAccount(f"paper-{t}-{a}") for t in state.TOUCHES for a in ARMS}
    tape = replay.ExecutionTape(market, {ISSUES[0]: []})
    cutoff = tape.latest + 1
    known = tape.known(cutoff)
    if any(t not in known for t in range(ISSUES[0], TERMINAL, 300)) or not frequency[0]:
        raise ValueError("Missing registered settlement receipts or dated frequency comparator")
    verified = {}
    with open_snapshot(market, market_only=True) as public:
        predict = cache(partial(fit.predict, public)) if fit is not None else None

        def process(row, ranked, params, ctx):
            ts = row["ts"]
            neutral = native.alternatives(row, ranked, params, ctx, 5)
            prior = reference[ts]
            if (
                row["status"] not in ("order", "abstained")
                or any(row[k] != prior[k] for k in row)
                or [terms(r) for r in neutral] != [terms(r) for r in menus.get(ts, [])]
            ):
                raise ValueError(f"Native clock or first-five terms changed at {ts}")
            verified[ts] = len(neutral)
            menu_cache, selected = {}, {}
            for (touch, arm), account in accounts.items():
                account.release(ts, known)
                entry = {
                    "ts": ts,
                    "cash_gp": account.cash,
                    "inventory_at_cost_gp": sum(h["cost_gp"] for h in account.stock.values()),
                }
                account.decisions.append(entry)
                if account.pending is not None:
                    entry["action"] = "busy"
                    continue
                menu = account.menu(ctx, params, neutral, scratch, menu_cache)
                if not menu:
                    entry["action"] = "abstain"
                    continue
                if arm == "quantity":
                    chosen, entry["forecast"] = quantity_pick(menu, predict)
                else:
                    chosen = state.choose(arm, menu, None, frequency)
                entry.update(action="accepted", menu=[terms(r) for r in menu], choice=terms(chosen))
                selected[touch, arm] = chosen
            if not selected:
                return
            # Every arm has issued before the matcher can see this hour's exits.
            future = replay.ExecutionTape(market, {ts: list(selected.values())})
            for (touch, arm), chosen in selected.items():
                fills, status = future.outcomes(ts, [chosen], (30, 2, touch), known, cutoff)
                if status != "scored" or len(fills) != 1 or fills[0]["label_available_at"] is None:
                    raise ValueError(f"Incomplete registered settlement at {ts}")
                accounts[touch, arm].accept(chosen, fills[0])

        rows = replay_engine(ISSUES, market, catalogues, scratch, on_screen=process)
    if [r["ts"] for r in rows] != list(ISSUES) or list(verified) != list(ISSUES):
        raise ValueError("Missing or unordered native issue clocks")
    paths = {}
    for touch in state.TOUCHES:
        paths[touch] = {}
        for arm in ARMS:
            paper = accounts[touch, arm]
            path = paper.finish()
            path["uncertain_active_buckets"] = sum(
                o["uncertain_active_buckets"] for o in paper.orders
            )
            paths[touch][arm] = path
    return paths, verified


def decision_trace(decisions):
    """Retain paper ticket terms and the model's departures from its own funded native choice."""
    trace = []
    for d in decisions:
        entry = {"ts": d["ts"], "action": d["action"]}
        if d["action"] == "accepted":
            entry["choice"] = d["choice"]
            if "forecast" in d and d["choice"]["rank"] > 1:
                entry["own_native"] = d["menu"][0]
                adjusted = d["forecast"]["scores"]
                entry["compared_forecasts"] = [adjusted[0], adjusted[d["choice"]["rank"] - 1]]
        trace.append(entry)
    return trace


def evaluate(paths, closing_market, captured):
    held = {i for arms in paths.values() for p in arms.values() for i in p["account"]["inventory"]}
    tape = replay.ExecutionTape(closing_market, {TERMINAL: [{"item_id": i} for i in sorted(held)]})
    known = tape.known(captured)
    closing = {t: known.get(t) for t in range(TERMINAL, TERMINAL + 1800, 300)}
    if None in closing.values():
        raise ValueError("Missing public receipt for the common terminal sale")
    scenarios = {}
    for touch, arms in paths.items():
        summaries, comparisons = {}, {}
        for arm, path in arms.items():
            a = path["account"]
            decisions = path["decisions"]
            settled = [r for r in a["ledger"] if r["event"] == "released"]
            quoted = {d["ts"]: d["choice"]["qty"] for d in decisions if d["action"] == "accepted"}
            liquidation = valuation.liquidation(a, tape, known, terminal=TERMINAL)
            liquidation["ending_cash_gp"] = a["ending_cash_gp"] + liquidation["net_proceeds_gp"]
            liquidation["remaining_units"] = sum(liquidation["unpriced_units_by_item"].values())
            summaries[arm] = {
                **{k: v for k, v in a.items() if k not in ("ledger", "days_by_issue", "busy")},
                "busy": path["status"].get("busy", 0),
                "abstain": path["status"].get("abstain", 0),
                "uncertain_active_buckets": path["uncertain_active_buckets"],
                "wealth_at_cost_gp": a["ending_cash_gp"] + a["inventory_at_cost_gp"],
                "placed_units": sum(quoted.values()),
                "bought_units": sum(r["purchased_units"] for r in settled),
                "ask_units": sum(r["sold_at_ask"] for r in settled),
                "exit_units": sum(r["liquidated"] for r in settled),
                "residual_units": sum(r["retained_units"] for r in settled),
                "partial_bids": sum(0 < r["purchased_units"] < quoted[r["issue"]] for r in settled),
                "non_native_choices": sum(
                    d["choice"]["rank"] > 1 for d in decisions if d["action"] == "accepted"
                ),
                "late_releases": len(path["release_receipt_lag"]),
                "liquidation": liquidation,
                "decisions": decision_trace(decisions),
            }
            if arm == "quantity":
                flags = [d["forecast"]["supported"] for d in decisions if "forecast" in d]
                summaries[arm].update(supported_menus=sum(flags), fallback_menus=flags.count(False))
        candidate = summaries["quantity"]
        for control in ("engine", "frequency"):
            base = summaries[control]
            rates = [a["gp_per_occupied_hour_at_cost"] for a in (candidate, base)]
            comparisons[control] = {
                "rate_difference_gp_per_occupied_hour": rates[0] - rates[1]
                if None not in rates
                else None,
                "wealth_at_cost_difference_gp": candidate["wealth_at_cost_gp"]
                - base["wealth_at_cost_gp"],
                "cash_difference_gp": candidate["ending_cash_gp"] - base["ending_cash_gp"],
                "post_liquidation_cash_difference_gp": candidate["liquidation"]["ending_cash_gp"]
                - base["liquidation"]["ending_cash_gp"],
                "shared_inventory_price_difference_bounds_gp": valuation.wealth_stress(
                    arms["quantity"]["account"], arms[control]["account"]
                ),
            }
        passed = candidate["non_native_choices"] > 0 and all(
            p["rate_difference_gp_per_occupied_hour"] is not None
            and p["rate_difference_gp_per_occupied_hour"] > 0
            and p["wealth_at_cost_difference_gp"] > 0
            and p["post_liquidation_cash_difference_gp"] > 0
            for p in comparisons.values()
        )
        scenarios[str(touch)] = {"arms": summaries, "comparisons": comparisons, "passed": passed}
    return {
        "terminal_receipts": closing,
        "scenarios": scenarios,
        "development_gate_passed": all(s["passed"] for s in scenarios.values()),
    }


def run(early, candidates, manifest_file, source_root, terminal_dir, scratch_root):
    from ml.owner_quantity_study import TEST_START, fit_early

    custody.check_file(manifest_file, custody.BASELINE_SHA256)
    manifest, menus = replay.load_menus(candidates, manifest_file)
    reference = {c["ts"]: c for c in manifest["clocks"]}
    paths = {key: source_root / key for key in (*manifest["catalogues"], manifest["market"])}
    for key, path in paths.items():
        custody.check_file(path, manifest["source_sha256"][key])
    custody.check_file(terminal_dir / "source.json", TERMINAL_MARKER_SHA)
    marker = custody.read_json(terminal_dir / "source.json")
    closing_market = terminal_dir / "full.db"
    custody.check_file(closing_market, marker["source_market_sha256"])
    if not ISSUES[0] - 3600 < TEST_START <= ISSUES[0]:
        raise ValueError("First studied clock must match the frozen owner embargo")
    market = paths[manifest["market"]]
    catalogues = [paths[c] for c in manifest["catalogues"]]
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory(dir=scratch_root) as tmp:
        fitted = fit_early(early)
        frequency = replay.past_drop_rates(market, [DAY])[DAY]
        funded, verified = account_paths(
            market, catalogues, reference, menus, fitted, frequency, Path(tmp)
        )
        result = evaluate(funded, closing_market, marker["archived_at"])
    return {
        "study": "owner_quantity_funded_development_20261119",
        "protocol_sha256": PROTOCOL_SHA,
        "decision_clock_ids": list(ISSUES),
        "first_eligible_second": TEST_START,
        "verified_original_neutral_offers": sum(verified.values()),
        "frequency_training_rows": frequency[0],
        "training": fitted.diagnostics,
        "inputs": {
            "native_clock_manifest_sha256": manifest["manifest_sha256"],
            "native_candidates_sha256": manifest["candidates_sha256"],
            "public_and_early_source_digests": manifest["source_sha256"],
            "terminal_market_sha256": marker["source_market_sha256"],
            "terminal_marker_sha256": TERMINAL_MARKER_SHA,
        },
        **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("early", "candidates", "manifest_file", "source_root", "terminal_dir", "scratch"):
        parser.add_argument(name, type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(
        args.early,
        args.candidates,
        args.manifest_file,
        args.source_root,
        args.terminal_dir,
        args.scratch,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
