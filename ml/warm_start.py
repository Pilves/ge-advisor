"""Evaluate training-only historical market menus against later, dated native session picks."""

import argparse
import csv
import json
import math
import statistics
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ge_advisor.engine.tax import net_proceeds
from ge_advisor.reference_data import load_tax_exempt
from ml import feasible_menu_forward as terminal_sale
from ml import native_candidates as native
from ml import native_forward_run as custody
from ml import native_menu_learning as learning
from ml import native_pick_replay as replay
from ml import slot_targets
from ml import state_screen_forward as state
from ml.replay_session_engine import run as replay_engine
from ml.selloff_execution import BUCKET_S, Bar
from ml.selloff_trial import digest

HOUR = replay.HOUR
PROTOCOL_SHA = "714968c718e48e7ffb41218c3bcaf5d9038534e2bda59282a1185fffd05e8d81"
MARKET_SHA = "0a91565809ba085e96b3a5e7cd0204555daf9fad6075843910860a0df344f7dd"
MAP_SHA = "42cd64a8130cb5bf27a73b2a4b1c383fb8ffde774473b4236beb872426dd75e9"
START = int(datetime(2026, 11, 10, tzinfo=UTC).timestamp())
END = int(datetime(2026, 11, 17, tzinfo=UTC).timestamp())
CUT = END + 22 * HOUR
FITS = (END + 24 * HOUR, END + 48 * HOUR)
OVERLAP = range(END + 10 * HOUR, END + 20 * HOUR, HOUR)


def load_proxy(folder, *, check):
    manifest = json.loads((folder / "native-clocks.json").read_bytes())
    data = folder / "native-candidates.csv"
    if (
        manifest["artifact_kind"]
        != ("proxy_quote_fidelity_only" if check else "synthetic_training_only")
        or manifest["source_market_sha256"] != MARKET_SHA
        or manifest["catalogue_sha256"] != MAP_SHA
        or manifest["catalogue_actual_receipt"] != END + 9 * HOUR + 27 * 60 + 19
        or manifest["actual_receipt_strict_cutoff"] != CUT
        or manifest["baseline_lags_sec"] != {"5m": 315, "1h": 4200}
        or manifest["latest_policy"] != "empty"
        or manifest["protocol_sha256"] != PROTOCOL_SHA
        or manifest["top_k"] is not None
        or manifest["candidates_sha256"] != digest(data)
    ):
        raise ValueError("Historical generator provenance mismatch")
    frame = pd.read_csv(data)
    if list(frame.columns) != native.COLUMNS:
        raise ValueError("Expected the original native menu columns")
    menus = {int(t): g.to_dict("records") for t, g in frame.groupby("ts", sort=False)}
    clocks = [r["ts"] for r in manifest["clocks"]]
    if clocks != sorted(set(clocks)) or set(menus) - set(clocks):
        raise ValueError("Duplicate, out-of-order or undeclared historical issue")
    if check and clocks != list(OVERLAP):
        raise ValueError("Expected ten fixed overlap hours")
    exempt = load_tax_exempt()
    for row in manifest["clocks"]:
        t = row["ts"]
        if t % HOUR or row.get("latest_rows") != 0:
            raise ValueError("Invalid historical issue or nonempty latest-price snapshot")
        m = menus.get(t, [])
        if (
            len(m) != row["exported"]
            or (row["status"] == "order") != bool(m)
            or [q["rank"] for q in m] != list(range(1, len(m) + 1))
            or len({q["item_id"] for q in m}) != len(m)
            or any(
                q["bid"] <= 0
                or not q["bid"] < q["ask"]
                or not 0 < q["qty"] <= q["limit_remaining"]
                or q["qty"] * q["bid"] > 2_500_000
                or q["unit_profit"] != net_proceeds(q["ask"], q["item_id"] in exempt) - q["bid"]
                or not all(map(math.isfinite, learning.design(q)))
                for q in m
            )
        ):
            raise ValueError("Incomplete, non-fundable or invalid historical menu")
        if not check and (
            row["actual_trail_last_receipt"] >= CUT
            or row["actual_target_last_receipt"] >= CUT
            or row["input_bar_count"] != 12
            or row["label_bar_count"] != 24
        ):
            raise ValueError("Unsupported reconstructed training clock")
    if not check:
        menus = {t: m for t, m in menus.items() if START <= t < END}
    return manifest, menus


def overlap_summary(proxy, original):
    totals = Counter()
    counts = []
    for t in OVERLAP:
        left, right = proxy.get(t, [])[:5], original.get(t, [])[:5]
        totals["original_five_clocks"] += len(right) == 5
        totals["proxy_five_clocks"] += len(left) == 5
        if len(left) != 5 or len(right) != 5:
            continue
        totals["paired_clocks"] += 1
        a = {o["item_id"]: o for o in left}
        b = {o["item_id"]: o for o in right}
        common = a.keys() & b.keys()
        counts.append(len(common))
        for i in common:
            equal = (a[i]["bid"], a[i]["ask"]) == (b[i]["bid"], b[i]["ask"])
            totals["matched_pairs"] += 1
            totals["same_bid_and_ask"] += equal
            totals["same_size"] += a[i]["qty"] == b[i]["qty"]
            totals["same_complete_ticket"] += equal and a[i]["qty"] == b[i]["qty"]
    out = dict(totals)
    out["common_counts"] = counts
    out["median_common"] = statistics.median(counts) if counts else None
    out["passed"] = bool(
        totals["paired_clocks"] >= 6
        and out["median_common"] >= 3
        and totals["matched_pairs"]
        and 2 * totals["same_bid_and_ask"] >= totals["matched_pairs"]
    )
    return out


class TrainingTape:
    """Use fit-known history for proxy orders and genuine issue receipts for ordinary orders."""

    def __init__(self, proxy, observed, market):
        if proxy.keys() & observed.keys() or any(not START <= t < END for t in proxy):
            raise ValueError("Training cohorts must be disjoint, with proxy issues dated Nov 10–16")
        self.last_known = {}
        self.queue_receipts = {}
        self.outcome_receipts = {}
        self.proxy_labels = {}
        # Retain only the ticket outcomes between fits. Building one day of price bars at a time
        # keeps the costs of a week of full cross-sections bounded on a shared production host.
        for day in sorted({t // 86400 for t in proxy}):
            daily = {t: m for t, m in proxy.items() if t // 86400 == day}
            tape = replay.ExecutionTape(market, daily)
            known = tape.known(CUT)
            for t, menu in daily.items():
                history = range(t - 3900, t - 300, BUCKET_S)
                target = range(t, t + 2 * HOUR, BUCKET_S)
                if t + 2 * HOUR >= CUT or any(u not in known for u in (*history, *target)):
                    raise ValueError(
                        "Proxy execution lacks the required fit-known five-minute tape"
                    )
                for order in menu:
                    i = order["item_id"]
                    tape.trails[t, i] = [tape.bars.get((i, u), Bar()) for u in history]
                labels, status = tape.outcomes(t, menu, replay.SCENARIOS[0], known, CUT)
                if (
                    status != "scored"
                    or not labels
                    or any(
                        not o["label_available_at"] or o["label_available_at"] >= CUT
                        for o in labels
                    )
                ):
                    raise ValueError("Proxy outcome had a late actual receipt")
                self.proxy_labels[t] = labels
                self.queue_receipts[t] = max(known[u] for u in history)
                self.outcome_receipts[t] = max(known[u] for u in target)
                self.last_known[t] = max(self.queue_receipts[t], self.outcome_receipts[t])
        self.real = replay.ExecutionTape(market, observed)

    def known(self, cutoff):
        return self.real.known(cutoff)

    def outcomes(self, t, menu, scenario, arrived, cutoff):
        if t in self.proxy_labels:
            if tuple(scenario) != replay.SCENARIOS[0] or cutoff < CUT:
                raise ValueError("Unsupported historical training scenario or cutoff")
            return self.proxy_labels[t], "scored"
        return self.real.outcomes(t, menu, scenario, arrived, cutoff)


def fit_days(proxy, observed, market, label_audit, clocks):
    dates = sorted({replay.utc_date(t) for t in proxy})
    tickets = sum(map(len, proxy.values()))
    if len(dates) < 4 or tickets < 500:
        raise ValueError("Insufficient historical dates or orders for the registered fit")
    tape = TrainingTape(proxy, observed, market)
    reference = {r["ts"]: r for r in clocks}
    if any(
        tape.queue_receipts[t] != reference[t]["actual_trail_last_receipt"]
        or tape.outcome_receipts[t] != reference[t]["actual_target_last_receipt"]
        for t in proxy
    ):
        raise ValueError("Market receipts disagree with the generator's independent clock audit")
    with label_audit.open("w", newline="") as out:
        fields = (
            "ts",
            "item_id",
            "bid",
            "ask",
            "qty",
            "bought",
            "sold_at_ask",
            "liquidated",
            "inventory",
            "realized_matched_gp",
            "net_cash_flow_gp",
            "occupied_minutes",
            "label_available_at",
        )
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for t in sorted(tape.proxy_labels):
            writer.writerows(tape.proxy_labels[t])
    models, audits = {}, {}
    for d in FITS:
        models[d], audits[d] = learning.fit(tape, {**proxy, **observed}, d)
        if models[d] is None:
            raise ValueError("Required model was unavailable")
    return models, {
        "proxy_dates": dates,
        "proxy_tickets": tickets,
        "proxy_menus": len(proxy),
        "latest_actual_proxy_queue_or_outcome_receipt": max(tape.last_known.values()),
        "latest_actual_proxy_trail_receipt": max(tape.queue_receipts.values()),
        "latest_actual_proxy_label_receipt": max(tape.outcome_receipts.values()),
        "daily_fits": audits,
        "proxy_label_audit_sha256": digest(label_audit),
    }


def funded_paths(market, catalogues, menu_ref, observed, prior, warm, cold, rates, scratch):
    clocks = [r["ts"] for r in prior["clocks"]]
    if len(clocks) != 45 or min(clocks) != FITS[0] or max(clocks) != FITS[1] + 20 * HOUR:
        raise ValueError("Expected the original 45 historical issue clocks")
    initial = replay.ExecutionTape(market, {clocks[0]: []})
    cutoff = initial.latest + 1
    known = initial.known(cutoff)
    if any(t not in known for c in clocks for t in range(c, c + 7200, 300)):
        raise ValueError("Incomplete original public evaluation tape")
    arms = ("engine", "frequency", "learned_five", "warm")
    accounts = {(t, a): state.PaperAccount(f"warm-{t}-{a}") for t in state.TOUCHES for a in arms}
    quotes = 0

    def terms(r):
        return {k: int(r[k]) for k in native.TERMS}

    def process(row, ranked, params, ctx):
        nonlocal quotes
        t = row["ts"]
        day = t // 86400 * 86400
        source = menu_ref[t]
        full = native.alternatives(row, ranked, params, ctx, None)
        archived = observed.get(t, [])
        if (
            len(full) != len(archived)
            or any(source[k] != v for k, v in row.items())
            or any(
                learning.design(a) != learning.design(b) or any(a[k] != b[k] for k in native.TERMS)
                for a, b in zip(full, archived, strict=True)
            )
        ):
            raise ValueError("Original engine quote, rank or features changed")
        quotes += len(full)
        cache, selections = {}, {}
        for (touch, arm), account in accounts.items():
            account.release(t, known)
            entry = {
                "ts": t,
                "cash_gp": account.cash,
                "stock_cost_gp": sum(lot["cost_gp"] for lot in account.stock.values()),
            }
            account.decisions.append(entry)
            if account.pending is not None:
                entry["action"] = "busy"
                continue
            options = account.menu(ctx, params, full[:5], scratch, cache)
            if not options:
                entry["action"] = "abstain"
                continue
            model = warm[day] if arm == "warm" else cold[day]
            chosen = state.choose(arm, options, model, rates[day])
            selections[touch, arm] = chosen
            entry.update(
                action="accepted",
                menu=[terms(o) for o in options],
                choice=terms(chosen),
                chosen_rank=chosen["rank"],
            )
        if selections:
            tape = replay.ExecutionTape(market, {t: list(selections.values())})
            for key, o in selections.items():
                result, status = tape.outcomes(t, [o], (30, 2, key[0]), known, cutoff)
                if (
                    status != "scored"
                    or len(result) != 1
                    or result[0]["label_available_at"] is None
                ):
                    raise ValueError("Missing native ticket settlement")
                accounts[key].accept(o, result[0])

    rows = replay_engine(clocks, market, catalogues, scratch, on_screen=process)
    if [r["ts"] for r in rows] != clocks:
        raise ValueError("Native times differ")
    paths = {str(t): {a: accounts[t, a].finish() for a in arms} for t in state.TOUCHES}
    for touch, by_arm in paths.items():
        for arm, expected in prior["paths"][touch].items():
            current = by_arm[arm]
            # Normalize integer JSON inventory keys, while preserving every field and list order.
            if (
                json.loads(json.dumps(current["account"])) != expected["account"]
                or current["decisions"] != expected["decisions"]
            ):
                raise ValueError(
                    f"Cold comparison failed to reproduce the archived {touch} {arm} path"
                )
    return paths, quotes


def economics(paths, closing, captured, terminal):
    ids = sorted(
        {i for by_arm in paths.values() for p in by_arm.values() for i in p["account"]["inventory"]}
    )
    tape = replay.ExecutionTape(closing, {terminal: [{"item_id": i} for i in ids]})
    known = tape.known(captured)
    receipts = {t: known.get(t) for t in range(terminal, terminal + 1800, 300)}
    if any(v is None for v in receipts.values()):
        raise ValueError("Incomplete original terminal sale window")
    tables = {}
    gates = {}
    for touch, by_arm in paths.items():
        arms = {}
        for arm, p in by_arm.items():
            a = p["account"]
            liquidate = terminal_sale.liquidation(a, tape, known, terminal=terminal)
            switches = Counter(
                replay.utc_date(r["ts"])
                for r in p["decisions"]
                if r["action"] == "accepted" and r["chosen_rank"] > 1
            )
            days = {replay.utc_date(d): a["days_by_issue"][replay.utc_date(d)] for d in FITS}
            for v in days.values():
                v["gp_per_occupied_hour_at_cost"] = (
                    60 * v["gain_at_cost_gp"] / v["occupied_minutes"]
                    if v["occupied_minutes"]
                    else None
                )
            arms[arm] = {
                "at_cost_gp_per_occupied_hour": a["gp_per_occupied_hour_at_cost"],
                "days": days,
                "switches": dict(switches),
                "accepted_orders": a["accepted"],
                "missed_bids": a["missed"],
                "uncertain_orders": a["uncertain"],
                "ending_cash_gp": a["ending_cash_gp"],
                "gain_at_cost_gp": a["gain_at_cost_gp"],
                "inventory_at_cost_gp": a["inventory_at_cost_gp"],
                "residual_units": sum(v["units"] for v in a["inventory"].values()),
                "post_liquidation_cash_gp": a["ending_cash_gp"] + liquidate["net_proceeds_gp"],
                "remaining_units_after_liquidation": sum(
                    liquidate["unpriced_units_by_item"].values()
                ),
                "occupied_minutes": a["occupied_minutes"],
            }
        warm = arms["warm"]
        for control in ("engine", "frequency", "learned_five"):
            ref = arms[control]
            for day in warm["days"]:
                x = warm["days"][day]["gp_per_occupied_hour_at_cost"]
                y = ref["days"][day]["gp_per_occupied_hour_at_cost"]
                gates[f"{touch}_{control}_{day}_rate"] = x is not None and y is not None and x > y
            for k in ("gain_at_cost_gp", "post_liquidation_cash_gp"):
                gates[f"{touch}_{control}_{k}"] = warm[k] > ref[k]
        gates[f"{touch}_changes_on_both_dates"] = len(warm["switches"]) == len(FITS)
        tables[touch] = arms
    return {
        "scenarios": tables,
        "gates": gates,
        "passed": all(gates.values()),
        "closing_receipts": receipts,
    }


def calendar_targets(paths, terminal):
    """Score the owner's elapsed-hour targets on the same fixed economic replay."""
    first = FITS[0]
    out = {}
    for touch, arms in paths.items():
        out[touch] = {}
        for arm, path in arms.items():
            orders = slot_targets.released_tickets(path["account"])
            score = slot_targets.calendar_summary(orders, first, terminal)
            out[touch][arm] = {
                "gp_per_elapsed_hour": score["gp_per_calendar_hour"],
                "elapsed_hours": score["calendar_hours"],
                "meets_elapsed_targets": score["window_meets_calendar_target"],
                "tickets_meeting_occupied_targets": score["orders_meeting_occupied_target"],
                "elapsed_windows": slot_targets.elapsed_windows(orders, first, terminal),
            }
    return out


def run(root, generated, source_audit, closing_folder, scratch_root):
    work = root / "ml-work"
    report = json.loads((work / "research/r35/account-screen-review.json").read_bytes())
    baseline = root / "pick-study/native-clocks.json"
    custody.check_file(baseline, custody.BASELINE_SHA256)
    prior_file = root / "feasible-menu-study/rescreen-path-results.json"
    custody.check_file(prior_file, report["source_sha256"][prior_file.name])
    prior = json.loads(prior_file.read_bytes())
    custody.check_file(
        source_audit, "9cf5c15dbe67bf336dc63e7f905bb79050b89c6132b2310324d95f720a380709"
    )
    source = json.loads(source_audit.read_bytes())
    if (
        source["early_sha"] != "19bb9f53631eaeb049ef7f55244e594901a10878cfd0f27420a90d8e6ba2c6f5"
        or source["market_sha"] != MARKET_SHA
        or source["cutoff"] != CUT
        or any(
            source[p][k]
            for p in ("5m", "1h")
            for k in ("revised_receipts", "different_receipts", "cell_disagreements")
        )
    ):
        raise ValueError("Archive has an unauthenticated or revised training observation")
    m, observed = learning.all_menus(root / "pick-study/native-candidates.csv", baseline)
    named = {k: work / k for k in m["source_sha256"]}
    for k, p in named.items():
        custody.check_file(p, m["source_sha256"][k])
    market = named[m["market"]]
    if digest(market) != MARKET_SHA:
        raise ValueError("Mismatched source market")
    overlap_manifest, check = load_proxy(generated / "warmup-check", check=True)
    gate = overlap_summary(check, observed)
    output = {
        "overlap": gate,
        "physical_snapshot_crosscheck": source,
        "fidelity_csv_sha256": overlap_manifest["candidates_sha256"],
        "historical_market_sha256": MARKET_SHA,
        "historical_catalogue_sha256": MAP_SHA,
        "protocol_sha256": "b956abd162b22e7efc4ebeeee5a492a73ebc1bcfc0e350fa5ea6cf345a0c8de3",
    }
    if not gate["passed"]:
        return dict(output, status="failed_representation_gate")
    proxy_manifest, proxy = load_proxy(generated / "training", check=False)
    warm, audit = fit_days(
        proxy, observed, market, scratch_root / "proxy-labels.csv", proxy_manifest["clocks"]
    )
    output.update(training=audit, training_csv_sha256=proxy_manifest["candidates_sha256"])
    cold_tape = replay.ExecutionTape(market, observed)
    cold = {}
    for d in FITS:
        cold[d], f = learning.fit(cold_tape, observed, d)
        if f != prior["fits"][str(d)]:
            raise ValueError("Original cold fit failed to reproduce")
    rates = replay.past_drop_rates(market, FITS)
    ref = {r["ts"]: r for r in m["clocks"]}
    with tempfile.TemporaryDirectory(dir=scratch_root, prefix="warm-state-") as stage:
        paths, n = funded_paths(
            market,
            [named[k] for k in m["catalogues"]],
            ref,
            observed,
            prior,
            warm,
            cold,
            rates,
            Path(stage),
        )
    audit_path = scratch_root / "warm-development-paths.json"
    audit_path.write_text(json.dumps(paths, allow_nan=False) + "\n")
    closing = closing_folder / "full.db"
    marker = closing_folder / "source.json"
    custody.check_file(marker, "59be2b2ee3ce36e97e2cb3ba84da225874683cd2515fb8d9cb463ef41c9208f3")
    meta = json.loads(marker.read_bytes())
    custody.check_file(closing, report["closing_tape_sha256"])
    final = max(r["ts"] for r in prior["clocks"]) + 7200
    out = economics(paths, closing, meta["archived_at"], final)
    output.update(
        status="graded",
        neutral_quotes_verified=n,
        decision_path_audit_sha256=digest(audit_path),
        cold_control_paths_reproduced=6,
        native_manifest_sha256=digest(baseline),
        closing_market_sha256=digest(closing),
        requested_elapsed_hour_targets=calendar_targets(paths, final),
        **out,
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "generated", "source_audit", "closing", "scratch", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report = run(args.root, args.generated, args.source_audit, args.closing, args.scratch)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
