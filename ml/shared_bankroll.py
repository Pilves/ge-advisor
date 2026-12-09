"""Replay simultaneously funded member GE slots on a dated, offline engine tape."""

import argparse
import gzip
import json
import math
import pickle
import sqlite3
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from ge_advisor import db, screener
from ge_advisor.config import Config
from ge_advisor.engine import max_order
from ml import feasible_menu_forward as sale
from ml import half_hour_funded as study
from ml import native_candidates as native
from ml import native_forward_run as custody
from ml import native_menu_learning as learning
from ml import native_pick_replay as replay
from ml import slot_targets
from ml.replay_session_engine import run as replay_engine

CAPITAL = 100_000_000
SLOTS = 8
POLICIES = ("engine", "frequency", "cold", "warm")
FIT_FILES = {
    "warm.pkl": "3183f9f2d500c3e7f02249500c877223a26dd472d1e88ea720c1859f71955191",
    "cold-frequency.pkl": "5718672098f30dc8cba54014ccf37978205c7f1217b3d3e5aac3fe12ee9c56aa",
}


def ticket(c, ts):
    return {
        "ts": ts,
        **{k: getattr(c, k) for k in native.TERMS},
        "buy_limit_group": c.buy_limit_group,
        "family": max_order.selection_key(c),
        "rank_ep": max_order.rank_ep(c),
        "unit_profit": c.unit_profit,
        **{k: c.numbers.get(source) for k, source in native.NUMBERS.items()},
    }


def best_indices(scores, n):
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("Nonfinite portfolio ranking")
    # Stable sort for equal positive forecasts and retain native order for fallback rows.
    return sorted(range(len(scores)), key=lambda j: -max(0, scores[j]))[:n]


def choose(ranked, params, ctx, arm, model, rates):
    native_plan = [c for c in ranked if c.selected]
    if arm == "engine" or (arm == "cold" and model is None):
        return [ticket(c, ctx.now) for c in native_plan]
    pool, terms = [], []
    for c in max_order.top_offers(ranked, ctx.slots + 4):
        (sized,), _ = max_order.plan([c], params, ctx, slots=1)
        if sized.qty:
            pool.append(c)
            terms.append(ticket(sized, ctx.now))
    if not pool:
        return []
    if arm == "frequency":
        count, prior, by_item = rates
        if count <= 0:
            raise ValueError("Frequency comparator missing")
        scores = [by_item.get(c.item_id, prior) for c in pool]
    else:
        scores = model.predict([learning.design(t) for t in terms])
    picks = [pool[i] for i in best_indices(scores, ctx.slots)]
    planned, _ = max_order.plan(picks, params, ctx, slots=ctx.slots)
    return [ticket(c, ctx.now) for c in planned if c.selected]


class Portfolio:
    def __init__(self):
        self.cash = CAPITAL
        self.pending = {}
        self.stock = defaultdict(Counter)
        self.debits = []
        self.orders = []
        self.decisions = []

    def release(self, ts):
        for slot, order in sorted(list(self.pending.items())):
            if order["release"] > ts or order["receipt"] >= ts:
                continue
            self.pending.pop(slot)
            self.cash += order["reserved"] + order["net_cash_flow_gp"]
            item = order["item_id"]
            if order["inventory"]:
                self.stock[item].update(
                    units=order["inventory"], cost_gp=order["inventory"] * order["bid"]
                )
            if order["bought"]:
                last_buy = min(order["release"], order["ts"] + 1800)
                self.debits.append(
                    (
                        slot,
                        order["ts"],
                        item,
                        order["bought"],
                        last_buy,
                        order["release"],
                        last_buy + 14400,
                    )
                )
        self.debits = [r for r in self.debits if r[-1] > ts]

    def state(self):
        excluded = screener._expand_group_items(
            [*self.stock, *(o["item_id"] for o in self.pending.values())]
        )
        reserved = sum(o["reserved"] for o in self.pending.values())
        stock_cost = sum(s["cost_gp"] for s in self.stock.values())
        return (
            self.cash,
            reserved,
            stock_cost,
            SLOTS - len(self.pending),
            excluded,
            tuple(self.debits),
        )

    def place(self, orders, known):
        slots = [s for s in range(SLOTS) if s not in self.pending]
        taken = {tuple(o["family"]) for o in self.pending.values()}
        held = screener._expand_group_items(self.stock)
        if len(orders) > len(slots):
            raise ValueError("Portfolio has too few free slots")
        staged = []
        for slot, order in zip(slots, orders, strict=False):
            family = tuple(order["family"])
            if (
                family in taken
                or order["item_id"] in held
                or not 0 < order["qty"] <= order["limit_remaining"]
            ):
                raise ValueError("Repeated exposure or insufficient allowance")
            taken.add(family)
            end = order["ts"] + 60 * order["occupied_minutes"]
            last = max(known[t] for t in range(order["ts"] + 300, end, 300))
            order = dict(
                order, slot=slot, reserved=order["qty"] * order["bid"], release=end, receipt=last
            )
            staged.append(order)
        required = sum(order["reserved"] for order in staged)
        if required > self.cash:
            raise ValueError("Overcommitted account")
        self.cash -= required
        for order in staged:
            self.pending[order["slot"]] = order
        self.orders.extend(staged)

    def close(self):
        self.release(2**62)
        at_cost = self.cash - CAPITAL + sum(s["cost_gp"] for s in self.stock.values())
        if self.pending or at_cost != sum(r["realized_matched_gp"] for r in self.orders):
            raise ValueError("Cash and unsold inventory do not reconcile")
        return {
            "orders": self.orders,
            "decisions": self.decisions,
            "stock": dict(self.stock),
            "cash_gp": self.cash,
        }


def screen(state, ctx, params, cfg):
    cash, reserved, cost, n, excluded, debits = state
    own = replace(ctx, liquid=cash, bankroll=cash + reserved + cost, slots=n)
    with closing(db.account_connection(cfg)) as conn:
        with conn:
            conn.execute("DELETE FROM ge_bridge_buy_observations")
            conn.executemany(
                "INSERT INTO ge_bridge_buy_observations "
                "(slot,episode,item_id,qty,source_at,detected_at,expires_at,basis) "
                "VALUES (?,?,?,?,?,?,?,'new_offer')",
                debits,
            )
        ranked, meta = screener.run_screen(
            conn, ctx.now, cfg, params, own, mode="session", ignored=excluded
        )
    if meta.get("stale") or meta["free_slots"] != n:
        raise ValueError("Portfolio engine screen stale or slot count changed")
    return ranked, own


def select_all(accounts, ctx, params, cfg, warm, cold, rates):
    cache, batches = {}, {}
    for (touch, arm), account in accounts.items():
        account.release(ctx.now)
        key = account.state()
        cash, reserved, cost, n, _, _ = key
        offers = []
        if cash and n:
            if key not in cache:
                cache[key] = screen(key, ctx, params, cfg)
            ranked, own = cache[key]
            offers = choose(ranked, params, own, arm, warm if arm == "warm" else cold, rates)
        account.decisions.append(
            dict(
                ts=ctx.now,
                cash_gp=cash,
                reserved_gp=reserved,
                cost_gp=cost,
                free_slots=n,
                accepted=[o["item_id"] for o in offers],
            )
        )
        batches[touch, arm] = offers
    return batches


def stage_account(scratch):
    cfg = Config(db_path=scratch / "market.db", accounts_dir=scratch / "wallet")
    dest = db.account_path(cfg)
    if not dest.exists():
        dest.parent.mkdir()
        with (
            closing(sqlite3.connect(db.account_path(replace(cfg, accounts_dir=None)))) as src,
            closing(sqlite3.connect(dest)) as dst,
        ):
            src.backup(dst)
    return cfg


def score(path, closing, receipts, start, end):
    orders = path["orders"]
    metrics = slot_targets.calendar_summary(orders, start, end)
    metrics.pop("positive_gain_by_item")
    path["liquidation"] = sale.liquidation(
        {"inventory": path["stock"], "cash_change_gp": path["cash_gp"] - CAPITAL},
        closing,
        receipts,
        terminal=end,
        slots=SLOTS,
        pending=[o for o in orders if o["release"] > end or o["receipt"] >= end],
    )
    liq = path["liquidation"]
    metrics["after_sale_cash_gp"] = path["cash_gp"] + liq["net_proceeds_gp"]
    metrics["after_sale_remaining_units"] = sum(liq["unpriced_units_by_item"].values())
    metrics["per_available_slot_hour_gp"] = metrics["gp_per_calendar_hour"] / SLOTS
    metrics["after_sale_cash_gain_per_available_slot_hour"] = (
        metrics["after_sale_cash_gp"] - CAPITAL
    ) / (SLOTS * (metrics["calendar_hours"] + 0.5))
    metrics["per_slot"] = []
    for s in range(SLOTS):
        rows = [o for o in orders if o["slot"] == s]
        slot = slot_targets.calendar_summary(rows, start, end)
        metrics["per_slot"].append(
            {k: slot[k] for k in ("orders", "gp_per_calendar_hour", "gp_per_occupied_hour")}
        )
    # Scale the per-hour target by all eight slots; the complete account has one wallet.
    unit_rows = [dict(o, realized_matched_gp=o["realized_matched_gp"] / SLOTS) for o in orders]
    metrics["average_slot_windows"] = slot_targets.elapsed_windows(unit_rows, start, end)
    return metrics


def fitted(root):
    part = root / "warm-fit-transfer"
    for name, sha in FIT_FILES.items():
        custody.check_file(part / name, sha)
    # Accept only the verified local files corresponding to the preregistered fits.
    warm = pickle.loads((part / "warm.pkl").read_bytes())
    cold, rates, _ = pickle.loads((part / "cold-frequency.pkl").read_bytes())
    return warm, cold, rates


def simulate(inputs, output, accounts, select):
    """Run independent wallet policies through the same authenticated planner and fill tape."""
    output.mkdir(parents=True, exist_ok=True)
    manifest = custody.read_json(inputs / "pick-study/native-clocks.json")
    custody.check_file(inputs / "pick-study/native-clocks.json", custody.BASELINE_SHA256)
    market = inputs / Path(manifest["market"]).relative_to("..")
    custody.check_file(market, learning.MARKET_SHA)
    catalogues = [inputs / Path(p).relative_to("..") for p in manifest["catalogues"]]
    for p, k in zip(catalogues, manifest["catalogues"], strict=True):
        custody.check_file(p, manifest["source_sha256"][k])
    cert = custody.read_json(study.REPORTS / "one-slot-halfhour.json")["artifact_sha256"]
    neutral_dir = inputs / "slot-halfhour-study"
    for name in ("menus.json.gz", "clocks.json"):
        custody.check_file(neutral_dir / name, cert[name])
    with gzip.open(neutral_dir / "menus.json.gz", "rt") as stream:
        reference = {int(t): study.menu_hash(rows) for t, rows in json.load(stream).items()}
    initial = replay.ExecutionTape(market, {study.FIRST: []})
    cutoff = initial.latest + 1
    known = initial.known(cutoff)
    if any(t not in known for t in range(study.FIRST, study.END, 300)):
        raise ValueError("Missing public settlement coverage")
    with tempfile.TemporaryDirectory(dir=output, prefix="replay-") as stage:
        scratch = Path(stage)

        def process(row, ranked, params, ctx):
            ts = ctx.now
            neutral = native.alternatives(row, ranked, params, ctx, None)
            if (
                study.menu_hash(neutral) != reference[ts]
                or not params.members
                or params.slots != SLOTS
            ):
                raise ValueError("Neutral terms, features or member profile changed")
            batches = select(accounts, ctx, params, stage_account(scratch))
            if batches.keys() != accounts.keys():
                raise ValueError("Each portfolio must commit its orders at every decision")
            unique = {o["item_id"]: o for orders in batches.values() for o in orders}
            tape = replay.ExecutionTape(market, {ts: list(unique.values())})
            for (touch, arm), offers in batches.items():
                matched, status = tape.outcomes(ts, offers, (30, 2, touch), known, cutoff)
                if (
                    status != "scored"
                    or len(matched) != len(offers)
                    or any(o["label_available_at"] is None for o in matched)
                ):
                    raise ValueError("Incomplete portfolio settlement")
                accounts[touch, arm].place(matched, known)
            print(f"{1 + (ts - study.FIRST) // 1800}/{len(study.ISSUES)}", flush=True)

        clocks = replay_engine(study.ISSUES, market, catalogues, scratch, on_screen=process)
    if clocks != custody.read_json(neutral_dir / "clocks.json")["clocks"]:
        raise ValueError("Complete neutral schedule differs")
    paths = {}
    for (touch, policy), account in accounts.items():
        paths.setdefault(str(touch), {})[policy] = account.close()
    return paths


def run(inputs, closing_release, output):
    warm, cold, rates = fitted(inputs)
    accounts = {(t, a): Portfolio() for t in (0.5, 1) for a in POLICIES}

    def select(wallets, ctx, params, cfg):
        day = ctx.now - ctx.now % replay.DAY
        return select_all(wallets, ctx, params, cfg, warm[day], cold[day], rates[day])

    write_results(simulate(inputs, output, accounts, select), closing_release, output)


def score_paths(paths, closing_release):
    items = {i for arms in paths.values() for p in arms.values() for i in p["stock"]}
    closing_file = closing_release / "full.db"
    prior = custody.read_json(study.REPORTS / "account-screen-review.json")
    custody.check_file(closing_file, prior["closing_tape_sha256"])
    tape = replay.ExecutionTape(closing_file, {study.END: [{"item_id": i} for i in items]})
    arrived = tape.known(custody.read_json(closing_release / "source.json")["archived_at"])
    if {str(t): arrived[t] for t in range(study.END, study.END + 1800, 300)} != prior[
        "closing_buckets_receipts"
    ]:
        raise ValueError("Incomplete closing tape")
    return {
        t: {a: score(p, tape, arrived, study.FIRST, study.END) for a, p in arms.items()}
        for t, arms in paths.items()
    }


def write_results(paths, closing_release, output):
    scores = score_paths(paths, closing_release)
    checks = {}
    for t, arms in scores.items():
        warm = arms["warm"]
        checks[t] = {
            a: {
                k: warm[k] > s[k]
                for k in ("gp_per_occupied_hour", "gain_at_cost_gp", "after_sale_cash_gp")
            }
            for a, s in arms.items()
            if a != "warm"
        }
        for a in ("engine", "frequency"):
            checks[t][a].update(
                {d: warm["dates"][d]["gp"] > day["gp"] for d, day in arms[a]["dates"].items()}
            )
    study.save(output / "paths.json", paths)
    study.save(
        output / "results.json",
        {
            "start": study.FIRST,
            "end": study.END,
            "settings": scores,
            "checks": checks,
            "gate": all(v for c in checks.values() for group in c.values() for v in group.values()),
            "capital": CAPITAL,
            "slots": SLOTS,
            "clock_count": len(study.ISSUES),
            "model_sha256": FIT_FILES,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "closing-release", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    a = parser.parse_args()
    run(a.inputs, a.closing_release, a.output)
