"""Grade the frozen November 19 account-state reranker against the two registered controls."""

import argparse
import errno
import sqlite3
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from threadpoolctl import threadpool_limits

from ge_advisor import db, screener
from ge_advisor.config import Config
from ml import feasible_menu_forward as window
from ml import native_bankroll as bank
from ml import native_candidates as native
from ml import native_forward_run as custody
from ml import native_menu_learning as learning
from ml import native_pick_replay as replay
from ml import native_vintages as archive_tools
from ml.replay_session_engine import run as replay_engine
from ml.selloff_execution import CAPITAL

FIT_DAY = 1795046400
REFERENCE_PICKS = "31d7660c37132bcfa0cc702e7b6a797427921a135a4800511b1c6e04af8cc667"
TOUCHES = (0.5, 1)
ARMS = ("engine", "frequency", "learned_five")
STUDY = "state_screen_20261120T0100Z_20261126T2300Z"


def frozen_model(market, candidates, baseline, source_root, scratch):
    """Reproduce the original receipt replay, then fit at the registered cutoff."""
    manifest, menus = learning.all_menus(candidates, baseline)
    if manifest["manifest_sha256"] != custody.BASELINE_SHA256:
        raise ValueError("Original clock digest differs")
    expected = {row["ts"]: row for row in manifest["clocks"]}

    def compare(row, ranked, params, ctx):
        menu = native.alternatives(row, ranked, params, ctx, None)
        old = menus.get(row["ts"], [])
        if len(menu) != len(old) or any(
            any(a[k] != b[k] for k in native.TERMS) or learning.design(a) != learning.design(b)
            for a, b in zip(menu, old, strict=True)
        ):
            raise ValueError("Original neutral ranking, terms or features changed")

    rows = replay_engine(
        expected,
        market,
        [source_root / k for k in manifest["catalogues"]],
        scratch,
        on_screen=compare,
    )
    if [r["ts"] for r in rows] != sorted(expected) or any(
        any(r.get(k) != v for k, v in expected[r["ts"]].items() if k != "exported") for r in rows
    ):
        raise ValueError("Original neutral decision clocks changed")
    model, audit = learning.fit(replay.ExecutionTape(market, menus), menus, FIT_DAY)
    if model is None or audit != {
        "menus": 32,
        "training_dates": ["2026-11-17", "2026-11-18"],
        "tickets": 6051,
        "uncertain_item_execution": 4520,
        "cutoff": FIT_DAY - 7200,
        "latest_label_receipt": 1795035615,
        "enabled": True,
    }:
        raise ValueError("Frozen November 19 training support changed")
    # The published development panel comprises 24 native-default hours and 21 enabled hours.
    reference = {
        t: learning.select(model if t >= FIT_DAY else None, menus[t][:5])[0]["item_id"]
        for t in range(FIT_DAY - replay.DAY, FIT_DAY + 21 * replay.HOUR, replay.HOUR)
    }
    if learning.picks_digest(reference) != REFERENCE_PICKS:
        raise ValueError("Original neutral learned choices changed")
    return model, dict(audit, neutral_clocks=len(rows), neutral_picks_sha256=REFERENCE_PICKS)


class PaperAccount:
    """Fund one slot with inventory at cost and conservatively timed releases."""

    def __init__(self, name, *, opening_cash=CAPITAL):
        if type(opening_cash) is not int or opening_cash <= 0:
            raise ValueError("Opening cash must be a positive integer GP amount")
        self.name = name
        self.opening_cash = opening_cash
        self.cash = opening_cash
        self.stock = defaultdict(Counter)
        self.debits = []
        self.pending = None
        self.orders = []
        self.decisions = []
        self.delayed_receipts = []

    def release(self, now, receipts, *, record=True):
        order = self.pending
        if order is None:
            return
        issued = order["ts"]
        end = issued + 60 * order["occupied_minutes"]
        if end > now:
            return
        if record:
            late = [t for t in range(issued + 300, end, 300) if receipts[t] >= now]
            if late:
                self.delayed_receipts.append(
                    {
                        "decision_ts": now,
                        "issue": issued,
                        "release": end,
                        "buckets_not_received_before_decision": late,
                    }
                )
        self.pending = None
        self.cash += order["qty"] * order["bid"] + order["net_cash_flow_gp"]
        if order["inventory"]:
            self.stock[order["item_id"]].update(
                units=order["inventory"], cost_gp=order["inventory"] * order["bid"]
            )
        if order["bought"]:
            last_buy = min(end, issued + 1800)
            self.debits.append(
                (issued, order["item_id"], order["bought"], last_buy, end, last_buy + 14400)
            )

    def menu(self, ctx, params, neutral, scratch, cache, *, top_k=5):
        held = screener._expand_group_items(self.stock)
        cost = sum(s["cost_gp"] for s in self.stock.values())
        debits = tuple(row for row in self.debits if row[-1] > ctx.now)
        key = (self.cash, cost, held, debits, top_k)
        if key in cache:
            return cache[key]
        if self.cash == ctx.liquid == ctx.bankroll and not self.stock and not debits:
            return neutral[:top_k]
        cfg = Config(db_path=scratch / "market.db", accounts_dir=scratch / self.name)
        dest = db.account_path(cfg)
        if not dest.exists():
            dest.parent.mkdir()
            with (
                closing(sqlite3.connect(db.account_path(replace(cfg, accounts_dir=None)))) as src,
                closing(sqlite3.connect(dest)) as dst,
            ):
                src.backup(dst)
        own = replace(ctx, liquid=self.cash, bankroll=self.cash + cost)
        with closing(db.account_connection(cfg)) as conn:
            with conn:
                conn.execute("DELETE FROM ge_bridge_buy_observations")
                conn.executemany(
                    "INSERT INTO ge_bridge_buy_observations "
                    "(slot,episode,item_id,qty,source_at,detected_at,expires_at,basis) "
                    "VALUES (0,?,?,?,?,?,?,'new_offer')",
                    debits,
                )
            # Excluding these complete families before ranking has the same effect on all passing
            # rows as the held-inventory prefilter. No player preferences are inserted or stored.
            ranked, meta = screener.run_screen(
                conn, ctx.now, cfg, params, own, mode="session", ignored=held
            )
            picks = [r for r in ranked if r.selected]
            if len(picks) > 1 or meta.get("stale") or meta["free_slots"] != 1:
                raise ValueError("Inconsistent state-specific one-slot screen")
            row = {"ts": ctx.now, "status": "abstained"}
            if picks:
                row.update(status="order", **{k: getattr(picks[0], k) for k in native.TERMS})
            menu = native.alternatives(row, ranked, params, own, top_k)
            used = screener.load_limit_used(conn, ctx.now)
            for offer in menu:
                item = offer["item_id"]
                if (
                    item in held
                    or not 0 < offer["qty"] <= offer["buy_limit"] - used.get(item, 0)
                    or not 0 < offer["capital_tied"] <= self.cash
                ):
                    raise ValueError("Native menu contains an unavailable order")
        cache[key] = menu
        return menu

    def accept(self, chosen, result):
        if self.pending is not None or any(chosen[k] != result[k] for k in ("ts", *native.TERMS)):
            raise ValueError("Settlement does not match the chosen order")
        self.cash -= chosen["qty"] * chosen["bid"]
        if self.cash < 0:
            raise ValueError("Insufficient spendable cash")
        self.pending = result
        self.orders.append(result)

    def finish(self):
        self.release(2**62, {}, record=False)
        account = bank.fund(self.orders, capital=self.opening_cash)
        if (
            account["accepted"] != len(self.orders)
            or account["ending_cash_gp"] != self.cash
            or account["inventory"] != dict(self.stock)
        ):
            raise ValueError("Per-order unit, cash or inventory reconciliation failed")
        return {
            "account": account,
            "decisions": self.decisions,
            "status": dict(Counter(d["action"] for d in self.decisions)),
            "release_receipt_lag": self.delayed_receipts,
        }


def choose(arm, menu, model, rates):
    if arm == "engine":
        return menu[0]
    if arm == "frequency":
        n, prior, by_item = rates
        if not n:
            raise ValueError("No dated frequency comparator")
        return max(menu, key=lambda r: by_item.get(r["item_id"], prior))
    return learning.select(model, menu)[0]


def grade(market, catalogues, available, captured, model, rates, scratch):
    from ml import state_screen_economics

    # Global coverage is independent of choices. An empty ID set loads only the receipt calendar.
    initial = replay.ExecutionTape(market, {window.START: []})
    cutoff = min(captured, initial.latest) + 1
    known = initial.known(cutoff)
    coverage = {
        t: {
            "native_status": "no_dated_catalogue",
            "frequency_training_rows": rates[t // replay.DAY * replay.DAY][0],
            "missing_execution_buckets": [u for u in range(t, t + 7200, 300) if u not in known],
        }
        for t in window.ISSUES
    }
    terminal_missing = [
        t for t in range(window.TERMINAL, window.TERMINAL + 1800, 300) if t not in known
    ]
    unsupported = bool(
        terminal_missing
        or any(
            c["missing_execution_buckets"] or not c["frequency_training_rows"]
            for c in coverage.values()
        )
    )
    accounts = {(touch, a): PaperAccount(f"paper-{touch}-{a}") for touch in TOUCHES for a in ARMS}
    prior = window.START - replay.HOUR

    def process(row, ranked, params, ctx):
        nonlocal prior, unsupported
        ts = row["ts"]
        if ts != prior + replay.HOUR or row["status"] not in ("order", "abstained"):
            unsupported = True
        prior = ts
        coverage[ts].update(native_status=row["status"], neutral_passed=row["passed"])
        if unsupported:
            return
        neutral = native.alternatives(row, ranked, params, ctx, 5)
        cache, selected = {}, {}
        for (touch, arm), account in accounts.items():
            account.release(ts, known)
            entry = {
                "ts": ts,
                "cash_gp": account.cash,
                "stock_cost_gp": sum(s["cost_gp"] for s in account.stock.values()),
            }
            account.decisions.append(entry)
            if account.pending is not None:
                entry["action"] = "busy"
                continue
            options = account.menu(ctx, params, neutral, scratch, cache)
            if not options:
                entry["action"] = "abstain"
                continue
            offer = choose(arm, options, model, rates[ts // replay.DAY * replay.DAY])
            selected[touch, arm] = offer
            entry.update(
                action="accepted",
                menu=[{k: r[k] for k in native.TERMS} for r in options],
                chosen_rank=offer["rank"],
                choice={k: offer[k] for k in native.TERMS},
            )
        if selected:
            # Generate every account's choice first. The retrospective matcher sees the later tape
            # only now, and cash and inventory remain unavailable until the scheduled release.
            by_item = {r["item_id"]: r for r in selected.values()}
            tape = replay.ExecutionTape(market, {ts: list(by_item.values())})
            for (touch, arm), offer in selected.items():
                out, status = tape.outcomes(ts, [offer], (30, 2, touch), known, cutoff)
                if status != "scored" or len(out) != 1 or out[0]["label_available_at"] is None:
                    raise ValueError("Complete aggregate tape failed to grade an issued order")
                accounts[touch, arm].accept(offer, out[0])

    rows = replay_engine(
        window.ISSUES,
        market,
        catalogues,
        scratch,
        on_screen=process,
        include_market_catalogue=False,
        catalogue_available_at=available,
    )
    if [r["ts"] for r in rows] != list(window.ISSUES):
        raise ValueError("Reconstruction omitted or reordered scheduled clocks")
    for r in rows:
        coverage[r["ts"]]["native_status"] = r["status"]
        if r["status"] not in ("order", "abstained"):
            unsupported = True
    result = {
        "scheduled_hours": len(window.ISSUES),
        "coverage": coverage,
        "missing_liquidation_buckets": terminal_missing,
    }
    if unsupported:
        return dict(
            result, decision="incomplete", reason="Missing clock, comparator or receipt coverage"
        )
    paths = {str(touch): {arm: accounts[touch, arm].finish() for arm in ARMS} for touch in TOUCHES}
    held = {i for p in accounts.values() for i in p.stock}
    terminal = replay.ExecutionTape(
        market, {window.TERMINAL: [{"item_id": i} for i in sorted(held)]}
    )
    economics = state_screen_economics.evaluate(paths, terminal, known)
    return {**result, **economics, "paths": paths}


def run(archive, baseline, source_root, training_candidates, training_market, output):
    if time.time() < archive_tools.STOP:
        raise ValueError("Grading awaits the completed November 27 terminal capture")
    market, catalogues, available, spec = custody.inputs(archive.resolve(), baseline, source_root)
    custody.check_file(training_market, learning.MARKET_SHA)
    custody.check_file(training_candidates, learning.NATIVE_SHA)
    spec = dict(
        spec,
        training_market_sha256=learning.MARKET_SHA,
        training_candidates_sha256=learning.NATIVE_SHA,
        original_primary_picks_sha256=REFERENCE_PICKS,
        fit_at=FIT_DAY,
    )

    def existing():
        result = custody.read_json(output / "run.json")
        if (
            result.get("study") != STUDY
            or result.get("inputs") != spec
            or set(result.get("artifacts", {})) != {"economics.json"}
        ):
            raise ValueError("Existing result differs from authenticated inputs")
        custody.check_file(output / "economics.json", result["artifacts"]["economics.json"])
        return result

    if output.exists():
        return existing()
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=output.parent, prefix=".state-screen-") as tmp,
        threadpool_limits(limits=1),
    ):
        root = Path(tmp)
        for name in ("training", "forward", "result"):
            (root / name).mkdir()
        model, audit = frozen_model(
            training_market, training_candidates, baseline, source_root, root / "training"
        )
        captured = custody.read_json(archive / "outcome/source.json")["outcome_archived_at"]
        result = grade(
            market,
            catalogues,
            available,
            captured,
            model,
            replay.past_drop_rates(market, window.DAYS),
            root / "forward",
        )
        result["frozen_model"] = audit
        custody.check_file(baseline, custody.BASELINE_SHA256)
        custody.check_file(training_market, learning.MARKET_SHA)
        custody.check_file(training_candidates, learning.NATIVE_SHA)
        for path, sha in spec["source_sha256"].items():
            custody.check_file(Path(path), sha)
        custody.check_file(archive / "outcome/source.json", spec["outcome_marker_sha256"])
        stage = root / "result"
        archive_tools.save_json(stage / "economics.json", result)
        manifest = {
            "study": STUDY,
            "inputs": spec,
            "artifacts": {"economics.json": archive_tools.file_hash(stage / "economics.json")},
        }
        archive_tools.save_json(stage / "run.json", manifest)
        try:
            stage.rename(output)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            return existing()
        archive_tools.sync_dir(output.parent)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "archive",
        "baseline-manifest",
        "source-root",
        "training-candidates",
        "training-market",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        run(
            args.archive,
            args.baseline_manifest,
            args.source_root,
            args.training_candidates,
            args.training_market,
            args.output,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"State-screen evaluation unavailable: {exc}\n")
    print(f"Verified state-screen evaluation at {args.output}")


if __name__ == "__main__":
    main()
