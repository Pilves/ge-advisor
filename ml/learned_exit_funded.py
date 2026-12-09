"""Shared 100M development replay of one frozen exit-price policy."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

from ge_advisor.engine.tax import net_proceeds
from ge_advisor.reference_data import load_tax_exempt
from ml import frozen_ask
from ml import shared_bankroll as bank
from ml.half_hour_funded import REPORTS, save
from ml.native_forward_run import check_file
from ml.snapshots import open_snapshot

SETTINGS = (0.5, 1)
ARMS = ("engine", "learned_exit")
KEYS = ("per_available_slot_hour_gp", "gp_per_occupied_hour", "after_sale_cash_gp")


def funded_orders(wallets, ctx, params, cfg, price):
    """Commit one native plan per independently evolving portfolio before seeing fills."""
    result = {}
    for arm in ARMS:
        accounts = {(t, "engine"): wallets[t, arm] for t in SETTINGS}
        original = bank.select_all(accounts, ctx, params, cfg, None, None, None)
        for touch in SETTINGS:
            orders = original[touch, "engine"]
            if arm == "learned_exit":
                orders = [price(o) for o in orders]
            result[touch, arm] = orders
    return result


def matched_orders(native, learned):
    """Separate same buy terms from later changes to funded items or quantities."""

    def index(orders):
        by_key = {(o["ts"], o["item_id"]): o for o in orders}
        if len(by_key) != len(orders):
            raise ValueError("Duplicate item at a decision")
        return by_key

    left, right = index(native), index(learned)
    groups = {}
    for key in left.keys() | right.keys():
        a, b = left.get(key), right.get(key)
        if a is None:
            label = "learned_only"
        elif b is None:
            label = "native_only"
        elif (a["bid"], a["qty"]) != (b["bid"], b["qty"]):
            label = "changed_buy_terms"
        elif a["ask"] != b["ask"]:
            label = "same_buy_changed_ask"
        else:
            label = "identical_terms"
        row = groups.setdefault(label, {"item_decisions": 0, "matched_gain_difference_gp": 0})
        row["item_decisions"] += 1
        row["matched_gain_difference_gp"] += (b["realized_matched_gp"] if b else 0) - (
            a["realized_matched_gp"] if a else 0
        )
    if groups.get("identical_terms", {}).get("matched_gain_difference_gp", 0):
        raise ValueError("Identical terms earned unequal gains on the common tape")
    return groups


def summarize(paths, scores, prior_paths, prior_scores):
    results = {}
    for touch, arms in paths.items():
        # Match program input, all issued terms and every credited unit. JSON encodes tuple
        # family IDs as lists and stock keys as strings in the previously signed record.
        baseline = json.loads(json.dumps(arms["engine"]))
        if (
            baseline != prior_paths[touch]["engine"]
            or json.loads(json.dumps(scores[touch]["engine"])) != prior_scores[touch]["engine"]
        ):
            raise ValueError(f"Authenticated native wallet differs at participation {touch}")
        candidate = scores[touch]["learned_exit"]
        native = scores[touch]["engine"]
        orders = arms["learned_exit"]["orders"]
        profile = {
            k: candidate[k]
            for k in (
                *KEYS,
                "orders",
                "gain_at_cost_gp",
                "occupied_minutes",
                "after_sale_remaining_units",
                "dates",
            )
        }
        changes = {
            "higher": sum(o["ask"] > o["original_ask"] for o in orders),
            "lower": sum(o["ask"] < o["original_ask"] for o in orders),
        }
        checks = {
            arm: {k: candidate[k] > prior_scores[touch][arm][k] for k in KEYS}
            for arm in ("engine", "frequency")
        }
        checks["date_gain_above_engine"] = {
            day: data["gp"] > native["dates"][day]["gp"] for day, data in candidate["dates"].items()
        }
        results[touch] = {
            "learned_exit": profile,
            "changed_asks": changes,
            "matched_orders": matched_orders(arms["engine"]["orders"], orders),
            "baseline_paths_reproduced": True,
            "reference": {
                a: {k: prior_scores[touch][a][k] for k in KEYS}
                for a in ("engine", "frequency", "warm")
            },
            "checks": checks,
            "passes_funded_gate": all(all(group.values()) for group in checks.values()),
        }
    return results


def run(root, closing, output):
    from ml.learned_exit_price import choose

    market = root / "ta-study/preissue/market-2221.db"
    source = json.loads((REPORTS / "shared-bankroll-results.json").read_bytes())[
        "inputs_and_evidence"
    ]
    old = root / "portfolio-100m"
    for path, key in (
        (market, "public_market"),
        (old / "paths.json", "paths"),
        (old / "results.json", "full_results"),
    ):
        check_file(path, source[key])
    prior_paths = json.loads((old / "paths.json").read_bytes())
    prior_scores = json.loads((old / "results.json").read_bytes())["settings"]
    wallets = {(t, arm): bank.Portfolio() for t in SETTINGS for arm in ARMS}
    exempt = load_tax_exempt()
    model = frozen_ask.FrozenAsk.load()
    with open_snapshot(market, market_only=True) as conn:

        @lru_cache(maxsize=256)
        def history(t, item):
            return frozen_ask.inputs(conn, t, item)

        def price(order):
            t, item, bid, ask, qty = (order[k] for k in ("ts", "item_id", "bid", "ask", "qty"))
            known, bars = history(t, item)
            planned = choose(
                model, t, item, bid, ask, qty, item in exempt, known, bars, allow_retrospective=True
            )
            if type(planned) is not int or net_proceeds(planned, item in exempt) <= bid:
                raise ValueError("Invalid alternative ask from the frozen price rule")
            return dict(
                order,
                ask=planned,
                original_ask=ask,
                unit_profit=net_proceeds(planned, item in exempt) - bid,
            )

        def select(accounts, ctx, params, cfg):
            return funded_orders(accounts, ctx, params, cfg, price)

        paths = bank.simulate(root, output, wallets, select)

    scores = bank.score_paths(paths, closing)
    values = summarize(paths, scores, prior_paths, prior_scores)
    save(output / "paths.json", paths)
    save(
        output / "results.json",
        {
            "settings": values,
            "clock_count": len(bank.study.ISSUES),
            "capital": bank.CAPITAL,
            "slots": bank.SLOTS,
            "historical_only": True,
            "passes_funded_gate": all(v["passes_funded_gate"] for v in values.values()),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "closing", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.inputs, args.closing, args.output)
