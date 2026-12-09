"""Grade the registered feasible-menu comparison from a completed public archive."""

import argparse
import csv
import errno
import math
import tempfile
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from ge_advisor.engine.tax import net_proceeds
from ml import feasible_menu_replay as feasible
from ml import native_candidates, native_forward_run
from ml import native_pick_replay as native
from ml import native_vintages as archive_tools

START = archive_tools.FIRST_ISSUE + native.HOUR
END = archive_tools.ISSUE_END
TERMINAL = END + native.HOUR
ISSUES = range(START, END, native.HOUR)
DAYS = tuple(range(archive_tools.FIRST_ISSUE, END, native.DAY))
CONTROLS = ("rank_one", "frequency")
ARTIFACTS = ("native-candidates.csv", "native-clocks.json", "economics.json")


def load_forward_menus(csv_path, manifest):
    if manifest["top_k"] is not None or (
        manifest["candidates_sha256"] != archive_tools.file_hash(csv_path)
    ):
        raise ValueError("Expected a verified full-menu native export")
    emitted = [r for r in manifest["clocks"] if r["ts"] in ISSUES]
    clocks = {r["ts"]: r for r in emitted}
    if len(emitted) != len(ISSUES) or set(clocks) != set(ISSUES):
        raise ValueError("Native clock manifest does not cover the registered schedule")
    menus = {t: [] for t in ISSUES}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            ts = int(row["ts"])
            if ts in menus:
                quote = {k: int(row[k]) for k in ("ts", "rank", *native_candidates.TERMS)}
                for key in ("buy_limit", "buy_limit_group"):
                    quote[key] = int(row[key]) if row[key] else None
                menus[ts].append(quote)
    for ts, rows in menus.items():
        clock = clocks[ts]
        if (
            len(rows) != clock["exported"]
            or [r["rank"] for r in rows] != list(range(1, len(rows) + 1))
            or len({r["item_id"] for r in rows}) != len(rows)
            or bool(rows) != (clock["status"] == "order")
            or (rows and any(rows[0][k] != clock[k] for k in native_candidates.TERMS))
        ):
            raise ValueError(f"Menu differs from the original native clock at {ts}")
    return menus, clocks


def liquidation(account, tape, known, *, terminal=None, slots=1, pending=()):
    terminal = TERMINAL if terminal is None else terminal
    if type(slots) is not int or slots < 1:
        raise ValueError("Expected a positive integer slot count")
    if any(o["release"] > terminal + 1800 or o["receipt"] >= terminal + 1800 for o in pending):
        raise ValueError("An opening trade is still unsettled after the terminal sale")
    stock = account["inventory"]
    remaining = {i: h["units"] for i, h in stock.items()}
    basis = {i: Fraction(h["cost_gp"], h["units"]) for i, h in stock.items()}
    proceeds, orders = 0, []
    for ts in range(terminal, terminal + 1800, 300):
        if not remaining:
            break
        blocked = [o for o in pending if o["release"] > ts or o["receipt"] >= ts]
        free = slots - len(blocked)
        if free < 0:
            raise ValueError("More unsettled trades than slots")
        eligible = remaining.keys() - {o["item_id"] for o in blocked}
        for item in sorted(eligible, key=lambda i: (-remaining[i] * basis[i], i))[:free]:
            bar = tape.bars.get((item, ts))
            n = price = 0
            if ts in known and bar and bar.low:
                n = min(remaining[item], bar.low.volume // 10)
                price = net_proceeds(math.floor(bar.low.price), item in tape.exempt)
            proceeds += n * price
            remaining[item] -= n
            orders.append({"ts": ts, "item_id": item, "units": n, "net_unit_gp": price})
            if not remaining[item]:
                del remaining[item]
    return {
        "net_proceeds_gp": proceeds,
        "gain_gp": account["cash_change_gp"] + proceeds,
        "unpriced_units_by_item": remaining,
        "additional_occupied_minutes": 5 * len(orders),
        "orders": orders,
    }


def wealth_stress(candidate, control):
    """Apply one shared recovery price to net terminal units of each item."""
    cap = defaultdict(int)
    for account in (candidate, control):
        for event in account["ledger"]:
            if event["event"] == "released" and event["retained_units"]:
                price, remainder = divmod(event["retained_cost_gp"], event["retained_units"])
                if remainder:
                    raise ValueError("Terminal lot cost must reconcile to whole-GP units")
                item = event["item_id"]
                cap[item] = max(cap[item], price)
    lower = upper = candidate["ending_cash_gp"] - control["ending_cash_gp"]
    for item in candidate["inventory"].keys() | control["inventory"].keys():
        units = [a["inventory"].get(item, {}).get("units", 0) for a in (candidate, control)]
        if item not in cap:
            raise ValueError("Terminal inventory has no recorded acquisition price")
        delta = (units[0] - units[1]) * cap[item]
        lower += min(delta, 0)
        upper += max(delta, 0)
    return [lower, upper]


def paired_rate(candidate, control):
    if not candidate["occupied_minutes"] or not control["occupied_minutes"]:
        return {"difference_gp_per_hour": None, "day_block_se": None}
    difference = candidate["gp_per_occupied_hour_at_cost"] - control["gp_per_occupied_hour_at_cost"]
    influences = []
    for ts in DAYS:
        residuals = []
        for arm in (candidate, control):
            day = arm["days_by_issue"].get(native.utc_date(ts), {})
            residual = (
                60 * day.get("gain_at_cost_gp", 0)
                - arm["gp_per_occupied_hour_at_cost"] * day.get("occupied_minutes", 0)
            ) / arm["occupied_minutes"]
            residuals.append(residual)
        influences.append(residuals[0] - residuals[1])
    se = math.sqrt(len(DAYS) / (len(DAYS) - 1) * sum(x * x for x in influences))
    return {"difference_gp_per_hour": difference, "day_block_se": se}


def evaluate(menus, clocks, tape, rates, captured):
    known = tape.known(min(captured, tape.latest) + 1)
    coverage = {}
    for ts in ISSUES:
        day = ts // native.DAY * native.DAY
        coverage[ts] = {
            "native_status": clocks[ts]["status"],
            "menu_size": len(menus[ts]),
            "missing_execution_buckets": [u for u in range(ts, ts + 7200, 300) if u not in known],
            "frequency_training_rows": rates[day][0],
        }
    complete = all(
        r["native_status"] in ("order", "abstained")
        and not r["missing_execution_buckets"]
        and (r["frequency_training_rows"] or not r["menu_size"])
        for r in coverage.values()
    )
    report = {"coverage": coverage, "scheduled_hours": len(ISSUES), "calendar_hours": 168}
    terminal_gaps = [t for t in range(TERMINAL, TERMINAL + 1800, 300) if t not in known]
    report["missing_liquidation_buckets"] = terminal_gaps
    if not complete or terminal_gaps:
        return dict(report, decision="incomplete", reason="missing clock, baseline or market input")

    def frequency(ts, rows):
        _, pooled, item_rates = rates[ts // native.DAY * native.DAY]
        return max(rows, key=lambda row: item_rates.get(row["item_id"], pooled))

    scenarios, criteria = {}, {}
    for touch in (0.5, 1):

        def settle(ts, row, scale=touch):
            orders, status = tape.outcomes(
                ts, [row], (30, 2, scale), known, min(captured, tape.latest) + 1
            )
            if status != "scored" or len(orders) != 1 or orders[0]["label_available_at"] is None:
                raise ValueError(f"Registered complete clock failed settlement at {ts}")
            return orders[0]

        paths = {}
        for arm, choose in (
            ("first_feasible", feasible.ordinary),
            ("rank_one", feasible.ordinary),
            ("frequency", frequency),
        ):
            path = feasible.account_path(menus, choose, settle, first_only=arm == "rank_one")
            account = path["one_account"]
            path["liquidation_proxy"] = liquidation(account, tape, known)
            path["gain_at_cost_per_calendar_hour"] = account["gain_at_cost_gp"] / 168
            path["idle_calendar_minutes"] = 168 * 60 - account["occupied_minutes"]
            accepted = {x["ts"]: x["qty"] for x in account["ledger"] if x["event"] == "accepted"}
            released = [x for x in account["ledger"] if x["event"] == "released"]
            path["partially_bought_orders"] = sum(
                0 < x["purchased_units"] < accepted[x["issue"]] for x in released
            )
            path["partially_resold_orders"] = sum(
                0 < x["retained_units"] < x["purchased_units"] for x in released
            )
            daily_status = defaultdict(Counter)
            for d in path["decisions"]:
                daily_status[native.utc_date(d["ts"])][d["action"]] += 1
            path["days"] = {}
            accumulated = 0
            for day in DAYS:
                date = native.utc_date(day)
                activity = account["days_by_issue"].get(date, {})
                gp = activity.get("gain_at_cost_gp", 0)
                minutes = activity.get("occupied_minutes", 0)
                accumulated += gp
                path["days"][date] = {
                    "clock_status": dict(daily_status[date]),
                    "gain_at_cost_gp_by_issue": gp,
                    "cumulative_gain_at_cost_gp_by_issue": accumulated,
                    "occupied_minutes": minutes,
                    "gp_per_occupied_hour": 60 * gp / minutes if minutes else None,
                }
            paths[arm] = path
        ours = paths["first_feasible"]
        a = ours["one_account"]
        comparisons = {}
        for arm in CONTROLS:
            b = paths[arm]["one_account"]
            result = paired_rate(a, b)
            diff = result["difference_gp_per_hour"]
            criteria[f"{touch}_higher_rate_than_{arm}"] = diff is not None and diff > 0
            result["gain_at_cost_difference_gp"] = a["gain_at_cost_gp"] - b["gain_at_cost_gp"]
            result["liquidation_difference_gp"] = (
                ours["liquidation_proxy"]["gain_gp"] - paths[arm]["liquidation_proxy"]["gain_gp"]
            )
            result["shared_recovery_difference_bounds_gp"] = wealth_stress(a, b)
            if touch == 0.5:
                criteria[f"paired_day_uncertainty_vs_{arm}"] = (
                    diff is not None and diff > 2 * result["day_block_se"]
                )
                criteria[f"terminal_wealth_vs_{arm}"] = (
                    result["gain_at_cost_difference_gp"] > 0
                    and result["liquidation_difference_gp"] > 0
                    and result["shared_recovery_difference_bounds_gp"][0] > 0
                )
            comparisons[arm] = result
        fallback_dates = sorted(
            {
                native.utc_date(d["ts"])
                for d in ours["decisions"]
                if d["action"] == "accepted" and d["rank"] > 1
            }
        )
        if touch == 0.5:
            criteria["primary_fallback_on_four_dates"] = len(fallback_dates) >= 4
        scenarios[str(touch)] = {
            "paths": paths,
            "comparisons": comparisons,
            "fallback_dates": fallback_dates,
        }
    return dict(
        report,
        scenarios=scenarios,
        criteria=criteria,
        decision="owner_validation_only" if all(criteria.values()) else "missed",
    )


def run(archive, baseline, source_root, output):
    if time.time() < archive_tools.STOP:
        raise ValueError("Grading awaits the completed November 27 terminal capture")
    market, catalogues, available, spec = native_forward_run.inputs(
        archive.resolve(), baseline, source_root
    )

    def existing():
        saved = native_forward_run.read_json(output / "run.json")
        if saved["inputs"] != spec or set(saved["artifacts"]) != set(ARTIFACTS):
            raise ValueError("Existing forward result differs from the verified archive")
        for name, sha in saved["artifacts"].items():
            native_forward_run.check_file(output / name, sha)
        return saved

    if output.exists():
        return existing()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".feasible-forward-") as tmp:
        stage = Path(tmp) / "graded"
        manifest = native_candidates.export(
            native.FIRST_NATIVE,
            END,
            market,
            catalogues,
            stage,
            reference=baseline,
            include_market_catalogue=False,
            catalogue_available_at=available,
        )
        if (
            manifest["source_sha256"] != spec["source_sha256"]
            or manifest["native_reference"]["sha256"] != native_forward_run.BASELINE_SHA256
        ):
            raise ValueError("Verified source changed during reconstruction")
        menus, clocks = load_forward_menus(stage / "native-candidates.csv", manifest)
        captured = native_forward_run.read_json(archive / "outcome/source.json")[
            "outcome_archived_at"
        ]
        report = evaluate(
            menus,
            clocks,
            native.ExecutionTape(market, menus),
            native.past_drop_rates(market, DAYS),
            captured,
        )
        native_forward_run.check_file(
            archive / "outcome/source.json", spec["outcome_marker_sha256"]
        )
        native_forward_run.check_file(market, spec["source_sha256"][str(market)])
        archive_tools.save_json(stage / "economics.json", report)
        result = {
            "study": "feasible_menu_20261120T0100Z_20261126T2300Z",
            "inputs": spec,
            "artifacts": {name: archive_tools.file_hash(stage / name) for name in ARTIFACTS},
        }
        archive_tools.save_json(stage / "run.json", result)
        try:
            stage.rename(output)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            return existing()
        archive_tools.sync_dir(output.parent)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "baseline-manifest", "source-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.archive, args.baseline_manifest, args.source_root, args.output)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"Feasible-menu evaluation unavailable: {exc}\n")
    print(f"Verified feasible-menu evaluation at {args.output}")


if __name__ == "__main__":
    main()
