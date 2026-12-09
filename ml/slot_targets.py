"""One-slot profit thresholds and hindsight schedules on original, fixed native quotes."""

from bisect import bisect_left
from collections import defaultdict

from ml.native_bankroll import fund, optional_int
from ml.native_pick_replay import utc_date
from ml.selloff_execution import CAPITAL

TARGETS = (50_000, 100_000)


def best_schedule(menus, clocks, eligible):
    """Maximize fixed-menu total GP with one slot and waiting allowed. Ties retain waiting."""
    gains = [0] * (len(clocks) + 1)
    steps = [None] * len(clocks)
    for n in range(len(clocks) - 1, -1, -1):
        t = clocks[n]
        gains[n] = gains[n + 1]
        for row in menus[t]:
            if not eligible(row):
                continue
            end = t + row["occupied_minutes"] * 60
            next_n = bisect_left(clocks, end, n + 1)
            value = row["realized_matched_gp"] + gains[next_n]
            if value > gains[n]:
                gains[n] = value
                steps[n] = (row, next_n)
    path = []
    n = 0
    while n < len(clocks):
        if steps[n] is None:
            n += 1
        else:
            row, n = steps[n]
            path.append(row)
    if sum(r["realized_matched_gp"] for r in path) != gains[0]:
        raise ValueError("Hindsight schedule and value differ")
    return path


def allowance_key(order):
    group = optional_int(order.get("buy_limit_group"))
    return ("item", order["item_id"]) if group is None else ("group", group)


def funded_hindsight(menus, clocks, *, complete_prints=False):
    """Construct one fully liquid positive-return path, replanning with accrued debits."""
    cash = CAPITAL
    debits = defaultdict(list)
    path = []
    start = 0

    def eligible(row):
        limit = optional_int(row.get("buy_limit"))
        used = sum(q for expiry, q in debits[allowance_key(row)] if expiry > row["ts"])
        return (
            limit is not None
            and row["qty"] <= limit - used
            and row["qty"] * row["bid"] <= cash
            and row["inventory"] == 0
            and row["net_cash_flow_gp"] > 0
            and (not complete_prints or not row["uncertain_active_buckets"])
        )

    while start < len(clocks):
        remaining = best_schedule(menus, clocks[start:], eligible)
        if not remaining:
            break
        row = remaining[0]
        path.append(row)
        end = row["ts"] + row["occupied_minutes"] * 60
        debits[allowance_key(row)].append((min(end, row["ts"] + 1800) + 14400, row["bought"]))
        cash += row["net_cash_flow_gp"]
        start = bisect_left(clocks, end, start + 1)
    account = fund(path)
    if (
        account["accepted"] != len(path)
        or account["ending_cash_gp"] != cash
        or account["inventory"]
    ):
        raise ValueError("Selected hindsight trades fail the independent one-slot account")
    return path


def calendar_summary(path, start, end):
    if end <= start or any(
        r["ts"] < start or r["ts"] + 60 * r["occupied_minutes"] > end for r in path
    ):
        raise ValueError("Orders outside the calendar window")
    days = {}
    for midnight in range(start // 86400 * 86400, end, 86400):
        date = utc_date(midnight)
        rows = [r for r in path if utc_date(r["ts"]) == date]
        seconds = min(midnight + 86400, end) - max(midnight, start)
        gp = sum(r["realized_matched_gp"] for r in rows)
        days[date] = {
            "orders": len(rows),
            "calendar_hours": seconds / 3600,
            "gp": gp,
            "gp_per_calendar_hour": gp * 3600 / seconds,
        }
    gain = sum(r["realized_matched_gp"] for r in path)
    minutes = sum(r["occupied_minutes"] for r in path)
    if gain != sum(v["gp"] for v in days.values()):
        raise ValueError("Per-date attribution does not reconcile")
    positive_by_item = defaultdict(int)
    for row in path:
        positive_by_item[row["item_id"]] += max(0, row["realized_matched_gp"])
    return {
        "orders": len(path),
        "occupied_minutes": minutes,
        "gain_at_cost_gp": gain,
        "calendar_hours": (end - start) / 3600,
        "gp_per_calendar_hour": gain * 3600 / (end - start),
        "gp_per_occupied_hour": gain * 60 / minutes if minutes else None,
        "dates": days,
        "orders_meeting_occupied_target": {
            str(target): sum(
                60 * r["realized_matched_gp"] >= target * r["occupied_minutes"] for r in path
            )
            for target in TARGETS
        },
        "window_meets_calendar_target": {str(k): gain * 3600 >= k * (end - start) for k in TARGETS},
        "inventory_units_across_tickets": sum(r["inventory"] for r in path),
        "distinct_items": len({r["item_id"] for r in path}),
        "positive_gain_by_item": dict(positive_by_item),
    }


def released_tickets(account):
    rows = []
    for event in account["ledger"]:
        if event["event"] == "released":
            rows.append(
                {
                    "ts": event["issue"],
                    "item_id": event["item_id"],
                    "occupied_minutes": (event["ts"] - event["issue"]) // 60,
                    "realized_matched_gp": event["net_cash_flow_gp"] + event["retained_cost_gp"],
                    "inventory": event["retained_units"],
                }
            )
    if (
        len(rows) != account["accepted"]
        or sum(r["realized_matched_gp"] for r in rows) != account["gain_at_cost_gp"]
        or sum(r["occupied_minutes"] for r in rows) != account["occupied_minutes"]
    ):
        raise ValueError("Releases differ from funded account aggregates")
    return rows


def elapsed_windows(path, start, end):
    """Credit each ticket's at-cost gain once at release, including quiet calendar hours."""
    if start >= end or (end - start) % 3600:
        raise ValueError("Expected an integer number of calendar hours")
    hours = [0] * ((end - start) // 3600)
    for row in path:
        release = row["ts"] + 60 * row["occupied_minutes"]
        if not start <= row["ts"] < release <= end:
            raise ValueError("Trade outside the calendar window")
        hours[(release - start - 1) // 3600] += row["realized_matched_gp"]
    summary = {}
    for length in (1, 8):
        gains = [sum(hours[n : n + length]) for n in range(len(hours) - length + 1)]
        summary[str(length)] = {
            "windows": len(gains),
            "maximum_gp_per_calendar_hour": max(gains) / length if gains else None,
            "windows_meeting_target": {
                str(k): sum(g >= k * length for g in gains) for k in TARGETS
            },
        }
    return summary


def weekly_scorecard(result):
    """Measure both thresholds on the funded ledgers of the registered week."""
    from ml import feasible_menu_forward as window
    from ml import state_screen_forward as state

    if result.get("decision") == "incomplete":
        return {
            "status": "incomplete",
            "reason": result.get("reason", "registered grading incomplete"),
        }
    if result.get("decision") not in ("missed", "owner_validation_only"):
        raise ValueError("Expected the registered state-aware week result")
    if result.get("scheduled_hours") != len(window.ISSUES):
        raise ValueError("Wrong number of decision hours")
    results = {}
    start, end = window.ISSUES[0], window.TERMINAL
    for touch in state.TOUCHES:
        key = str(touch)
        results[key] = {}
        for arm in state.ARMS:
            path = result["paths"][key][arm]
            if [d["ts"] for d in path["decisions"]] != list(window.ISSUES):
                raise ValueError("Incomplete decision calendar")
            account = path["account"]
            tickets = released_tickets(account)
            scores = calendar_summary(tickets, start, end)
            scores["elapsed_windows"] = elapsed_windows(tickets, start, end)
            sale = result["scenarios"][key]["arms"][arm]["liquidation_proxy"]
            cash = account["ending_cash_gp"] + sale["net_proceeds_gp"]
            if cash != sale["ending_liquid_cash_gp"]:
                raise ValueError("Terminal cash does not reconcile")
            scores.update(
                remaining_units_after_sale=sum(sale["unpriced_units_by_item"].values()),
                cash_after_sale=cash,
                cash_change_per_calendar_hour_after_sale=(cash - account["starting_cash_gp"])
                * 3600
                / (end + 1800 - start),
            )
            results[key][arm] = scores
    return {"status": "scored", "source_decision": result["decision"], "settings": results}


def main():
    import argparse
    import json
    from pathlib import Path

    from ml import native_forward_run as custody
    from ml import state_screen_forward as state

    parser = argparse.ArgumentParser(
        description="Measure the 50k and 100k targets on a verified weekly run."
    )
    parser.add_argument("result_directory", type=Path)
    args = parser.parse_args()
    try:
        manifest = custody.read_json(args.result_directory / "run.json")
        if manifest["study"] != state.STUDY:
            raise ValueError("Wrong study for the slot targets")
        path = args.result_directory / "economics.json"
        custody.check_file(path, manifest["artifacts"]["economics.json"])
        print(json.dumps(weekly_scorecard(custody.read_json(path)), indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"Slot target scorecard unavailable: {exc}\n")


if __name__ == "__main__":
    main()
