"""Score frozen account-aware ML, native and frequency paths on the registered forward week."""

from collections import Counter
from collections.abc import Mapping

from ml import feasible_menu_forward as funded
from ml.native_pick_replay import utc_date

ARMS = ("learned_five", "engine", "frequency")
TOUCHES = ("0.5", "1")


def outcome_summary(path, account, tape, known):
    offers = {r["ts"]: r["qty"] for r in account["ledger"] if r["event"] == "accepted"}
    closed = [r for r in account["ledger"] if r["event"] == "released"]
    bought = sum(r["purchased_units"] for r in closed)
    residual = sum(r["retained_units"] for r in closed)
    quoted = sum(offers.values())
    decisions = path["decisions"]
    switches = Counter(
        utc_date(d["ts"]) for d in decisions if d["action"] == "accepted" and d["chosen_rank"] > 1
    )
    liquidation = funded.liquidation(account, tape, known)
    liquidation["ending_liquid_cash_gp"] = (
        account["ending_cash_gp"] + liquidation["net_proceeds_gp"]
    )
    late = []
    for event in closed:
        # The last active bar can determine proceeds, remaining stock, or an unfilled release.
        release = event["ts"]
        next_issue = (release + 3599) // 3600 * 3600
        if next_issue not in funded.ISSUES:
            continue
        bar = release - 300
        receipt = (
            known[bar]
            if isinstance(known, Mapping)
            else getattr(tape, "fetches", {}).get(bar, (None,))[0]
        )
        if receipt is None or receipt >= next_issue:
            late.append(
                {
                    "order_issue": event["issue"],
                    "release": release,
                    "next_issue": next_issue,
                    "last_settlement_bucket": bar,
                    "public_receipt": receipt,
                    "terminal_sale_units": event["liquidated"],
                }
            )
    dates = {utc_date(t): account["days_by_issue"].get(utc_date(t), {}) for t in funded.DAYS}
    return {
        **{k: v for k, v in account.items() if k != "ledger"},
        "days_by_issue": dates,
        "last_settlement_bar_late_or_unverified": late,
        "decision_status": dict(Counter(d["action"] for d in decisions)),
        "own_native_deviations_by_date": dict(sorted(switches.items())),
        "gain_at_cost_per_calendar_hour": account["gain_at_cost_gp"] / 168,
        "quoted_units": quoted,
        "bought_units": bought,
        "sold_at_ask_units": sum(r["sold_at_ask"] for r in closed),
        "terminal_dump_units": sum(r["liquidated"] for r in closed),
        "residual_units": residual,
        "bought_share_of_quoted_units": bought / quoted if quoted else None,
        "residual_share_of_bought_units": residual / bought if bought else None,
        "partially_bought_orders": sum(
            0 < r["purchased_units"] < offers[r["issue"]] for r in closed
        ),
        "residual_lots": sum(r["retained_units"] > 0 for r in closed),
        "liquidation_proxy": liquidation,
    }


def evaluate(paths, tape, known):
    """Use shared prices for inventory stress and a separate one-slot terminal liquidation."""
    schedule = list(funded.ISSUES)
    coverage_errors = {}
    for touch in TOUCHES:
        for arm in ARMS:
            decisions = paths.get(touch, {}).get(arm, {}).get("decisions", [])
            if [d["ts"] for d in decisions] != schedule:
                coverage_errors[f"{touch}_{arm}"] = "missing, duplicate or out-of-order issue clock"
            elif any(d["action"] not in ("accepted", "busy", "abstain") for d in decisions):
                coverage_errors[f"{touch}_{arm}"] = "unsupported decision"
    execution_gaps = [t for t in range(funded.START, funded.TERMINAL, 300) if t not in known]
    liquidation_gaps = [
        t for t in range(funded.TERMINAL, funded.TERMINAL + 1800, 300) if t not in known
    ]
    report = {
        "scheduled_issues": len(schedule),
        "calendar_hours": 168,
        "issue_counts_by_date": dict(Counter(utc_date(t) for t in schedule)),
        "coverage_errors": coverage_errors,
        "missing_execution_buckets": execution_gaps,
        "missing_liquidation_buckets": liquidation_gaps,
    }
    if coverage_errors or execution_gaps or liquidation_gaps:
        return dict(report, decision="incomplete", criteria={}, scenarios={})

    criteria, scenarios = {}, {}
    for touch in TOUCHES:
        accounts, arms, comparisons = {}, {}, {}
        for arm in ARMS:
            p = paths[touch][arm]
            a = p["account"]
            # JSON represents item IDs in an inventory dictionary as strings.
            accounts[arm] = dict(a, inventory={int(i): lot for i, lot in a["inventory"].items()})
            arms[arm] = outcome_summary(p, accounts[arm], tape, known)
        ml = accounts["learned_five"]
        for arm in ("engine", "frequency"):
            control = accounts[arm]
            pair = funded.paired_rate(ml, control)
            rate = pair["difference_gp_per_hour"]
            se = pair["day_block_se"]
            pair["cash_difference_gp"] = ml["ending_cash_gp"] - control["ending_cash_gp"]
            pair["cost_marked_wealth_difference_gp"] = (
                ml["gain_at_cost_gp"] - control["gain_at_cost_gp"]
            )
            pair["liquidation_difference_gp"] = (
                arms["learned_five"]["liquidation_proxy"]["gain_gp"]
                - arms[arm]["liquidation_proxy"]["gain_gp"]
            )
            pair["shared_recovery_difference_bounds_gp"] = funded.wealth_stress(ml, control)
            pair["rate_minus_two_day_block_se"] = rate - 2 * se if rate is not None else None
            criteria[f"{touch}_higher_rate_vs_{arm}"] = rate is not None and rate > 0
            criteria[f"{touch}_higher_cost_marked_wealth_vs_{arm}"] = (
                pair["cost_marked_wealth_difference_gp"] > 0
            )
            criteria[f"{touch}_higher_liquidation_wealth_vs_{arm}"] = (
                pair["liquidation_difference_gp"] > 0
            )
            if touch == "0.5":
                criteria[f"primary_robust_terminal_wealth_vs_{arm}"] = (
                    pair["shared_recovery_difference_bounds_gp"][0] > 0
                )
                criteria[f"primary_day_block_gain_vs_{arm}"] = rate is not None and rate > 2 * se
            comparisons[arm] = pair
        if touch == "0.5":
            criteria["primary_deviates_on_four_dates"] = (
                len(arms["learned_five"]["own_native_deviations_by_date"]) >= 4
            )
        scenarios[touch] = {"arms": arms, "comparisons": comparisons}
    return dict(
        report,
        scenarios=scenarios,
        criteria=criteria,
        decision="owner_validation_only" if all(criteria.values()) else "missed",
    )
