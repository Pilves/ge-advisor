"""Settle pre-issued four-hour rebound and time-of-day paper policies on matched native clocks."""

import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from ml import day_low_study as economic
from ml import day_low_watch as watch
from ml.day_low_execution import SwingTape
from ml.native_pick_replay import utc_date
from ml.native_vintages import FIRST_ISSUE, ISSUE_END
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

ARMS = ("model", "calendar", "frequency", "engine")


def verify(job, ts, model_hash, frequency_hash):
    path = job / "forecasts" / f"{ts}.json"
    witness_path = job / "receipts" / f"{ts}.json"
    if not path.is_file() or not witness_path.is_file():
        return None
    rec = json.loads(path.read_bytes())
    receipt = json.loads(witness_path.read_bytes())
    seen = receipt["seen_ns"]
    if (
        receipt["forecast_sha256"] != digest(path)
        or receipt["issue"] != ts
        or rec["issue_ts"] != ts
        or rec["kind"] != "preissued_four_hour_paper_watch"
        or rec["model_sha256"] != model_hash
        or rec["frequency_sha256"] != frequency_hash
        or rec["exit_ts"] != ts + 4 * 3600
        or rec["exit_window_end_ts"] != ts + economic.GAP
        or set(rec["orders"]) != set(ARMS) - {"engine"}
        or type(seen) is not int
        or rec["input_receipts_before"] > rec["issued_at"]
        or rec["issued_at"] * 10**9 > seen
    ):
        raise ValueError("Inconsistent dated swing forecast or receipt")
    return rec if seen < ts * 10**9 else None


def grade(job: Path, market: Path | None, native, *, as_of):
    """native contains only previously verified native orders/abstentions, keyed by UTC issue."""
    model_hash, frequency_hash = digest(watch.FROZEN), digest(watch.FREQUENCIES)
    statuses, clocks = {}, []
    source = open_snapshot(market, market_only=True) if market is not None else nullcontext()
    with source as conn:
        tape = SwingTape(conn, as_of) if conn is not None else None
        for t in range(FIRST_ISSUE, ISSUE_END, 3600):
            if t >= as_of:
                statuses[t] = "upcoming"
                continue
            rec = verify(job, t, model_hash, frequency_hash)
            if rec is None:
                statuses[t] = "no_timely_swing_watch"
                continue
            if t not in native:
                statuses[t] = "no_timely_native_decision"
                continue
            if tape is None:
                statuses[t] = "no_terminal_market"
                continue
            if tape.coverage(t)["available_at"] is None:
                statuses[t] = "missing_outcome_window"
                continue
            settled = {}
            orders = {**rec["orders"], "engine": native[t]}
            for arm, order in orders.items():
                if order is None:
                    continue
                r = tape.settle(t, order["item_id"], order["bid"], order["qty"])
                if (
                    r["status"] != "scored"
                    or r["qty"] != order["qty"]
                    or r["qty"] > order["buy_limit"]
                ):
                    raise ValueError("A verified paper order has inconsistent terms")
                settled[arm] = dict(
                    r, buy_limit=order["buy_limit"], buy_limit_group=order["buy_limit_group"]
                )
            clocks.append(dict(ts=t, coverage="complete", outcomes=settled))
            statuses[t] = "matched"
    comparisons = economic.summarize(clocks, policies=ARMS)
    arms = comparisons["by_arm"]

    def better(account, field):
        values = {a: arms[a][account][field] for a in ARMS}
        return all(v is not None for v in values.values()) and all(
            values["calendar"] > values[a] for a in ARMS if a != "calendar"
        )

    calendar = arms["calendar"]["one_account"]
    positive_dates = sum(
        d["accepted"] > 0 and d["gain_at_cost_gp"] > 0 for d in calendar["days_by_issue"].values()
    )
    criteria = dict(
        beats_controls_on_one_account=better("one_account", "gp_per_occupied_hour_at_cost"),
        beats_controls_independently=better("independent", "gp_per_reserved_hour"),
        positive_funded_dates=positive_dates,
    )
    return dict(
        study="four_hour_calendar_forward",
        market_sha256=digest(market) if market is not None else None,
        as_of=as_of,
        hours=dict(Counter(statuses.values())),
        status_by_issue=statuses,
        matched_by_date=dict(Counter(utc_date(c["ts"]) for c in clocks)),
        matched_cohort=comparisons,
        criteria=criteria,
        complete_coverage=len(clocks) == 168,
        matched_subset_meets_criteria=criteria["beats_controls_on_one_account"]
        and criteria["beats_controls_independently"]
        and positive_dates >= 4,
    )
