"""Fit and grade a daily reranker of funded, engine-native one-slot trading alternatives."""

import argparse
import hashlib
import io
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor import quality, reference_data
from ge_advisor.config import Config
from ge_advisor.engine.shadow import FIVE_KNOWN_S
from ge_advisor.engine.tax import net_proceeds
from ml import hourly_regime as hourly
from ml import native_pick_model
from ml import technical_signals as technical
from ml.hourly_regime_economics import paired, stats
from ml.hourly_regime_execution import replay_hourly
from ml.price_ranges import availability
from ml.selloff_execution import BUCKET_S, CAPITAL, Bar, _fetch_log, _records
from ml.snapshots import open_snapshot
from ml.technical_item_effects import FORWARD_START

ARMS = ("engine", "model", "frequency")
SCENARIOS = ((30, 2, 0.5), (30, 2, 1), (180, 6, 0.5))
DAY, HOUR = hourly.DAY, hourly.HOUR
FIRST_NATIVE = int(datetime(2026, 11, 17, 10, tzinfo=UTC).timestamp())


def utc_date(ts):
    return datetime.fromtimestamp(ts, UTC).date().isoformat()


def past_drop_rates(market, fits):
    tape, meta = hourly.read_tape(market, pilot=False, post_end=max(fits) - 3 * HOUR)
    clock = technical.read_clock(market, meta)
    rates = {}
    for fit in fits:
        cutoff = fit - 4 * HOUR
        valid = availability(*clock, cutoff)
        counts, drops = Counter(), Counter()
        for i in range(13, len(valid)):
            ts = meta["first"] + i * HOUR
            if ts + 2 * HOUR + hourly.HOUR_KNOWN_S >= cutoff:
                break
            frame = hourly.at_decision((*tape[:-1], valid), meta, i)
            if frame is not None:
                observed = frame.dropna(subset=["label"])
                counts.update(observed.item_id)
                drops.update(observed.loc[observed.label.eq(1), "item_id"])
        n = counts.total()
        pooled = drops.total() / n if n else None
        item_rates = {i: (drops[i] + 20 * pooled) / (count + 20) for i, count in counts.items()}
        rates[fit] = (n, pooled, item_rates)
    return rates


class ExecutionTape:
    def __init__(self, market, menus):
        first, last = min(menus), max(menus)
        ids = sorted({row["item_id"] for menu in menus.values() for row in menu})
        with open_snapshot(market, market_only=True) as con:
            self.fetches = _fetch_log(con, hourly.EPOCH, 2**63 - 1)
            self.bars = _records(con, ids, first - 13 * BUCKET_S, last + 6 * HOUR)
        self.exempt = reference_data.load_tax_exempt()
        self.latest = max((v[0] for v in self.fetches.values()), default=0)
        self.trails = {}
        for t, menu in menus.items():
            arrived = self.known(t)
            for order in menu:
                i = order["item_id"]
                self.trails[t, i] = [
                    self.bars.get((i, u), Bar()) if u in arrived else Bar()
                    for u in range(t - 13 * BUCKET_S, t - BUCKET_S, BUCKET_S)
                ]

    def known(self, cutoff):
        counts = [
            (t, n)
            for t, (receipt, n) in self.fetches.items()
            if receipt < cutoff and t + FIVE_KNOWN_S <= cutoff
        ]
        suspect = quality.flag_suspects(counts, Config().suspect_share)
        return {t: self.fetches[t][0] for t, _ in counts if t not in suspect}

    def outcomes(self, t, menu, scenario, arrived, cutoff):
        bid_minutes, exit_h, touch = scenario
        end = t + exit_h * HOUR
        grid = range(t, end, BUCKET_S)
        valid = [u for u in grid if u in arrived]
        if end - BUCKET_S + FIVE_KNOWN_S >= min(cutoff, self.latest + 1):
            return [], "open_exit"
        if not valid:
            return [], "no_market_window"
        ready = max(arrived[u] for u in valid) if len(valid) == len(grid) else None
        outcomes = []
        for order in menu:
            i = order["item_id"]
            future = [self.bars.get((i, u)) if u in arrived else None for u in grid]
            filled = replay_hourly(
                order["bid"],
                order["ask"],
                order["qty"],
                i in self.exempt,
                self.trails[t, i],
                future,
                touch,
                bid_minutes,
            )
            outcomes.append(
                dict(
                    order,
                    status="order",
                    label_available_at=ready,
                    valid_market_buckets=len(valid),
                    **filled,
                )
            )
        return outcomes, "scored"


def select_picks(tape, market, menus, fits):
    frequencies = past_drop_rates(market, fits)
    choices, days = {}, {}
    for fit in fits:
        cutoff = fit - BUCKET_S
        past = tape.known(cutoff)
        train = []
        for t, menu in menus.items():
            if t + 2 * HOUR >= cutoff:
                continue
            rows, _ = tape.outcomes(t, menu, SCENARIOS[0], past, cutoff)
            train.extend(rows)
        model = native_pick_model.fit(train, fit)
        n, pooled, rates = frequencies[fit]
        eligible = [r for r in train if r["label_available_at"] is not None]
        days[utc_date(fit)] = {
            **model.diagnostics,
            "frequency_training_rows": n,
            "funded_training_tickets": len(eligible),
            "tickets_with_uncertain_execution": sum(
                r["uncertain_active_buckets"] > 0 for r in eligible
            ),
        }
        for t, menu in menus.items():
            if not fit <= t < fit + DAY:
                continue
            pred = native_pick_model.select(model, menu)
            freq = max(menu, key=lambda r: rates.get(r["item_id"], pooled)) if n else None
            choices[t] = {
                "engine": menu[0]["item_id"],
                "frequency": freq["item_id"] if freq else None,
                "model": pred["item_id"],
                "model_rank": pred["rank"],
                "delta_gp": pred["delta_gp"],
                "model_fallback": pred["fallback"],
                "model_reason": pred["reason"],
            }
    return choices, days


def comparison(samples, hours):
    return {
        "common_clocks": len(samples),
        "arms": {arm: stats([s[arm] for s in samples], hours, exact_minutes=True) for arm in ARMS},
        "pairs": {
            "model-" + b: paired(samples, "model", b, hours) for b in ("engine", "frequency")
        },
    }


def forward_verdict(primary, *, unsupported_input_clocks=0):
    controls = ("engine", "frequency")

    def wins(arms):
        model = arms["model"]
        return all(
            model["matched_gp"] * arms[b]["occupied_minutes"]
            > arms[b]["matched_gp"] * model["occupied_minutes"]
            for b in controls
        )

    by_day = primary["days"]
    expected_dates = {utc_date(FORWARD_START + d * DAY) for d in range(7)}
    if unsupported_input_clocks or any(
        primary["exclusions"].get(k) for k in ("no_frequency_training", "open_exit")
    ):
        return {
            "status": "incomplete",
            "reason": "one or more input clocks or baseline picks are unknown",
        }
    scored = (primary, *by_day.values())
    if set(by_day) != expected_dates or any(
        not sample["common_clocks"] or any(sample["arms"][a]["occupied_minutes"] <= 0 for a in ARMS)
        for sample in scored
    ):
        return {"status": "incomplete", "reason": "missing comparable occupied time on a date"}
    comparisons = [primary["all_issued_pairs"]["model-" + b] for b in controls]
    winning_days = [day for day, result in by_day.items() if wins(result["arms"])]
    conditions = {
        "beats_both_per_occupied_hour": wins(primary["arms"]),
        "beats_both_on_five_dates": len(winning_days) >= 5,
        "changed_a_native_ticket": primary["pairs"]["model-engine"]["identical"]
        < primary["common_clocks"],
        "strict_lower_bounds_positive": all(
            comparison["wealth_delta_per_reserved_bounds"][0] > 0 for comparison in comparisons
        ),
    }
    return {
        "status": "eligible_for_further_evaluation" if all(conditions.values()) else "missed",
        "winning_days": winning_days,
        "conditions": conditions,
    }


def load_menus(candidates, clocks_file):
    """Verify the candidate file, funding and rank-one terms against its clock manifest."""
    raw = candidates.read_bytes()
    manifest_bytes = clocks_file.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["candidates_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("Candidate file does not match its frozen manifest")
    manifest["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    frame = pd.read_csv(io.BytesIO(raw))
    frame = frame.loc[frame["rank"] <= 5].sort_values(["ts", "rank"])
    numbers = ["rank", "item_id", "ts", "bid", "ask", "qty", "rank_ep", "unit_profit"]
    if not np.isfinite(frame[numbers].to_numpy(dtype=float)).all():
        raise ValueError("Missing native economic or model inputs")
    integer_fields = [c for c in numbers if c != "rank_ep"]
    if not (
        frame[integer_fields].mod(1).eq(0).all().all()
        and frame[["rank", "item_id", "bid", "qty"]].gt(0).all().all()
        and frame.ask.gt(frame.bid).all()
        and (frame.bid * frame.qty <= CAPITAL).all()
    ):
        raise ValueError("Invalid or unfunded native menu ticket")
    exempt = reference_data.load_tax_exempt()
    if any(
        r.unit_profit != net_proceeds(r.ask, r.item_id in exempt) - r.bid
        for r in frame.itertuples()
    ):
        raise ValueError("Native after-tax spread differs from quoted ticket")
    if manifest["top_k"] is not None and manifest["top_k"] < 5:
        raise ValueError("Export must retain at least the first five alternatives per native menu")
    clocks = manifest["clocks"]
    grid = set(range(manifest["start"], manifest["stop_exclusive"], HOUR))
    if grid != {r["ts"] for r in clocks}:
        raise ValueError("Clock manifest has missing or unexpected hours")
    if len({r["ts"] for r in clocks}) != len(clocks):
        raise ValueError("Expected unique issue clocks")
    menus = {int(t): g.to_dict("records") for t, g in frame.groupby("ts")}
    if not menus:
        raise ValueError("No funded native menus")
    for clock in clocks:
        t = clock["ts"]
        menu = menus.get(t, [])
        if [r["rank"] for r in menu] != list(range(1, min(5, clock["exported"]) + 1)):
            raise ValueError("Missing native alternatives or invalid rank order")
        if len({r["item_id"] for r in menu}) != len(menu):
            raise ValueError("Duplicate native item at a clock")
        if clock["status"] == "order":
            if t not in menus or any(
                menus[t][0][k] != clock[k] for k in ("item_id", "bid", "ask", "qty")
            ):
                raise ValueError("Menu first choice disagrees with the native ticket")
        elif t in menus:
            raise ValueError("Candidate list on a clock without an engine order")
    if menus.keys() - {r["ts"] for r in clocks}:
        raise ValueError("Menu has no matching engine clock")
    return manifest, menus


def evaluate(market, candidates, clocks_file, *, forward=False):
    manifest, menus = load_menus(candidates, clocks_file)
    clocks = manifest["clocks"]
    tape = ExecutionTape(market, menus)
    if forward:
        fits = [FORWARD_START + d * DAY for d in range(7)]
        expected = set(range(FIRST_NATIVE, FORWARD_START + 7 * DAY, HOUR))
        if expected - {r["ts"] for r in clocks}:
            raise ValueError(
                "Forward replay requires the full training grid and all 168 evaluation clocks"
            )
        last_bar = fits[-1] + DAY + 5 * HOUR - BUCKET_S
        if (
            tape.latest < last_bar + FIVE_KNOWN_S
            or max(tape.known(tape.latest + 1), default=0) < last_bar
        ):
            raise ValueError("Forward replay requires a tape covering the final six-hour exit")
    else:
        fits = sorted({t // DAY * DAY for t in menus if t < FORWARD_START})
    choices, days = select_picks(tape, market, menus, fits)
    final = tape.known(tape.latest + 1)
    report = {
        "source_sha256": hourly.digest(market),
        "candidates_sha256": manifest["candidates_sha256"],
        "clocks_sha256": manifest["manifest_sha256"],
        "training": days,
        "scenarios": {},
        "input_status_counts": dict(
            Counter(r["status"] for r in clocks if r["ts"] // DAY * DAY in fits)
        ),
        "issued": len(choices),
        "changed_picks": sum(p["model"] != p["engine"] for p in choices.values()),
    }
    for bid_minutes, hours, touch in SCENARIOS:
        matched, exclusions, reserved = {}, Counter(), []
        for t, pick in choices.items():
            results, status = tape.outcomes(
                t, menus[t], (bid_minutes, hours, touch), final, tape.latest + 1
            )
            if status == "scored":
                tickets = {r["item_id"]: r for r in results}
            else:
                tickets = {
                    r["item_id"]: dict(
                        r,
                        status=status,
                        pnl_lower_gp=-r["bid"] * r["qty"],
                        pnl_upper_gp=r["qty"]
                        * max(0, net_proceeds(r["ask"], r["item_id"] in tape.exempt) - r["bid"]),
                    )
                    for r in menus[t]
                }
            if pick["frequency"] is not None and status != "open_exit":
                reserved.append({arm: tickets[pick[arm]] for arm in ARMS})
            if status != "scored" or pick["frequency"] is None:
                exclusions[status if status != "scored" else "no_frequency_training"] += 1
                continue
            by_id = {r["item_id"]: r for r in results}
            matched[t] = {arm: by_id[pick[arm]] for arm in ARMS}
        report["scenarios"][f"bid{bid_minutes}m-exit{hours}h-touch{touch}"] = {
            **comparison(list(matched.values()), hours),
            "exclusions": dict(exclusions),
            "all_issued_pairs": {
                "model-" + b: paired(reserved, "model", b, hours) for b in ("engine", "frequency")
            },
            "clock_ids": list(matched),
            "days": {
                utc_date(f): comparison([s for t, s in matched.items() if f <= t < f + DAY], hours)
                for f in fits
            },
        }
    if forward:
        report["decision"] = forward_verdict(
            report["scenarios"]["bid30m-exit2h-touch0.5"],
            unsupported_input_clocks=sum(
                n
                for status, n in report["input_status_counts"].items()
                if status not in ("order", "abstained")
            ),
        )
    return report, choices


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("market", type=Path)
    p.add_argument("candidates", type=Path)
    p.add_argument("clocks", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--forward", action="store_true")
    args = p.parse_args()
    report, picks = evaluate(args.market, args.candidates, args.clocks, forward=args.forward)
    args.output.mkdir(parents=True, exist_ok=True)
    picks_bytes = (json.dumps(picks, indent=2, allow_nan=False) + "\n").encode()
    if args.forward:
        report["choices_sha256"] = hashlib.sha256(picks_bytes).hexdigest()
    (args.output / "economics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (args.output / "choices.json").write_bytes(picks_bytes)
