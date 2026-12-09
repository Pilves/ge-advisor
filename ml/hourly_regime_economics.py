"""Score the frozen hourly picks. All inputs are explicitly named research snapshot copies."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from ge_advisor import reference_data
from ge_advisor.engine.tax import net_proceeds
from ml.hourly_regime_execution import replay_hourly
from ml.selloff_execution import CAPITAL, Bar, _market, offers, replay
from ml.snapshots import open_snapshot

ARMS = ("post", "pooled", "regime", "item", "engine")
MODELS = {
    "regime": ARMS[:3],
    "ta": ("base", "trend", "flow", "combined"),
    "ta_identity": ("identity", "identity_ta"),
    "ta_identity_forward": ("identity", "identity_ta"),
}
TARGET_ALIGNED_SCENARIOS = ((3, 6, 0.5), (3, 6, 1), (0.5, 2, 0.5))
SCENARIOS = {
    "regime": ((0.5, 2, 0.5), (0.5, 2, 1), (0.5, 6, 0.5), (0.5, 6, 1), (3, 6, 0.5), (3, 6, 1)),
    "ta": TARGET_ALIGNED_SCENARIOS,
    "ta_identity": TARGET_ALIGNED_SCENARIOS,
    "ta_identity_forward": TARGET_ALIGNED_SCENARIOS,
}
DAY = 86400
BUCKET_S = 300
FIRST_TEST = int(datetime(2026, 10, 23, tzinfo=UTC).timestamp())
FORWARD_FIRST = int(datetime(2026, 11, 20, tzinfo=UTC).timestamp())
FORWARD_STOP = FORWARD_FIRST + 7 * DAY
FORWARD_EXIT = FORWARD_STOP - 3600 + 6 * 3600


def date(ts):
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d")


def read_picks(path, arms=ARMS, *, forward=False):
    """One dated choice per strategy and issued hour, before any execution joins."""
    start, stop = (FORWARD_FIRST, FORWARD_STOP) if forward else (FIRST_TEST, FIRST_TEST + 28 * DAY)
    scores = {}
    with path.open() as fp:
        for row in csv.DictReader(fp):
            t = int(row["ts"])
            if t % 3600 or not start <= t < stop:
                raise ValueError(
                    "Expected a whole post-epoch UTC hour within the registered test window"
                )
            for arm in arms[:-1]:
                if row[arm + "_watch"] not in ("True", "1", "true"):
                    continue
                if (t, arm) in scores:
                    raise ValueError(f"Duplicate {arm} pick at {t}")
                scores[t, arm] = (int(row["item_id"]), float(row["reference_gp"]))
    times = sorted({t for t, _ in scores})
    if not times or any((t, arm) not in scores for t in times for arm in arms[:-1]):
        raise ValueError("Expected one pick for each forecast strategy on every issued clock")
    return times, scores


def limits(ids, market, catalogues, owner):
    dated = defaultdict(list)
    for source in dict.fromkeys([*catalogues, owner, market]):
        with open_snapshot(source, market_only=True) as c:
            for i, limit, at in c.execute(
                "SELECT item_id,buy_limit,updated_at FROM items WHERE buy_limit>0"
            ):
                if i in ids:
                    dated[i].append((at, limit))
    with open_snapshot(owner) as c:
        for i, at, limit in c.execute(
            "SELECT r.item_id,e.shown_ts,e.buy_limit FROM recommendation_exposures e "
            "JOIN screener_recommendations r USING (rec_id) WHERE e.buy_limit>0"
        ):
            if i in ids:
                dated[i].append((at, limit))
    return dated


def stats(samples, hours, *, exact_minutes=False):
    """Pool the GP and time separately, including nonfills and positions left unsold."""
    orders = [s for s in samples if s["status"] == "order"]

    def total(k):
        return sum(s[k] for s in orders)

    def per(x, denom):
        return round(x / denom, 3) if denom else None

    minutes = total("occupied_minutes")
    occupied = minutes / 60
    reserve = len(samples) * hours
    cash, matched = total("net_cash_flow_gp"), total("realized_matched_gp")
    low, high = total("pnl_lower_gp"), total("pnl_upper_gp")
    # Earliest possible completed trade: first buy bar, one reaction bar, then its sale bar.
    min_hours = sum(
        1 / 3 if s["uncertain_active_buckets"] else s["occupied_minutes"] / 60 for s in orders
    )
    max_hours = sum(
        hours if s["uncertain_active_buckets"] else s["occupied_minutes"] / 60 for s in orders
    )
    interval = [v / h for v in (low, high) for h in (min_hours, max_hours)] if min_hours else []
    return dict(
        opportunities=len(samples),
        orders=len(orders),
        missed=sum(s["bought"] == 0 for s in orders),
        residual_lots=sum(s["inventory"] > 0 for s in orders),
        unsold_at_cost_gp=matched - cash,
        uncertain=sum(s["uncertain_active_buckets"] > 0 for s in orders),
        **({"occupied_minutes": minutes} if exact_minutes else {}),
        occupied_h=round(occupied, 3),
        reserved_h=reserve,
        cash_gp=cash,
        matched_gp=matched,
        cash_per_occupied=per(cash, occupied),
        matched_per_occupied=per(matched, occupied),
        cash_per_reserved=per(cash, reserve),
        matched_per_reserved=per(matched, reserve),
        wealth_per_occupied_bounds=[round(min(interval), 3), round(max(interval), 3)]
        if interval
        else None,
    )


def paired(samples, left, right, hours):
    """Identical orders share every missing print, so their paired difference is exactly zero."""
    lo = hi = same = 0

    def ticket(order):
        return tuple(order.get(k) for k in ("status", "item_id", "bid", "ask", "qty"))

    for sample in samples:
        a, b = sample[left], sample[right]
        if ticket(a) == ticket(b):
            same += 1
        else:
            lo += a.get("pnl_lower_gp", 0) - b.get("pnl_upper_gp", 0)
            hi += a.get("pnl_upper_gp", 0) - b.get("pnl_lower_gp", 0)
    n = len(samples)
    return {
        "n": n,
        "identical": same,
        "wealth_delta_per_reserved_bounds": [round(v / (n * hours), 3) for v in (lo, hi)]
        if n
        else None,
    }


def run(picks_file, prefix, *, market, extension, catalogues, owner, engine_picks, study="regime"):
    models = MODELS[study]
    baseline, *candidates = models
    arms = (*models, "item", "engine")
    all_policies_key = {4: "all_four", 5: "all_five", 6: "all_six"}[len(arms)]
    forward = study == "ta_identity_forward"
    first_fold, span, nfolds = (FORWARD_FIRST, DAY, 7) if forward else (FIRST_TEST, 7 * DAY, 4)
    times, picks = read_picks(picks_file, arms, forward=forward)
    engine = {r["ts"]: r for r in json.loads(engine_picks.read_text())}
    ids = {i for i, _ in picks.values()} | {
        r["item_id"] for r in engine.values() if r.get("item_id")
    }
    provenance = limits(ids, market, catalogues, owner)
    _, arrived, tape, _ = _market(
        market,
        extension,
        sorted(ids),
        min(times) - 13 * BUCKET_S,
        FORWARD_EXIT if forward else max(times) + 6 * 3600,
    )
    exemptions = reference_data.load_tax_exempt()
    final = max(arrived, default=0)
    if forward and final < FORWARD_EXIT - BUCKET_S:
        raise ValueError("Forward execution requires a closed tape through 2026-11-27 05:00 UTC")
    if not arrived:
        raise ValueError("No eligible five-minute execution tape in the registered window")

    def ticket(t, arm):
        if arm == "engine":
            e = engine.get(t, {})
            if e.get("status") != "order":
                return {"status": e.get("status", "engine_input_unavailable")}
            return {k: e[k] for k in ("status", "item_id", "bid", "ask", "qty")}
        i, reference = picks[t, arm]
        dated_limit = max((p for p in provenance[i] if p[0] < t), default=(0, None))[1]
        bid, ask, qty = offers(reference, dated_limit)
        return dict(
            status="unsized" if qty is None else "order" if qty else "abstained",
            item_id=i,
            bid=bid,
            ask=ask,
            qty=qty,
        )

    tickets = {(t, a): ticket(t, a) for t in times for a in arms}
    report = {
        "forecast_opportunities": len(times),
        "clock_range": [times[0], times[-1]],
        "folds": {},
        "last_usable_execution_bucket": final,
        "scenarios": {},
    }
    if forward:
        report["forward_picks_sha256"] = hashlib.sha256(picks_file.read_bytes()).hexdigest()
    for j in range(nfolds):
        start = first_fold + j * span
        clocks = [t for t in times if start <= t < start + span]
        report["folds"]["fold_" + str(j + 1)] = {
            "start": date(start),
            "forecast_clocks": len(clocks),
        }
    raw = []
    for bid_hours, hrs, touch in SCENARIOS[study]:
        full = {}
        for t in times:
            clock = range(t, t + hrs * 3600, BUCKET_S)
            available = sum(tick in arrived for tick in clock)
            if t + hrs * 3600 - BUCKET_S > final:
                reason = "exit_not_elapsed"
            elif not available:
                reason = "no_market_window"
            else:
                reason = None
            row = {}
            seen = {}
            for a in arms:
                terms = tickets[t, a]
                if reason or terms["status"] != "order":
                    row[a] = terms | {"status": reason or terms["status"]}
                    continue
                i, bid, ask, n = (terms[k] for k in ("item_id", "bid", "ask", "qty"))
                key = i, bid, ask, n
                if key not in seen:
                    trail = [
                        tape.get((i, u), Bar()) if arrived.get(u, t) < t else Bar()
                        for u in range(t - 13 * BUCKET_S, t - BUCKET_S, BUCKET_S)
                    ]
                    future = [tape.get((i, u)) if u in arrived else None for u in clock]
                    args = (bid, ask, n, i in exemptions, trail, future, touch)
                    results = replay_hourly(*args, int(bid_hours * 60))
                    if bid_hours == 0.5:
                        old = replay(*args)
                        assert all(results[k] == v for k, v in old.items())
                    assert (
                        results["bought"]
                        == results["sold_at_ask"] + results["liquidated"] + results["inventory"]
                    )
                    assert (
                        results["net_cash_flow_gp"] + bid * results["inventory"]
                        == results["realized_matched_gp"]
                    )
                    seen[key] = terms | results
                row[a] = seen[key]
                raw.append(dict(ts=t, arm=a, bid_h=bid_hours, exit_h=hrs, touch=touch, **row[a]))
            full[t] = row
        cell = {}
        groups = {all_policies_key: arms, "all_watches": arms[:-1]}
        for g, compared in groups.items():
            common = [
                t
                for t, row in full.items()
                if all(row[a]["status"] in ("abstained", "order") for a in compared)
            ]
            samples = [full[t] for t in common]
            cell[g] = {
                "arms": {
                    a: stats([r[a] for r in samples], hrs, exact_minutes=forward) for a in compared
                },
                "pairs": {},
            }
            if study != "regime":
                cell[g]["common_clocks"] = common
            for a in (*candidates, baseline):
                for b in (baseline, "item", "engine"):
                    if a != b and b in compared:
                        cell[g]["pairs"][a + "-" + b] = paired(samples, a, b, hrs)
            cell[g]["by_day"] = {
                day: {
                    a: stats([full[t][a] for t in common if date(t) == day], hrs) for a in compared
                }
                for day in sorted({date(t) for t in common})
            }
            cell[g]["fold_support"] = {
                f"fold_{j + 1}": sum((t - first_fold) // span == j for t in common)
                for j in range(nfolds)
            }
        cell["statuses"] = {
            a: dict(Counter(row[a]["status"] for row in full.values())) for a in arms
        }
        # Supplement the estimable cohort with valid exposure bounds across all elapsed
        # forecast clocks. Unsupported catalogues/tape never silently become zero fills.
        elapsed = []
        for t, row in full.items():
            if t + hrs * 3600 - BUCKET_S > final:
                continue
            bounded = {}
            for arm in arms[:-1]:
                entry = row[arm]
                if entry["status"] == "order":
                    bounded[arm] = entry
                    continue
                terms = tickets[t, arm]
                bid, ask = terms["bid"], terms["ask"]
                n = terms["qty"]
                if n is None:
                    n = CAPITAL // bid
                value = net_proceeds(ask, terms["item_id"] in exemptions)
                bounded[arm] = terms | {
                    "pnl_lower_gp": -n * bid,
                    "pnl_upper_gp": n * max(value - bid, 0),
                }
            elapsed.append(bounded)
        cell["all_elapsed_watch_pair_bounds"] = {
            f"{a}-{baseline}": paired(elapsed, a, baseline, hrs) for a in candidates
        }
        report["scenarios"][f"bid{bid_hours:g}-exit{hrs:g}-touch{touch:g}"] = cell
    (prefix.parent / (prefix.name + "-result.json")).write_text(json.dumps(report, indent=2) + "\n")
    (prefix.parent / (prefix.name + "-rows.json")).write_text(json.dumps(raw) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=tuple(MODELS), default="regime")
    parser.add_argument("--picks", type=Path, required=True, help="Hourly forecasts CSV")
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--market", type=Path, required=True, help="Official dated market tape")
    parser.add_argument("--extension", type=Path, help="Later official market tape, if available")
    parser.add_argument("--catalogue", type=Path, action="append", default=[], help="Dated mapping")
    parser.add_argument(
        "--owner",
        type=Path,
        required=True,
        help="Authorized owner backup for historical buy limits only",
    )
    parser.add_argument(
        "--engine-picks", type=Path, required=True, help="ml.replay_session_engine JSON"
    )
    args = parser.parse_args()
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    run(
        args.picks,
        args.out_prefix,
        market=args.market,
        extension=args.extension,
        catalogues=args.catalogue,
        owner=args.owner,
        engine_picks=args.engine_picks,
        study=args.study,
    )


if __name__ == "__main__":
    main()
