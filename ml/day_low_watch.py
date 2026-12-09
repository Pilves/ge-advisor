"""Issue the frozen broad-market four-hour paper watch from a dated public market copy."""

import argparse
import json
import time
from pathlib import Path

from ge_advisor import reference_data
from ge_advisor.engine.shadow import HOUR, HOUR_KNOWN_S
from ml import day_low_ranker as ranker
from ml import day_low_reversal as features
from ml import hourly_demand
from ml.day_low_study import order_terms
from ml.native_pick_forecast import source_info
from ml.selloff_trial import digest, seal
from ml.snapshots import open_snapshot

FROZEN = Path(__file__).resolve().parents[1] / "research/r35/day-low-swing-fit.json"

FREQUENCIES = FROZEN.with_name("day-low-frequency.json")


def watch_rows(rows, catalogue, model, issue):
    terms = order_terms(rows, catalogue)
    by_id = {r["item_id"]: r for r in rows if r["near_low"]}
    result = []
    for t in ranker.tickets(model, rows, issue_ts=issue, terms=terms):
        i = t["item_id"]
        if i not in by_id:
            continue
        r = by_id[i]
        result.append(
            {
                **t,
                "name": catalogue.get(i, {}).get("name"),
                "reference_gp": r["reference_low"],
                "rolling_low_gp": r["day_low"],
                "latest_hour_start": r["last_bar"],
                "latest_hour_received_at": r["last_bar_received_at"],
                "turning": r["turning"],
                "confirmed_signal": r["signal"],
            }
        )
    return result


def paper_controls(watches, catalogue, demand, item_rates, pooled):
    groups = {
        item: g.group_id for g in reference_data.load_buy_limit_groups() for item in g.item_ids
    }
    eligible = []
    ordered = sorted((r for r in watches if r["rank"] is not None), key=lambda r: r["rank"])
    for row in watches:
        i = row["item_id"]
        baseline, calendar = demand.get(i, (None, None))
        row["usual_buyer_share"] = baseline
        row["expected_buyer_share_at_exit_hour"] = calendar
        if row["confirmed_signal"] and row["quantity"]:
            eligible.append(row)
    picks = {
        "model": next(iter(ordered), None),
        "calendar": next(
            (
                r
                for r in ordered
                if r["expected_buyer_share_at_exit_hour"] is not None
                and r["expected_buyer_share_at_exit_hour"] > r["usual_buyer_share"]
            ),
            None,
        ),
        "frequency": min(
            eligible,
            key=lambda r: (-item_rates.get(r["item_id"], pooled), r["item_id"]),
            default=None,
        ),
    }
    return {
        arm: {
            "item_id": r["item_id"],
            "bid": r["entry_gp"],
            "qty": r["quantity"],
            "buy_limit": catalogue[r["item_id"]]["limit"],
            "buy_limit_group": groups.get(r["item_id"]),
        }
        if r
        else None
        for arm, r in picks.items()
    }


def forecast(market, issue, destination, *, clock=time.time):
    before = int(clock())
    if type(issue) is not int or issue % HOUR or not before < issue <= before + HOUR:
        raise ValueError("The paper issue must be the next whole UTC hour")
    if destination.exists():
        raise FileExistsError(destination)
    market = market.resolve(strict=True)
    stat = market.stat()
    info = source_info(market, before, primary=True)
    if not ("archive_marker_sha256" in info or "backup_marker_sha256" in info):
        raise ValueError("Use the completed public archive with its matching manifest")
    model = ranker.from_dict(json.loads(FROZEN.read_bytes()))
    latest = (issue - HOUR_KNOWN_S) // HOUR * HOUR
    with open_snapshot(market, market_only=True) as conn:
        receipt = conn.execute(
            "SELECT fetched_at FROM fetch_log WHERE endpoint='1h' AND ts=? AND http_status=200 "
            "AND revised=0 AND n_items>0 AND fetched_at>=? AND fetched_at<?",
            (latest, latest + HOUR, before),
        ).fetchone()
        catalogue = {
            i: {"limit": limit, "name": name}
            for i, limit, name in conn.execute(
                "SELECT item_id,buy_limit,name FROM items WHERE updated_at<?", (before,)
            )
        }
    if receipt is None or latest + HOUR_KNOWN_S >= before:
        raise ValueError(
            "Latest eligible hourly market bar is unavailable in the completed archive"
        )
    tape = features.Tape.read(market, end=issue)
    rows = features.candidates(tape, issue, observed_before=before)
    if not any(r["supported"] for r in rows):
        raise ValueError("No liquid candidate has a complete issue-time price history")
    watches = watch_rows(rows, catalogue, model, issue)
    ids, baseline, calendar, _ = hourly_demand.predictions(tape, issue, observed_before=before)
    demand = {
        int(tape.item_ids[i]): (float(b), float(c))
        for i, b, c in zip(ids, baseline, calendar, strict=True)
    }
    frequencies = json.loads(FREQUENCIES.read_bytes())
    rates = {int(k): v for k, v in frequencies["rates"].items()}
    orders = paper_controls(watches, catalogue, demand, rates, frequencies["pooled"])
    current = market.stat()
    if (
        current.st_dev,
        current.st_ino,
        current.st_size,
        current.st_mtime_ns,
        current.st_ctime_ns,
    ) != (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns):
        raise ValueError("Market archive changed while computing the paper watch")
    record = {
        "kind": "preissued_four_hour_paper_watch",
        "issued_at": int(clock()),
        "issue_ts": issue,
        "exit_ts": issue + ranker.HORIZON,
        "exit_window_end_ts": issue + ranker.EMBARGO,
        "source": info,
        "market": str(market),
        "model_sha256": digest(FROZEN),
        "frequency_sha256": digest(FREQUENCIES),
        "orders": orders,
        "input_receipts_before": before,
        "liquid_items": len(rows),
        "supported_items": sum(r["supported"] for r in rows),
        "status": "paper_entry"
        if any(w["status"] == "actionable" for w in watches)
        else "watch_only",
        "watches": watches,
    }
    seal(destination, record, deadline=issue, clock=clock)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("issue", type=int)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        entry = forecast(args.market, args.issue, args.destination)
    except (ValueError, FileExistsError, TimeoutError) as exc:
        parser.exit(2, str(exc) + "\n")
    print(f"{entry['status']}, {len(entry['watches'])} low watches")
