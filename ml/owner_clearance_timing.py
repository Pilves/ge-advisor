"""Measure time from a real sell terminal notice to a confirmed free slot."""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from ml import stack_completion_labels as labels
from ml import stack_completion_study as stack
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

HORIZONS = (0, 10, 60, 300, 1800)
LATE_START = stack.TRAIN_FREEZE + 35 * 60


def clearance_lag(events, terminal, lost):
    """Keep interval evidence for each horizon, even if exact clearance is unobserved."""
    after = [e for e in events if e["t_ms"] >= terminal and not e["unobserved"]]
    active = max(
        (e["t_ms"] for e in after if e["type"] != "cleared" and not e["offline"]),
        default=terminal,
    )
    clear = next((e for e in after if e["type"] == "cleared"), None)
    exact = None
    latest = None
    if clear is not None and not lost:
        latest = clear["t_ms"]
        if not clear["offline"]:
            exact = latest - terminal
        elif clear["since"] is not None:
            active = max(active, clear["since"])
    values = {}
    for seconds in HORIZONS:
        deadline = terminal + seconds * 1000
        if exact is not None:
            values[seconds] = int(exact <= seconds * 1000)
        elif latest is not None and latest <= deadline:
            values[seconds] = 1
        elif active > deadline:
            values[seconds] = 0
        else:
            values[seconds] = None
    return exact, values


def cohort(conn, early):
    cursor = conn.execute(
        "SELECT covered_to,skipped_lines,updated_at FROM ge_bridge_event_cursor WHERE id=1"
    ).fetchone()
    state = conn.execute(
        "SELECT version,last_event_id FROM event_ledger_state WHERE id=1"
    ).fetchone()
    head, received = conn.execute(
        "SELECT max(event_id),max(received_at) FROM ge_bridge_events"
    ).fetchone()
    if (
        not cursor
        or not cursor[0]
        or cursor[1]
        or not state
        or state[0] not in labels.OFFER_FILL_VERSIONS
    ):
        raise ValueError("Owner archive lacks continuous confirmed event coverage")
    if state[1] != head or (early and max(cursor[2], received) > stack.TRAIN_FREEZE):
        raise ValueError("Unconfirmed ledger or future training receipts")
    cutoff = min(stack.TRAIN_FREEZE, cursor[0]) if early else cursor[0]
    ledgers = {
        r["offer_id"]: r for r in conn.execute("SELECT * FROM event_offers WHERE side='sell'")
    }
    fills = labels._fill_counters(conn)
    counts, data = defaultdict(Counter), defaultdict(list)
    for oid, events in labels._lifecycles(conn).items():
        placed = events[0]
        if not early and placed["t_ms"] < LATE_START * 1000:
            continue
        period = (
            "early" if early else ("morning" if placed["t_ms"] < stack.NOON * 1000 else "later")
        )
        tally = counts[period]
        tally["placed"] += 1
        if placed["offline"] or placed["unobserved"]:
            tally["unknown_placement"] += 1
            continue
        if events[-1]["t_ms"] > cutoff * 1000 or not labels._reconciled(
            events, ledgers.get(oid), fills[oid]
        ):
            tally["unconfirmed_or_unreconciled"] += 1
            continue
        terminal = next((e for e in events if e["type"] in ("completed", "cancelled")), None)
        if terminal is None or terminal["offline"] or terminal["unobserved"]:
            tally["no_exact_terminal"] += 1
            continue
        if terminal["t_ms"] + 1_800_000 > cutoff * 1000:
            tally["immature_terminal"] += 1
            continue
        kind = terminal["type"]
        tally[kind] += 1
        data[period, kind].append(
            clearance_lag(events, terminal["t_ms"], bool(ledgers[oid]["unobserved"]))
        )
    return {
        "cursor_end": cutoff,
        "placement_counts": {k: dict(v) for k, v in counts.items()},
        "outcomes": {
            period: {kind: distribution(data[period, kind]) for kind in ("completed", "cancelled")}
            for period in counts
        },
    }


def distribution(observations):
    exact = sorted(lag for lag, _ in observations if lag is not None)
    bounds = {}
    for horizon in HORIZONS:
        counts = Counter(states[horizon] for _, states in observations)
        bounds[horizon] = {
            "yes": counts[1],
            "no": counts[0],
            "unresolved": counts[None],
            "possible_cleared_count": [counts[1], counts[1] + counts[None]],
        }
    return {
        "orders": len(observations),
        "exact_clears": len(exact),
        "exact_median_s": statistics.median(exact) / 1000 if exact else None,
        "exact_p90_s": exact[math.ceil(0.9 * len(exact)) - 1] / 1000 if exact else None,
        "cleared_by_seconds": bounds,
    }


def grid_use(paths):
    result = {}
    for setting, arms in paths.items():
        result[setting] = {}
        for name, path in arms.items():
            accepted = {e["ts"] for e in path["decisions"] if e["action"] == "accepted"}
            hits = Counter()
            for e in path["account"]["ledger"]:
                if e["event"] != "released" or e["ts"] not in accepted:
                    continue
                bought = e["purchased_units"]
                if bought == 0:
                    kind = "missed_bid"
                elif e["sold_at_ask"] == bought:
                    kind = "sold_at_ask"
                else:
                    kind = "forced_sale_or_residual_stock"
                hits[kind] += 1
            result[setting][name] = {
                k: hits[k] for k in ("sold_at_ask", "missed_bid", "forced_sale_or_residual_stock")
            }
    return result


def run(early, market, owner, development):
    expected = {
        early: stack.EARLY_SHA,
        market: stack.MARKET_SHA,
        owner: stack.ACCOUNT_SHA,
        development: "c767e74941a04d764ac3b3d6d87c90701bf98327927100dda6dbee90cf0574ab",
    }
    if any(digest(p) != sha for p, sha in expected.items()):
        raise ValueError("Expected the registered immutable archives and six development ledgers")
    with open_snapshot(early) as conn:
        training = cohort(conn, True)
    with open_snapshot(market, owner) as conn:
        later = cohort(conn, False)
    return {
        "study": "terminal_to_clear_sell_slot",
        "source_sha256": {
            k: expected[p]
            for k, p in zip(
                ("early", "market", "owner", "development"),
                (early, market, owner, development),
                strict=True,
            )
        },
        "early": training,
        "later": later,
        "issue_on_same_timestamp": grid_use(json.loads(development.read_bytes())["paths"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("early", "market", "owner", "development", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = run(args.early, args.market, args.owner, args.development)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
