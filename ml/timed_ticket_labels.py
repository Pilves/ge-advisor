"""Build paired, independent 2h ticket labels with separate recommendation and placement clocks.

python -I -B ml/timed_ticket_labels.py --scorer R49 --market MARKET.db --tickets ISSUES.json \
    --cutoff UTC_SECONDS --output LABELS.json

The caller supplies the original shown terms and ten as-of features. Nothing is recomputed
at placement. Each alternative gets its own empty 2.5M GP slot and half participation.
Management uses the native five-minute grid, 30 seconds after close. The observation ends
exactly two hours after placement. A historical static comparator uses the same posted terms.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sqlite3
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

STEP = 300
LAG = 30
HORIZON = 7200
CAPITAL = 2_500_000
REQUIRED = {"shown_ts", "placed_ts", "item_id", "bid", "ask", "qty", "features"}
OPTIONAL = {"rank", "native_rank", "buy_limit_group"}


def ticket_groups(rows):
    groups = defaultdict(dict)
    shown = {}
    for row in rows:
        if not isinstance(row, dict) or not REQUIRED <= row.keys() <= REQUIRED | OPTIONAL:
            raise ValueError("Invalid issued ticket fields")
        for k in ("shown_ts", "placed_ts", "item_id", "bid", "ask", "qty", "rank", "native_rank"):
            if k in row and (type(row[k]) is not int or row[k] <= 0):
                raise ValueError(f"Expected positive integer {k}")
        features = row["features"]
        if (
            not isinstance(features, list)
            or len(features) != 10
            or not all(type(x) in (float, int) and math.isfinite(x) for x in features)
        ):
            raise ValueError("Expected ten finite shown-time features")
        t, p, item = (row[k] for k in ("shown_ts", "placed_ts", "item_id"))
        if p < t or row["qty"] * row["bid"] > CAPITAL:
            raise ValueError("Placement precedes showing or original order exceeds capital")
        fixed = {k: v for k, v in row.items() if k != "placed_ts"}
        if shown.setdefault((t, item), fixed) != fixed:
            raise ValueError("Original shown terms, features or rank changed with the delay")
        group = groups[t, p]
        if item in group or (
            "rank" in row and any(r.get("rank") == row["rank"] for r in group.values())
        ):
            raise ValueError("Duplicate item or rank at the same showing and placement")
        group[item] = row
    if not groups:
        raise ValueError("An issued menu is required")
    return groups


def grid(placed):
    bar = placed // STEP * STEP
    end = placed + HORIZON
    first = ((placed - LAG) // STEP + 1) * STEP + LAG
    return (
        range(bar - 3600, bar, STEP),
        range(bar, bar + HORIZON, STEP),
        range(first, end + 1, STEP),
    )


def receipt_projection(conn, market):
    """Use pinned recent_reader on immutable source rows, gated at each decision receipt."""
    from ml.snapshots import _uri

    clock = [0]
    conn.row_factory = sqlite3.Row
    conn.create_function("decision_now", 0, lambda: clock[0])
    conn.execute("ATTACH DATABASE ? AS src", (_uri(market),))
    conn.execute(
        "CREATE TEMP VIEW fetch_log AS SELECT * FROM src.fetch_log WHERE "
        "endpoint='5m' AND fetched_at < decision_now() AND fetched_at>=ts+300 AND revised=0"
    )
    conn.execute(
        "CREATE TEMP VIEW bucket_5m AS SELECT b.* FROM src.bucket_5m b "
        "JOIN fetch_log f USING(ts) WHERE f.http_status=200 AND f.n_items>0"
    )
    return clock


def residual_mark(conn, item, qty, cost, end, known, exempt):
    """Newest qualified, fully closed seller-side bar starting within the observed two hours."""
    from ge_advisor.engine.tax import net_proceeds

    if qty:
        rows = conn.execute(
            "SELECT ts,avg_low FROM bucket_5m WHERE item_id=? AND ts BETWEEN ? AND ? "
            "AND low_vol>0 AND avg_low>0 ORDER BY ts DESC",
            (item, end - HORIZON, end - STEP),
        )
        for u, price in rows:
            receipt = known.get(u)
            if receipt is not None and receipt < end:
                net = net_proceeds(math.floor(price), exempt)
                return u, receipt, net, min(cost, qty * net)
    return None, None, None, 0


def check_provenance(source, market, market_hash, cutoff, file_sha):
    metadata = source.get("metadata", {})
    upstream = source.get("source", {})
    for claims in (metadata, upstream):
        if claims.get("market_sha256", market_hash) != market_hash:
            raise ValueError("Shown-menu source differs from the supplied market snapshot")
    if (
        metadata.get("cutoff_exclusive", cutoff) != cutoff
        or source.get("training_cutoff_exclusive", cutoff) != cutoff
    ):
        raise ValueError("Shown-menu training cutoff differs from the label embargo")
    if source.get("capital_gp", CAPITAL) != CAPITAL or source.get("slots", 1) != 1:
        raise ValueError("Shown-menu account differs from the 2.5M GP one-slot account")
    claims = {
        container[key]
        for container, key in (
            (metadata, "training_manifest_sha256"),
            (upstream, "train_manifest_sha256"),
        )
        if key in container
    }
    if claims:
        path = market.parent / "manifest.json"
        manifest = json.loads(path.read_bytes())
        if (
            claims != {file_sha(path)}
            or manifest.get("phase") != "train"
            or manifest.get("cutoff_exclusive") != cutoff
            or manifest.get("market_sha256") != market_hash
        ):
            raise ValueError("Incompatible certified training source or embargo")


def settle_group(rows, src, reader, clock, calendar, catalogue, cfg, params, live, cutoff):
    from ge_advisor.engine.shadow import FIVE_KNOWN_S
    from ml.hourly_regime_execution import replay_hourly

    placed = rows[0]["placed_ts"]
    end = placed + HORIZON
    history_starts, future_starts, decisions = grid(placed)
    if end >= cutoff:
        return [], "horizon_at_or_after_cutoff"
    final = calendar(cutoff)
    if not all(u in final for u in (*history_starts, *future_starts)):
        return [], "missing_or_suspect_market_coverage"
    last_receipt = max(final[u] for u in future_starts)
    legacy_known = max(last_receipt, future_starts[-1] + FIVE_KNOWN_S)
    if legacy_known >= cutoff:
        return [], "label_not_known_before_cutoff"
    # A late older receipt can alter the quality history of an out-of-order archive.
    # Every legacy outcome bar must qualify when the label actually becomes available.
    if not all(u in calendar(legacy_known + 1) for u in future_starts):
        return [], "missing_or_suspect_market_coverage"
    placement_known = calendar(placed)
    cache = live.BarCache(src, future_starts.stop)
    cache.loaded = {r["item_id"]: history_starts[0] for r in rows}
    history = live.history_reader(cache, placement_known)
    limits, groups, exempt = catalogue
    actors = []
    for row in rows:
        i, bid, ask, qty = (row[k] for k in ("item_id", "bid", "ask", "qty"))
        group = groups.get(i)
        if ("buy_limit_group" in row and row["buy_limit_group"] != group) or qty > (
            limits.get(i) or 0
        ):
            raise ValueError("Shown terms conflict with the frozen catalogue or empty-slot limit")
        family = ("group", group) if group is not None else ("item", i)
        ref = replay_hourly(
            bid,
            ask,
            qty,
            i in exempt,
            history(i, placed),
            [cache.get(i, u) for u in future_starts],
            0.5,
            30,
        )
        account = live.Account(CAPITAL, 1, 0.5, 0.5, offers="engine")
        account.place(
            placed,
            [dict(row, ts=placed, family=family, limit_remaining=limits[i])],
            exempt,
            history,
        )
        actors.append((row, account, account.open[0], ref))

    freed = {}
    last_used = {}
    arrived = live.known_at(final)
    for d in decisions:
        if all(not acc.open for _, acc, _, _ in actors):
            break
        clock[0] = d
        known = calendar(d)
        bars = live.KnownBars(cache, known)
        # R49 defers an out-of-order receipt until it arrives. An unusable aggregate is
        # excluded by the registered whole-window support test above.
        recent, since, stale = live.recent_reader(reader, cfg, d, params.k_recent)
        for _, account, t, _ in actors:
            if not account.open:
                continue
            prev = t.next_bar
            account.settle(d, bars, arrived)
            consumed = [known[u] for u in range(prev, t.next_bar, STEP) if u in known]
            if consumed:
                last_used[t.item_id] = max(last_used.get(t.item_id, 0), max(consumed))
            account.manage(d, recent, since, live.history_reader(cache, known), stale, params)
            if not account.open:
                freed[t.item_id] = d
    out = []
    for row, account, t, ref in actors:
        i = t.item_id
        free = freed.get(i)
        r49_known = free if free is not None else end
        known_at = max(r49_known, legacy_known)
        if known_at >= cutoff:
            raise ValueError("An admitted observation crossed the exclusive training cutoff")
        u, receipt, net, value = residual_mark(
            src, i, t.held, t.held_cost, end, calendar(end), i in exempt
        )
        if (not account.open) != (free is not None) or t.bought != t.sold + t.held:
            raise ValueError("Continuous ticket failed to reconcile")
        cash = t.proceeds - t.spent
        if cash != account.cash + t.unspent - CAPITAL:
            raise ValueError("Continuous account cash failed to reconcile")
        out.append(
            {
                **row,
                "horizon_end_ts": end,
                "known_at": known_at,
                "r49_known_at": r49_known,
                "last_settlement_receipt_ts": last_used.get(i),
                "legacy_known_at": legacy_known,
                "legacy_last_receipt_ts": last_receipt,
                "placement_history_receipts": sum(u in placement_known for u in history_starts),
                "last_placement_history_receipt_ts": max(
                    (placement_known[u] for u in history_starts if u in placement_known),
                    default=None,
                ),
                "freed_at": free,
                "censored": free is None,
                "occupied_seconds": r49_known - placed,
                "first_buy_at": t.first_buy_at,
                "bought": t.bought,
                "sold": t.sold,
                "spent_gp": t.spent,
                "proceeds_gp": t.proceeds,
                "residual_qty": t.held,
                "residual_cost_gp": t.held_cost,
                "mark_bar_ts": u,
                "mark_receipt_ts": receipt,
                "mark_net_unit_gp": net,
                "marked_value_gp": value,
                "target_gp": cash + value,
                "legacy_bought": ref["bought"],
                "legacy_sold": ref["sold_at_ask"],
                "legacy_liquidated": ref["liquidated"],
                "legacy_matched_gp": ref["realized_matched_gp"],
                "legacy_occupied_seconds": 60 * ref["occupied_minutes"],
            }
        )
    return out, None


def dataset(market, tickets, cutoff, scorer):
    # Load the sibling adapter directly: importing the checkout's ml package before pinning
    # would mask the authenticated historical ml package with today's implementation.
    spec = importlib.util.spec_from_file_location(
        "timed_r49_adapter", Path(__file__).with_name("october_wallet_score.py")
    )
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    native = adapter.load_scorer(scorer)
    from ge_advisor import db, reference_data, screener
    from ge_advisor.config import Config
    from ge_advisor.engine.shadow import FIVE_KNOWN_S
    from ml.snapshots import open_snapshot

    builder = Path(__file__)
    builder_hash = adapter.file_sha(builder)
    market_hash = adapter.file_sha(market)
    data = tickets.read_bytes()
    source = json.loads(data)
    groups = ticket_groups(source["rows"])
    check_provenance(source, market, market_hash, cutoff, adapter.file_sha)
    with (
        open_snapshot(market, market_only=True) as src,
        closing(sqlite3.connect(":memory:")) as reader,
    ):
        if src.execute("PRAGMA application_id").fetchone()[0] != db.MARKET_ID:
            raise ValueError("A separate market-only snapshot is required")
        cfg = Config()
        if any(shown < cfg.model_epoch for shown, _ in groups):
            raise ValueError("A shown clock precedes the supported market epoch")
        cat = {
            i: (n, stamp)
            for i, n, stamp in src.execute("SELECT item_id,buy_limit,updated_at FROM items")
        }
        if not cat or max(stamp for n, stamp in cat.values()) >= min(t for t, _ in groups):
            raise ValueError("The catalogue must be known before the first showing")
        shared = screener._group_limits(src)
        membership = {
            i: g.group_id for g in reference_data.load_buy_limit_groups() for i in g.item_ids
        }
        limits = {i: shared[membership[i]] if i in membership else n for i, (n, _) in cat.items()}
        catalogue = limits, membership, reference_data.load_tax_exempt()
        fetches = dict(
            (u, (receipt, n))
            for u, receipt, n in src.execute(
                "SELECT ts,fetched_at,n_items FROM fetch_log WHERE endpoint='5m' "
                "AND ts>=? AND ts<? "
                "AND fetched_at<? AND fetched_at>=ts+300 AND http_status=200 AND n_items>0 "
                "AND revised=0 ORDER BY ts",
                (cfg.model_epoch, cutoff, cutoff),
            )
        )
        if any(u % STEP for u in fetches):
            raise ValueError("Five-minute bar keys must be aligned UTC timestamps")
        # ExecutionTape.known filters by actual receipt and qualified market counts. With
        # ordered receipts its suspect flags depend only on earlier bars and remain stable.
        # For out-of-order archives retain the exact as-of calculation on each decision.
        initial = min(t for t, _ in groups)
        tape = native.Bars(src, fetches, catalogue[2], cutoff).tape({initial: []})
        fixed = tape.known(cutoff)
        ordered = all(x[0] <= y[0] for x, y in pairwise(fetches.values()))

        @lru_cache(maxsize=48)
        def calendar(d):
            if ordered:
                return {u: r for u, r in fixed.items() if r < d and u + FIVE_KNOWN_S <= d}
            return tape.known(d)

        clock = receipt_projection(reader, market)
        params = native.session_params({})
        finished, skipped = [], []
        for (shown, p), by_item in sorted(groups.items()):
            labels, why = settle_group(
                list(by_item.values()),
                src,
                reader,
                clock,
                calendar,
                catalogue,
                cfg,
                params,
                native.live,
                cutoff,
            )
            if why:
                skipped.append(
                    {"shown_ts": shown, "placed_ts": p, "ticket_count": len(by_item), "reason": why}
                )
            finished.extend(labels)
    if adapter.file_sha(market) != market_hash or adapter.file_sha(builder) != builder_hash:
        raise ValueError("Market or builder changed during labeling")
    return {
        "metadata": {
            "version": 1,
            "horizon_seconds_after_placement": HORIZON,
            "capital_gp": CAPITAL,
            "participation": 0.5,
            "cutoff_exclusive": cutoff,
            "scorer_revision": adapter.REVISION,
            "scorer_code_sha256": adapter.SCORER_CODE,
            "market_sha256": market_hash,
            "tickets_sha256": hashlib.sha256(data).hexdigest(),
            "builder_sha256": builder_hash,
            "input_tickets": len(source["rows"]),
            "labeled_tickets": len(finished),
        },
        "unsupported_groups": skipped,
        "rows": finished,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scorer", "market", "tickets", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--cutoff", type=int, required=True, help="Exclusive embargo timestamp in UTC seconds"
    )
    args = parser.parse_args()
    # No multicore estimator is needed for ticket settlement.
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    result = dataset(args.market, args.tickets, args.cutoff, args.scorer)
    from ml.selloff_trial import encode, seal

    try:
        seal(args.output, result)
    except FileExistsError:
        if args.output.read_bytes() != encode(result):
            raise ValueError("Existing output belongs to a different dataset") from None


if __name__ == "__main__":
    main()
