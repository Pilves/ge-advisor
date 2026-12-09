"""Reproduce the owner's FIFO profit, fixed 72-hour labels and their availability times.

Run with `python -m ml.owner_winner_labels --help` in the offline ML environment.
Pass the archived reporter as --reporter. On the research workstation it is
~/projects/.worktrees/ge-advisor-reality/research/real_lab/marked.py, alongside its original
issued.py and scoreboard.py. Only the canonical account contributes trades. The optional
second account copy corroborates recommendation attribution. For a historical fit, supply
physical backups of the correct vintage and --before with the exclusive Unix cutoff.

Only ts, item_id, bid, qty, requested_gp and slot describe the submitted order. Other
columns are for auditing or supervision. Require the chosen label's known_ts < fit time.
"""

import argparse
import importlib.util
import json
import sqlite3
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
from itertools import accumulate
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from ml.snapshots import _uri

HORIZON = 72 * 3600
DAY = 86400
BUCKET = 300


class ReceiptClock:
    """Time when the ledger events through an instant were available for FIFO matching."""

    def __init__(self, events):
        ordered = sorted((e["t_ms"] // 1000, e["received_at"]) for e in events)
        self.times = [event for event, _ in ordered]
        self.received = list(accumulate((max(pair) for pair in ordered), max))

    def through(self, timestamp):
        end = bisect_right(self.times, timestamp)
        return max(timestamp, self.received[end - 1]) if end else timestamp

    def horizon(self, timestamp):
        # A first observation at or after the horizon attests resumed monitoring.
        pos = bisect_left(self.times, timestamp)
        if pos < len(self.times):
            return max(self.received[pos], self.through(timestamp))
        return None


def closing_mark(market, item, at):
    return market.execute(
        """SELECT b.ts, b.avg_low, f.fetched_at FROM bucket_5m b JOIN fetch_log f
           ON f.endpoint='5m' AND f.ts=b.ts
           WHERE b.item_id=? AND b.ts<=? AND b.ts>? AND b.avg_low>0 AND b.low_vol>0
           AND f.revised=0 AND f.http_status=200 AND f.n_items>0
           AND f.fetched_at>=b.ts+300 AND f.fetched_at<=?
           ORDER BY b.ts DESC LIMIT 1""",
        (item, at - BUCKET, at - BUCKET - DAY, at),
    ).fetchone()


def index_ledger(conn):
    offers = {o["offer_id"]: o for o in conn.execute("SELECT * FROM event_offers")}
    events = {e["event_id"]: e for e in conn.execute("SELECT * FROM ge_bridge_events")}
    clock = ReceiptClock(events.values())
    terminals = defaultdict(list)
    for event in events.values():
        if event["type"] in ("cancelled", "completed"):
            body = json.loads(event["body"])
            key = (
                body["slot"],
                body["side"],
                body["itemId"],
                body["price"],
                body["total"],
                event["type"],
                event["t_ms"] // 1000,
            )
            terminals[key].append(event)
    buys, sales, decants = defaultdict(list), defaultdict(list), defaultdict(list)
    for fill in conn.execute("SELECT * FROM event_fills WHERE side='buy' AND basis!='opening'"):
        buys[fill["offer_id"]].append(fill)
    for sale in conn.execute(
        """SELECT t.*, f.basis, f.low_ts, o.placed_ts AS listing_ts FROM event_trips t
           JOIN event_fills f ON f.fill_id=t.sell_fill_id
           JOIN event_offers o ON o.offer_id=t.sell_offer_id WHERE t.buy_offer_id IS NOT NULL"""
    ):
        sales[sale["buy_offer_id"]].append(sale)
    for row in conn.execute("SELECT * FROM event_decant_lots WHERE buy_offer_id IS NOT NULL"):
        decants[row["buy_offer_id"]].append(row)
    return offers, events, clock, terminals, buys, sales, decants


def first_sale_time(sale):
    if sale["low_ts"] is not None:
        return sale["low_ts"]
    return sale["sold_ts"] if sale["basis"] == "exact" else sale["listing_ts"]


def closed_label(o, native, buys, sales, decants, observed, terminal, clock):
    problems = []
    if not observed:
        problems.append("placement not observed")
    if terminal is None or o["unobserved"]:
        problems.append("buy end unobserved")
    if any(not f["gp_known"] for f in buys) or any(t["profit_gp"] is None for t in sales):
        problems.append("unknown cost or sale")
    if decants or native["forg_q"]:
        problems.append("decant or forgotten stock")
    if sum(f["qty"] for f in buys) != sum(s["qty"] for s in sales) or native["held_q"]:
        problems.append("incomplete matched sale")
    if sum(f["gp"] for f in buys) != sum(s["cost_gp"] or 0 for s in sales):
        problems.append("unreconciled cost")
    if problems:
        return None, None, " | ".join(problems)
    last_event = max([o["ended_ts"], *(s["sold_ts"] for s in sales)])
    return (
        sum(s["profit_gp"] for s in sales),
        max(terminal["received_at"], clock.through(last_event)),
        "",
    )


def horizon_label(
    *,
    start,
    observed,
    offer,
    buys,
    sales,
    decants,
    forgotten,
    clock,
    end,
    market,
    market_last,
    reporter,
    exempt,
    closed_known,
):
    at = start + HORIZON
    known = clock.horizon(at)
    left = price = bucket = receipt = gp = None
    problems = []
    if not observed:
        problems.append("placement not observed")
    if at >= end or known is None:
        problems.append("horizon beyond owner record")
    if not problems:
        bought = [f for f in buys if f["ts"] <= at]
        sold = [s for s in sales if s["sold_ts"] <= at]
        left = sum(f["qty"] for f in bought) - sum(s["qty"] for s in sold)
        buy_cross = any(
            f["ts"] > at
            and (f["low_ts"] < at if f["low_ts"] is not None else f["basis"] in ("gap", "offline"))
            for f in buys
        )
        sale_cross = any(
            s["sold_ts"] > at and (first_sale_time(s) is None or first_sale_time(s) < at)
            for s in sales
        )
        if buy_cross or sale_cross:
            problems.append("fill interval straddles horizon")
        if any(not f["gp_known"] for f in bought) or any(
            s["profit_gp"] is None or s["cost_gp"] is None for s in sold
        ):
            problems.append("unknown cost or sale")
        if any(z["ts"] <= at for z in decants):
            problems.append("decanted by horizon")
        if offer["unobserved"] and offer["cleared_ts"] is not None and offer["cleared_ts"] <= at:
            problems.append("unobserved bid ending")
        if left < 0:
            problems.append("unreconciled inventory")
        if left > 0 and any(start <= t <= at for t in forgotten):
            problems.append("possible forgotten inventory by horizon")
        item = offer["item_id"]
        if left > 0 and item == reporter.GE_BOND:
            problems.append("bond conversion unpriced")
        if not problems:
            remaining_cost = sum(f["gp"] for f in bought) - sum(s["cost_gp"] for s in sold)
            if left > 0:
                bar = closing_mark(market, item, at)
                if bar is None or at > market_last:
                    problems.append("missing qualifying 24h instant-sell mark")
                else:
                    bucket, raw, receipt = bar
                    price = reporter.net(int(raw), item in exempt)
            if left == 0 and remaining_cost != 0:
                problems.append("unreconciled cost")
            if not problems:
                gp = sum(s["profit_gp"] for s in sold) + min(
                    0, left * (price or 0) - remaining_cost
                )
                if left > 0:
                    # Later offline fills may span the horizon. Certify the historical
                    # interval check on full closure or at this physical snapshot's watermark.
                    known = max(
                        known, closed_known if closed_known is not None else clock.received[-1]
                    )
    return dict(
        label72_gp=gp,
        label72_known_ts=known if not problems else None,
        label72_valid=not problems,
        label72_censor=" | ".join(problems),
        label72_horizon_ts=at,
        label72_remaining_qty=left,
        label72_mark_gp=price,
        label72_mark_bucket_ts=bucket,
        label72_mark_received_ts=receipt,
    )


def observed_rows(conn, market, report, reporter):
    offers, events, clock, terminals, fills, trips, decants = index_ledger(conn)
    forgotten = defaultdict(list)
    for entry in report["extra"]["state"].get("forgotten", ()):
        forgotten[entry["item_id"]].append(entry["t"] // 1000)
    market_last = market.execute(
        "SELECT max(fetched_at) FROM fetch_log WHERE endpoint='5m'"
    ).fetchone()[0]
    for native in report["rows"]:
        oid = native["offer"]
        offer, entry = offers[oid], events[oid]
        body = json.loads(entry["body"])
        if (body["price"], body["total"]) != (offer["price"], offer["total"]):
            raise ValueError("Placement terms disagree with ledger")
        start = offer["placed_ts"] if offer["placed_ts"] is not None else offer["first_ts"]
        observed = bool(
            offer["placed_ts"] is not None
            and entry["type"] == "placed"
            and not body.get("unobserved")
            and not body.get("offline")
            and not offer["opening"]
        )
        item, buys, sales = offer["item_id"], fills[oid], trips[oid]
        gain = sum(s["profit_gp"] for s in sales if s["profit_gp"] is not None)
        if gain != native["realised"] + native["after"]:
            raise ValueError("FIFO attribution disagrees with archived reporter")
        key = (
            offer["slot"],
            offer["side"],
            item,
            offer["price"],
            offer["total"],
            offer["ended"],
            offer["ended_ts"],
        )
        endings = [e for e in terminals[key] if e["event_id"] >= oid]
        if len(endings) > 1:
            raise ValueError("Ambiguous native buy order ending")
        terminal = endings[0] if endings else None
        closed, closed_known, closed_censor = closed_label(
            offer, native, buys, sales, decants[oid], observed, terminal, clock
        )
        yield dict(
            order_id=oid,
            ts=start,
            item_id=item,
            name=report["market"].names.get(item),
            bid=body["price"],
            qty=body["total"],
            requested_gp=body["price"] * body["total"],
            slot=body["slot"],
            placed_observed=observed,
            entry_received_ts=entry["received_at"],
            entry_known_ts=max(start, entry["received_at"]),
            issued_source=native["issued_source"],
            filled_qty=sum(f["qty"] for f in buys),
            purchase_cost_gp=native["bought"],
            first_fill_ts=min((f["ts"] for f in buys), default=None),
            last_fill_ts=max((f["ts"] for f in buys), default=None),
            buy_ended_ts=offer["ended_ts"],
            buy_cleared_ts=offer["cleared_ts"],
            bid_ended_state=offer["ended"],
            missing_end=bool(offer["unobserved"] or terminal is None),
            first_sell_placed_ts=min(
                (s["listing_ts"] for s in sales if s["listing_ts"] is not None), default=None
            ),
            last_sale_low_ts=max(
                (t for s in sales if (t := first_sale_time(s)) is not None), default=None
            ),
            last_sale_ts=max((s["sold_ts"] for s in sales), default=None),
            sell_offers=len({s["sell_offer_id"] for s in sales}),
            sold_qty=sum(s["qty"] for s in sales),
            realized_gp=native["realised"],
            terminal_marked_gp=native["total"],
            terminal_held_mark_gp=native["lcm"],
            terminal_unpriced_qty=native["unpriced_q"],
            held_cost_gp=native["held_cost"],
            held_qty=native["held_q"],
            forgotten_cost_gp=native["forg_cost"],
            forgotten_qty=native["forg_q"],
            transformed_or_forgotten=bool(decants[oid] or native["forg_q"]),
            closed_label_gp=closed,
            closed_label_known_ts=closed_known,
            closed_label_valid=not closed_censor,
            closed_censor=closed_censor,
            **horizon_label(
                start=start,
                observed=observed,
                offer=offer,
                buys=buys,
                sales=sales,
                decants=decants[oid],
                forgotten=forgotten[item],
                clock=clock,
                end=report["b"]["tl"]["t_end"],
                market=market,
                market_last=market_last,
                reporter=reporter,
                exempt=report["exempt"],
                closed_known=closed_known,
            ),
        )


def account_receipts(conn):
    head, last = conn.execute(
        "SELECT max(event_id),max(received_at) FROM ge_bridge_events"
    ).fetchone()
    state = conn.execute("SELECT last_event_id FROM event_ledger_state WHERE id=1").fetchone()
    cursor = conn.execute("SELECT skipped_lines FROM ge_bridge_event_cursor WHERE id=1").fetchone()
    if not state or state[0] != head or not cursor or cursor[0]:
        raise ValueError("Expected complete event coverage and a reconciled physical ledger")
    shown = conn.execute("SELECT max(shown_ts) FROM recommendation_exposures").fetchone()[0]
    return max(last or 0, shown or 0)


def extract(account, witness, market_path, reporter_path, before=None):
    spec = importlib.util.spec_from_file_location("owner_winner_reporter", reporter_path)
    if spec is None or spec.loader is None:
        raise ValueError("Supply the archived real_lab/marked.py")
    reporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reporter)
    with (
        closing(sqlite3.connect(_uri(account), uri=True)) as conn,
        closing(sqlite3.connect(_uri(market_path), uri=True)) as market,
    ):
        conn.row_factory = sqlite3.Row
        latest = [
            account_receipts(conn),
            market.execute("SELECT max(fetched_at) FROM fetch_log").fetchone()[0],
        ]
        if witness:
            with closing(sqlite3.connect(_uri(witness), uri=True)) as secondary:
                latest.append(account_receipts(secondary))
        if before is not None and max(latest) >= before:
            raise ValueError(
                "Later trade, exposure or market receipts require an earlier physical snapshot"
            )
        report = reporter.build(str(account), str(witness) if witness else None, str(market_path))
        with closing(report["market"].con):
            frame = pd.DataFrame(observed_rows(conn, market, report, reporter)).sort_values(
                ["ts", "order_id"], ignore_index=True
            )
    if not frame.order_id.is_unique:
        raise ValueError("Duplicate owner bid")
    for col in frame:
        if col.endswith(("_ts", "_gp", "_qty")):
            frame[col] = pd.array(frame[col], dtype="Int64")
    if before is not None and any(
        (frame[col].dropna() >= before).any()
        for col in ("ts", "closed_label_known_ts", "label72_known_ts")
    ):
        raise ValueError("The training window includes immature placements or labels")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--account", type=Path, required=True, help="Canonical physical account database"
    )
    parser.add_argument(
        "--witness", type=Path, help="Optional second store corroborating shown quotes"
    )
    parser.add_argument(
        "--market",
        type=Path,
        required=True,
        help="Checkpointed market of the same or earlier vintage",
    )
    parser.add_argument("--reporter", type=Path, required=True, help="Archived real_lab/marked.py")
    parser.add_argument(
        "--before", type=int, help="Exclusive Unix second for all trade receipts and labels"
    )
    parser.add_argument("--output", type=Path, required=True, help="Private output parquet")
    args = parser.parse_args()
    if args.output.resolve() in {
        p.resolve() for p in (args.account, args.witness, args.market, args.reporter) if p
    }:
        parser.error("Choose an output path distinct from all inputs")
    frame = extract(args.account, args.witness, args.market, args.reporter, args.before)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as out:
        partial = Path(out.name)
    try:
        frame.to_parquet(partial, index=False)
        partial.replace(args.output)
    finally:
        partial.unlink(missing_ok=True)
    print(
        f"{len(frame)} bids, {frame.label72_valid.sum()} mature 72h labels, "
        f"{frame.closed_label_valid.sum()} fully settled bids"
    )


if __name__ == "__main__":
    main()
