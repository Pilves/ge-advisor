"""Build the study tables from a copy of the app's database, opened read-only.

    uv run --group ml python -m ml.build <db> [--out DIR] [--market-every-h 1] [--market-share 0.34]

Writes to DIR (default ~/.local/share/ge-advisor/ml/data/<db file stem>/):

- offers.parquet  one row per real buy offer placed in the event log
- rows.parquet    one row per recommendation the app recorded as shown
- market.parquet  synthetic bids at six positions on liquid items every hour (R22 T2's market data)
- manifest.json   what was read, the time the outcomes are known to, row counts, seeds

Columns and the leakage rules: ml/README.md. Features come from engine/shadow.py, the same
functions the app's shadow scores run, at the decision time; outcomes from ml/outcomes.py and the
event ledger, after it. Reproducible: the same database and arguments give the same tables.
"""

import argparse
import json
import math
import random
import sqlite3
import subprocess
import time
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

import pandas as pd

from ge_advisor import fill_record, profit, quality, reference_data, settings, shadow_scores
from ge_advisor.config import Config
from ge_advisor.engine import score, shadow
from ge_advisor.engine.features import BUCKET_5M, HOUR
from ge_advisor.engine.model import Bucket, Context, ItemData
from ge_advisor.engine.tax import net_proceeds
from ml import outcomes
from ml.snapshots import open_snapshot

ML_HOME = Path.home() / ".local/share/ge-advisor/ml"
TABLES = Path(__file__).resolve().parent / "tables"
SEED = 28
# R7's replay convention, which A8 was fitted at: 30M over 8 slots. Only the engine's flow numbers
# are read from this context; A8 sizes its own slot from the table's slot_cash_gp.
REPLAY_CASH = 30_000_000
RECENT_LOOKBACK_S = 6 * 3600  # screener.LOOKBACK_5M_S
MARKET_POSITIONS = ("fresh", "join", "m25", "m50", "p25", "med")
MIN_TWO_SIDED = 9  # of the 12 newest known 5m buckets: the engine's persistence share 0.75


class Market:
    """The copy's buckets per item (suspect buckets dropped, nothing before the model epoch)."""

    def __init__(self, conn: sqlite3.Connection, cfg: Config):
        self.conn, self.cfg = conn, cfg
        self.suspect, self.fetched = {}, {}
        for period in ("5m", "1h"):
            share = cfg.suspect_share
            bad = quality.suspect_buckets(conn, period, cfg.model_epoch, 2**40, share=share)
            self.suspect[period] = bad
            self.fetched[period] = sorted(
                ts
                for (ts,) in conn.execute(
                    "SELECT ts FROM fetch_log WHERE endpoint = ? AND n_items > 0 AND ts >= ?",
                    (period, cfg.model_epoch),
                )
                if ts not in bad
            )
        self.newest5 = self.fetched["5m"][-1]
        self._item: tuple[int, tuple[dict, dict]] | None = None

    def item(self, item_id: int) -> tuple[dict[int, Bucket], dict[int, Bucket]]:
        """(5m, 1h) buckets of one item by start; the last item asked for stays loaded."""
        if self._item is None or self._item[0] != item_id:
            out = []
            for period in ("5m", "1h"):
                bad = self.suspect[period]
                out.append(
                    {
                        row[0]: Bucket(*row)
                        for row in self.conn.execute(
                            "SELECT ts, avg_high, high_vol, avg_low, low_vol FROM "
                            f"bucket_{period} WHERE item_id = ? AND ts >= ? ORDER BY ts",
                            (item_id, self.cfg.model_epoch),
                        )
                        if row[0] not in bad
                    }
                )
            self._item = (item_id, tuple(out))
        return self._item[1]

    def known(self, period: str, t: int, since: int) -> list[int]:
        """Fetched, non-suspect bucket starts in [since, newest known at t], ascending."""
        newest = shadow.five_starts(t)[-1] if period == "5m" else shadow.hour_starts(t)[-1]
        ts = self.fetched[period]
        return ts[bisect_left(ts, since) : bisect_right(ts, newest)]


def engine_numbers(mk: Market, item, t: int, params, limit: int) -> dict:
    """score.evaluate's numbers for one item at `t`, from the buckets known at t: the engine's
    recent window (the 12 newest usable 5m buckets within 6 h) and its hourly baseline."""
    five, hours = mk.item(item["item_id"])
    epoch = mk.cfg.model_epoch
    recent_ts = tuple(mk.known("5m", t, max(epoch, t - RECENT_LOOKBACK_S))[-params.k_recent :])
    base_ts = mk.known("1h", t, max(epoch, int(t - params.baseline_days * 86400)))
    data = ItemData(
        item_id=item["item_id"],
        name=item["name"],
        buy_limit=max(1, limit),
        exempt=item["exempt"],
        recent_ts=recent_ts,
        recent=tuple(five[s] for s in recent_ts if s in five),
        baseline=tuple(hours[s] for s in base_ts if s in hours),
        baseline_ts=frozenset(base_ts),
        members=item["members"],
    )
    ctx = Context(now=t, bankroll=REPLAY_CASH, liquid=REPLAY_CASH, display_tz=mk.cfg.display_tz)
    return score.evaluate(data, params, ctx).numbers


def control_quote(bid, ask, arm, ref) -> tuple[int, int] | None:
    """The plus-1 gp quote a shown row was priced from (engine/placement.py): its own bid, or
    for a join / deep test row round(P) + 1 from its reference price P."""
    if bid is None or ask is None:
        return None
    return (int(bid) if arm in (None, "plus1") else round(ref) + 1), int(ask)


def scores_at(mk, tables, item, t, params, *, bid, qty, limit, quote=None) -> dict:
    """Features at `t` for a bid of `qty` at `bid`; the engine's quote and flow numbers; A8 and
    the live rank score at `quote` (the shown row's control (bid, ask); the engine's own fresh
    quote when None), as the app's shadow hook computes them; the committed fill5 table's
    probability at `bid`."""
    five, hours = mk.item(item["item_id"])
    m = shadow.market_features(t, five, hours)
    x = m | shadow.bid_features(t, five, m, bid, qty)
    out = dict(x)
    out["pace_h"] = fill_record.pace_h(qty, x["touch12"], 12)
    out["dip"] = fill_record.is_dip(x["touch12"], m["lv12"])
    out["fill5_table"] = shadow.probability(tables.fill5, x)
    n = engine_numbers(mk, item, t, params, limit) if limit is not None else {}
    keys = ("bid", "ask", "unit_profit", "E_buy_rank", "E_sell_rank")
    eng = {k: n.get(k) for k in keys}
    out |= {f"eng_{k.lower()}": v for k, v in eng.items()}
    if quote is not None:
        a8_bid, a8_profit = quote[0], net_proceeds(quote[1], item["exempt"]) - quote[0]
    else:
        a8_bid, a8_profit = eng["bid"], eng["unit_profit"]
    nl, ml_ = m["newest_low"], m["med_low"]
    out["quote_rule"] = (
        None
        if a8_bid is None
        else "fresh"
        if nl is not None and a8_bid == round(nl) + 1
        else "median"
        if ml_ is not None and a8_bid == round(ml_) + 1
        else "other"
    )
    a8 = rank_ep = None
    if None not in (a8_bid, a8_profit, eng["E_buy_rank"], eng["E_sell_rank"], limit):
        a = shadow.a8_features(
            tables.a8, m, bid=a8_bid, unit_profit=a8_profit, e_buy_rank=eng["E_buy_rank"],
            e_sell_rank=eng["E_sell_rank"], limit_remaining=limit,
        )  # fmt: skip
        if a is not None:
            a8 = shadow.points_score(tables.a8, a)
            rank_ep = 10 ** a["log_rank_ep"] - 1
            out |= {f"a8_{k}": v for k, v in a.items()}
    out["a8"], out["rank_ep"] = a8, rank_ep
    return out


def sessions(conn: sqlite3.Connection, as_of: int) -> list[tuple[int, int]]:
    """Logged-in intervals of the event log (fill_record.session_ends' query)."""
    return profit.logged_in(
        (
            (row[0] // 1000, row[1], None if row[2] is None else row[2] // 1000)
            for row in conn.execute(
                "SELECT t_ms, type, (SELECT max(p.t_ms) FROM ge_bridge_events p "
                "WHERE p.t_ms < e.t_ms) FROM ge_bridge_events e "
                "WHERE type IN ('start', 'login', 'logout') AND t_ms < ? ORDER BY t_ms, event_id",
                ((as_of + 1) * 1000,),
            )
        ),
        as_of,
    )


def items(conn) -> dict[int, dict]:
    exempt = reference_data.load_tax_exempt()
    return {
        r[0]: {
            "item_id": r[0],
            "name": r[1],
            "buy_limit": r[2],
            "members": bool(r[3]),
            "exempt": r[0] in exempt,
        }  # fmt: skip
        for r in conn.execute("SELECT item_id, name, buy_limit, members FROM items")
    }


def has_shadow(conn) -> bool:
    """Whether the copy has migration 0029's stored shadow scores (schema 29 on)."""
    return any(r[1] == "shadow_a8" for r in conn.execute("PRAGMA table_info(event_offer_links)"))


def build_offers(conn, mk, tables, catalog, params, as_of, spans) -> pd.DataFrame:
    ends = sorted(end for _, end in spans)
    stored = (
        "l.shadow_a8 AS stored_a8, l.shadow_fill5 AS stored_fill5"
        if has_shadow(conn)
        else "NULL AS stored_a8, NULL AS stored_fill5"
    )
    offers = conn.execute(
        f"""
        SELECT o.offer_id, o.item_id, o.price, o.total, o.placed_ts, o.done, o.ended, o.ended_ts,
               o.cleared_ts, o.unobserved, l.status AS link, l.rec_id, l.mode AS link_mode,
               l.shown_ts, l.rec_bid, l.rec_ask, l.rec_qty, l.expected_sold_qty,
               l.liquidity_tier, l.bid_arm, l.bid_ref, l.bid_test, {stored},
               r.remaining_limit AS rec_remaining
        FROM event_offers o
        LEFT JOIN event_offer_links l USING (offer_id)
        LEFT JOIN screener_recommendations r ON r.rec_id = l.rec_id
        WHERE o.side = 'buy' AND o.placed_ts IS NOT NULL AND o.opening = 0 AND o.placed_ts <= ?
        ORDER BY o.item_id, o.placed_ts, o.offer_id
        """,
        (as_of,),
    ).fetchall()
    out = []
    for o in offers:
        o = dict(o)
        item = catalog.get(o["item_id"])
        if item is None:
            continue
        placed, total = o["placed_ts"], o["total"]
        fills = conn.execute(
            "SELECT ts, qty, gp, gp_known, basis FROM event_fills WHERE offer_id = ? AND ts <= ? "
            "ORDER BY ts, fill_id",
            (o["offer_id"], as_of),
        ).fetchall()
        cancelled = o["ended_ts"] if o["ended"] == "cancelled" else None
        stop = fill_record.clock_stop(placed, ends, as_of, o["cleared_ts"], cancelled)
        logout = next((e for e in ends if e >= placed), None)
        reasons = {"cancelled": cancelled, "logout": logout, "cleared": o["cleared_ts"]}
        stop_reason = next((k for k, v in reasons.items() if v == stop), "log_end")
        exact = [f for f in fills if f["basis"] == "exact" and f["ts"] <= stop]
        first = exact[0]["ts"] if exact else None
        cum, complete_ts = 0, None
        for f in exact:
            cum += f["qty"]
            if cum >= total and complete_ts is None:
                complete_ts = f["ts"]
        within60 = sum(f["qty"] for f in exact if f["ts"] <= placed + 3600)
        trips = conn.execute(
            "SELECT coalesce(sum(qty), 0), coalesce(sum(cost_gp), 0), coalesce(sum(gross_gp), 0), "
            "coalesce(sum(tax_gp), 0), coalesce(sum(profit_gp), 0), "
            "coalesce(sum(profit_gp IS NULL), 0) FROM event_trips "
            "WHERE buy_offer_id = ? AND sold_ts <= ?",
            (o["offer_id"], as_of),
        ).fetchone()
        sold, sold_cost, gross, tax_gp, sold_profit, unpriced = trips
        bought = sum(f["qty"] for f in fills)
        limit = o["rec_remaining"] if o["rec_remaining"] is not None else item["buy_limit"]
        row = {
            "offer_id": o["offer_id"],
            "item_id": o["item_id"],
            "placed_ts": placed,
            "day": time.strftime("%Y-%m-%d", time.gmtime(placed)),
            "price": o["price"],
            "total": total,
            "exempt": item["exempt"],
            "link": o["link"] or "unlinked",
            **{
                k: o[k]
                for k in (
                    "rec_id",
                    "link_mode",
                    "shown_ts",
                    "rec_bid",
                    "rec_ask",
                    "rec_qty",
                    "expected_sold_qty",
                    "liquidity_tier",
                    "bid_arm",
                    "bid_ref",
                    "bid_test",
                    "stored_a8",
                    "stored_fill5",
                )
            },  # fmt: skip
            "limit_source": "row" if o["rec_remaining"] is not None else "catalog",
        }
        quote = control_quote(o["rec_bid"], o["rec_ask"], o["bid_arm"], o["bid_ref"])
        row |= scores_at(mk, tables, item, placed, params, bid=o["price"], qty=total, limit=limit,
                         quote=quote)  # fmt: skip
        # outcomes, all after `placed`
        row |= {
            "as_of": as_of,
            "stop_ts": stop,
            "stop_reason": stop_reason,
            "watched_s": stop - placed,
            "first_fill_ts": first,
            "wait_first_s": None if first is None else first - placed,
            "wait_complete_s": None if complete_ts is None else complete_ts - placed,
            **{
                f"fill{h // 60}": outcomes.first_fill_label(placed, first, stop, h)
                for h in outcomes.FILL_HORIZONS_S
            },
            "share_60": within60 / total
            if stop - placed >= 3600 or (complete_ts is not None and complete_ts <= placed + 3600)
            else None,
            "share_final": bought / total,
            "bought_units": bought,
            "sold_units": sold,
            "sold_cost_gp": sold_cost,
            "sold_gross_gp": gross,
            "sold_tax_gp": tax_gp,
            "sold_profit_gp": sold_profit if not unpriced else None,
            "held_units": max(0, bought - sold),
            "still_open": o["ended_ts"] is None or o["ended_ts"] > as_of,
            "still_held": bought > sold,
            "unobserved": bool(o["unobserved"]),
            "logout_within_6h": logout is not None and logout < placed + 6 * 3600,
        }
        quote = o["rec_ask"] if o["rec_ask"] is not None else row["eng_ask"]
        q = None if quote is None else net_proceeds(int(quote), item["exempt"]) - o["price"]
        row["quoted_unit_profit"] = q
        row["kept_share"] = (
            sold_profit / sold / q if sold and not unpriced and q is not None and q > 0 else None
        )
        end = placed + shadow_scores.PROFIT_HORIZON_S
        row["profit_6h"] = shadow_scores.realised(conn, o, end, as_of, item["exempt"])
        out.append(row)
    if not out:
        raise SystemExit(
            "No placed buy offers with catalog data in the verified observation window."
        )
    return pd.DataFrame(out).sort_values(["placed_ts", "offer_id"], ignore_index=True)


def build_rows(conn, mk, tables, catalog, params, spans) -> pd.DataFrame:
    recs = conn.execute(
        """
        SELECT r.*, (SELECT count(*) FROM recommendation_exposures e
                     WHERE e.rec_id = r.rec_id) AS exposures,
               (SELECT count(*) FROM event_offer_links l
                WHERE l.rec_id = r.rec_id AND l.status = 'app') AS taken
        FROM screener_recommendations r ORDER BY r.item_id, r.created_ts, r.rec_id
        """
    ).fetchall()
    out = []
    for r in recs:
        r = dict(r)
        item = catalog.get(r["item_id"])
        if item is None:
            continue
        t = r["created_ts"]
        row = {
            "rec_id": r["rec_id"],
            "mode": r["mode"],
            "item_id": r["item_id"],
            "created_ts": t,
            "day": time.strftime("%Y-%m-%d", time.gmtime(t)),
            "last_seen_ts": r["last_seen_ts"],
            "exposures": r["exposures"],
            "rec_bid": r["rec_buy_price"],
            "rec_ask": r["rec_sell_price"],
            "rec_qty": r["rec_qty"],
            **{
                k: r[k]
                for k in (
                    "liquidity_tier",
                    "buy_limit",
                    "remaining_limit",
                    "expected_sold_qty",
                    "bid_arm",
                    "bid_ref",
                )
            },  # fmt: skip
            "capture": r["assumed_capture_rate"],
            "stored_a8": r.get("shadow_a8"),
            "stored_fill5": r.get("shadow_fill5"),
            "logged_in": any(a <= t <= b for a, b in spans),
            "taken": r["taken"] > 0,
        }
        limit = r["remaining_limit"] if r["mode"] == "flip_now" else None
        quote = control_quote(r["rec_buy_price"], r["rec_sell_price"], r["bid_arm"], r["bid_ref"])
        row |= scores_at(mk, tables, item, t, params, bid=r["rec_buy_price"], qty=r["rec_qty"],
                         limit=limit, quote=quote)  # fmt: skip
        out.append(row)
    return pd.DataFrame(out).sort_values(["created_ts", "rec_id"], ignore_index=True)


def bid_positions(newest_low: float, med_low: float) -> dict[str, int]:
    """R22 t23_build's six bids around the newest instant-sell price (numpy's rint is Python's
    round: half to even)."""
    join = round(newest_low)
    bids = {
        "fresh": join + 1,
        "join": join,
        "m25": min(math.floor(newest_low * (1 - 25e-4)), join - 1),
        "m50": min(math.floor(newest_low * (1 - 50e-4)), join - 1),
        "p25": max(math.ceil(newest_low * (1 + 25e-4)), join + 2),
        "med": round(med_low) + 1,
    }
    return {k: max(1, v) for k, v in bids.items()}


def build_market(conn, mk, catalog, every_h: int, share: float, slot_cash: int) -> pd.DataFrame:
    """Synthetic bids: every `every_h` hours (15 s past the hour, when the bucket just closed is
    known), items two-sided in >= MIN_TWO_SIDED of the 12 newest known 5m buckets, sampled at
    `share` per (time, item), at R22's six positions; labels by crossing after t."""
    rng = random.Random(SEED)
    first5 = mk.fetched["5m"][0]
    start = (first5 + shadow.N_FIVE * BUCKET_5M) // HOUR * HOUR + HOUR
    stop = mk.newest5 - HOUR - BUCKET_5M
    pairs: dict[int, list[int]] = defaultdict(list)
    for hour in range(start, stop, every_h * HOUR):
        t = hour + 15
        starts = [s for s in shadow.five_starts(t)[-12:] if s not in mk.suspect["5m"]]
        for (item_id,) in conn.execute(
            f"SELECT item_id FROM bucket_5m WHERE ts IN ({','.join('?' * len(starts))}) "
            "AND avg_low IS NOT NULL AND avg_high IS NOT NULL "
            "GROUP BY item_id HAVING count(*) >= ? ORDER BY item_id",
            (*starts, MIN_TWO_SIDED),
        ):
            item = catalog.get(item_id)
            if item is not None and item["buy_limit"] and rng.random() < share:
                pairs[item_id].append(t)
    out = []
    for item_id in sorted(pairs):
        five, hours = mk.item(item_id)
        limit = catalog[item_id]["buy_limit"]
        for t in pairs[item_id]:
            m = shadow.market_features(t, five, hours)
            if m["newest_low"] is None or m["med_low"] is None:
                continue
            for position, bid in bid_positions(m["newest_low"], m["med_low"]).items():
                qty = max(1, min(limit, slot_cash // bid))
                labels = outcomes.crossing_labels(t, five, bid, mk.newest5)
                x = shadow.bid_features(t, five, m, bid, qty)
                out.append(
                    {
                        "t": t,
                        "day": time.strftime("%Y-%m-%d", time.gmtime(t)),
                        "item_id": item_id,
                        "position": position,
                        "bid": bid,
                        "q": qty,
                    }  # fmt: skip
                    | m
                    | x
                    | {"pace_h": fill_record.pace_h(qty, x["touch12"], 12)}
                    | {f"fill{h // 60}": v for h, v in labels.items()}
                )
    return pd.DataFrame(out).sort_values(["t", "item_id", "position"], ignore_index=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("db", type=Path, help="a copy of the app's database (opened read-only)")
    ap.add_argument(
        "--account-db", type=Path, help="private backup paired with a split market backup"
    )
    ap.add_argument("--out", type=Path, help="output folder (default: under ~/.local/share)")
    ap.add_argument("--market-every-h", type=int, default=1)
    ap.add_argument("--market-share", type=float, default=0.34)
    ap.add_argument("--no-market", action="store_true", help="skip the synthetic market bids")
    args = ap.parse_args(argv)
    out = args.out or ML_HOME / "data" / args.db.stem
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open_snapshot(args.db, args.account_db) as conn:
        write_dataset(args, out, t0, conn)


def write_dataset(args, out, t0, conn):
    cfg = Config()
    tables = shadow.Tables(
        shadow.parse_points(json.loads((TABLES / "ranker_points_a8.json").read_text())),
        shadow.parse_logistic(json.loads((TABLES / "fill5_lr8.json").read_text())),
    )
    params = settings.load_params()
    mk = Market(conn, cfg)
    catalog = items(conn)
    # An EOF read can cover quiet hours; overlapping readers can also store events ahead
    # of the confirmed cursor. Last-event time alone cannot establish observation.
    as_of = conn.execute("SELECT max(covered_to) FROM ge_bridge_event_cursor").fetchone()[0]
    if as_of is None:
        raise SystemExit("The database copy has no verified GE Bridge event coverage.")
    spans = sessions(conn, as_of)
    counts = {}
    frames = {
        "offers": lambda: build_offers(conn, mk, tables, catalog, params, as_of, spans),
        "rows": lambda: build_rows(conn, mk, tables, catalog, params, spans),
    }
    if not args.no_market:
        frames["market"] = lambda: build_market(
            conn, mk, catalog, args.market_every_h, args.market_share, tables.a8.slot_cash
        )
    for name, make in frames.items():
        df = make()
        df.to_parquet(out / f"{name}.parquet", index=False)
        counts[name] = len(df)
        print(f"{name}: {len(df):,} rows ({time.time() - t0:.0f} s)", flush=True)
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         cwd=Path(__file__).parent)  # fmt: skip
    manifest = {
        "db": str(args.db.resolve()),
        "db_bytes": args.db.stat().st_size,
        **(
            {
                "account_db": str(args.account_db.resolve()),
                "account_bytes": args.account_db.stat().st_size,
                "market_schema": conn.execute("PRAGMA market.user_version").fetchone()[0],
            }
            if args.account_db is not None
            else {}
        ),
        "schema": conn.execute("PRAGMA user_version").fetchone()[0],
        "as_of": as_of,
        "newest_5m": mk.newest5,
        "built_at": int(time.time()),
        "git": rev.stdout.strip() or None,
        "args": {k: str(v) for k, v in vars(args).items()},
        "seed": SEED,
        "tables": {"a8": tables.a8.version, "fill5": tables.fill5.version},
        "params": {k: getattr(params, k) for k in ("k_recent", "baseline_days", "horizon_h")},
        "rows": counts,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
