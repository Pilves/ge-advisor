"""Reconstruct a neutral one-slot current session planner from dated, immutable Wiki snapshots."""

import argparse
import csv
import json
import tempfile
from contextlib import closing
from pathlib import Path

from ge_advisor import db, screener, settings
from ge_advisor.config import Config
from ge_advisor.engine.model import Context
from ml.selloff_execution import CAPITAL
from ml.snapshots import _uri


def run(
    clocks,
    market,
    catalogues,
    scratch,
    *,
    on_screen=None,
    include_market_catalogue=True,
    catalogue_available_at=None,
    capital=CAPITAL,
):
    """Copy only public market inputs, in arrival order, into a fresh scratch account and store."""
    if type(capital) is not int or capital <= 0:
        raise ValueError("An ordinary session replay requires positive integer capital")
    clocks = sorted(set(clocks))
    if not clocks:
        return []
    cfg = Config(db_path=scratch / "market.db")
    if cfg.db_path.exists():
        raise ValueError("Use a fresh engine scratch directory")
    db.initialize_storage(cfg)
    params = settings.load_params("session")
    sources = list(dict.fromkeys([*catalogues, market] if include_market_catalogue else catalogues))
    available_at = catalogue_available_at or {}
    tick_cols = "item_id,high,high_time,low,low_time,fetched_at"
    result = []
    with closing(db.market_connection(cfg)) as writer, closing(db.account_connection(cfg)) as conn:
        writer.execute("PRAGMA temp_store=MEMORY")
        # Only two read-only source files need to be attached at once, even for a week of
        # catalogue and latest-price vintages. Their compact tick history lives on scratch disk.
        writer.execute("ATTACH DATABASE ? AS market_source", (_uri(market),))
        writer.execute("ATTACH DATABASE ? AS archive", (str(scratch / "ticks.db"),))
        writer.execute(
            "CREATE TABLE archive.ticks AS SELECT *, 0 AS known_at FROM main.latest LIMIT 0"
        )
        writer.execute("CREATE UNIQUE INDEX archive.by_item_receipt ON ticks(item_id,fetched_at)")
        versions = {}
        for index, source in sorted(
            enumerate(sources), key=lambda pair: available_at.get(pair[1], 0)
        ):
            captured = available_at.get(source, 0)
            if captured >= clocks[-1]:
                continue
            writer.execute("ATTACH DATABASE ? AS incoming", (_uri(source),))
            with writer:
                stamp = writer.execute("SELECT max(updated_at) FROM incoming.items").fetchone()[0]
                if stamp is not None:
                    versions[stamp, captured, f"source_{index}"] = source
                    # The previous replay chose the first supplied source on an equal tick receipt.
                    writer.execute(
                        "INSERT OR IGNORE INTO archive.ticks SELECT *,max(fetched_at,?) "
                        "FROM incoming.latest WHERE fetched_at<?",
                        (captured, clocks[-1]),
                    )
            writer.execute("DETACH DATABASE incoming")
        writer.execute("CREATE INDEX archive.by_time ON ticks(known_at)")

        last_clock = 0
        active_catalogue = None
        for ts in clocks:
            version = max((v for v in versions if max(v[:2]) < ts), default=None)
            if version is None:
                result.append({"ts": ts, "status": "no_dated_catalogue"})
                continue
            stamp = version[0]
            if active_catalogue != version:
                if active_catalogue is not None:
                    writer.execute("DETACH DATABASE selected_map")
                writer.execute("ATTACH DATABASE ? AS selected_map", (_uri(versions[version]),))
            with writer:
                if active_catalogue != version:
                    writer.execute("DELETE FROM items")
                    cols = "item_id,name,members,buy_limit,lowalch,highalch,value,updated_at"
                    writer.execute(
                        f"INSERT INTO items ({cols}) SELECT {cols} FROM selected_map.items "
                        "WHERE updated_at < ?",
                        (ts,),
                    )
                    active_catalogue = version
                for period, days in (("1h", max(30, params.baseline_days)), ("5m", 3)):
                    earliest = max(cfg.model_epoch, clocks[0] - days * 86400)
                    window = (period, last_clock, ts, earliest)
                    writer.execute(
                        "INSERT OR REPLACE INTO fetch_log SELECT * FROM market_source.fetch_log "
                        "WHERE endpoint=? AND fetched_at>=? AND fetched_at<? AND ts>=?",
                        window,
                    )
                    writer.execute(
                        f"INSERT OR REPLACE INTO bucket_{period} SELECT b.* "
                        f"FROM market_source.fetch_log f JOIN market_source.bucket_{period} b "
                        "ON b.ts=f.ts WHERE f.endpoint=? AND f.fetched_at>=? AND f.fetched_at<? "
                        "AND f.ts>=? AND f.http_status=200 AND f.n_items>0",
                        window,
                    )
                # A latest-tick snapshot is usable only at/after its own recorded receipt.
                writer.execute(
                    f"INSERT INTO latest SELECT {tick_cols} FROM archive.ticks "
                    "WHERE known_at>=? AND known_at<? ORDER BY fetched_at "
                    "ON CONFLICT(item_id) DO UPDATE SET "
                    "high=excluded.high,high_time=excluded.high_time,low=excluded.low,"
                    "low_time=excluded.low_time,fetched_at=excluded.fetched_at "
                    "WHERE excluded.fetched_at>latest.fetched_at",
                    (last_clock, ts),
                )
            ctx = Context(now=ts, bankroll=capital, liquid=capital, slots=1)
            ranked, meta = screener.run_screen(conn, ts, cfg, params, ctx, mode="session")
            selected = [r for r in ranked if r.selected]
            if len(selected) > 1:
                raise ValueError("A one-slot engine replay produced multiple orders")
            row = {
                "ts": ts,
                "catalogue": stamp,
                "latest_rows": writer.execute("SELECT count(*) FROM latest").fetchone()[0],
                "passed": meta.get("passed", 0),
            }
            if selected:
                (buy,) = selected
                row.update(
                    status="order", item_id=buy.item_id, bid=buy.bid, ask=buy.ask, qty=buy.qty
                )
            else:
                row["status"] = "stale_feed" if meta.get("stale") else "abstained"
            if on_screen is not None:
                on_screen(row, ranked, params, ctx)
            result.append(row)
            last_clock = ts
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clocks", required=True, type=Path, help="CSV containing ts (UTC seconds)"
    )
    parser.add_argument("--market", required=True, type=Path, help="Official local market snapshot")
    parser.add_argument(
        "--catalogue", action="append", type=Path, default=[], help="Earlier catalogue"
    )
    parser.add_argument("--start", type=int, help="First desired UTC clock, inclusive")
    parser.add_argument("--stop", type=int, help="Last desired UTC clock, exclusive")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.clocks.open() as f:
        clocks = {int(row["ts"]) for row in csv.DictReader(f)}
    if args.start is not None:
        clocks = {t for t in clocks if t >= args.start}
    if args.stop is not None:
        clocks = {t for t in clocks if t < args.stop}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix="engine-replay-") as scratch:
        rows = run(clocks, args.market, args.catalogue, Path(scratch))
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
