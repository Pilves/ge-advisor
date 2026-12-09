"""Issue-time market features for the user's buys and matched comparison orders.

The input contains integer Unix seconds ts, item_id, bid, qty. Output is keyed by these four
fields and carries no event outcomes. For each placement, take the most recent 24 whole 5m
buckets with native close-plus-15s strictly before placement. Each must also have a successful,
nonempty, unrevised, nonsuspect receipt strictly before placement. Re-polls overwrite previous
fetch times in the market backup, so use only the retained proof: historical backfills cannot
make an early placement observable. Coverage counters use only evidence available by ts.

The buyer side is the instant-buy high price and volume, the seller side the instant-sell low.
Each VWAP weights valid side means by that side's market volume. Net margin uses the native
per-unit tax on the floored buyer VWAP; bid discount and spread use the unrounded seller VWAP.
Flow is the two-hour side volume divided by the issued quantity. Seller move compares the final
six buckets' seller VWAP to the prior eighteen. A missing required side or incomplete feed
leaves all economic features missing. These are aggregate market indications, not fill prices.
"""

import argparse
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from pandas.api.types import is_integer_dtype

from ge_advisor import quality, reference_data
from ge_advisor.config import Config
from ge_advisor.engine.features import BUCKET_5M
from ge_advisor.engine.shadow import FIVE_KNOWN_S
from ge_advisor.engine.tax import net_proceeds
from ml.selloff_execution import _records
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

KEY = ("ts", "item_id", "bid", "qty")
FEATURES = (
    "buyer_vwap_2h",
    "seller_vwap_2h",
    "buyer_volume_2h",
    "seller_volume_2h",
    "net_margin_fraction",
    "bid_discount_fraction",
    "buyer_flow_per_order",
    "seller_flow_per_order",
    "seller_move_30m",
    "spread_fraction",
)
BUCKETS = 24
SHORT_BUCKETS = 6


def _window(ts):
    # ts is the second before which a receipt must already be known.
    last = (ts - FIVE_KNOWN_S - 1) // BUCKET_5M * BUCKET_5M
    return range(last - (BUCKETS - 1) * BUCKET_5M, last + BUCKET_5M, BUCKET_5M)


def _clock(ts, receipts):
    grid = _window(ts)
    warmup = 2 * quality.TRAILING_N * BUCKET_5M
    known_counts = []
    missing = failed = revised = 0
    known_times = {}
    for u in range(grid.start - warmup, grid.stop, BUCKET_5M):
        record = receipts.get(u)
        in_window = u >= grid.start
        if not record or record[0] >= ts or record[0] < u + BUCKET_5M:
            missing += in_window
            continue
        receipt, status, count, changes = record
        if changes:
            revised += in_window
        elif status != 200 or count <= 0:
            failed += in_window
        else:
            known_counts.append((u, count))
            if in_window:
                known_times[u] = receipt
    suspects = quality.flag_suspects(known_counts, Config().suspect_share)
    suspect = sum(u in suspects for u in grid)
    return grid, dict(
        history_start_ts=grid.start,
        history_last_bar_ts=grid[-1],
        latest_receipt_ts=max(
            (r for u, r in known_times.items() if u not in suspects), default=None
        ),
        expected_buckets=BUCKETS,
        covered_buckets=BUCKETS - missing - failed - revised - suspect,
        missing_buckets=missing,
        failed_buckets=failed,
        revised_buckets=revised,
        suspect_buckets=suspect,
    )


def _economics(row, grid, records, exempt):
    recent = grid.stop - SHORT_BUCKETS * BUCKET_5M
    high_gp = earlier_gp = recent_gp = 0.0
    high_qty = earlier_qty = recent_qty = 0
    for u in grid:
        bar = records.get((row.item_id, u))
        if not bar:
            continue
        if bar.high:
            high_gp += bar.high.price * bar.high.volume
            high_qty += bar.high.volume
        if bar.low:
            value = bar.low.price * bar.low.volume
            if u >= recent:
                recent_gp += value
                recent_qty += bar.low.volume
            else:
                earlier_gp += value
                earlier_qty += bar.low.volume
    if not high_qty or not recent_qty or not earlier_qty:
        return None
    high = high_gp / high_qty
    low_qty = recent_qty + earlier_qty
    low = (recent_gp + earlier_gp) / low_qty
    earlier = earlier_gp / earlier_qty
    return dict(
        buyer_vwap_2h=high,
        seller_vwap_2h=low,
        buyer_volume_2h=high_qty,
        seller_volume_2h=low_qty,
        net_margin_fraction=net_proceeds(math.floor(high), exempt) / row.bid - 1,
        bid_discount_fraction=1 - row.bid / low,
        buyer_flow_per_order=high_qty / row.qty,
        seller_flow_per_order=low_qty / row.qty,
        seller_move_30m=recent_gp / recent_qty / earlier - 1,
        spread_fraction=high / low - 1,
    )


def build(placements, market: Path):
    """Emit one row per distinct order key, suitable for a many-to-one join to original events."""
    if missing := set(KEY).difference(placements):
        raise ValueError(f"Missing placement fields {sorted(missing)}")
    if placements.empty:
        raise ValueError("An owner or candidate placement is required")
    keys = placements[list(KEY)].drop_duplicates().sort_values(list(KEY))
    for k in KEY:
        if not is_integer_dtype(keys[k]) or keys[k].isna().any() or (keys[k] <= 0).any():
            raise ValueError(f"Expected positive integer {k}")
    exempt = reference_data.load_tax_exempt()
    out = []
    with open_snapshot(market, market_only=True) as conn:
        first, last = int(keys.ts.min()), int(keys.ts.max())
        rows = conn.execute(
            "SELECT ts,fetched_at,http_status,n_items,revised FROM fetch_log WHERE endpoint='5m' "
            "AND ts BETWEEN ? AND ? AND fetched_at<?",
            (_window(first).start - 2 * quality.TRAILING_N * BUCKET_5M, _window(last)[-1], last),
        )
        receipts = {ts: (when, status, n, revised) for ts, when, status, n, revised in rows}
        for _, day in keys.groupby(keys.ts // 86400, sort=True):
            ids = sorted(set(map(int, day.item_id)))
            records = _records(
                conn, ids, _window(int(day.ts.min())).start, _window(int(day.ts.max()))[-1]
            )
            for ts, clock_rows in day.groupby("ts", sort=True):
                grid, health = _clock(int(ts), receipts)
                complete = health["covered_buckets"] == BUCKETS
                for row in clock_rows.itertuples(index=False):
                    values = (
                        _economics(row, grid, records, row.item_id in exempt) if complete else None
                    )
                    reason = None
                    if not complete:
                        reason = "incomplete_market_window"
                    elif values is None:
                        reason = "insufficient_item_prints"
                    out.append(
                        {
                            **row._asdict(),
                            **health,
                            "features_ok": values is not None,
                            "feature_censor_reason": reason,
                            **(values or {}),
                        }
                    )
    result = pd.DataFrame(out)
    result["latest_receipt_ts"] = result.latest_receipt_ts.astype("Int64")
    for feature in FEATURES:
        if feature not in result:
            result[feature] = float("nan")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tickets", "market", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve() in (args.market.resolve(), args.tickets.resolve()):
        parser.error("Choose a separate output path")
    features = build(pd.read_parquet(args.tickets, columns=list(KEY)), args.market)
    features.attrs["provenance"] = {
        "market_sha256": digest(args.market),
        "placements_sha256": digest(args.tickets),
        "builder_sha256": digest(Path(__file__)),
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".parquet") as temp:
        features.to_parquet(temp.name, index=False)
        args.output.hardlink_to(temp.name)
    print(f"Wrote {len(features)} keys ({features.features_ok.sum()} supported) to {args.output}")


if __name__ == "__main__":
    main()
