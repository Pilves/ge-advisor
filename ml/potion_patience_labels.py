"""Paired offline S1 labels for posted asks with two- and eight-hour deadlines.

Each issue has its own funded slot. Its standing bid buys at the posted bid for at most 30
minutes. Both arms share those fills. Only entire five-minute intervals strictly after placement
are eligible. At half participation, a matching interval supplies floor(side volume / 2)
units. The low mean must be at or below the bid, and the high mean at or above the ask.
The buyer pays the bid and the passive seller receives the ask even on better prints. Public
side averages model touches and volume; they do not identify the player's queue or fills.

Buy fills are detected at the end of the interval, as an approximation to in-game offer status.
The ask is ready 30 seconds after the bid finishes or times out. The short arm cancels at two
hours and crosses standing bids for the next 30 minutes at the floored observed instant-sell
(low-side) price, capped at half its volume. The patient arm keeps the ask active until eight
hours. Active time includes bid, reaction, sale and any clearance until release. Banked residual
stock uses capital after release but uses no slot. The two arms do not reinvest freed cash here.

At the common eight-hour close, residual stock is valued per unit at the lesser of bid and the
last known, after-tax, positive-volume low print in the final 30 minutes. A missing terminal
print censors the pair, even for an empty position. Market gaps or suspect/revised buckets also
censor the pair. An absent item in an otherwise covered market bucket has zero matching volume.
Cash GP deducts the entire purchase; realized GP deducts only the cost of units sold; marked GP
adds the residual mark to cash GP. All sales pay the native per-unit tax with its exemptions.

Recorded availability is the later of actual receipt and the native close-plus-15s convention.
The optional R59 backfill convention uses close-plus-15s for terminal marks before the start of
live recording on Nov 17. Even then the paired label is available only after the actual receipts.
Use an exclusive cutoff and admit training rows only when known_at is strictly before fitting.
"""

import argparse
import math
import sqlite3
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from pandas.api.types import is_integer_dtype

from ge_advisor import quality, reference_data
from ge_advisor.config import Config
from ge_advisor.engine.features import BUCKET_5M, HOUR
from ge_advisor.engine.shadow import FIVE_KNOWN_S
from ge_advisor.engine.tax import net_proceeds
from ml.selloff_execution import _records
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

BID_WINDOW = CLEARANCE_WINDOW = MARK_WINDOW = HOUR // 2
SHORT_WINDOW = 2 * HOUR
HORIZON = 8 * HOUR
REACTION = 30
LIVE_INGEST_START = 1794911160
TERMS = ("ts", "item_id", "rank", "bid", "ask", "qty")
ISSUE = (
    "name",
    "potion_family",
    "potion_family_id",
    "dose",
    "is_potion",
    "family",
    "menu_n",
    *(f"f{i}" for i in range(10)),
)
ARM_FIELDS = (
    "ask_sold",
    "liquidated",
    "sold",
    "held",
    "proceeds_gp",
    "cash_gp",
    "realized_gp",
    "marked_gp",
    "released_at",
    "occupied_hours",
)
AUDIT = (
    "terminal_ts",
    "known_at",
    "missing_buckets",
    "mark_bar_ts",
    "mark_known_at",
    "mark_receipt_at",
    "mark_unit_gp",
    "bought",
    "bid_released_at",
)
OUTCOMES = [f"{key}_{arm}" for arm in ("short", "patient") for key in ARM_FIELDS]


def _receipts(conn: sqlite3.Connection, cutoff: int):
    rows = conn.execute(
        "SELECT ts,fetched_at,n_items FROM fetch_log WHERE endpoint='5m' AND ts<? "
        "AND http_status=200 AND revised=0 AND n_items>0 AND fetched_at>=ts+? "
        "AND fetched_at<? ORDER BY ts",
        (cutoff, BUCKET_5M, cutoff),
    ).fetchall()
    suspects = quality.flag_suspects(((ts, n) for ts, _, n in rows), Config().suspect_share)
    return {ts: when for ts, when, _ in rows if ts not in suspects}


def _terms(tickets):
    terms = tickets.copy()
    for name, alias in [("rank", "rank_v1"), ("qty", "qty_S1")]:
        if alias in terms:
            if name in terms and not terms[name].eq(terms[alias]).all():
                raise ValueError(f"{name} and native alias {alias} disagree")
            terms[name] = terms[alias]
    if missing := set(TERMS).difference(terms):
        raise ValueError(f"Missing native ticket fields {sorted(missing)}")
    if terms.empty:
        raise ValueError("An issued ticket is required")
    for key in TERMS:
        col = terms[key]
        if not is_integer_dtype(col) or col.isna().any() or (col <= 0).any():
            raise ValueError(f"Expected positive integer {key}")
    if terms.duplicated(["ts", "item_id"]).any() or terms.duplicated(["ts", "rank"]).any():
        raise ValueError("Duplicate item or rank at one decision")
    if (terms.qty > 12_500_000 // terms.bid).any():
        raise ValueError("Issued quantity exceeds the S1 slot's cash")
    return terms[[*TERMS, *(key for key in ISSUE if key in terms)]].sort_values(["ts", "rank"])


def _bid(row, bars):
    deadline = row.ts + BID_WINDOW
    bought = 0
    for start, bar in bars:
        if start + BUCKET_5M > deadline:
            break
        if bar.low and bar.low.price <= row.bid:
            bought += min(row.qty - bought, bar.low.volume // 2)
            if bought == row.qty:
                return bought, start + BUCKET_5M
    return bought, deadline


def _sell(row, bars, bought, bid_release, mark, exempt, window):
    deadline = row.ts + window
    clear_end = deadline + (CLEARANCE_WINDOW if window == SHORT_WINDOW else 0)
    released = clear_end if bought else bid_release
    held, ask_sold, liquidated, proceeds = bought, 0, 0, 0
    ask_net = net_proceeds(row.ask, exempt)
    for start, bar in bars:
        if not held or start + BUCKET_5M > clear_end:
            break
        if start < bid_release + REACTION:
            continue
        if start + BUCKET_5M <= deadline and bar.high and bar.high.price >= row.ask:
            sold = min(held, bar.high.volume // 2)
            proceeds += sold * ask_net
            ask_sold += sold
        elif start >= deadline and bar.low:
            sold = min(held, bar.low.volume // 2)
            proceeds += sold * net_proceeds(math.floor(bar.low.price), exempt)
            liquidated += sold
        else:
            continue
        held -= sold
        if not held:
            released = start + BUCKET_5M
            break
    sold = bought - held
    cash = proceeds - bought * row.bid
    return dict(
        ask_sold=ask_sold,
        liquidated=liquidated,
        sold=sold,
        held=held,
        proceeds_gp=proceeds,
        cash_gp=cash,
        realized_gp=proceeds - sold * row.bid,
        marked_gp=cash + held * mark,
        released_at=released,
        occupied_hours=(released - row.ts) / HOUR,
    )


def _settle_clock(menu, records, receipts, cutoff, backfill, exempt):
    ts = int(menu.ts.iloc[0])
    terminal = ts + HORIZON
    grid = range((ts // BUCKET_5M + 1) * BUCKET_5M, terminal - BUCKET_5M + 1, BUCKET_5M)
    missing = sum(start not in receipts for start in grid)
    before_live = backfill and grid.start < LIVE_INGEST_START
    mode = "r59_backfill_then_recorded" if before_live else "recorded"
    known_at = None
    if terminal >= cutoff:
        reason = "horizon_at_or_after_cutoff"
    elif missing:
        reason = "missing_or_suspect_receipt"
    else:
        reason = None
        known_at = max(terminal, *(receipts[start] for start in grid))
    labels = []
    for row in menu.itertuples(index=False):
        result = dict(
            terminal_ts=terminal,
            receipt_mode=mode,
            known_at=known_at,
            missing_buckets=missing,
            ok=False,
            censor_reason=reason,
        )
        labels.append(result)
        if reason:
            continue
        bars = [(start, bar) for start in grid if (bar := records.get((row.item_id, start)))]
        for start, bar in reversed(bars):
            if start < terminal - MARK_WINDOW:
                break
            earliest = start + FIVE_KNOWN_S
            recorded = receipts[start]
            available = (
                earliest if backfill and start < LIVE_INGEST_START else max(earliest, recorded)
            )
            if bar.low and available < terminal:
                mark = min(row.bid, net_proceeds(math.floor(bar.low.price), row.item_id in exempt))
                result.update(
                    mark_bar_ts=start,
                    mark_known_at=available,
                    mark_receipt_at=recorded,
                    mark_unit_gp=mark,
                )
                break
        if "mark_unit_gp" not in result:
            result["censor_reason"] = "missing_terminal_mark"
            continue
        bought, release = _bid(row, bars)
        result.update(ok=True, bought=bought, bid_released_at=release)
        for arm, window in [("short", SHORT_WINDOW), ("patient", HORIZON)]:
            arm_result = _sell(row, bars, bought, release, mark, row.item_id in exempt, window)
            result.update({f"{key}_{arm}": value for key, value in arm_result.items()})
    return labels


def build(tickets, market: Path, cutoff: int, *, r59_backfill=False):
    """Return all issued keys, including censored rows with explicitly missing outcomes."""
    terms = _terms(tickets).reset_index(drop=True)
    exempt = reference_data.load_tax_exempt()
    labels = []
    with open_snapshot(market, market_only=True) as conn:
        receipts = _receipts(conn, cutoff)
        for _, day in terms.groupby(terms.ts // 86400, sort=True):
            ids = sorted(set(map(int, day.item_id)))
            records = _records(
                conn, ids, int(day.ts.min()), min(cutoff, int(day.ts.max()) + HORIZON)
            )
            for _, menu in day.groupby("ts", sort=True):
                labels.extend(_settle_clock(menu, records, receipts, cutoff, r59_backfill, exempt))
    columns = ["ok", "censor_reason", "receipt_mode", *AUDIT, *OUTCOMES]
    outcomes = pd.DataFrame(labels, columns=columns)
    for key in (*AUDIT, *OUTCOMES):
        outcomes[key] = outcomes[key].astype(
            "Float64" if key.startswith("occupied_hours") else "Int64"
        )
    return pd.concat([terms, outcomes], axis=1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tickets",
        type=Path,
        nargs="+",
        required=True,
        help="One or more dated native menu Parquets",
    )
    for name in ("market", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cutoff", type=int, required=True, help="Exclusive UTC epoch seconds")
    parser.add_argument(
        "--r59-backfill",
        action="store_true",
        help="Use R59 modeled mark availability for pre-live Nov 17 buckets",
    )
    args = parser.parse_args(argv)
    if args.output.resolve() in {args.market.resolve(), *(p.resolve() for p in args.tickets)}:
        parser.error("Choose a separate output path")
    labels = build(
        pd.concat([pd.read_parquet(path) for path in args.tickets], ignore_index=True),
        args.market,
        args.cutoff,
        r59_backfill=args.r59_backfill,
    )
    labels.attrs["provenance"] = {
        "market_sha256": digest(args.market),
        "ticket_sha256": [digest(path) for path in args.tickets],
        "builder_sha256": digest(Path(__file__)),
        "cutoff_exclusive": args.cutoff,
        "r59_backfill": args.r59_backfill,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".parquet") as temp:
        labels.to_parquet(temp.name, index=False)
        # Hard-link publishes the complete immutable file and preserves any earlier result.
        args.output.hardlink_to(temp.name)
    print(f"Wrote {len(labels)} paired rows ({labels.ok.sum()} graded) to {args.output}")


if __name__ == "__main__":
    main()
