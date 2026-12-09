"""Offline, aggregate-only grading of owner execution during confirmed whole-bucket exposure."""

import argparse
import json
import math
import re
import sqlite3
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ml.selloff_execution import Bar, _queue, _take
from ml.selloff_order_trial import _tape
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot
from ml.stack_completion_labels import OFFER_FILL_VERSIONS, _reconciled

START = int(datetime(2026, 11, 20, 2, tzinfo=UTC).timestamp())
STOP = int(datetime(2026, 11, 27, tzinfo=UTC).timestamp())
MATURE = STOP + 1800
BUCKET_MS = 300_000
MARKET = "market.db"
OWNER = "accounts/default.db"
SCALES = (0.5, 1)


def utc_second(value):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", value):
        raise argparse.ArgumentTypeError("Use a whole-second UTC timestamp ending in Z")
    try:
        return int(datetime.fromisoformat(value).timestamp())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Invalid UTC date or time") from exc


def utc_day(stamp):
    return datetime.fromtimestamp(stamp, UTC).date().isoformat()


@dataclass
class Group:
    coverage: Counter = field(default_factory=Counter)
    item_bars: set = field(default_factory=set)
    scores: dict = field(default_factory=lambda: defaultdict(list))

    def summary(self, side):
        kernels = {}
        for kind in ("listed", "smooth") if side == "sell" else ("listed",):
            for scale in SCALES:
                key = f"{kind}:{scale}"
                rows = self.scores[key]
                errors = [pred - obs for _, _, obs, pred in rows]
                absolute = sum(map(abs, errors))
                largest = max(errors, key=abs, default=0)
                n = len(rows)
                kernels[key] = {
                    "orders": n,
                    "posted_units": sum(r[0] for r in rows),
                    "remaining_units": sum(r[1] for r in rows),
                    "actual_units": sum(r[2] for r in rows),
                    "sim_units": sum(r[3] for r in rows),
                    "signed_error_units": sum(errors),
                    "absolute_error_units": absolute,
                    "mean_signed_error_share_posted": sum(
                        e / r[0] for r, e in zip(rows, errors, strict=True)
                    )
                    / n
                    if n
                    else None,
                    "mean_absolute_error_share_posted": sum(
                        abs(e) / r[0] for r, e in zip(rows, errors, strict=True)
                    )
                    / n
                    if n
                    else None,
                    "overpredicted": sum(e > 0 for e in errors),
                    "underpredicted": sum(e < 0 for e in errors),
                    "largest_absolute_error_units": abs(largest) if n else None,
                    "largest_order_share_absolute_error": abs(largest) / absolute
                    if absolute
                    else None,
                    "signed_error_after_largest": sum(errors) - largest if n else None,
                }
        coverage = {"placements": 0, "scored": 0, "whole_bars": 0, **self.coverage}
        out = {"coverage": coverage, "unique_item_bars": len(self.item_bars), "kernels": kernels}
        if side == "sell":
            out["smooth_minus_listed_absolute_error_units"] = {
                str(s): kernels[f"smooth:{s}"]["absolute_error_units"]
                - kernels[f"listed:{s}"]["absolute_error_units"]
                if coverage["scored"]
                else None
                for s in SCALES
            }
        return out


def _event_rows(db, o):
    """Read one slot generation. A new ledger head, including a baseline, displaces it."""
    events = []
    for e in db.execute(
        """SELECT g.event_id,g.t_ms,g.type,g.slot,o.offer_id AS head,
           json_extract(body,'$.side') AS side,json_extract(body,'$.itemId') AS item_id,
           json_extract(body,'$.price') AS price,json_extract(body,'$.total') AS total,
           json_extract(body,'$.done') AS done,json_extract(body,'$.spent') AS spent,
           json_extract(body,'$.offline') AS offline,json_extract(body,'$.since') AS since,
           json_extract(body,'$.unobserved') AS unobserved,json_extract(body,'$.state') AS state
           FROM ge_bridge_events g LEFT JOIN event_offers o ON o.offer_id=g.event_id
           WHERE g.slot=? AND (g.t_ms,g.event_id)>=(?,?) ORDER BY g.t_ms,g.event_id""",
        (o["slot"], o["placement_ms"], o["offer_id"]),
    ):
        if events and (e["head"] is not None or e["type"] == "placed"):
            break
        events.append(e)
        if e["type"] == "cleared":
            break
    return events


def _fills(db, o):
    counters = defaultdict(lambda: [0, 0, 0, 0, True])
    spans = []
    for f in db.execute(
        """SELECT f.event_id,f.qty,f.gp,f.basis,f.low_ts,g.t_ms,
           json_extract(g.body,'$.since') AS since,f.item_id,f.side
           FROM event_fills f JOIN ge_bridge_events g USING(event_id) WHERE offer_id=?""",
        (o["offer_id"],),
    ):
        vals = counters[f["event_id"]]
        qty, basis, hi = f["qty"], f["basis"], f["t_ms"]
        vals[0] += qty
        vals[1] += f["gp"]
        vals[2] += qty if basis == "exact" else 0
        vals[3] += qty if basis == "offline" else 0
        vals[4] &= (
            (f["item_id"], f["side"]) == (o["item_id"], o["side"])
            and basis in ("exact", "offline", "gap")
            and qty > 0
            and f["gp"] >= 0
        )
        lo = o["placement_ms"]
        if basis == "exact":
            lo = hi
        elif basis == "offline" and f["since"] is not None:
            lo = f["since"] + 1  # The previous observation is an exclusive lower bound.
        elif f["low_ts"] is not None:
            lo = f["low_ts"] * 1000
        spans.append((qty, max(lo, o["placement_ms"]), hi))
    return counters, spans


def _units(spans, start, end):
    if start >= end:
        return 0, 0
    return (
        sum(q for q, a, b in spans if start <= a and b < end),
        sum(q for q, a, b in spans if a < end and start <= b),
    )


def _exit(events, counters, total, end):
    for e in events:
        observed = not e["offline"] and not e["unobserved"]
        if e["type"] == "cancelled" or e["done"] == total:
            # A duplicate online terminal after an offline first terminal cannot date the exit.
            if observed and e["type"] == "cancelled" and e["done"] < total:
                return min(end, e["t_ms"] + 1), "cancelled"
            if observed and e["done"] == total and counters.get(e["event_id"], (0, 0, 0))[2]:
                return min(end, e["t_ms"] + 1), "full"
            break
        if (
            observed
            and e["t_ms"] >= end
            and (
                e["type"] == "fill"
                and counters.get(e["event_id"], (0, 0, 0))[2]
                or e["type"] == "baseline"
                and e["state"] in ("BUYING", "SELLING")
            )
        ):
            return end, "active_at_horizon"
    return None, "unknown_trading_endpoint"


def _market_bars(db, item, lo, hi, as_of):
    valid, tape = _tape(db, [item], lo, hi, as_of)
    return [tape.get((item, t), Bar()) if t in valid else Bar() for t in range(lo, hi + 1, 300)]


def _side(bar, buy):
    s = bar.low if buy else bar.high
    return s if s and math.isfinite(s.price) and s.price > 0 and s.volume > 0 else None


def _measure(db, o, cursor, checkpoint, counts):
    """Return scores and public exposure keys for one order, or one disjoint exclusion."""
    if o["offer_id"] is None or o["opening"]:
        return "missing_ledger", None
    events = _event_rows(db, o)
    if (
        not events
        or events[0]["type"] != "placed"
        or events[0]["offline"]
        or events[0]["unobserved"]
    ):
        return "unknown_placement_time", None
    if o["unobserved"] or events[-1]["t_ms"] > cursor * 1000:
        return "unconfirmed_observation", None
    counters, spans = _fills(db, o)
    if any(a > b for _, a, b in spans) or not _reconciled(events, o, counters):
        return "unreconciled", None
    placed = o["placement_ms"]
    clock = placed // BUCKET_MS * 300
    begin, end = (clock + 300) * 1000, (clock + 1800) * 1000
    qty = o["total"]
    stop, kind = _exit(events, counters, qty, end)
    if stop is None:
        return kind, None
    counts[f"endpoint_{kind}"] += 1
    if stop <= begin:
        counts["stopped_by_first_eligible_bucket"] += 1
    elif stop < end:
        counts["stopped_within_eligible_window"] += 1
    else:
        counts["exposed_through_horizon"] += 1
    after = max(0, stop - begin)
    n, tail = divmod(after, BUCKET_MS)
    whole_end = begin + n * BUCKET_MS
    pre = _units(spans, placed, min(begin, stop))
    whole = _units(spans, begin, whole_end)
    terminal = _units(spans, whole_end, stop)
    leading_ms = min(begin, stop) - placed
    for name, duration, observed in (
        (
            "placement_partial" if leading_ms < BUCKET_MS else "placement_full_excluded",
            leading_ms,
            pre,
        ),
        ("terminal_partial", tail, terminal),
    ):
        if duration:
            counts[f"{name}_segments"] += 1
            counts[f"{name}_ms"] += duration
            counts[f"{name}_units_lower"] += observed[0]
            counts[f"{name}_units_upper"] += observed[1]
            counts[f"{name}_units"] += observed[0] if observed[0] == observed[1] else 0
            counts[f"{name}_unknown_units_orders"] += int(observed[0] != observed[1])
    if not n:
        return "no_whole_bars", None
    counts["confirmed_whole_bars_before_market_checks"] += n
    if pre[0] != pre[1] or whole[0] != whole[1]:
        return "ambiguous_quantity", None
    remaining = qty - pre[0]
    buy = o["side"] == "buy"
    item, price = o["item_id"], o["price"]
    first = begin // 1000
    # Publication/quality logic uses only the as-of vintages present in this physical archive.
    future = _market_bars(db, item, first, first + 300 * (n - 1), checkpoint)
    bars = [_side(b, buy) for b in future]
    missing = bars.count(None)
    if missing:
        counts["missing_side_bars"] += missing
        return "missing_side_print", None
    queue = 0.0
    if price < 1000:
        history = _market_bars(db, item, clock - 3900, clock - 600, clock)
        history = [b if _side(b, buy) else Bar() for b in history]
        queue, known = _queue(price, history, buy)
        if not known:
            return "missing_queue_history", None
    predictions = {}
    for kernel in ("listed",) if buy else ("listed", "smooth"):
        tick = kernel == "listed" and price < 1000
        for scale in SCALES:
            left, ahead = remaining, queue if tick else 0
            for bar in bars:
                volume, ahead = _take(price, bar, buy, tick, scale, ahead)
                left = max(0, left - volume)
            predictions[f"{kernel}:{scale}"] = (qty, remaining, whole[0], remaining - left)
    counts["whole_bars"] += n
    return "scored", (predictions, [(item, first + 300 * j) for j in range(n)])


def _groups():
    days = [utc_day(t) for t in range(START // 86400 * 86400, STOP, 86400)]
    return {day: {side: Group() for side in ("buy", "sell")} for day in [*days, "overall"]}


def _report(groups, pins, reason=None):
    summary = {day: {s: g.summary(s) for s, g in sides.items()} for day, sides in groups.items()}
    return {
        "status": "incomplete" if reason else "complete",
        "reason": reason,
        "source": pins,
        "issue_start": START,
        "issue_end_exclusive": STOP,
        "required_owner_coverage": MATURE,
        "overall": summary.pop("overall"),
        "dates": summary,
    }


def grade(backup_set: Path, *, checkpoint: int, cursor=None, market_sha=None, owner_sha=None):
    """Read only the completion manifest and its two named members. Never select a release."""
    if time.time() < MATURE:
        raise ValueError("Run after November 27 00:30 UTC")
    if type(checkpoint) is not int or checkpoint <= 0 or checkpoint > int(time.time()):
        raise ValueError("Invalid physical checkpoint time")
    groups = _groups()
    pins = {"checkpoint": checkpoint}
    if checkpoint < MATURE:
        return _report(groups, pins, "checkpoint_before_horizon")
    root = Path(backup_set).absolute()
    paths = [root / "backup.json", root / MARKET, root / OWNER]
    if "visitors" in root.parts or any(f.is_symlink() for p in paths for f in (p, *p.parents)):
        raise ValueError("Expected explicit regular primary-owner backup paths")
    if not all(p.is_file() for p in paths):
        return _report(groups, pins, "missing_checkpoint_member")
    manifest, market, owner = paths
    meta = json.loads(manifest.read_bytes())
    if (
        not isinstance(meta, dict)
        or meta.get("version") not in (1, 2)
        or meta.get("primary_account") != "default.db"
        or not isinstance(meta.get("sha256"), dict)
    ):
        raise ValueError("Invalid backup primary role or manifest version")
    for name, path, expected in ((MARKET, market, market_sha), (OWNER, owner, owner_sha)):
        seal = meta.get("sha256", {}).get(name)
        if not isinstance(seal, str) or not re.fullmatch("[0-9a-f]{64}", seal):
            raise ValueError("Missing named member SHA-256 in backup manifest")
        if (expected is not None and expected != seal) or digest(path) != seal:
            raise ValueError("Named backup member SHA-256 mismatch")
        pins["market_sha256" if name == MARKET else "owner_sha256"] = seal
    with open_snapshot(market, owner) as db:
        cover = db.execute(
            "SELECT covered_to,skipped_lines,updated_at FROM ge_bridge_event_cursor WHERE id=1"
        ).fetchone()
        head, receipt, earliest = db.execute(
            "SELECT max(event_id),max(received_at),min(t_ms) FROM ge_bridge_events"
        ).fetchone()
        state = db.execute(
            "SELECT version,last_event_id FROM event_ledger_state WHERE id=1"
        ).fetchone()
        confirmed = cover[0] if cover else None
        pins["owner_cursor"] = confirmed
        if cursor is not None and cursor != confirmed:
            raise ValueError("Confirmed owner cursor differs from supplied pin")
        market_receipt = db.execute("SELECT max(fetched_at) FROM fetch_log").fetchone()[0]
        if max(receipt or 0, market_receipt or 0, cover[2] if cover else 0) > checkpoint:
            raise ValueError("Checkpoint predates archive receipts")
        if not cover or not confirmed or confirmed < MATURE:
            return _report(groups, pins, "insufficient_owner_cursor")
        if confirmed > checkpoint:
            raise ValueError("Owner cursor exceeds physical checkpoint")
        if cover[1] or not state or state[0] not in OFFER_FILL_VERSIONS or state[1] != head:
            return _report(groups, pins, "skipped_or_unconfirmed_ledger")
        placements = db.execute(
            """SELECT g.t_ms AS placement_ms,json_extract(g.body,'$.side') AS raw_side,o.*
               FROM ge_bridge_events g LEFT JOIN event_offers o ON o.offer_id=g.event_id
               WHERE g.type='placed' AND g.t_ms>=? AND g.t_ms<? ORDER BY g.t_ms,g.event_id""",
            (START * 1000, STOP * 1000),
        )
        for o in placements:
            side = o["raw_side"]
            if side not in ("buy", "sell"):
                raise ValueError("Invalid placement side in confirmed ledger")
            counts = Counter(placements=1)
            outcome, data = _measure(db, o, confirmed, checkpoint, counts)
            counts[outcome] += 1
            for group in (
                groups[utc_day(o["placement_ms"] // 1000)][side],
                groups["overall"][side],
            ):
                group.coverage.update(counts)
                if data:
                    scores, keys = data
                    group.item_bars.update(keys)
                    for key, row in scores.items():
                        group.scores[key].append(row)
    reason = None
    if earliest is None or earliest > START * 1000:
        reason = "unconfirmed_start_of_event_history"
    elif not any(g.coverage["scored"] for g in groups["overall"].values()):
        reason = "no_scorable_whole_bar_orders"
    return _report(groups, pins, reason)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-set", type=Path, required=True)
    parser.add_argument("--checkpoint", type=utc_second, required=True)
    parser.add_argument("--cursor", type=utc_second)
    parser.add_argument("--market-sha256")
    parser.add_argument("--owner-sha256")
    args = parser.parse_args(argv)
    try:
        result = grade(
            args.backup_set,
            checkpoint=args.checkpoint,
            cursor=args.cursor,
            market_sha=args.market_sha256,
            owner_sha=args.owner_sha256,
        )
    except (OSError, sqlite3.DatabaseError):
        parser.error("Unreadable or invalid split checkpoint")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    main()
