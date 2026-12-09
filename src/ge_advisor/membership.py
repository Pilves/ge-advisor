"""Account-local bond renewal plans and the membership expense used by the Profit report."""

import json
from datetime import date, datetime, time

from ge_advisor import ge_events, market
from ge_advisor.engine.filters import TRADEABLE_BOND

DAYS = {1: 14, 3: 45}
DAY = 86400
KEY = "bond_membership"


def load(conn):
    row = conn.execute("SELECT value_json FROM settings WHERE key=?", (KEY,)).fetchone()
    return json.loads(row[0]) if row else None


def save(conn, plan):
    conn.execute(
        "INSERT INTO settings(key, value_json) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
        (KEY, json.dumps(plan)),
    )


def _take_bonds(lots, count):
    """Consume up to count FIFO bonds, preserving all integer GP when splitting a lot."""
    known = unknown = 0
    while lots and count:
        qty, cost = lots[0]
        used = min(qty, count)
        if cost is None:
            unknown += used
            spent = None
        else:
            spent = cost * used // qty
            known += spent
        if used == qty:
            lots.pop(0)
        else:
            lots[0] = [qty - used, cost - spent if cost is not None else None]
        count -= used
    return known, unknown + count


def stock(conn, plan, now):
    lots = [lot.copy() for lot in plan["lots"]]
    # A manual count already includes earlier purchases. After a redemption, a Bridge
    # upload can still deliver a late fill from between that count and the redemption.
    for side, qty, gp, known in conn.execute(
        "SELECT f.side, f.qty, f.gp, f.gp_known FROM event_offers o "
        "JOIN event_fills f ON f.offer_id=o.offer_id WHERE o.item_id=? "
        "AND f.ts >= ? AND (f.ts > ? OR f.event_id > ?) AND f.ts <= ? AND f.basis != 'opening' "
        "ORDER BY f.ts, f.event_id, f.fill_id",
        (TRADEABLE_BOND, plan["counted_at"], plan["as_of"], plan["cursor"], now),
    ):
        if side == "buy":
            lots.append([qty, gp if known else None])
        else:
            _take_bonds(lots, qty)
    return lots


def view(conn, plan, now):
    lots = stock(conn, plan, now)
    held = sum(qty for qty, _ in lots)
    paid, unpriced = _take_bonds(lots, plan["bonds"])
    quote = conn.execute(
        "SELECT high FROM latest WHERE item_id=? AND high > 0 AND high_time BETWEEN ? AND ?",
        (TRADEABLE_BOND, now - market.PRICE_MAX_AGE_S, now),
    ).fetchone()
    price = quote[0] if quote else None
    missing = max(0, plan["bonds"] - held)
    total = paid
    if unpriced:
        total = paid + price * unpriced if price is not None else None
    return dict(
        plan=plan,
        days=DAYS[plan["bonds"]],
        held=held,
        missing=missing,
        spent=paid,
        unpriced=unpriced,
        price=price,
        total=total,
        daily=(total + DAYS[plan["bonds"]] // 2) // DAYS[plan["bonds"]]
        if total is not None
        else None,
        due=now >= plan["due"],
    )


def _checkpoint(conn, plan, now, lots):
    plan.update(
        as_of=now,
        cursor=conn.execute(
            "SELECT coalesce(max(last_event_id), 0) FROM event_ledger_state"
        ).fetchone()[0],
        lots=lots,
    )


def configure(conn, plan, now, zone, due_date: date, bonds: int, held: int, *, displayed_held=None):
    due = int(datetime.combine(due_date, time.min, tzinfo=zone).timestamp())
    initial = not plan
    if plan:
        lots = stock(conn, plan, now)
        if displayed_held == held:
            held = sum(qty for qty, _ in lots)
        if plan["renewals"] and due_date != datetime.fromtimestamp(plan["due"], zone).date():
            raise ValueError("The expiry date comes from your recorded renewal.")
    else:
        lots = [
            [row["qty"], row["cost_gp"]]
            for row in sorted(ge_events.held_lots(conn) or [], key=lambda row: row["bought_ts"])
            if row["item_id"] == TRADEABLE_BOND
        ]
        plan = {"renewals": [], "version": 0}
    # Match the most recent known purchases to the player's opening count.
    extra = sum(qty for qty, _ in lots) - held
    if extra > 0:
        _take_bonds(lots, extra)
    elif extra < 0:
        lots.insert(0, [-extra, None])
    if initial or extra:
        plan["counted_at"] = now
        _checkpoint(conn, plan, now, lots)
    plan.update(bonds=bonds, version=plan["version"] + 1)
    if not plan["renewals"]:
        plan["due"] = due
        first = conn.execute("SELECT min(t_ms) FROM ge_bridge_events").fetchone()[0]
        start = min(now, due, first // 1000 if first is not None else now)
        estimate = plan.get("estimate")
        if not estimate or estimate["cost"] is None:
            estimate = {"days": DAYS[bonds], "cost": view(conn, plan, now)["total"]}
        plan["estimate"] = estimate | {"start": start, "end": due}
    return plan


def redeem(conn, plan, now, paid_gp):
    lots = stock(conn, plan, now)
    bonds = plan["bonds"]
    if sum(qty for qty, _ in lots) < bonds:
        raise ValueError("Confirm how many bonds you hold before recording the redemption.")
    cost, unknown = _take_bonds(lots, bonds)
    if unknown:
        if paid_gp is None or paid_gp <= cost:
            raise ValueError(
                "Enter the full purchase cost of the redeemed bonds, including known fills."
            )
        cost = paid_gp
    start = max(now, plan["due"])
    end = start + DAYS[bonds] * DAY
    plan["renewals"].append({"start": start, "end": end, "cost": cost})
    _checkpoint(conn, plan, now, lots)
    plan.update(due=end, version=plan["version"] + 1)


def expense(plan, start, end):
    """Difference of cumulative whole-GP accruals. Adjacent windows add exactly."""
    initial = plan["estimate"]

    def elapsed(ts, term):
        return max(0, min(ts, term["end"]) - term["start"])

    before, after = elapsed(start, initial), elapsed(end, initial)
    total = 0
    if after > before:
        if initial["cost"] is None:
            return None
        duration = initial["days"] * DAY
        total = after * initial["cost"] // duration - before * initial["cost"] // duration
    for term in plan["renewals"]:
        if term["start"] >= end or term["end"] <= start:
            continue
        duration = term["end"] - term["start"]
        total += (
            elapsed(end, term) * term["cost"] // duration
            - elapsed(start, term) * term["cost"] // duration
        )
    return total


def apply_to_report(report, plan, now):
    if report["empty"]:
        return
    report["membership_estimated"] = (
        plan["estimate"]["end"] > report["period"]["start_ts"] and now > plan["estimate"]["start"]
    )
    for window in (report["today"], report["period"]):
        cost = expense(plan, window["start_ts"], now)
        window["membership_gp"] = cost
        window["after_membership_gp"] = window["realised_gp"] - cost if cost is not None else None
    curve = report["curve"]
    curve["after_membership"] = [
        gp - cost if (cost := expense(plan, curve["ts"][0], ts)) is not None else None
        for ts, gp in zip(curve["ts"], curve["realised"], strict=True)
    ]
