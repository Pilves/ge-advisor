"""Reconcile capacity, allocation, linked fills and balances for every slot budget."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from ml.checkin_cycle import replay as cycle
from ml.checkin_cycle.audit import Raw, credit
from ml.checkin_fraction.audit import Independent, confirm
from ml.checkin_fraction.settlement import Setting
from ml.checkin_headroom.panel import STARTS, inputs
from ml.checkin_receipts import check, digest, read
from ml.checkin_slots import replay
from ml.ranker_refit_build import write_json


def capacity(tick, slots):
    """Verify the usable budget, then express free space as physical slots for confirm()."""
    asks = sum(o[6] is not None for o in tick["orders"])
    check(
        type(slots) is int
        and 1 <= slots <= 8
        and len(tick["orders"]) <= slots
        and tick["free"] == slots - asks
        and tick["bids"] == len(tick["orders"]) - asks
        and tick["hidden"] == 0,
        "Oversubscribed account or wrong cash availability",
    )
    return dict(tick, free=8 - asks)


def observe(raw, logs, end):
    """Account for right-censored trials. The last purchase may lack a full sale window."""
    events = [dict(t["fills"]) for t in logs] + [dict(end)]
    samples = []
    profit = 0
    for j, tick in enumerate(logs):
        for f, i, bid, _, qty, start, ask, _ in tick["orders"]:
            if ask is not None or len(samples) >= 10:
                continue
            if credit(i, raw.menu(start)[i][3]) - bid != 1:
                continue
            bought = events[j + 1][f]
            sold = price = None
            if j + 2 < len(events):
                sold = 0
                if bought:
                    (sale,) = (o for o in logs[j + 1]["orders"] if o[0] == f)
                    check(
                        sale[1] == i
                        and sale[2] == bid
                        and sale[4] == bought
                        and sale[6] is not None,
                        "Lost stock",
                    )
                    price = sale[6]
                    sold = events[j + 2][f]
                    profit += sold * (credit(i, price) - bid)
            samples.append(
                dict(
                    at=start,
                    family=f,
                    item=i,
                    bid=bid,
                    requested=qty,
                    bought=bought,
                    sold=sold,
                    ask=price,
                )
            )
    complete = [s for s in samples if s["sold"] is not None]
    totals = {k: sum(s[k] for s in complete) for k in ("bought", "requested", "sold")}
    done = len(complete) == 10
    return dict(
        entries=samples,
        profit=profit,
        count=len(complete),
        **totals,
        at=(complete[-1]["at"] + 86400 if done else None),
        step_down=done and 5 * totals["sold"] < totals["requested"],
    )


def choices(tick, gate, ranked, raw):
    """Use the archived limits to fund the ordered candidates in two passes."""
    cash, equity = tick["cash"], tick["capital"]
    blocked = {o[0] for o in tick["orders"] if o[6] is not None}
    bids = []
    for row in ranked:
        if len(bids) == tick["free"]:
            break
        ticket = row.ticket
        i, n = ticket.item_id, ticket.qty
        f, limit, b, ask, cap, depth = raw[i]
        if (gate and b < 50) or f in blocked or n * b > cash:
            continue
        check(
            row.score > 0
            and (ticket.family, ticket.bid, ticket.ask) == (f, b, ask)
            and 0 < n <= cap <= limit
            and n in {min(cap, equity // (d * b)) for d in (4, 8, 32)},
            "Unexpected ranked ticket",
        )
        ceiling = min(3 * limit, equity // (4 * b), depth // 10) if n == limit else n
        bids.append((i, b, n, ceiling))
        blocked.add(f)
        cash -= n * b
    expected = []
    for i, b, n, ceiling in bids:
        extra = min(max(0, ceiling - n), cash // b)
        expected.append((i, b, n + extra))
        cash -= extra * b
    actual = [(o[1], o[2], o[4]) for o in tick["orders"] if o[6] is None]
    check(expected == actual, "The funded choices do not match the slot budget")


def account(c, wallet, reader, capital, moments):
    ticks, result = wallet["orders"], wallet["result"]
    physical = [capacity(t, c.slots) for t in ticks]
    observed = observe(reader.raw, ticks, result["last_fills"])
    check(
        result["observed"] == observed and result["mode"] == c.method and result["start"] == c.at,
        "Trial mismatch",
    )
    gate = observed["at"] if observed["step_down"] else None
    for tick in ticks:
        t = tick["t"]
        limited = gate is not None and gate <= t
        check(
            not limited or all(o[6] is not None or o[2] >= 50 for o in tick["orders"]),
            "Auto ignored",
        )
        moments[t].append((c, tick, limited))
    # The ledger check uses physical slots. Check Auto and reserved slots independently.
    adjusted = dict(wallet, orders=physical, result=dict(result, observed=None))
    stats = confirm(reader, 14, capital, "all", adjusted)
    stats["verified"] = int(c.slots == 8)
    busy = stats["bids"] + stats["sales"]
    check(result["counts"]["occupied_hours"] == 12 * busy, "Wrong occupancy")
    row = dict(
        capital=capital,
        method=c.method,
        start=c.at,
        slots=c.slots,
        better=c.rate.better,
        equal=c.rate.buy,
        treatment=c.rate.treatment,
        bids=stats["bids"],
        listings=stats["sales"],
        extended=result["counts"].get("extended", 0),
        measured=observed["count"],
        switched=int(observed["step_down"]),
        tested=observed["requested"],
        sold=observed["sold"],
        booked=result["realized"],
        gain=result["gp"],
        cash=result["cash"],
        stock=result["basis"],
        marked=result["marked"],
        bill=result["bond"],
        paid=int(result["covers"]),
        drawdown=result["drawdown"],
    )
    return stats, row


def run(name, folder, reference, reader, menus, source, models):
    path = folder / (name + ".json")
    data = read(path)
    capital, method = replay.GRID[name]
    prior, proof = replay.reference(reference, capital, method)
    check(
        data["reference"] == proof
        and data["source"] == source
        and data["verified"] == len(prior)
        and data["code"] == digest(Path(replay.__file__))
        and (data["name"], data["capital"], data["method"]) == (name, capital, method),
        "Different inputs",
    )
    missing = {
        replay.Case(t, q, method, n) for t in STARTS for q in replay.RATES for n in range(1, 9)
    }
    moments = defaultdict(list)
    ledger = []
    counts = Counter()
    for entry in data["records"]:
        row = entry["wallet"]
        q = Setting(row["better"], row["equal"], row["equal"], row["treatment"])
        c = replay.Case(row["at"], q, method, entry["slots"])
        missing.remove(c)
        if c.slots == 8:
            check(prior.pop(c) == row, "Control differs")
        stats, outcome = account(c, row, reader, capital, moments)
        counts.update(stats)
        ledger.append(outcome)
    check(not missing and not prior, "Missing accounts")
    for t, items in sorted(moments.items()):
        params = {
            c: SimpleNamespace(bank=SimpleNamespace(pending={"capital": tick["capital"]}))
            for c, tick, _ in items
        }
        check(len(params) == len(items), "Duplicate visit")
        boards = cycle.boards(menus[t], params, t, models)
        menu = reader.raw.menu(t)
        for c, tick, gate in items:
            choices(tick, gate, boards[c].tables[tick["capital"]], menu)
        print(name, t, len(items), flush=True)
    return dict(
        name=name, rows=ledger, counts=counts, source=digest(path), code=digest(Path(__file__))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "reference", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("names", nargs="+", choices=replay.GRID)
    args = parser.parse_args()
    _, menus, source, models = inputs(args.work, args.root, args.extra)
    reader = Independent(Raw(args.work, args.root, args.extra))
    for name in args.names:
        target = args.out / (name + ".audit.json")
        data = run(name, args.out, args.reference, reader, menus, source, models)
        if target.exists():
            check(read(target) == data, "Different replay")
        else:
            write_json(target, data)
        print(name, data["counts"], flush=True)


if __name__ == "__main__":
    main()
