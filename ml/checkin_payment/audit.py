"""Reconcile each purchase and the exact payment return from public market history."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from ml.checkin_cycle.audit import GAP, Raw, credit, require, step_down
from ml.checkin_fraction.audit import Independent
from ml.checkin_payment import decision, replay
from ml.checkin_receipts import digest, read
from ml.ranker_refit_build import write_json


def debit_every_return(policy, j, spot, cash, gains):
    if j == 28:
        return min(cash, gains) >= spot
    needed = spot + (spot + 19) // 20 if policy == "cushion" else spot
    first = {"due": 28, "earned": 0, "last_four": 20, "cushion": 0}[policy]
    return j >= first and cash >= spot and gains >= needed


def settle(reader, t, tick, fills, cash, income, rates, desired, capital, gate, counts):
    raw = reader.raw
    offers = {o[0]: o for o in tick["orders"]}
    require(
        len(offers) == len(tick["orders"]) <= 8
        and len(offers) == len(desired) + tick["bids"]
        and tick["free"] == 8 - len(desired)
        and tick["t"] == t
        and tick["cash"] == cash
        and tick["capital"] == capital
        and not tick["hidden"]
        and set(offers) == set(fills)
        and all(offers[k] == v for k, v in desired.items()),
        "Different post-payment balance or outstanding listing",
    )
    counts["visits"] += 1
    counts["bids"] += tick["bids"]
    counts["listings"] += len(desired)
    remaining = {}
    for family, item, bid, limit, qty, opened, ask, age in offers.values():
        require(opened == t and qty > 0, "Bad clock")
        if ask is None:
            group, max_lot, buy, _, cap, depth = raw.menu(t)[item]
            require(
                (group, max_lot, buy) == (family, limit, bid)
                and bid == raw.prices(t, item)[0]
                and (not gate or bid >= 50)
                and 4 * qty * bid <= capital
                and qty <= 3 * limit
                and (qty <= cap or cap == limit and 10 * qty <= depth)
                and family not in desired
                and not age,
                "Unknown or oversized bid",
            )
            cash -= bid * qty
            require(cash >= 0, "Unfunded offer")
        else:
            require(family in desired, "Sale without inventory")
    for family, item, bid, limit, qty, _, ask, age in offers.values():
        buying = ask is None
        potential = reader.available(
            t,
            item,
            bid if buying else ask,
            limit if buying else 0,
            "original",
            rates.better,
            rates.buy if buying else rates.sell,
        )
        units = min(qty, potential)
        require(fills[family] == units, "Wrong execution quantity")
        if buying:
            cash += (qty - units) * bid
            left = units
            counts["bought"] += units
        else:
            cash += units * credit(item, ask)
            income[item] += (credit(item, ask) - bid) * units
            left = qty - units
            counts["sold"] += units
        if left:
            target = raw.prices(t + GAP, item)[1] or ask or 0
            remaining[family] = [
                family,
                item,
                bid,
                limit,
                left,
                t + GAP,
                target,
                0 if buying else age + 1,
            ]
    return cash, remaining


def reconcile(entry, initial, reader, quotes, rates, counts):
    r = entry["final"]
    start = r["start"]
    ticks = entry["clocks"]
    require(len(ticks) == len(r["visit_history"]) == 28, "Unexpected decision count")
    trial = r["observed"]
    gate = step_down(reader.raw, dict(method="auto", observed=trial), ticks)
    policy = entry["policy"]
    cash, paid = initial, 0
    desired = {}
    income = Counter()
    low = None
    purchase = {}
    tests = []
    high = drawdown = 0
    for j, state in enumerate([*r["visit_history"], r]):
        t = start + j * GAP
        spot, vwap = quotes[t]
        basis = sum(o[2] * o[4] for o in desired.values())
        marked = sum(min(o[2], reader.raw.mark(t, o[1])) * o[4] for o in desired.values())
        booked = sum(income.values())
        gain = booked - basis + marked
        high = max(gain, high)
        drawdown = max(drawdown, high - gain)
        require(
            cash + marked + paid - initial == gain
            and (t, cash, basis, marked, gain, booked)
            == tuple(state[k] for k in ("t", "cash", "basis", "marked", "gp", "realized")),
            "Wrong price, cash or inventory mark",
        )
        if j in (6, 14, 20) and policy == "due":
            days = j // 2
            flags = decision.progress(days, gain, booked, spot)
            trial_pass = decision.check_fill(t, trial)
            tests.append(
                dict(
                    day=days,
                    price=spot,
                    gains=gain,
                    booked=booked,
                    cash=cash,
                    trial=trial_pass,
                    **flags,
                )
            )
        if not paid and debit_every_return(policy, j, spot, cash, gain):
            purchase = dict(t=t, visit=j, price=spot, reference=vwap, gains=gain, cash=cash)
            cash -= spot
            paid = spot
            require(cash >= 0 and gain >= paid, "Spending principal")
        if paid:
            equity = cash + marked - initial
            low = min(low, equity) if low is not None else equity
        if j == 28:
            break
        fill_list = ticks[j + 1]["fills"] if j + 1 < 28 else r["last_fills"]
        fills = dict(fill_list)
        require(len(fills) == len(fill_list), "Duplicate fill")
        cash, desired = settle(
            reader,
            t,
            ticks[j],
            fills,
            cash,
            income,
            rates,
            desired,
            initial + booked - paid,
            bool(gate and gate <= t),
            counts,
        )
    held = cash + marked - initial
    funded = paid > 0 and held >= 0
    require(
        entry["purchase"] == purchase
        and entry["available"] == cash
        and entry["paid"] == paid
        and held == entry["remaining"] == r["gp"] - paid
        and funded == entry["sustainable"]
        and r["drawdown"] == drawdown
        and r["bond"] == spot
        and r["vwap"] == vwap,
        "Payment or closing account differs",
    )
    counts["accounts"] += 1
    return dict(
        capital=initial,
        start=start,
        better=rates.better,
        buy=rates.buy,
        sell=rates.sell,
        policy=policy,
        paid=paid,
        visit=purchase.get("visit"),
        reference=purchase.get("reference"),
        paid_cash=purchase.get("cash"),
        paid_gp=purchase.get("gains"),
        due=spot,
        available=cash,
        basis=basis,
        marked=marked,
        realized=booked,
        gain=gain,
        remaining=held,
        low=low,
        sustainable=funded,
        tests=tests,
    )


def verify(name, folder, reader, prior, quotes):
    file = folder / (name + ".json")
    data = read(file)
    path = prior / (name + ".json")
    capital, suite = replay.GRID[name]
    old = replay.original(path, name)
    require(
        data["name"] == name
        and data["capital"] == capital
        and data["verified"] == len(old)
        and data["quotes"] == {str(t): list(p) for t, p in quotes.items()}
        and data["benchmark"] == digest(path)
        and data["code"]
        == {p.name: digest(p) for p in (Path(replay.__file__), Path(decision.__file__))},
        "Incompatible source or quote",
    )
    expected = set(product(replay.STARTS, replay.pilot.GRID[suite], decision.POLICIES))
    counts = Counter()
    rows = []
    for entry in data["records"]:
        r = entry["final"]
        rates = replay.pilot.Scenario(r["better"], r["buy"], r["sell"])
        policy, start = entry["policy"], r["start"]
        expected.remove((start, rates, policy))
        require(r["mode"] == "auto" and r["policy"] == "twice", "Wrong Auto mode or schedule")
        original, history = old[start, rates]
        if policy == "due":
            require(
                r == original and entry["clocks"] == history, "Mismatched final payment control"
            )
            counts["references"] += 1
        boundary = entry["purchase"].get("visit", 28)
        require(
            r["visit_history"][:boundary] == original["visit_history"][:boundary]
            and entry["clocks"][:boundary] == history[:boundary],
            "Orders changed before the first payment",
        )
        rows.append(reconcile(entry, capital, reader, quotes, rates, counts))
    require(not expected, "Missing accounts")
    return dict(rows=rows, counts=counts, source=digest(file), audit=digest(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "prior", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("names", nargs="+", choices=replay.GRID)
    args = parser.parse_args()
    reader = Independent(Raw(args.work, args.root, args.extra))
    quotes = {t: reader.raw.bond(t) for t in (*replay.TIMES, replay.STOP)}
    for name in args.names:
        doc = verify(name, args.folder, reader, args.prior, quotes)
        dest = args.folder / (name + ".audit.json")
        if dest.exists():
            require(read(dest) == doc, "Disagreement with recorded totals")
        else:
            write_json(dest, doc)
        print(name, doc["counts"], flush=True)


if __name__ == "__main__":
    main()
