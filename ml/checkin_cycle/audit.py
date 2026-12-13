"""Reconcile the order logs without the simulator, wallet code or exported ML weights."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from math import ceil
from pathlib import Path

import pandas as pd

from ge_advisor import reference_data
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest, midnight

EXEMPT = reference_data.load_tax_exempt()
SPLICE = midnight("2026-12-11") + 12 * HOUR
NO_MENU = midnight("2026-11-17") + 8 * HOUR
GAP = HOUR * 12


def require(cond, issue):
    if not cond:
        raise ValueError(issue)


def credit(item, price):
    return price if item in EXEMPT else price - min(5_000_000, price // 50)


class Raw:
    def __init__(self, work, root, extra):
        self.older = Market(work / "tape")
        self.newer = Market(work / "fwd-a")
        self.root, self.extra = root, extra
        self.menu = lru_cache(maxsize=128)(self.menu)
        self.tape = lru_cache(maxsize=40000)(self.tape)
        self.filled = lru_cache(maxsize=90000)(self.filled)
        self.mark = lru_cache(maxsize=24000)(self.mark)
        self.prices = lru_cache(maxsize=24000)(self.prices)
        self.bond = lru_cache(maxsize=64)(self.bond)

    def market(self, t):
        return self.older if t < SPLICE else self.newer

    def menu(self, t):
        if t == NO_MENU:
            return {}
        root = self.extra if t == NO_MENU + GAP else self.root
        path = root / "charts" / f"{t}-12-12.parquet"
        frame = pd.read_parquet(
            path,
            columns=["item_id", "family", "limit", "bid", "ask", "limit_qty", "passages"],
            filters=[("recipe", "=", "quartile")],
        )
        result = {}
        for i, family, limit, bid, ask, cap, passages in frame.itertuples(index=False, name=None):
            depth = sorted(int(n) for n in passages[3::5])
            result[i] = (family, limit, bid, ask, cap, depth[(len(depth) - 1) // 4])
        g = self.older.hour
        prior = (t - g.start) // HOUR
        fresh = any(0 < int(s) < t + 120 for s in g.seen[prior - 3 : prior])
        require(len(result) == len(frame) and bool(result) == fresh, "Incorrect menu")
        return result

    def tape(self, at, item, bid, ask):
        m = self.market(at)
        g = m.five
        events = []
        side = "low" if bid else "high"
        size = "lv" if bid else "hv"
        for t in range(at + STEP, at + GAP, STEP):
            idx = (t - g.start) // STEP
            if not 0 < int(g.seen[idx]) < t + STEP + 30:
                continue
            row = g.bars[idx, m.index[item]]
            px, qty = float(row[side]), int(row[size])
            if qty > 0 and (0 < px <= bid if bid else px >= ask):
                events.append((t, qty, px == (bid or ask)))
        return events

    def filled(self, t, item, price, ask, qty, limit, better, equal):
        if ask is not None:
            if not ask:
                return 0
            flow = sum(
                q * (equal if exact else better) for _, q, exact in self.tape(t, item, 0, ask)
            )
            return min(flow // 1000, qty)
        # Reconstruct each allowance independently from the first whole captured unit.
        remaining = qty
        start = t
        residue = 0
        events = self.tape(t, item, price, 0)
        while remaining:
            first = None
            flow = residue
            for stamp, q, exact in events:
                if stamp < start:
                    continue
                if first is not None and stamp >= first + STEP + 4 * HOUR:
                    break
                flow += q * (equal if exact else better)
                if first is None and flow >= 1000:
                    first = stamp
            if first is None:
                break
            take = min(remaining, flow // 1000, limit)
            remaining -= take
            residue = flow % 1000 if take < limit else 0
            start = first + STEP + 4 * HOUR
        return qty - remaining

    def mark(self, t, item):
        m = self.market(t)
        g = m.five
        for stamp in range(t - STEP, t - DAY - 1, -STEP):
            idx = (stamp - g.start) // STEP
            if 0 < int(g.seen[idx]) < t + 120:
                row = g.bars[idx, m.index[item]]
                if row["lv"] > 0:
                    return credit(item, int(row["low"]))
        return 0

    def prices(self, t, item):
        m = self.market(t)
        g = m.hour
        bids, asks, available = [], [], []
        for stamp in range(t - DAY, t, HOUR):
            idx = (stamp - g.start) // HOUR
            if not 0 < g.seen[idx] < t + 120:
                continue
            available.append(stamp)
            row = g.bars[idx, m.index[item]]
            if row["lv"] > 0 and int(row["low"]) > 0:
                bids.append(int(row["low"]))
            if row["hv"] > 0 and int(row["high"]) > 0:
                asks.append(int(row["high"]))
        if min(len(bids), len(asks)) < 12:
            return 0, 0
        bid = sorted(bids)[(len(bids) - 1) // 4]
        ask = sorted(asks)[3 * (len(asks) - 1) // 4]
        if credit(item, ask) == credit(item, ask - 1):
            ask -= 1
        if len(available) < 20 or available[-1] < t - 3 * HOUR:
            return bid, 0
        return bid, ask

    def bond(self, t):
        m = self.market(t)
        g = m.five
        samples = []
        for stamp in range(t - DAY, t, STEP):
            idx = (stamp - g.start) // STEP
            if 0 < int(g.seen[idx]) < t + 120:
                row = g.bars[idx, m.index[13190]]
                if row["hv"] > 0 and row["high"] > 0:
                    samples.append((stamp, float(row["high"]), int(row["hv"])))
        require(samples and samples[-1][0] >= t - HOUR, "Missing bond quote")
        average = sum(p * q for _, p, q in samples) / sum(q for _, _, q in samples)
        return ceil(samples[-1][1]), ceil(average)


def availability(source):
    start = midnight("2026-10-25") + 8 * HOUR
    stop = midnight("2026-12-12") + 8 * HOUR
    rows = []
    for t in range(start, stop, GAP):
        m = source.market(t)
        g = m.five
        bars = Counter()
        for stamp in range(t + STEP, t + GAP, STEP):
            i = (stamp - g.start) // STEP
            receipt = int(g.seen[i])
            if receipt <= 0:
                bars["missing"] += 1
            elif receipt >= stamp + STEP + 30:
                bars["late"] += 1
            elif stamp < NO_MENU - 8 * HOUR:
                bars["nominal"] += 1
            else:
                bars["recorded"] += 1
        require(sum(bars.values()) == 143, "Wrong number of settlement bars")
        rows.append(dict(t=t, **bars))
    return rows


def verify_bill(raw, t, count, cash, gains, paid, event):
    spot, average = raw.bond(t)
    debit = spot * count
    remaining = gains - paid
    affordable = cash >= debit and remaining >= debit
    amount = debit if affordable else 0
    require(
        event
        == dict(
            t=t,
            number=count,
            spot=spot,
            reference=average,
            bill=debit,
            cash=cash,
            saved=remaining,
            margin=min(cash - debit, remaining - debit),
            vwap_covers=min(cash, remaining) >= average * count,
            stress_covers=min(cash, remaining) >= (spot + (spot + 19) // 20) * count,
            debit=amount,
        ),
        "Incorrect renewal, rounding or margin",
    )
    return amount


def identity(row):
    return tuple(row[k] for k in ("at", "better", "buy", "sell", "method", "cycle"))


def step_down(source, row, ticks):
    if row["method"] == "all":
        require(row["observed"] is None, "Unexpected observation")
        return None
    samples = []
    for j, tick in enumerate(ticks[:-2]):
        for f, i, bid, _, q, t, ask, _ in tick["orders"]:
            if ask is not None or len(samples) >= 10:
                continue
            if credit(i, source.menu(t)[i][3]) - bid != 1:
                continue
            bought = dict(ticks[j + 1]["fills"])[f]
            listed = None
            sold = 0
            if bought > 0:
                (sale,) = [o for o in ticks[j + 1]["orders"] if o[0] == f]
                require(sale[1] == i and sale[2] == bid and sale[4] == bought, "Wrong sale")
                listed = sale[6]
                sold = dict(ticks[j + 2]["fills"])[f]
            samples.append(
                dict(
                    at=t,
                    family=f,
                    item=i,
                    bid=bid,
                    requested=q,
                    bought=bought,
                    sold=sold,
                    ask=listed,
                )
            )
        if len(samples) == 10:
            break
    require(len(samples) == 10, "Incomplete reconstructed trial")
    tracker = row["observed"]
    require(samples == tracker["entries"], "Wrong first ten bids")
    ratio = sum(x["sold"] for x in samples) * 5 < sum(x["requested"] for x in samples)
    when = samples[-1]["at"] + DAY
    require(ratio == tracker["step_down"] and when == tracker["at"], "Changed cutoff")
    return when if ratio else None


def audit(source, result, record):
    require(identity(result) == identity(record), "Mismatched wallet")
    first = result["at"]
    ticks = record["clocks"]
    final = result["t"]
    require(
        [x["t"] for x in ticks] == list(range(first, final, GAP))
        and final <= first + DAY * 45
        and (final - first) % DAY == 0,
        "Missing or out-of-sequence visit",
    )
    gate = step_down(source, result, ticks)
    capital = result["capital"]
    cash = capital
    book = {}
    counts, realized = Counter(), Counter()
    high = worst = paid = bills = rejected = 0
    bundle = result["cycle"] == "bundle"
    visits = {45: 3} if bundle else {14: 1, 28: 1, 42: 1}
    for clock in [*ticks, dict(t=final, fills=result["last_fills"])]:
        t = clock["t"]
        counts["occupied_hours"] += len(book) * 12
        fills = dict(clock["fills"])
        require(len(fills) == len(clock["fills"]) and book.keys() == fills.keys(), "Lost order")
        held = {}
        for f, n in fills.items():
            family, item, price, limit, q, at, ask, age = book[f]
            side = result["buy"] if ask is None else result["sell"]
            volume = source.filled(at, item, price, ask, q, limit, result["better"], side)
            require(n == volume and f == family and at == t - GAP, "Incorrect allowance or fill")
            if ask is None:
                cash += price * (q - n)
                counts["bought"] += n
                counts["filled"] += int(bool(n))
                counts["purchase_gp"] += price * n
                left, age = n, 0
            else:
                cash += n * credit(item, ask)
                realized[item] += n * (credit(item, ask) - price)
                counts["sold"] += n
                counts["completed"] += int(q == n)
                left, age = q - n, age + 1
                if left and age <= 2:
                    counts[f"remained_{age}"] += 1
            if left:
                target = source.prices(t, item)[1] or ask or 0
                held[f] = [f, item, price, limit, left, t, target, age]
        basis = sum(o[2] * o[4] for o in held.values())
        require(
            cash >= 0 and basis + cash + paid == capital + sum(realized.values()),
            "Cash, basis and proceeds disagree",
        )
        gains = realized.copy()
        for _, item, price, _, n, *_ in held.values():
            gains[item] -= n * max(0, price - source.mark(t, item))
        total = sum(gains.values())
        marked = total + capital - cash - paid
        require(0 <= marked <= basis, "Impossible mark")
        high = max(high, total)
        worst = max(worst, high - total)
        if (t - first) % DAY == 0 and (t - first) // DAY in visits:
            count = visits[(t - first) // DAY]
            amount = verify_bill(source, t, count, cash, total, paid, result["bills"][bills])
            bills += 1
            paid += amount
            cash -= amount
            if not amount:
                require(t == final, "Orders continued after a missed renewal")
                rejected += 1
        if t == final:
            require(
                final == first + 45 * DAY or rejected == 1,
                "Account stopped too soon",
            )
            break
        counts["visits"] += 1
        counts["listings"] += len(held)
        book = {o[0]: o for o in clock["orders"]}
        require(
            len(book) == len(clock["orders"]) <= 8
            and all(book[f] == order for f, order in held.items())
            and len(book) - len(held) == clock["bids"]
            and clock["cash"] == cash
            and clock["capital"] == cash + basis
            and not clock["hidden"]
            and clock["free"] == 8 - len(held),
            "Infeasible order, sale price or funding",
        )
        for f in book.keys() - held.keys():
            family, item, price, limit, q, at, ask, age = book[f]
            group, max_buy, bid, _, cap, depth = source.menu(t)[item]
            require(
                f == family == group
                and at == t
                and ask is None
                and not age
                and price == bid == source.prices(t, item)[0]
                and limit == max_buy
                and 0 < q <= 3 * limit
                and q * price <= clock["capital"] // 4
                and (q <= cap or cap == limit and q <= depth // 10)
                and (gate is None or t < gate or price >= 50),
                "Ineligible purchase",
            )
            cash -= q * price
            require(cash >= 0, "Paid a bid from later sale proceeds")
            counts["bids"] += 1
            counts["requested"] += q
            counts["extended"] += int(q > limit)
    require(
        result["successful"] == (rejected == 0)
        and bills == len(result["bills"])
        and (rejected or bills == len(visits)),
        "Renewal count",
    )
    check = {
        "cash": cash,
        "paid": paid,
        "basis": basis,
        "marked": marked,
        "gp": total,
        "realized": sum(realized.values()),
        "saved": total - paid,
        "slots": len(held),
        "unsold": sum(o[4] for o in held.values()),
        "drawdown": worst,
        "aged": sum(o[7] > 0 for o in held.values()),
        "old": sum(o[7] > 1 for o in held.values()),
    }
    require(all(result[key] == n for key, n in check.items()), "Final account mismatch")
    require(
        {i: v for i, v in gains.items() if v}
        == {int(i): v for i, v in result["by_item"].items() if v},
        "Item attribution",
    )
    counts["offers"] = counts["bids"] + counts["listings"]
    require(
        counts["bought"] - counts["sold"] == result["unsold"]
        and all(counts[k] == v for k, v in result["counts"].items()),
        ("Incorrect order counts", identity(result), counts, result["counts"], result["unsold"]),
    )
    counts.update(accounts=1, bills=bills, misses=rejected)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "root", "extra"):
        parser.add_argument(key, type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    source = Raw(args.work, args.root, args.extra)
    for name in args.names:
        path = args.extra / f"{name}.json"
        data = json.loads(path.read_bytes())
        totals = Counter()
        seen = set()
        for result, record in zip(data["rows"], data["records"], strict=True):
            key = identity(result)
            require(key not in seen and result["capital"] == data["capital"], "Duplicate wallet")
            seen.add(key)
            totals.update(audit(source, result, record))
        target = path.with_suffix(".audit.json")
        summary = dict(
            totals=totals,
            source=digest(path),
            code=digest(Path(__file__)),
            availability=availability(source),
        )
        if target.exists():
            require(json.loads(target.read_bytes()) == summary, "Changed verification")
        else:
            write_json(target, summary)
        print(
            name,
            totals["accounts"],
            totals["visits"],
            totals["bids"],
            totals["listings"],
            flush=True,
        )


if __name__ == "__main__":
    main()
