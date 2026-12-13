"""Recompute volume, cash and sale results using interval sums and integer arithmetic."""

import argparse
import json
from collections import Counter
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from ml.checkin_cycle.audit import Raw, credit, require, step_down, verify_bill
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, HOUR, STEP, digest


def coefficients(rule, buy, delta):
    """Integer coefficients for the better and equal rate, each out of one hundred."""
    if abs(delta) >= 100:
        return (100, 0) if delta > 0 else (0, 0)
    if rule == "original" or (rule == "buys" and not buy) or (rule == "sales" and buy):
        return (100, 0) if delta > 0 else (0, 100 * int(delta == 0))
    if rule == "whole":
        return 0, 100 * int(delta >= 0)
    if rule == "cautious" and delta < 0:
        return 0, 0
    return max(0, delta), 100 - abs(delta)


def volume(flow, limit, better, equal):
    """Sum over windows found by the first completed unit, independent of the simulator."""
    if not limit:
        return (better * sum(p for _, p, _ in flow) + equal * sum(q for _, _, q in flow)) // 100000
    answer = start = carry = 0
    while True:
        picked = None
        actual = carry
        for ts, p, q in flow:
            if ts < start:
                continue
            if picked is not None and ts >= picked + STEP + 4 * HOUR:
                break
            actual += p * better + q * equal
            if picked is None and actual >= 100000:
                picked = ts
        if picked is None:
            return answer
        used = min(actual // 100000, limit)
        answer += used
        carry = actual % 100000 if used < limit else 0
        start = picked + STEP + 4 * HOUR


class Independent:
    def __init__(self, source):
        self.raw = source
        self.printed = lru_cache(maxsize=32000)(self.printed)
        self.chart = lru_cache(maxsize=64000)(self.chart)
        self.available = lru_cache(maxsize=160000)(self.available)

    def printed(self, t, end, i, p, buy):
        market = self.raw.market(t)
        grid = market.five
        side = "low" if buy else "high"
        size = "lv" if buy else "hv"
        out = []
        for stamp in range(t, end, STEP):
            idx = (stamp - grid.start) // STEP
            receipt = int(grid.seen[idx])
            if not 0 < receipt < stamp + STEP + 30:
                continue
            bar = grid.bars[idx, market.index[i]]
            price = float(bar[side])
            qty = int(bar[size])
            if qty > 0 and price > 0 and (price < p + 1 if buy else price > p - 1):
                cents = Decimal(str(price)) * 100
                require(cents == int(cents), "Unsupported market precision")
                delta = (p * 100 - int(cents)) * (1 if buy else -1)
                out.append((stamp, qty, delta))
        return out

    def chart(self, t, end, i, p, buy, rule):
        if not p:
            return []
        delay = {"late30": 1800, "late60": 3600}.get(rule, STEP)
        out = []
        for stamp, n, delta in self.printed(t, end, i, p, buy):
            if stamp < t + delay:
                continue
            x, y = coefficients(rule, buy, delta)
            if x + y:
                out.append((stamp, x * n, y * n))
        return out

    def available(self, t, i, p, limit, rule, better, equal):
        levels = self.chart(t, t + 12 * HOUR, i, p, bool(limit), rule)
        return volume(levels, limit, better, equal)


def confirm(reader, days, capital, method, row):
    prior = reader.raw
    at = row["at"]
    rule = row["treatment"]
    r = row["result"]
    ticks = row["orders"]
    last = at + days * DAY
    require(
        r["t"] == last and [z["t"] for z in ticks] == list(range(at, last, 12 * HOUR)),
        "Missed or changed clock",
    )
    require(
        (r["buy"], r["sell"], r["better"]) == (row["equal"], row["equal"], row["better"]),
        "Wrong queue rate",
    )
    gate = step_down(prior, dict(method=method, observed=r["observed"]), ticks)
    cash = capital
    net = Counter()
    stats = Counter()
    desired = {}
    peak = loss = 0
    for j, tick in enumerate(ticks):
        t = tick["t"]
        rows = {o[0]: o for o in tick["orders"]}
        require(
            len(rows) == len(tick["orders"]) <= 8
            and len(desired) + tick["bids"] == len(rows)
            and all(rows[k] == v for k, v in desired.items())
            and tick["cash"] == cash
            and tick["capital"] == capital + sum(net.values())
            and tick["free"] == 8 - len(desired),
            "Invalid funding, standing inventory or listing",
        )
        bids = [o for o in rows.values() if o[6] is None]
        require(len(bids) == tick["bids"], "Bids disagree")
        stats["bids"] += len(bids)
        stats["sales"] += len(rows) - len(bids)
        stats["visits"] += 1
        for f, i, b, limit, q, posted, _, age in bids:
            group, ceiling, price, _, cap, depth = prior.menu(t)[i]
            require(
                t == posted
                and age == 0
                and b == price == prior.prices(t, i)[0]
                and ceiling == limit
                and group == f
                and q > 0
                and q * b <= tick["capital"] // 4
                and q <= 3 * limit
                and (q <= cap or (cap == limit and q <= depth // 10))
                and (not gate or t < gate or b >= 50),
                "Ineligible bid",
            )
            cash -= q * b
            require(cash >= 0, "Unfunded bid")
        receipt = ticks[j + 1]["fills"] if j + 1 < len(ticks) else r["last_fills"]
        fills = dict(receipt)
        require(len(receipt) == len(fills) and fills.keys() == rows.keys(), "Missing fill")
        end = t + 12 * HOUR
        desired = {}
        for f, order in rows.items():
            _, i, b, limit, q, posted, ask, age = order
            buying = ask is None
            expected = reader.available(
                t,
                i,
                b if buying else ask,
                limit if buying else 0,
                rule,
                row["better"],
                row["equal"],
            )
            n = fills[f]
            require(t == posted and n == min(expected, q), "Incorrect volume or limit")
            if buying:
                cash += b * (q - n)
                stats["bought"] += n
                left = n
            else:
                cash += credit(i, ask) * n
                net[i] += n * (credit(i, ask) - b)
                stats["sold"] += n
                left = q - n
            if left:
                target = prior.prices(end, i)[1] or ask or 0
                desired[f] = [f, i, b, limit, left, end, target, 0 if buying else age + 1]
        cost = mark = 0
        gains = net.copy()
        for _, i, b, _, q, *_ in desired.values():
            cost += b * q
            liquidation = min(b, prior.mark(end, i)) * q
            gains[i] += liquidation - b * q
            mark += liquidation
        gp = cash + mark - capital
        require(
            cash + cost == capital + sum(net.values()) and sum(gains.values()) == gp, "Cash balance"
        )
        peak = max(peak, gp)
        loss = max(loss, peak - gp)
        if days == 14 and end != last:
            z = r["visit_history"][j + 1]
            require(
                (z["t"], z["cash"], z["basis"], z["marked"], z["gp"])
                == (end, cash, cost, mark, gp),
                "Intermediate valuation",
            )
    price, reference = prior.bond(last)
    covered = min(cash, gp) >= (3 if days == 45 else 1) * price
    if days == 45:
        paid = verify_bill(prior, last, 3, cash, gp, 0, r["bills"][0])
        require(
            covered == r["successful"] and r["paid"] == paid and gp == r["saved"] + paid,
            "Bundle account",
        )
        cash -= paid
    else:
        require(
            covered == r["covers"] and price == r["bond"] and reference == r["vwap"], "One bond"
        )
    require(
        (
            cash,
            cost,
            mark,
            sum(net.values()),
            gp,
            loss,
            len(desired),
            stats["bought"] - stats["sold"],
        )
        == tuple(
            r[k]
            for k in ("cash", "basis", "marked", "realized", "gp", "drawdown", "slots", "unsold")
        )
        and stats["bids"] == r["counts"]["bids"]
        and stats["sales"] == r["counts"]["listings"]
        and {k: v for k, v in gains.items() if v}
        == {int(k): v for k, v in r["by_item"].items() if v},
        "Changed terminal account",
    )
    stats["accounts"] += 1
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra"):
        parser.add_argument(name, type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    reader = Independent(Raw(args.work, args.root, args.extra))
    for file in args.reports:
        data = json.loads(file.read_bytes())
        totals = Counter()
        for row in data["records"]:
            totals.update(confirm(reader, data["days"], data["capital"], data["method"], row))
        receipt = dict(counts=totals, source=digest(file), code=digest(Path(__file__)))
        path = file.with_suffix(".audit.json")
        if path.exists():
            require(json.loads(path.read_bytes()) == receipt, "Verifier differs")
        else:
            write_json(path, receipt)
        print(file.name, totals["accounts"], totals["bids"], totals["sales"], flush=True)


if __name__ == "__main__":
    main()
