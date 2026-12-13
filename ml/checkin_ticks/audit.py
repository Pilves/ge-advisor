"""Reissue funding separately and independently audit quote choices and cash flow."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from ml.checkin_cycle.audit import GAP, Raw, credit, require
from ml.checkin_exit import funding
from ml.checkin_fraction.audit import Independent
from ml.checkin_headroom import panel
from ml.checkin_pilot.replay import higher
from ml.checkin_ticks import price, replay
from ml.checkin_ticks.independent import Judge, trial
from ml.checkin_turnover.audit import result
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, digest

CHANGES = (
    "raise",
    "discount",
    "premium",
    "lower",
    "smaller",
    "more_bought",
    "less_bought",
    "more_sold",
    "less_sold",
)


def units(reader, t, i, limit, rate, quote, size):
    return min(size, reader.available(t, i, quote, limit, rate.treatment, 100, rate.buy))


def audit_wallet(judge, key, capital, v, boards):
    w = v["wallet"]
    r = w["result"]
    first = w["at"]
    rate = panel.CASES[key]
    ticks = w["orders"]
    source = judge.raw
    at = trial(source, w)
    method = r["mode"]
    buy_mode, sell_mode = price.MODES[method]
    days = 10 if first == replay.reference.LATE else 14
    require(
        r["start"] == first
        and r["days"] == days
        and (w["better"], w["equal"], w["treatment"]) == (100, rate.buy, rate.treatment)
        and [m["t"] for m in ticks] == list(range(first, first + days * DAY, GAP)),
        "Wrong order calendar",
    )
    submitted = defaultdict(list)
    for t, i, p, q in v["funded"]:
        submitted[t].append((i, p, q))
    cash = capital
    net = Counter()
    balances = Counter(accounts=1)
    changes = Counter()
    inventory = {}
    best = loss = 0
    for j, tick in enumerate(ticks):
        t = tick["t"]
        stop = t + GAP
        floor = 50 if at and t >= at else 1
        menu = source.menu(t)
        rows = {o[0]: o for o in tick["orders"]}
        bids = [o for o in tick["orders"] if o[6] is None]
        funded = submitted.pop(t, [])
        require(
            len(rows) == len(tick["orders"]) <= 8
            and len(bids) == len(funded) == tick["bids"]
            and tick["capital"] == capital + sum(net.values())
            and tick["cash"] == cash
            and 8 - tick["free"] == len(inventory) == len(rows) - len(bids)
            and inventory.keys() == {f for f, o in rows.items() if o[6] is not None},
            "Cash or slots",
        )
        boards[t].append((tick, funded, floor))
        balances.update(visits=1, bids=len(bids), sales=len(inventory))
        marks = ticks[j + 1]["fills"] if j + 1 < len(ticks) else r["last_fills"]
        fills = dict(marks)
        require(len(marks) == len(fills) and fills.keys() == rows.keys(), "Incorrect fills")
        standing = {}
        baseline = {}
        for original, bid in zip(funded, bids, strict=True):
            i, px, n = original
            f, item, b, limit, q, posted, _, age = bid
            family, allowance, base, indicative, cap, depth = menu[i]
            desired = judge.adjust(t, buy_mode, i, px, n, px, allowance, floor)
            require(
                (i, f, limit, t, age) == (item, family, allowance, posted, 0)
                and (b, q) == desired
                and px == base == source.prices(t, i)[0]
                and b < credit(i, indicative)
                and floor <= b
                and abs(b - px) <= 1
                and 0 < q <= n <= 3 * allowance
                and (n <= cap or (cap == limit and n <= depth // 10))
                and q * b <= n * px <= tick["capital"] // 4,
                "Invalid price, size or funding",
            )
            baseline[f] = (px, n)
            changes.update(raise_=int(b > px), discount=int(b < px), smaller=int(q < n))
            cash -= b * q
            require(cash >= 0, "Negative balance")
        for family, (i, b, limit, q, previous, age) in inventory.items():
            refreshed = source.prices(t, i)[1]
            ask = (
                judge.adjust(t, sell_mode, i, b, q, refreshed, 0, floor)[0]
                if refreshed
                else previous
            )
            require(
                rows[family] == [family, i, b, limit, q, t, ask, age], "Different sale or inventory"
            )
            baseline[family] = (refreshed or previous, q)
            changes.update(
                premium=int(ask > (refreshed or previous)), lower=int(ask < (refreshed or previous))
            )
        for family, order in rows.items():
            _, i, b, limit, q, posted, ask, age = order
            buying = ask is None

            scope = judge.reader, t, i, limit if buying else 0, rate
            amount = units(*scope, b if buying else ask, q)
            original = units(*scope, *baseline[family])
            require(amount == fills[family] and posted == t, "Incorrect volume")
            if buying:
                cash += b * (q - amount)
                balances["bought"] += amount
                if amount:
                    standing[family] = (i, b, limit, amount, 0, 0)
                changes.update(
                    more_bought=int(amount > original), less_bought=int(amount < original)
                )
            else:
                cash += amount * credit(i, ask)
                net[i] += amount * (credit(i, ask) - b)
                balances["sold"] += amount
                if amount < q:
                    standing[family] = (i, b, limit, q - amount, ask, age + 1)
                changes.update(more_sold=int(amount > original), less_sold=int(amount < original))
        inventory = standing
        basis = marked = 0
        gains = net.copy()
        for i, b, _, q, _, _ in inventory.values():
            value = min(b, source.mark(stop, i)) * q
            gains[i] += value - b * q
            basis += b * q
            marked += value
        gp = cash + marked - capital
        best = max(best, gp)
        loss = max(loss, best - gp)
        state = r if j + 1 == len(ticks) else r["visit_history"][j + 1]
        require(
            cash + basis == capital + sum(net.values())
            and gp == sum(gains.values())
            and (stop, cash, gp, basis, marked, sum(net.values()), len(inventory))
            == tuple(state[k] for k in ("t", "cash", "gp", "basis", "marked", "realized", "slots")),
            "Incorrect collection or mark",
        )
    spot, reference = source.bond(stop)
    require(
        not submitted
        and loss == r["drawdown"]
        and r["covers"] == (min(cash, gp) >= spot)
        and (spot, reference) == (r["bond"], r["vwap"])
        and sum(x[3] for x in inventory.values())
        == balances["bought"] - balances["sold"]
        == r["unsold"]
        and {int(i): n for i, n in r["by_item"].items() if n}
        == {i: n for i, n in gains.items() if n}
        and balances["bids"] == r["counts"]["bids"]
        and balances["sales"] == r["counts"]["listings"],
        "Final balance or bill",
    )
    out = result(key, capital, w, None)
    changes["raise"] = changes["raise_"]
    out.update({k: changes[k] for k in CHANGES})
    return balances, out


def check(folder, signals, name, judge, inputs):
    _, menus, source, models = inputs
    file = folder / (name + ".json")
    data = json.loads(file.read_bytes())
    capital, keys = replay.GRID[name]
    controls, receipt = replay.sizes.histories(signals, name, keys)
    require(
        data["code"]
        == {k: digest(Path(replay.__file__).with_name(k)) for k in ("price.py", "replay.py")}
        and data["sources"] == source
        and data["capital"] == capital
        and data["reference"] == receipt,
        "Incorrect inputs",
    )
    want = {(key, t, method) for key, t in controls for method in price.MODES}
    counts = Counter()
    out = []
    boards = defaultdict(list)
    for v in data["records"]:
        key = v["key"]
        w = v["wallet"]
        method = w["result"]["mode"]
        want.remove((key, w["at"], method))
        if method == "auto":
            require(controls.pop((key, w["at"])) == w, "Different control")
            counts["controls"] += 1
        sums, record = audit_wallet(judge, key, capital, v, boards)
        counts.update(sums)
        out.append(record)
    require(not want and not controls and set(boards) == set(panel.TIMES), "Missing decisions")
    for t, events in sorted(boards.items()):
        menu = menus[t]
        base = funding.prepare(menu, {r[0]["capital"] for r in events}, 12, t, models["later"])
        high = higher(base)
        for tick, funded, floor in events:
            board = high if floor == 50 else base
            blocked = {o[0] for o in tick["orders"] if o[6] is not None}
            chosen = board.choose(
                SimpleNamespace(cnt=Counter()),
                tick["capital"],
                tick["cash"],
                8 - len(blocked),
                blocked,
            )
            require(funded == [(o.item_id, o.bid, o.qty) for o in chosen], "Altered funding order")
    return dict(
        name=name,
        source=digest(file),
        code={
            p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("independent.py"))
        },
        counts=dict(counts),
        rows=out,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "signals", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("names", nargs="+", choices=replay.GRID)
    args = parser.parse_args()
    inputs = panel.inputs(args.work, args.root, args.extra)
    judge = Judge(Independent(Raw(args.work, args.root, args.extra)))
    for name in args.names:
        data = check(args.folder, args.signals, name, judge, inputs)
        target = args.folder / (name + ".audit.json")
        if target.exists():
            require(json.loads(target.read_bytes()) == data, "Different settlement checks")
        else:
            write_json(target, data)
        print(name, data["counts"], flush=True)


if __name__ == "__main__":
    main()
