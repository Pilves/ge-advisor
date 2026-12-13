"""Reconstruct missed-visit schedules from scratch, starting with the recorded market bars."""

import argparse
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from ml.checkin_cycle.audit import Raw, credit, require
from ml.checkin_exit import funding
from ml.checkin_fraction.audit import Independent, coefficients, volume
from ml.checkin_headroom.panel import CASES, STARTS
from ml.checkin_missed import replay
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, HOUR, STEP, digest


def calendar(start, kind, idx):
    base = [start + d * DAY + h * HOUR for d in range(14) for h in (0, 12)]
    if kind == "regular":
        require(not idx, "Control offset")
    else:
        weekly = kind.startswith("weekly_")
        routine = kind.removeprefix("weekly_")
        require(
            routine in ("morning", "evening", "day", "lunch")
            and 1 <= idx < 28
            and (idx % 2 == 1) == (routine == "evening"),
            "Invalid absence",
        )
        points = [idx]
        if routine == "day":
            require(not weekly, "Unknown whole-day schedule")
            points.append(idx + 1)
        if weekly:
            require(idx < 14, "Outside calendar")
            points.append(idx + 14)
        for k in reversed(points):
            if routine == "lunch":
                base[k] += 4 * HOUR
            else:
                del base[k]
    return [*base, start + 14 * DAY]


class Auditor(Independent):
    def __init__(self, source):
        super().__init__(source)
        self.total = lru_cache(maxsize=180000)(self.total)

    def total(self, t, end, i, p, limit, key):
        if not p:
            return 0
        setting = CASES[key]
        path = []
        # Read prints in successive archive segments, removing only the placement bar.
        first = t
        while first < end:
            stop = min(end, first + 12 * HOUR)
            for stamp, n, delta in self.printed(first, stop, i, p, bool(limit)):
                if stamp < t + STEP:
                    continue
                x, y = coefficients(setting.treatment, bool(limit), delta)
                if x + y:
                    path.append((stamp, n * x, n * y))
            first = stop
        return volume(path, limit, setting.better, setting.buy)


def reconcile(r, reader, key, boards):
    start = r["start"]
    dates = calendar(start, r["kind"], r["offset"])
    logs = r["orders"]
    require([v["t"] for v in logs] == dates[:-1] and dates[-1] == r["t"], "Wrong visits")
    cash = replay.CAPITAL
    gains = Counter()
    cnt = Counter(accounts=1, visits=len(logs))
    positions = {}
    max_hours = 0
    for j, tick in enumerate(logs):
        t = tick["t"]
        end = dates[j + 1]
        hours = (end - t) // HOUR
        max_hours = max(max_hours, hours)
        orders = tick["orders"]
        bids = [o for o in orders if o[6] is None]
        rows = {o[0]: o for o in orders}
        require(
            tick["cash"] == cash
            and tick["capital"] == replay.CAPITAL + sum(gains.values())
            and not tick["hidden"]
            and len(orders) == len(rows) <= 8
            and len(bids) == tick["bids"]
            and tick["free"] == 8 - len(positions)
            and {o[0] for o in orders if o[6] is not None} == positions.keys(),
            "Wrong available balances, bids or slots",
        )
        boards[t].append(tick)
        cnt.update(bids=len(bids), listings=len(positions), occupied_hours=hours * len(rows))
        if hours > 12:
            cnt.update(long_gaps=1, delayed_hours=(hours - 12) * len(rows))
        for f, (i, b, limit, q, prev, age) in positions.items():
            ask = reader.raw.prices(t, i)[1] or prev
            require(
                rows[f] == [f, i, b, limit, q, t, ask, age],
                "Repriced a sale during an absence or lost inventory",
            )
        for f, i, b, limit, q, posted, _ask, age in bids:
            px, indicative = reader.raw.prices(t, i)
            horizon = 8 if t % DAY == 12 * HOUR else 12
            require(
                f not in positions
                and b == px
                and b < credit(i, indicative)
                and posted == t
                and not age
                and 0 < q <= limit * (horizon // 4)
                and b * q <= tick["capital"] // 4,
                "Invalid order or price",
            )
            cash -= q * b
            require(cash >= 0, "Funding from uncollected proceeds")
            cnt["extended"] += int(q > limit)
        marks = logs[j + 1]["fills"] if j + 1 < len(logs) else r["last_fills"]
        executed = dict(marks)
        require(
            len(executed) == len(marks) == len(rows) and executed.keys() == rows.keys(),
            "Missing executions",
        )
        positions = {}
        for f, i, b, limit, q, _posted, ask, age in orders:
            buy = ask is None
            px = b if buy else ask
            allowance = limit if buy else 0
            amt = min(q, reader.total(t, end, i, px, allowance, key))
            require(amt == executed[f], "Different fill at next collection")
            if hours > 12:
                before = min(q, reader.total(t, t + 12 * HOUR, i, px, allowance, key))
                require(before <= amt, "Decreasing volume")
                label = "buys" if buy else "sales"
                cnt["extra_" + label] += int(amt > before)
                cnt["late_" + label] += amt - before
                cnt["ready"] += int(before == q)
            if buy:
                cash += (q - amt) * b
                if amt:
                    cnt.update(filled=1, bought=amt)
                    positions[f] = (i, b, limit, amt, 0, 0)
            else:
                cash += amt * credit(i, ask)
                gains[i] += amt * (credit(i, ask) - b)
                cnt["sold"] += amt
                if amt < q:
                    positions[f] = (i, b, limit, q - amt, ask, age + 1)
                else:
                    cnt["completed"] += 1
        require(
            cash + sum(b * q for _, b, _, q, _, _ in positions.values())
            == replay.CAPITAL + sum(gains.values()),
            "Cash conservation",
        )
    marked = basis = 0
    real = sum(gains.values())
    for i, b, _, q, _, _ in positions.values():
        mark = min(b, reader.raw.mark(dates[-1], i))
        marked += mark * q
        basis += b * q
        gains[i] += (mark - b) * q
    gain = sum(gains.values())
    spot, vwap = reader.raw.bond(dates[-1])
    require(
        gain == cash + marked - replay.CAPITAL
        and (gain, real, cash, basis, marked, spot, vwap, len(positions))
        == tuple(
            r[k] for k in ("gp", "realized", "cash", "basis", "marked", "bond", "vwap", "slots")
        )
        and r["covers"] == (min(cash, gain) >= spot)
        and cnt["bought"] - cnt["sold"] == sum(v[3] for v in positions.values()) == r["unsold"]
        and {int(i): n for i, n in r["by_item"].items() if n}
        == {i: n for i, n in gains.items() if n},
        "Wrong terminal account",
    )
    for k in ("bids", "visits", "listings", "filled", "completed", "occupied_hours", "extended"):
        require(r["counts"].get(k, 0) == cnt[k], f"Wrong activity {k}")
    row = dict(
        key=key,
        start=start,
        kind=r["kind"],
        offset=r["offset"],
        gp=gain,
        realized=real,
        cash=cash,
        basis=basis,
        marked=marked,
        bill=spot,
        covered=r["covers"],
        slots=len(positions),
        max_gap=max_hours,
    )
    for k in (
        "visits",
        "bids",
        "listings",
        "occupied_hours",
        "extended",
        "long_gaps",
        "delayed_hours",
        "ready",
        "extra_buys",
        "extra_sales",
        "late_buys",
        "late_sales",
    ):
        row[k] = cnt[k]
    return row, cnt


def run(key, paths, base, reader):
    source = paths.folder / (key + ".json")
    data = json.loads(source.read_bytes())
    _, menus, receipts, model = base
    old, token = replay.previous(paths.reference, replay.CAPITAL, [key])
    require(
        data["code"]
        == {n: digest(Path(replay.__file__).with_name(n)) for n in ("replay.py", "schedule.py")}
        and data["capital"] == replay.CAPITAL
        and data["key"] == key
        and data["reference"] == token
        and data["source"] == receipts,
        "Inputs changed",
    )
    totals = Counter()
    rows = []
    seen = set()
    boards = defaultdict(list)
    for r in data["records"]:
        start, kind, offset = (r[c] for c in ("start", "kind", "offset"))
        ident = start, kind, offset
        require(start in STARTS and ident not in seen, "Duplicate account")
        seen.add(ident)
        prior = old[key, start]
        if kind == "regular":
            replay.match(r, prior)
            totals["controls"] += 1
        else:
            require(r["orders"][:offset] == prior["orders"][:offset], "Earlier decisions changed")
        record, cnt = reconcile(r, reader, key, boards)
        totals.update(cnt)
        rows.append(record)
    require(len(seen) == 73 * len(STARTS) and totals["controls"] == len(STARTS), "Incomplete set")
    for t, batch in sorted(boards.items()):
        hours = 8 if t % DAY == 12 * HOUR else 12
        plan = funding.prepare(menus[t], {a["capital"] for a in batch}, hours, t, model)
        for a in batch:
            blocked = {o[0] for o in a["orders"] if o[6] is not None}
            expected = plan.choose(
                SimpleNamespace(cnt=Counter()), a["capital"], a["cash"], a["free"], blocked
            )
            bids = [
                [v.family, v.item_id, v.bid, plan.limits[v.item_id], v.qty, t, None, 0]
                for v in expected
            ]
            require(
                bids == [o for o in a["orders"] if o[6] is None], "Different selection or open bids"
            )
    return dict(
        code=digest(Path(__file__)), source=digest(source), key=key, counts=dict(totals), rows=rows
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "reference", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("keys", nargs="+", choices=replay.KEYS)
    args = parser.parse_args()
    base = replay.inputs(args.work, args.root, args.extra)
    reader = Auditor(Raw(args.work, args.root, args.extra))
    for key in args.keys:
        report = run(key, args, base, reader)
        target = args.folder / (key + ".audit.json")
        if target.exists():
            require(report == json.loads(target.read_bytes()), "Receipt changed")
        else:
            write_json(target, report)
        print(key, report["counts"], flush=True)


if __name__ == "__main__":
    main()
