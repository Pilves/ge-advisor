"""Carry a standing GE bid through a missed visit, without collecting or resetting it."""

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from ml.checkin_exit import funding
from ml.checkin_fraction.settlement import prints, supply
from ml.checkin_headroom import panel
from ml.checkin_lunch.wallet import Wallet
from ml.checkin_missed.schedule import HALF, length, patterns
from ml.checkin_queue.train import load_offers
from ml.checkin_turnover.replay import previous
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import HOUR, STEP, digest

KEYS = ("original-22", "gradual-22", "original-10", "original-100")
CAPITAL = 28_000_000


def inputs(work, root, extra):
    exchange, menus, source, models = panel.inputs(work, root, extra)
    for t in range(panel.STARTS[0] + 4 * HOUR, panel.STOP, 2 * HALF):
        menu, _, proof = load_offers(root, t, 8, 12, source["tape"], False)
        if not menu:
            raise ValueError("No noon board")
        source["charts"][str(t)] = proof
        menus[t] = menu
    return exchange, menus, source, models["later"]


class Standing:
    def __init__(self, exchange):
        self.exchange = exchange
        self.printed = lru_cache(maxsize=32000)(self.printed)
        self.available = lru_cache(maxsize=60000)(self.available)

    def printed(self, t, end, i, p, buy):
        events = []
        for a in range(t, end, HALF):
            m = self.exchange.market(a).market
            offset = (a - t) // STEP
            events.extend(
                (pos + offset, n, d) for pos, n, d in prints(m, a, min(end, a + HALF), i, p, buy)
            )
        return events

    def available(self, t, end, i, p, limit, setting):
        return supply(self.printed(t, end, i, p, bool(limit)), limit, setting)

    def units(self, o, end, setting):
        if end - o.at not in (8 * HOUR, HALF, 16 * HOUR, 2 * HALF, 3 * HALF):
            raise ValueError("Unsupported gap")
        amount = self.available(
            o.at,
            end,
            o.item,
            o.bid if o.buying else o.ask,
            o.limit if o.buying else 0,
            setting.side(o.buying),
        )
        return min(o.qty, amount)


class Account(Wallet):
    def __init__(self, start, pattern):
        super().__init__(CAPITAL, "twice", start, start + panel.HORIZON)
        self.pattern = pattern
        self.calendar = pattern.times(start)

    def collect(self, t, market, setting):
        if self.pending is not None or self.calendar[len(self.log)] != t:
            raise ValueError("Acted at the wrong time")
        tape = market.exchange.market(t)
        if self.last is not None:
            self.cnt["occupied_hours"] += len(self.orders) * ((t - self.last) // HOUR)
        self.last = t
        self.reconcile()
        positions = {}
        marks = []
        for f, o in self.orders.items():
            n = market.units(o, t, setting)
            if not 0 <= n <= o.qty or (not o.buying and not o.ask and n):
                raise ValueError("Fill outside posted quantity")
            marks.append([f, n])
            stock = self._collect(t, o, n)
            if stock is not None:
                if t != self.stop:
                    quote = tape.prices(t, o.item).get("quartile") or stock.ask
                    stock = stock.listed(t, quote, stock.qty, stock.age)
                positions[f] = stock
        self.orders = positions
        self.reconcile()
        if t == self.stop:
            row, gains = self.snapshot(t, tape)
            bond, ref = tape.bond(t)
            if (
                len(self.log) + 1 != len(self.calendar)
                or self.cnt["completed"] + len(self.orders) != self.cnt["filled"]
            ):
                raise ValueError("Incomplete visits or positions")
            return dict(
                start=self.start,
                kind=self.pattern.kind,
                offset=self.pattern.offset,
                **row,
                bond=bond,
                vwap=ref,
                covers=min(self.cash, row["gp"]) >= bond,
                by_item=dict(gains),
                counts=dict(self.cnt),
                last_fills=marks,
                orders=self.log,
            )
        self.cnt.update(visits=1, offers=len(positions), listings=len(positions))
        self.pending = dict(
            t=t,
            fills=marks,
            spendable=self.cash,
            hidden=0,
            capital=self._value(),
            free=8 - len(positions),
            blocked=set(positions),
        )
        return None


def match(row, old):
    r = old["result"]
    if old["orders"] != row["orders"] or r["observed"]["step_down"]:
        raise ValueError("Changed controls")
    for k in (
        "start",
        "t",
        "cash",
        "basis",
        "marked",
        "gp",
        "realized",
        "slots",
        "unsold",
        "bond",
        "vwap",
        "covers",
        "last_fills",
        "by_item",
    ):
        if r[k] != row[k]:
            raise ValueError(f"Outcome mismatch {k}")
    for k in ("bids", "listings", "filled", "occupied_hours", "extended"):
        if r["counts"].get(k, 0) != row["counts"].get(k, 0):
            raise ValueError(f"Activity mismatch {k}")


def run(inputs, reference, key):
    exchange, menus, source, model = inputs
    prior, token = previous(reference, CAPITAL, [key])
    market = Standing(exchange)
    pending = defaultdict(list)
    for start in panel.STARTS:
        for pattern in patterns():
            pending[start].append(Account(start, pattern))
    records = []
    setting = panel.CASES[key]
    for t in sorted((*menus, panel.STOP)):
        live = []
        for bank in pending.pop(t, []):
            closed = bank.collect(t, market, setting)
            if closed is not None:
                if bank.pattern.kind == "regular":
                    match(json.loads(json.dumps(closed)), prior.pop((key, bank.start)))
                records.append(closed)
            else:
                live.append(bank)
        if live:
            board = funding.prepare(
                menus[t], {a.pending["capital"] for a in live}, length(t), t, model
            )
            for bank in live:
                bank.place(board)
                pending[bank.calendar[len(bank.log)]].append(bank)
        if t in panel.STARTS or t == panel.STOP or (t - panel.STARTS[0]) % (4 * HALF) == 0:
            print(key, t, len(live), len(records), flush=True)
    if pending or prior or len(records) != len(panel.STARTS) * len(list(patterns())):
        raise ValueError("Unfinished accounts")
    return dict(
        capital=CAPITAL,
        key=key,
        source=source,
        reference=token,
        records=records,
        code={
            name: digest(Path(__file__).with_name(name)) for name in ("schedule.py", "replay.py")
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "reference", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("keys", nargs="+", choices=KEYS)
    args = parser.parse_args()
    base = inputs(args.work, args.root, args.extra)
    for key in args.keys:
        out = args.folder / (key + ".json")
        if out.exists():
            parser.error("Choose an unused path")
        data = run(base, args.reference, key)
        write_json(out, data)
        for group in dict.fromkeys(p.kind for p in patterns()):
            rows = [r for r in data["records"] if r["kind"] == group]
            print(
                key,
                group,
                round(sum(r["gp"] for r in rows) / len(rows)),
                sum(r["covers"] for r in rows),
                len(rows),
                flush=True,
            )


if __name__ == "__main__":
    main()
