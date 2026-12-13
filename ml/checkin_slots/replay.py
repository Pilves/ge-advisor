"""Run independent, cash-constrained check-ins with one to eight usable GE slots."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from ml.checkin_cycle import replay as cycle
from ml.checkin_fraction.settlement import Setting
from ml.checkin_headroom.panel import STARTS, STOP, TIMES, inputs
from ml.checkin_pilot.replay import STANDARD
from ml.checkin_receipts import check, digest, read
from ml.ranker_refit_build import write_json

GRID = {
    "main": (cycle.MID, "auto"),
    "rule": (cycle.MID, "rule"),
    "learned": (cycle.MID, "learned"),
    "small": (7_200_000, "auto"),
    "large": (100_000_000, "auto"),
}
RATES = (
    *(Setting(s.better, s.buy, s.sell, "original") for s in STANDARD),
    Setting(100, 22, 22, "gradual"),
)


@dataclass(frozen=True)
class Case:
    at: int
    rate: Setting
    method: str
    slots: int


def reserve(pending, slots):
    free = pending["free"]
    check(type(slots) is int and 1 <= slots <= 8 and 0 <= free <= 8, "Invalid slot budget")
    remaining = free - (8 - slots)
    check(remaining >= 0, "Inventory exceeds usable slots")
    pending["free"] = remaining


def reference(folder, capital, method):
    path = folder / f"14-{capital}-{method}.json"
    data = read(path)
    check((data["capital"], data["method"], data["days"]) == (capital, method, 14), "Reference")
    cases = {}
    for row in data["records"]:
        q = Setting(row["better"], row["equal"], row["equal"], row["treatment"])
        if q in RATES:
            c = Case(row["at"], q, method, 8)
            check(c not in cases, "Repeated control")
            cases[c] = row
    check(len(cases) == len(RATES) * len(STARTS), "Missing control")
    return cases, digest(path)


def run(name, folder, exchange, menus, source, models):
    capital, method = GRID[name]
    original, receipt = reference(folder, capital, method)
    active = {}
    history = []
    checked = 0
    for t in (*TIMES, STOP):
        if t in STARTS:
            for rate in RATES:
                for slots in range(1, 9):
                    c = Case(t, rate, method, slots)
                    active[c] = cycle.Cycle(capital, cycle.Case(t, rate, method, "control"))
        for c, account in list(active.items()):
            final = account.advance(exchange, t)
            if final is None:
                reserve(account.bank.pending, c.slots)
                continue
            row = dict(
                at=c.at,
                better=c.rate.better,
                equal=c.rate.buy,
                treatment=c.rate.treatment,
                result=final,
                orders=account.bank.log,
            )
            if c.slots == 8:
                check(original.pop(c) == json.loads(json.dumps(row)), "Changed eight-slot control")
                checked += 1
            history.append(dict(slots=c.slots, wallet=row))
            del active[c]
        if active:
            boards = cycle.boards(menus[t], active, t, models)
            for c, account in active.items():
                account.place(boards[c])
                check(len(account.bank.orders) <= c.slots, "Excess bids or listings")
        print(name, t, len(active), checked, flush=True)
    check(not original and not active and len(history) == checked * 8, "Unsettled cases")
    return dict(
        name=name,
        capital=capital,
        method=method,
        source=source,
        reference=receipt,
        verified=checked,
        records=history,
        code=digest(Path(__file__)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "reference", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("names", nargs="+", choices=GRID)
    args = parser.parse_args()
    tape, menus, source, models = inputs(args.work, args.root, args.extra)
    for name in args.names:
        target = args.out / (name + ".json")
        check(not target.exists(), "Use a fresh output")
        data = run(name, args.reference, tape, menus, source, models)
        write_json(target, data)
        print(name, len(data["records"]), digest(target), flush=True)


if __name__ == "__main__":
    main()
