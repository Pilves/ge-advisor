"""Reproduce the live wallet and change only how bids are funded at each visit."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from ml.checkin_allocation import funding, packing, proof
from ml.checkin_cycle import replay as cycle
from ml.checkin_headroom.panel import CASES, HORIZON, STARTS, STOP, TIMES, inputs
from ml.checkin_lunch.wallet import Wallet
from ml.checkin_pilot.replay import higher
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import digest

LATE = STARTS[0] + HORIZON
CORE = ("original-10", "original-22", "original-100")
GRID = {
    "main": (cycle.MID, "auto", CORE),
    "other": (cycle.MID, "auto", ("original-0", "gradual-10", "gradual-22")),
    "rule": (cycle.MID, "rule", CORE),
    "learned": (cycle.MID, "learned", CORE),
    "small": (7_200_000, "auto", ("original-10", "original-100")),
    "large": (100_000_000, "auto", ("original-10", "original-100")),
}


@dataclass(frozen=True)
class Case:
    key: str
    at: int
    method: str
    policy: str


@dataclass
class Fixed:
    caps: dict
    limits: dict
    orders: list

    def choose(self, *args):
        return self.orders


def files():
    return {
        p.name: digest(p)
        for p in (Path(x) for x in (__file__, funding.__file__, packing.__file__, proof.__file__))
    }


def previous(folder, name):
    capital, method, keys = GRID[name]
    path = folder / f"14-{capital}-{method}.json"
    setting = {(CASES[key].treatment, CASES[key].buy): key for key in keys}
    old = {}
    source = json.loads(path.read_bytes())
    if source["capital"] != capital or source["method"] != method:
        raise ValueError("Wrong baseline")
    for row in source["records"]:
        key = setting.get((row["treatment"], row["equal"]))
        if row["better"] == 100 and key:
            old[key, row["at"]] = row
    if len(old) != len(STARTS) * len(keys):
        raise ValueError("Missing controls")
    return old, digest(path)


def cases_at(name, t):
    capital, method, keys = GRID[name]
    for key in keys:
        for policy in funding.POLICIES:
            c = cycle.Case(t, CASES[key], method, "control")
            state = cycle.Cycle(capital, c)
            if t == LATE:
                state.bank = Wallet(capital, "twice", LATE, STOP)
            yield Case(key, t, method, policy), state


def place(state, board, policy):
    bank = state.bank
    d = bank.pending
    capital = d["capital"]
    subset = replace(board, tables={capital: board.tables[capital]})
    restricted = higher(subset) if state.tracker.switch else subset
    bids, decision = funding.fund(restricted, capital, bank.cash, d["free"], d["blocked"], policy)
    if policy == "greedy":
        state.place(subset)
    else:
        for bid in bids:
            if bid.qty > board.limits[bid.item_id]:
                bank.cnt["extended"] += 1
        bank.place(Fixed(board.caps, board.limits, bids))
        state.tracker.place(bank.last, bank.orders, board.listings)
    expected = [(o.item_id, o.bid, o.qty) for o in bids]
    actual = [(o.item, o.bid, o.qty) for o in bank.orders.values() if o.buying]
    if expected != actual:
        raise ValueError("Funded purchases do not match")
    return decision


def run(work, root, extra, fractions, name):
    capital, method, keys = GRID[name]
    exchange, menus, source, models = inputs(work, root, extra)
    original, receipt = previous(fractions, name)
    active = {}
    traces = defaultdict(list)
    output = []
    starts = (*STARTS, LATE) if name == "main" else STARTS
    matched = changes = 0
    for t in (*TIMES, STOP):
        if t in starts:
            active.update(cases_at(name, t))
        for c, account in list(active.items()):
            result = account.advance(exchange, t)
            if result is None:
                continue
            setting = CASES[c.key]
            row = dict(
                at=c.at,
                better=setting.better,
                equal=setting.buy,
                treatment=setting.treatment,
                result=result,
                orders=account.bank.log,
            )
            if c.policy == "greedy" and c.at in STARTS:
                if json.loads(json.dumps(row)) != original.pop((c.key, c.at)):
                    raise ValueError("Different ordinary bids", c)
                matched += 1
            output.append(dict(key=c.key, policy=c.policy, wallet=row, trace=traces.pop(c)))
            del active[c]
        if active:
            boards = cycle.boards(menus[t], active, t, models)
            for c, account in active.items():
                decision = place(account, boards[c], c.policy)
                traces[c].append(decision)
                changes += decision["different"]
        print(name, t, len(active), len(output), matched, changes, flush=True)
    if active or traces or original or len(output) != len(starts) * len(keys) * 3:
        raise ValueError("Unsettled balances or traces")
    return dict(
        name=name,
        capital=capital,
        rank=method,
        source=source,
        reference=receipt,
        verified=matched,
        records=output,
        code=files(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "fractions", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("names", nargs="+", choices=GRID)
    args = parser.parse_args()
    for name in args.names:
        out = args.folder / (name + ".json")
        if out.exists():
            parser.error("Choose an unused path")
        data = run(args.work, args.root, args.extra, args.fractions, name)
        write_json(out, data)
        for key in GRID[name][2]:
            for policy in funding.POLICIES:
                group = [
                    v["wallet"]["result"]
                    for v in data["records"]
                    if v["key"] == key and v["policy"] == policy
                ]
                main = [v for v in group if v["start"] in STARTS]
                print(
                    key,
                    policy,
                    round(sum(v["gp"] for v in main) / len(main)),
                    sum(v["covers"] for v in main),
                    [v["gp"] for v in group if v["start"] in (STARTS[0], LATE)],
                    flush=True,
                )


if __name__ == "__main__":
    main()
