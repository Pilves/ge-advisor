"""Compute the original funded board before changing any quantities."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from ml.checkin_cycle import replay as cycle
from ml.checkin_headroom.panel import CASES, STARTS, STOP, TIMES, filename, inputs, load
from ml.checkin_pilot.replay import higher
from ml.checkin_queue.paths import Archive
from ml.checkin_resize import selection as s
from ml.checkin_turnover import features as f
from ml.checkin_turnover import rank
from ml.checkin_turnover.replay import LATE, cases_at
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import digest

GRID = {
    "main": (cycle.MID, ("original-10", "original-100")),
    "other": (cycle.MID, ("original-22", "gradual-10", "gradual-22")),
    "small": (7200000, ("original-10",)),
    "large": (100000000, ("original-10",)),
}


@dataclass
class Chosen:
    limits: dict
    caps: dict
    bids: list

    def choose(self, *args):
        return self.bids


def regular(board, state):
    account = state.bank
    d = account.pending
    if not d["free"] or not account.cash:
        return []
    working = d["capital"]
    if state.tracker.switch:
        board = higher(replace(board, tables={working: board.tables[working]}))
    return board.choose(account, working, account.cash, d["free"], d["blocked"])


def place(account, board, bids, chosen):
    bank = account.bank
    revised = []
    if len(chosen) != len(bids):
        raise ValueError("A preselected item went missing")
    for bid, n in zip(bids, chosen, strict=True):
        if not 1 <= n <= bid.qty:
            raise ValueError("Cannot expand, cancel or replace offers")
        if n <= board.limits[bid.item_id] < bid.qty:
            bank.cnt["extended"] -= 1
        revised.append(replace(bid, qty=n))
    bank.place(Chosen(board.limits, board.caps, revised))
    account.tracker.place(bank.last, bank.orders, board.listings)


def histories(signals, name, keys):
    file = signals / ("sensitivity.json" if name == "other" else name + ".json")
    records = json.loads(file.read_bytes())["records"]
    eligible = {
        (v["key"], v["wallet"]["at"]): v["wallet"]
        for v in records
        if v["key"] in keys and v["wallet"]["result"]["mode"] == "auto"
    }
    if len(eligible) != (len(STARTS) + int(name == "main")) * len(keys):
        raise ValueError("Missing controls")
    return eligible, digest(file)


def run(work, root, extra, signals, headroom, name):
    capital, keys = GRID[name]
    model = rank.read(signals / "first.json")
    reference, receipt = histories(signals, name, keys)
    exchange, menus, source, models = inputs(work, root, extra)
    archive = Archive(exchange.early.market, exchange.later.market)
    offline = {}
    proofs = {}
    for key in keys:
        curves, meta = load(headroom, key)
        if meta != source:
            raise ValueError("Different hindsight data")
        offline[key] = curves
        proofs[key] = digest(filename(headroom, key))
    lookup = {CASES[k]: k for k in keys}
    trace = {}
    requests = defaultdict(list)
    active = {}
    output = []
    matches = 0

    def mark(end, i):
        return exchange.market(end).mark(end, i)

    for t in (*TIMES, STOP):
        if t in STARTS or t == LATE and name == "main":
            active.update(cases_at(t, keys, s.POLICIES, capital, t == LATE))
        for c, account in list(active.items()):
            result = account.advance(exchange, t)
            if result is None:
                continue
            key = lookup[c.scenario]
            row = dict(
                at=c.at,
                better=100,
                equal=c.scenario.buy,
                treatment=c.scenario.treatment,
                result=result,
                orders=account.bank.log,
            )
            if c.method == "auto":
                if json.loads(json.dumps(row)) != reference.pop((key, c.at)):
                    raise ValueError("Different Auto history", c.at, key)
                matches += 1
            output.append(dict(key=key, wallet=row, funded=requests.pop(c, [])))
            del active[c]
        if not active:
            continue
        menu = menus[t]
        spot = exchange.market(t).bond(t)[0]
        stamp, _ = archive.early.catalogue(t + f.OFFSET)
        if stamp >= t + f.OFFSET:
            raise ValueError("Unknown catalogue")
        snapshot = f.Snapshot.create(archive, t, menu, stamp)
        boards = cycle.boards(menu, active, t, models)
        issued = {c: regular(boards[c], account) for c, account in active.items()}
        pairs = {(o.item_id, o.qty) for c, orders in issued.items() for o in orders}
        candidates = s.candidates(snapshot, model, pairs)
        trace[t] = dict(
            spot=spot, options=[[i, q, asdict(curve)] for (i, q), curve in candidates.items()]
        )
        for c, account in active.items():
            bids = issued[c]
            key = lookup[c.scenario]
            sizes = []
            for o in bids:
                i, n = o.item_id, o.qty
                requests[c].append([t, i, n])
                if c.method == "perfect":
                    n = s.hindsight(offline[key][t][i], n, account.bank.stop, mark)
                elif c.method != "auto":
                    n = candidates[i, n].choose(c.method, spot)
                sizes.append(n)
            place(account, boards[c], bids, sizes)
        print(name, t, len(pairs), len(active), len(output), matches, flush=True)
    if active or requests or reference or len(output) != matches * len(s.POLICIES):
        raise ValueError("Missing histories")
    return dict(
        name=name,
        capital=capital,
        sources=source,
        modeled=digest(signals / "first.json"),
        proofs=proofs,
        trace=trace,
        reference=receipt,
        records=output,
        code={k: digest(Path(__file__).with_name(k)) for k in ("replay.py", "selection.py")},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "signals", "headroom", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("names", nargs="+", choices=GRID)
    args = parser.parse_args()
    for name in args.names:
        out = args.folder / (name + ".json")
        if out.exists():
            parser.error("Choose an unused path")
        data = run(args.work, args.root, args.extra, args.signals, args.headroom, name)
        write_json(out, data)
        for key in GRID[name][1]:
            for method in s.POLICIES:
                group = [
                    v["wallet"]["result"]
                    for v in data["records"]
                    if v["key"] == key and v["wallet"]["result"]["mode"] == method
                ]
                main = [v for v in group if v["start"] in STARTS]
                print(
                    key,
                    method,
                    round(sum(v["gp"] for v in main) / len(main)),
                    sum(v["covers"] for v in main),
                    [v["gp"] for v in group if v["start"] in (STARTS[0], LATE)],
                    flush=True,
                )


if __name__ == "__main__":
    main()
