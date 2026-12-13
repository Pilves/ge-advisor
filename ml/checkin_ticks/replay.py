"""Reissue issued prices one step inside or outside the observed spread."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from ml.checkin_cycle import replay as cycle
from ml.checkin_headroom.panel import CASES, STARTS, STOP, TIMES, inputs
from ml.checkin_resize import replay as sizes
from ml.checkin_ticks import price
from ml.checkin_turnover import replay as reference
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import digest

GRID = {k: v for k, v in reference.GRID.items() if not k.startswith("remove")}


def apply(state, book, board, spot):
    bank = state.bank
    t = bank.last
    mode, exit_rule = price.MODES[state.case.method]
    for family, o in bank.orders.items():
        if o.buying or o.at != t:
            raise ValueError("Standing order before regular visit")
        chosen = book.ask(t, exit_rule, o.item, o.bid, o.ask, o.qty, spot)
        bank.orders[family] = replace(o, ask=chosen)
    bids = sizes.regular(board, state)
    changed = []
    listings = {}
    for o in bids:
        i = o.item_id
        b, q = book.bid(
            t, mode, i, board.limits[i], o.bid, o.ask, o.qty, state.tracker.switch, spot
        )
        if b * q > o.bid * o.qty or q > o.qty or (b < 50 and state.tracker.switch):
            raise ValueError("Exceeded funded amount or violated the price gate")
        changed.append((replace(o, bid=b), q))
        listings[i] = replace(board.listings[i], bid=b)
    sizes.place(
        state, replace(board, listings=listings), [o for o, _ in changed], [q for _, q in changed]
    )
    return [[t, o.item_id, o.bid, o.qty] for o in bids]


def run(work, root, extra, signals, name):
    capital, keys = GRID[name]
    controls, receipt = sizes.histories(signals, name, keys)
    exchange, menus, source, models = inputs(work, root, extra)
    book = price.Evidence(exchange)
    lookup = {CASES[k]: k for k in keys}
    active = {}
    output = []
    funds = defaultdict(list)
    checked = 0
    for t in (*TIMES, STOP):
        if t in STARTS or t == reference.LATE and name == "main":
            active.update(reference.cases_at(t, keys, price.MODES, capital, t == reference.LATE))
        for c, account in list(active.items()):
            result = account.advance(exchange, t)
            if result is None:
                continue
            key = lookup[c.scenario]
            wallet = dict(
                at=c.at,
                better=100,
                equal=c.scenario.buy,
                treatment=c.scenario.treatment,
                result=result,
                orders=account.bank.log,
            )
            if c.method == "auto":
                if json.loads(json.dumps(wallet)) != controls.pop((key, c.at)):
                    raise ValueError("Original bids or sales changed")
                checked += 1
            output.append(dict(key=key, wallet=wallet, funded=funds.pop(c, [])))
            del active[c]
        if active:
            boards = cycle.boards(menus[t], active, t, models)
            spot = exchange.market(t).bond(t)[0]
            for c, account in active.items():
                funds[c].extend(apply(account, book, boards[c], spot))
            print(name, t, len(active), len(output), checked, flush=True)
    if active or funds or controls or len(output) != checked * len(price.MODES):
        raise ValueError("Unsettled accounts")
    return dict(
        name=name,
        capital=capital,
        sources=source,
        reference=receipt,
        records=output,
        code={k: digest(Path(__file__).with_name(k)) for k in ("price.py", "replay.py")},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "signals", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("names", nargs="+", choices=GRID)
    args = parser.parse_args()
    for name in args.names:
        out = args.folder / (name + ".json")
        if out.exists():
            parser.error("Choose an unused path")
        data = run(args.work, args.root, args.extra, args.signals, name)
        write_json(out, data)
        for key in GRID[name][1]:
            for method in price.MODES:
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
                    [v["gp"] for v in group if v["start"] in (STARTS[0], reference.LATE)],
                    flush=True,
                )


if __name__ == "__main__":
    main()
