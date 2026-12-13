"""Reorder existing funded tickets using different amounts of future knowledge."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from ge_advisor.engine import visit_rank
from ml.checkin_cycle import replay as cycle
from ml.checkin_headroom.panel import CASES, STARTS, TIMES, filename, inputs, load, stakes
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import digest

POLICIES = ("auto", "stop", "buy", "first", "ticket", "extended")


def value(method, ticket, profile, capital, limit, stop, mark):
    """The extended score estimates an upper size. Live allocation can give less."""
    if method not in POLICIES[2:] or ticket.item_id != profile.item or ticket.bid != profile.bid:
        raise ValueError("Check policy and identity")
    qty = ticket.qty
    if qty == limit and method != "ticket":
        qty = max(qty, capital // 4 // ticket.bid)
    if method == "buy":
        return ticket.net * min(profile.capacity, qty)
    deadline = profile.start + 2 * cycle.GAP if method == "first" else stop
    if deadline > stop:
        raise ValueError("Cannot look beyond the experiment")
    gp, ticks = profile.value(qty, deadline, mark)
    return gp / ticks


def revise(board, state, t, profiles, mark):
    method = state.case.method
    stop = state.bank.stop
    capital = state.bank.pending["capital"]
    ranking = board.tables[capital]
    if method == "auto":
        pass
    elif t + cycle.GAP == stop:
        ranking = []
    elif method != "stop":
        revised = []
        for row in ranking:
            i = row.ticket.item_id
            score = value(method, row.ticket, profiles[i], capital, board.limits[i], stop, mark)
            if score > 0:
                revised.append(replace(row, score=score))
        ranking = sorted(revised, key=visit_rank.ordering)
    return replace(board, tables={capital: ranking})


def replay(key, capital, panels, exchange, menus, models, reference):
    setting = CASES[key]
    cases = {}
    rows = []

    def mark(end, item):
        return exchange.market(end).mark(end, item)

    for t in (*TIMES, TIMES.stop):
        if t in STARTS:
            for method in POLICIES:
                c = cycle.Case(t, setting, method, "control")
                cases[c] = cycle.Cycle(capital, c)
        for c, state in list(cases.items()):
            result = state.advance(exchange, t)
            if result is None:
                continue
            row = dict(
                at=c.at,
                better=setting.better,
                equal=setting.buy,
                treatment=setting.treatment,
                result=result,
                orders=state.bank.log,
            )
            if c.method == "auto":
                if json.loads(json.dumps(row)) != reference.pop(c.at):
                    raise ValueError("Different baseline", key, capital, c.at)
            rows.append(row)
            del cases[c]
        if cases:
            boards = cycle.boards(menus[t], cases, t, models)
            for c, state in cases.items():
                state.place(revise(boards[c], state, t, panels[t], mark))
    if reference or cases or len(rows) != len(POLICIES) * len(STARTS):
        raise ValueError("Incomplete picker comparison")
    return rows


def path(folder, key, capital):
    return folder / f"picks-{key}-{capital}.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "folder", "fractions"):
        parser.add_argument(name, type=Path)
    parser.add_argument("keys", nargs="+", choices=CASES)
    args = parser.parse_args()
    exchange, menus, source, models = inputs(args.work, args.root, args.extra)
    for key in args.keys:
        panels, original = load(args.folder, key)
        setting = CASES[key]
        if source != original:
            raise ValueError("Menu or market changed")
        for capital in stakes(key):
            out = path(args.folder, key, capital)
            if out.exists():
                parser.error("Choose an unused path")
            before = args.fractions / f"14-{capital}-auto.json"
            reference = {
                r["at"]: r
                for r in json.loads(before.read_bytes())["records"]
                if (r["treatment"], r["better"], r["equal"])
                == (setting.treatment, setting.better, setting.buy)
            }
            rows = replay(key, capital, panels, exchange, menus, models, reference)
            write_json(
                out,
                dict(
                    records=rows,
                    key=key,
                    capital=capital,
                    reference=digest(before),
                    profiles=digest(filename(args.folder, key)),
                    code=digest(Path(__file__)),
                ),
            )
            for method in POLICIES:
                group = [r["result"] for r in rows if r["result"]["mode"] == method]
                print(
                    key,
                    capital,
                    method,
                    sum(r["gp"] for r in group) // len(group),
                    sum(r["covers"] for r in group),
                    flush=True,
                )


if __name__ == "__main__":
    main()
