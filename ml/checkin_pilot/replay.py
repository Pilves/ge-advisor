"""Replay a measured trial using only observed fills before every decision."""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

from ge_advisor.engine import visit_rank
from ml.checkin_exit import execution, funding
from ml.checkin_exit.replay import Experiment
from ml.checkin_lunch.replay import Exchange
from ml.checkin_lunch.wallet import Wallet
from ml.checkin_pilot.measurement import Tracker
from ml.checkin_queue.train import load_offers
from ml.checkin_study.tape import Tape
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import HOUR, Market, digest

POLICIES = ("all", "auto", "reverse", "higher")
COST_GATE = 50


@dataclass(frozen=True)
class Scenario:
    better: int
    buy: int
    sell: int

    def side(self, buy):
        return execution.Share(self.better, self.buy if buy else self.sell)


STANDARD = tuple(Scenario(s.better, s.equal, s.equal) for s in execution.SETTINGS)
IN_BETWEEN = tuple(Scenario(100, x, x) for x in (1, 3, 5, 7, 9, 12, 15, 20, 30))
ASYMMETRIC = tuple(
    Scenario(100, x, y)
    for a, b in ((0, 10), (10, 22), (10, 100), (22, 100))
    for x, y in ((a, b), (b, a))
)
GRID = {"regular": STANDARD, "denser": IN_BETWEEN, "two-sides": ASYMMETRIC}


def higher(board):
    return replace(
        board,
        tables={
            key: [r for r in ranking if r.ticket.bid >= COST_GATE]
            for key, ranking in board.tables.items()
        },
    )


def baseline(path, capital):
    d = json.loads(path.read_bytes())
    if d["phase"] != "rolling" or d["capital"] != capital:
        raise ValueError("Wrong original simulation")
    return {(r["start"], r["rate"]): r for r in d["rows"] if r["policy"] == "twice"}


def check(previous, result, start, rate):
    if rate.buy != rate.sell:
        raise ValueError("The original controls require equal participation")
    entry = previous.pop((start, f"{rate.better}-{rate.buy}"))
    actual = json.loads(json.dumps(result))
    if actual != entry:
        raise ValueError("Mismatched control", [k for k in actual if entry.get(k) != actual[k]])


def replay(study, root, capital, suite, control=None, other=None):
    if (suite == "regular") != (control is not None) or other and not control:
        raise ValueError("Run original controls alongside the reference cases")
    if capital <= 0 or (suite != "regular" and capital != 28_000_000):
        raise ValueError("Expected the specified comparison budget")
    model = json.loads((root / "pair.json").read_bytes())
    visit_rank.validate(model)
    token = digest(study / "tape/manifest.json")
    exchange = Exchange(Tape(Market(study / "tape")), Tape(Market(study / "fwd-a")))
    prior = {}
    controls = {}
    for rule, path in (("all", control), ("higher", other)):
        if path:
            prior[rule] = baseline(path, capital)
            controls[rule] = dict(sha256=digest(path), matches=len(prior[rule]))
    config = Experiment("rolling", "twice", capital, ("quartile",), execution.SETTINGS)
    _, ends = config.periods()
    open_accounts = {}
    rows = []
    records = []
    sources = {}
    scenarios = GRID[suite]
    for t in range(min(ends), max(ends.values()) + 1, 12 * HOUR):
        if t in ends:
            for case in scenarios:
                for rule in POLICIES:
                    acc = Wallet(capital, "twice", t, ends[t])
                    tracker = Tracker(rule == "reverse") if rule in ("auto", "reverse") else None
                    open_accounts[t, case, rule] = (acc, tracker)
        tape = exchange.market(t)
        for key, (acc, tracker) in list(open_accounts.items()):
            start, case, rule = key
            units = {f: exchange.units(o, t, case.side(o.buying)) for f, o in acc.orders.items()}
            if tracker is not None:
                tracker.observe(t, acc.orders, units)
            result = acc.arrive(t, tape, lambda order, _, filled=units: filled[order.family])
            if result is None:
                continue
            if rule in prior:
                check(prior[rule], dict(result, rate=case.side(True).key), start, case)
            idx = dict(start=start, better=case.better, buy=case.buy, sell=case.sell, mode=rule)
            stats = tracker.report() if tracker else None
            rows.append(
                dict(**result, **{k: v for k, v in idx.items() if k != "start"}, observed=stats)
            )
            records.append(dict(**idx, clocks=acc.log))
            del open_accounts[key]
        if not open_accounts:
            continue
        offers, _, sources[t] = load_offers(root, t, 12, 12, token, False)
        amounts = {
            acc.pending["capital"]
            for acc, _ in open_accounts.values()
            if acc.cash and acc.pending["free"]
        }
        if not amounts:
            for acc, _ in open_accounts.values():
                acc.place(None)
            continue
        full = funding.prepare(offers, amounts, 12, t, model)
        reduced = higher(full)
        for (_, _, rule), (acc, tracker) in open_accounts.items():
            step = rule == "higher" or bool(tracker and tracker.switch)
            acc.place(reduced if step else full)
            if tracker is not None:
                tracker.place(t, acc.orders, full.listings)
            if step and any(o.buying and o.bid < COST_GATE for o in acc.orders.values()):
                raise ValueError("Low price appeared after step down")
        print(t, len(amounts), len(open_accounts), len(rows), flush=True)
    total = len(ends) * len(scenarios) * len(POLICIES)
    if len(rows) != total or open_accounts or any(prior.values()):
        raise ValueError("Incomplete coverage")
    return dict(
        suite=suite,
        capital=capital,
        rows=rows,
        records=records,
        controls=controls,
        source=dict(
            charts=sources,
            early=token,
            later=digest(study / "fwd-a/manifest.json"),
            model=digest(root / "pair.json"),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("charts_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("suite", choices=GRID)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--higher", type=Path)
    parser.add_argument("--capital", type=int, default=28_000_000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new result path")
    data = replay(args.study, args.charts_root, args.capital, args.suite, args.control, args.higher)
    write_json(args.output, data)
    print(len(data["rows"]), data["controls"], digest(args.output))


if __name__ == "__main__":
    main()
