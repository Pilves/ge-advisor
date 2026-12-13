"""Grade optional collections and untouched orders against the two-visit strategy."""

import argparse
import json
from functools import lru_cache, partial
from pathlib import Path

from ge_advisor.engine import visit_rank
from ml.checkin_exit import execution, funding
from ml.checkin_exit.replay import SPLICE, Experiment
from ml.checkin_lunch.wallet import RULES, Wallet, regular, visits
from ml.checkin_queue.train import load_offers
from ml.checkin_study import charts
from ml.checkin_study.tape import Tape
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, HOUR, Market, digest


class Exchange:
    """Preserve the exact starting clock even when observing the order more than once."""

    def __init__(self, early, later):
        self.early = early
        self.later = later
        self.capacity = lru_cache(maxsize=16384)(self.capacity)

    def market(self, at):
        return self.early if at < SPLICE else self.later

    def capacity(self, first, stop, item, price, limit, rate):
        if not price:
            return 0
        data = execution.rows_for(self.market(first), first, stop, item)
        if limit:
            path = execution.purchase_path(*data, price)
            return execution.supply(path, limit, rate)
        market = execution.interest(*data, (price,))
        better, same = (int(side[0]) for side in market)
        return (better * rate.better + same * rate.equal) // 1000

    def units(self, order, t, rate):
        if not order.at < t <= order.at + 12 * HOUR:
            raise ValueError("Invalid standing order clock")
        buy = order.buying
        available = self.capacity(
            order.at,
            t,
            order.item,
            order.bid if buy else order.ask,
            order.limit if buy else 0,
            rate,
        )
        return min(order.qty, available)


def gap(t):
    if regular(t):
        return 12
    if t % DAY == 12 * HOUR:
        return 8
    if t % DAY == 16 * HOUR:
        return 4
    raise ValueError("Unexpected check-in")


def verify_control(baseline, output):
    expected = {(o["start"], o["rate"]): o for o in baseline["rows"] if o["policy"] == "quartile"}
    fields = (
        "t",
        "gp",
        "realized",
        "cash",
        "basis",
        "marked",
        "slots",
        "unsold",
        "aged",
        "old",
        "by_item",
        "daily_gp",
        "drawdown",
        "bond",
        "vwap",
        "covers",
        "visit_history",
    )
    count = 0
    for row in output:
        if row["policy"] != "twice" or row["attempted"]:
            continue
        key = row["start"], row["rate"]
        base = expected.pop(key)
        actual = json.loads(json.dumps(row))
        different = [k for k in fields if actual[k] != base[k]]
        if different:
            raise ValueError("Baseline financial states differ", key, different)
        other = {k: v for k, v in row["counts"].items() if v and k != "listings"}
        if other != {k: v for k, v in base["counts"].items() if v}:
            raise ValueError("Baseline order counts differ", key, other, base["counts"])
        count += 1
    if expected or not count:
        raise ValueError("Missing controls")
    return count


def run(study, root, phase, control, capital=28_000_000, higher=False):
    config = Experiment(phase, "twice", capital, ("quartile",), execution.SETTINGS, higher=higher)
    initial = json.loads(control.read_bytes())
    for k in ("capital", "layout", "phase", "higher", "static"):
        if initial["experiment"][k] != getattr(config, k):
            raise ValueError("Mismatched control", k)
    _, ends = config.periods()
    model = json.loads((root / "pair.json").read_bytes())
    visit_rank.validate(model)
    token = digest(study / "tape/manifest.json")
    exchange = Exchange(Tape(Market(study / "tape")), Tape(Market(study / "fwd-a")))
    banks = {}
    finished = []
    logs = []
    sources = {}
    attempts = (False, True) if phase == "full" else (False,)
    for t in range(min(ends), max(ends.values()) + 1, 4 * HOUR):
        if t in ends:
            for rate in config.settings:
                for rule in RULES:
                    for pay in attempts:
                        banks[t, rate, rule, pay] = Wallet(capital, rule, t, ends[t], pay)
        if not regular(t) and t % DAY not in (12 * HOUR, 16 * HOUR):
            continue
        current = []
        tape = exchange.market(t)
        for key, account in list(banks.items()):
            start, rate, rule, pay = key
            if not visits(rule, t):
                continue
            result = account.arrive(t, tape, partial(exchange.units, rate=rate))
            if result is not None:
                identity = dict(start=start, rate=rate.key, policy=rule, attempted=pay)
                logs.append(dict(**identity, clocks=account.log))
                finished.append(dict(result, rate=rate.key))
                del banks[key]
            else:
                current.append(account)
        if not current:
            continue
        needs = {ac.pending["capital"] for ac in current if ac.pending["free"] and ac.cash}
        hours = gap(t)
        board = None
        if needs:
            items, _, proof = load_offers(root, t, hours, 12, token, False)
            if higher:
                items = [o for o in items if o.bid >= 50]
            if not items:
                raise ValueError("Missing menu")
            board = funding.prepare(items, needs, hours, t, model)
            sources[charts.name(t, hours, 12)] = proof
        for ac in current:
            ac.place(board)
        if t % DAY == 20 * HOUR:
            print(t, len(banks), len(finished), len(sources), len(needs), flush=True)
    total = len(ends) * len(config.settings) * len(RULES) * len(attempts)
    if banks or len(finished) != total or len(logs) != total:
        raise ValueError("Wrong number of closed accounts")
    verified = verify_control(initial, finished)
    return dict(
        source=dict(
            early=token,
            later=digest(study / "fwd-a/manifest.json"),
            model=digest(root / "pair.json"),
            charts=sources,
            control=digest(control),
            verified=verified,
        ),
        phase=phase,
        capital=capital,
        higher=higher,
        rows=finished,
        records=logs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("charts_root", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("phase", choices=("select", "later", "rolling", "full"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--capital", type=int, default=28_000_000)
    parser.add_argument("--higher", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.capital < 1:
        parser.error("Use a new result path and positive initial balance")
    result = run(args.study, args.charts_root, args.phase, args.control, args.capital, args.higher)
    write_json(args.output, result)
    print("Matched", result["source"]["verified"], "two-visit controls", digest(args.output))


if __name__ == "__main__":
    main()
