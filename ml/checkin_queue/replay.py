"""Reproduce the live wallet at every visit and compare quantity-aware alternatives."""

import argparse
import json
from functools import partial
from pathlib import Path

from ml.checkin_exit import execution, funding
from ml.checkin_exit.replay import Experiment, capital_at
from ml.checkin_queue import features, paths, rank, train
from ml.checkin_study import charts
from ml.checkin_study.tape import Tape
from ml.checkin_study.wallet import Account
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import HOUR, Market, digest


class Visit:
    """Same public settlement as the earlier sale study. Keep a private order record for audits."""

    def __init__(self, account, trades, share):
        self.trades = trades
        self.share = share
        self.account = account
        self.orders = []
        self.mark = trades.tape.mark
        self.prices = trades.tape.prices
        self.bond = trades.tape.bond

    def volume(self, t, end, item, price, buy, strict):
        if strict or self.account.capture != 10:
            raise ValueError("Unexpected second adjustment for participation")
        method = self.trades.buy if buy else self.trades.sell
        n = method(t, end, item, price, self.share)
        # Account.step expects raw volume and takes 10% of it once.
        return n * 10

    def settle(self, t, end, choose, caps):
        before = self.account.hold
        selected = []

        def place(cash, free, blocked):
            selected.extend(choose(cash, free, blocked))
            return selected

        self.account.step(self, t, end, place, caps)
        held = self.account.hold
        for o in selected:
            n = held[o.family].units if o.family in held else 0
            self.orders.append([t, 1, o.item_id, o.family, o.bid, o.qty, n])
        for family, stock in before.items():
            item = stock.order.item_id
            ask = self.prices(t, item).get("quartile") or stock.listed
            left = held[family].units if family in held else 0
            self.orders.append([t, 0, item, family, ask, stock.units, stock.units - left])


def verify_control(result, prior):
    """Every held unit, cash movement and outcome must match the initial study."""
    expected = {(r["start"], r["rate"]): r for r in prior["rows"] if r["policy"] == "quartile"}
    seen = set()
    for row in result["rows"]:
        if row["policy"] != rank.CONTROL:
            continue
        key = row["start"], row["rate"]
        actual = json.loads(json.dumps(row)) | {"policy": "quartile"}
        if actual != expected[key]:
            raise ValueError(
                "Live control failed", key, [k for k in actual if actual[k] != expected[key][k]]
            )
        if key in seen:
            raise ValueError("Duplicated control")
        seen.add(key)
    if seen != set(expected):
        raise ValueError("Incomplete controls")
    return len(seen)


def run(w, root, fit, phase, *, capital=28_000_000, layout="twice", higher=False, exclude=()):
    config = Experiment(phase, layout, capital, ("quartile",), execution.SETTINGS, higher=higher)
    current = json.loads((root / "pair.json").read_bytes())
    model = json.loads(fit.read_bytes())
    early = Market(w / "tape")
    later = Market(w / "fwd-a")
    tapes = {source: Tape(source) for source in (early, later)}
    archive = paths.Archive(early, later)
    token = digest(w / "tape/manifest.json")
    clocks, ends = config.periods()
    banks = {}
    audits = {}
    settled = []
    records = []
    source = {}
    for t, b, s in clocks:
        if t in ends:
            for fraction in config.settings:
                for policy in rank.POLICIES:
                    banks[t, fraction, policy] = Account(capital, 10, False)
                    audits[t, fraction, policy] = []
        offers, stamp, receipt = train.load_offers(root, t, b, s, token, False)
        offers = [o for o in offers if (not higher or o.bid >= 50) and o.item_id not in exclude]
        history = archive.history(t, b, s, stamp, offers)
        menu = features.Menu.create(offers, history)
        balances = {key: capital_at(ac, False) for key, ac in banks.items()}
        baseline = funding.prepare(
            offers, (v for k, v in balances.items() if k[2] == rank.CONTROL), b, t, current
        )
        boards = rank.Boards(
            menu, (v for k, v in balances.items() if k[2] != rank.CONTROL), model, t
        )
        source[charts.name(t, b, s)] = dict(
            chart=receipt,
            stamp=stamp,
            latest=history.latest,
            actions=len(boards.qty),
            items=len(offers),
        )
        end = t + HOUR * b
        trades = execution.Trades(tapes[archive.market(t)], baseline.limits)
        for key, ac in list(banks.items()):
            start, fraction, policy = key
            visit = Visit(ac, trades, fraction)
            balance = balances[key]
            decide = (
                partial(baseline.choose, ac, balance)
                if policy == rank.CONTROL
                else partial(boards.choose, ac, balance, policy)
            )
            visit.settle(t, end, decide, baseline.caps)
            audits[key].extend(visit.orders)
            if end == ends[start]:
                result = ac.finish(visit, end)
                identity = dict(start=start, rate=fraction.key, policy=policy)
                settled.append(identity | result)
                records.append(identity | dict(orders=audits.pop(key)))
                del banks[key]
        if t % 86400 == 20 * HOUR:
            print(
                t,
                len(offers),
                len(boards.qty),
                len(set(balances.values())),
                len(settled),
                flush=True,
            )
    if banks or audits or len(settled) != len(ends) * len(rank.POLICIES) * len(config.settings):
        raise ValueError("Missing or repeated accounts")
    return dict(
        phase=phase,
        capital=capital,
        layout=layout,
        higher=higher,
        exclude=list(exclude),
        sources=dict(
            current=digest(root / "pair.json"),
            model=digest(fit),
            tape=token,
            later=digest(w / "fwd-a/manifest.json"),
            charts=source,
        ),
        rows=settled,
        records=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("charts_root", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("phase", choices=("select", "later", "rolling", "full"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--capital", type=int, default=28_000_000)
    parser.add_argument("--layout", choices=("twice", "optional", "lunch", "four"), default="twice")
    parser.add_argument("--higher", action="store_true")
    parser.add_argument("--exclude", nargs="+", type=int, default=[])
    args = parser.parse_args()
    if args.output.exists() or bool(args.control) == bool(args.exclude):
        parser.error("Use a new output and supply an existing control unless testing exclusions")
    result = run(
        args.work,
        args.charts_root,
        args.weights,
        args.phase,
        capital=args.capital,
        layout=args.layout,
        higher=args.higher,
        exclude=args.exclude,
    )
    if args.control:
        count = verify_control(result, json.loads(args.control.read_bytes()))
        result["control"] = dict(sha256=digest(args.control), matching=count)
        print(count, "verified original controls", flush=True)
    write_json(args.output, result)
    print(digest(args.output), flush=True)


if __name__ == "__main__":
    main()
