"""Reproduce the two-visit Auto wallet, allowing a single early payment."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from ml.checkin_cycle import replay as cycle
from ml.checkin_headroom.panel import STARTS, STOP, TIMES, inputs
from ml.checkin_lunch.replay import Exchange
from ml.checkin_payment import decision
from ml.checkin_pilot import replay as pilot
from ml.checkin_receipts import check, digest, read
from ml.ranker_refit_build import write_json

GRID = {
    "small": (7_200_000, "regular"),
    "half": (14_000_000, "regular"),
    "rolling": (28_000_000, "regular"),
    "large": (43_000_000, "regular"),
    "hundred": (100_000_000, "regular"),
    "denser": (28_000_000, "denser"),
    "two-sides": (28_000_000, "two-sides"),
}


@dataclass(frozen=True)
class Case:
    at: int
    rate: pilot.Scenario
    policy: str
    method: str = "auto"


def original(path, name):
    source = read(path)
    capital, suite = GRID[name]
    check(source["suite"] == suite and source["capital"] == capital, "Mismatched wallet")
    result = {}
    for row, record in zip(source["rows"], source["records"], strict=True):
        if row["mode"] != "auto":
            continue
        rate = pilot.Scenario(row["better"], row["buy"], row["sell"])
        check(all(row[k] == record[k] for k in ("better", "buy", "sell", "start", "mode")), "Keys")
        result[row["start"], rate] = row, record["clocks"]
    check(len(result) == len(STARTS) * len(pilot.GRID[suite]), "Missing baseline accounts")
    return result


def execute(account, policy, t, state, quotes, record):
    """Debit before funding. The history snapshot contains pre-payment balances."""
    bank = account.bank
    spot, reference = quotes[t]
    visit = (t - bank.start) // cycle.GAP
    debit = decision.payment(policy, visit, bank.withdrawn, bank.cash, state["gp"], spot)
    if debit:
        check(
            not record and not bank.withdrawn and bank.cash == state["cash"], "Duplicate purchase"
        )
        record.update(
            t=t, visit=visit, price=spot, reference=reference, gains=state["gp"], cash=bank.cash
        )
        bank.cash -= debit
        bank.withdrawn = debit
        if bank.pending is not None:
            bank.pending["capital"] -= debit
            bank.pending["spendable"] -= debit
        bank.reconcile()


def run(prior, name, exchange, menus, source, models):
    capital, suite = GRID[name]
    path = prior / (name + ".json")
    baseline = original(path, name)
    active = {}
    purchases = {}
    rows = []
    quotes = {}
    checked = 0
    for t in (*TIMES, STOP):
        quotes[t] = exchange.market(t).bond(t)
        if t in STARTS:
            for rate in pilot.GRID[suite]:
                for policy in decision.POLICIES:
                    c = Case(t, rate, policy)
                    active[c] = cycle.Cycle(capital, cycle.Case(t, rate, c.method, "control"))
                    purchases[c] = {}
        for c, account in list(active.items()):
            final = account.advance(exchange, t)
            bank = account.bank
            state = final if final is not None else bank.history[-1]
            execute(account, c.policy, t, state, quotes, purchases[c])
            if final is None:
                continue
            if c.policy == "due":
                old, clocks = baseline.pop((c.at, c.rate))
                check(
                    json.loads(json.dumps(final)) == old and bank.log == clocks, "Changed control"
                )
                checked += 1
            remaining = decision.remaining(capital, bank.cash, final["marked"], bank.withdrawn)
            check(remaining["remaining"] == final["gp"] - bank.withdrawn, "Double debit")
            rows.append(
                dict(
                    policy=c.policy,
                    purchase=purchases.pop(c),
                    final=final,
                    clocks=bank.log,
                    paid=bank.withdrawn,
                    available=bank.cash,
                    **remaining,
                )
            )
            del active[c]
        if active:
            boards = cycle.boards(menus[t], active, t, models)
            for c, account in active.items():
                account.place(boards[c])
        print(name, t, len(active), checked, flush=True)
    check(
        not baseline
        and not active
        and not purchases
        and len(rows) == checked * len(decision.POLICIES),
        "Missing account",
    )
    return dict(
        name=name,
        capital=capital,
        verified=checked,
        source=source,
        benchmark=digest(path),
        code={q.name: digest(q) for q in (Path(__file__), Path(decision.__file__))},
        quotes=quotes,
        records=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "prior", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("names", nargs="+", choices=GRID)
    args = parser.parse_args()
    tape, menus, source, models = inputs(args.work, args.root, args.extra)
    exchange = Exchange(tape.early, tape.later)
    for name in args.names:
        out = args.folder / (name + ".json")
        if out.exists():
            parser.error("Choose an unused path")
        payload = run(args.prior, name, exchange, menus, source, models)
        write_json(out, payload)
        for policy in decision.POLICIES:
            rows = [r for r in payload["records"] if r["policy"] == policy]
            print(
                name,
                policy,
                len(rows),
                sum(r["paid"] > 0 for r in rows),
                sum(r["sustainable"] for r in rows),
                flush=True,
            )


if __name__ == "__main__":
    main()
