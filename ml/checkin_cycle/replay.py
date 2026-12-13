"""Rehearse short and long membership deadlines with continuous account custody."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ge_advisor.engine import checkins, visit_rank, visit_sizes
from ml.checkin_cycle import early
from ml.checkin_exit import funding
from ml.checkin_lunch.replay import Exchange
from ml.checkin_lunch.wallet import Wallet
from ml.checkin_pilot.measurement import Tracker
from ml.checkin_pilot.replay import STANDARD, Scenario, higher
from ml.checkin_queue.train import load_offers
from ml.checkin_study import charts, replay, train
from ml.checkin_study.tape import Tape
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, HOUR, Market, digest

PRIMARY = "auto"
CONTROLS = ("rule", "learned", "early", "all")
BILLS = {"bundle": {45: 3}, "single": {14: 1, 28: 1, 42: 1}, "control": {}}
GAP = 12 * HOUR
MID = 28_000_000


def choices(capital):
    if capital not in train.ACCOUNT:
        raise ValueError("Unregistered capital")
    if capital == MID:
        return (*STANDARD, Scenario(100, 10, 100), Scenario(100, 100, 10))
    return STANDARD


def cost(state, paid, *, price, number, vwap):
    """Gross trading gain can pay only once. Uncollected inventory cannot pay a bill."""
    if min(price, vwap) < 1 or number not in (1, 3) or paid < 0 or state["cash"] < 0:
        raise ValueError("Invalid renewal")
    free = state["cash"]
    saved = state["gp"] - paid
    bill = price * number
    margin = min(free, saved) - bill
    return dict(
        t=state["t"],
        number=number,
        spot=price,
        reference=vwap,
        bill=bill,
        cash=free,
        saved=saved,
        margin=margin,
        vwap_covers=min(free, saved) >= number * vwap,
        stress_covers=min(free, saved) >= number * ((price * 105 + 99) // 100),
        debit=bill if margin >= 0 else 0,
    )


@dataclass(frozen=True)
class Case:
    at: int
    scenario: Scenario
    method: str
    bill: str

    def info(self):
        return dict(
            at=self.at,
            better=self.scenario.better,
            buy=self.scenario.buy,
            sell=self.scenario.sell,
            method=self.method,
            cycle=self.bill,
        )


def committed(bank):
    """Count only submitted offers. A missed renewal can leave a prepared board."""
    counts = dict(bank.cnt)
    offers = sum(len(step["orders"]) for step in bank.log)
    bids = sum(step["bids"] for step in bank.log)
    pending = int(bank.pending is not None)
    if (
        bids != bank.cnt["bids"]
        or offers + pending * len(bank.orders) != bank.cnt["offers"]
        or len(bank.log) + pending != bank.cnt["visits"]
    ):
        raise ValueError("Submitted orders disagree with the account")
    counts.update(visits=len(bank.log), offers=offers, listings=offers - bids)
    return counts


class Cycle:
    def __init__(self, capital, case):
        self.case = case
        self.days = 14 if case.bill == "control" else 45
        self.bank = Wallet(capital, "twice", case.at, case.at + self.days * DAY)
        self.tracker = Tracker() if case.method != "all" else None
        self.bills = []

    def advance(self, exchange, t):
        bank, case = self.bank, self.case
        tape = exchange.market(t)
        filled = {
            f: exchange.units(o, t, case.scenario.side(o.buying)) for f, o in bank.orders.items()
        }
        if self.tracker:
            self.tracker.observe(t, bank.orders, filled)
        result = bank.arrive(t, tape, lambda o, _: filled[o.family])
        if case.bill == "control":
            if result is None:
                return None
            return dict(
                **result,
                better=case.scenario.better,
                buy=case.scenario.buy,
                sell=case.scenario.sell,
                mode=case.method,
                observed=self.tracker.report() if self.tracker else None,
            )
        done = result is not None
        current = bank.history[-1] if not done else result
        due = BILLS[case.bill].get((t - case.at) // DAY) if (t - case.at) % DAY == 0 else None
        if due:
            spot, reference = tape.bond(t)
            entry = cost(current, bank.withdrawn, price=spot, number=due, vwap=reference)
            self.bills.append(entry)
            if entry["debit"]:
                bank.cash -= entry["debit"]
                bank.withdrawn += entry["debit"]
                if not done:
                    bank.pending["capital"] -= entry["debit"]
                    bank.pending["spendable"] -= entry["debit"]
                bank.reconcile()
            else:
                done = True
        if not done:
            return None
        state, gains = bank.snapshot(t, tape)
        if state["cash"] + state["marked"] != bank.initial + state["gp"] - bank.withdrawn:
            raise ValueError("Paid twice or spent more than available")
        if not self.bills or (t < bank.stop and self.bills[-1]["debit"]):
            raise ValueError("Unexpected last collection")
        saved = state["gp"] - bank.withdrawn
        return dict(
            **case.info(),
            **state,
            capital=bank.initial,
            paid=bank.withdrawn,
            saved=saved,
            successful=all(b["debit"] for b in self.bills),
            bills=self.bills,
            counts=committed(bank),
            drawdown=bank.drawdown,
            by_item=dict(gains),
            last_fills=sorted([f, n] for f, n in filled.items()),
            observed=self.tracker.report() if self.tracker else None,
        )

    def place(self, board):
        bank = self.bank
        restrict = self.tracker and self.tracker.switch
        bank.place(higher(board) if restrict else board)
        if self.tracker:
            self.tracker.place(bank.last, bank.orders, board.listings)
        if restrict and any(o.buying and o.bid < 50 for o in bank.orders.values()):
            raise ValueError("Filter was ignored")


def charts_at(root, temporary, t, token):
    if t == early.MISSING:
        return [], dict(omitted=True, projected=False)
    folder = temporary if t == early.MISSING + GAP else root
    offers, stamp, proof = load_offers(folder, t, 12, 12, token, t < train.CUT)
    source = charts.chart_files(folder / "charts", t, 12, 12)[1]
    clock = json.loads(source.read_bytes())["clock"]
    projected = t < early.MISSING
    if (
        bool(offers) != bool(clock["last"])
        or projected != clock["training_catalogue"]
        or projected
        and stamp != early.FIRST_CATALOGUE
        or not projected
        and stamp >= t + charts.OFFSET
    ):
        raise ValueError("Unexpected availability")
    return offers, dict(clock=clock, projected=projected, omitted=not offers, proof=proof)


def boards(offers, accounts, t, models):
    """For each size use the same tickets, funding order and spending cap as live."""
    entries = {o.item_id: o for o in offers}
    limits = {o.item_id: o.limit for o in offers}
    if len(entries) != len(offers) or any(o.recipe != "quartile" for o in offers):
        raise ValueError("Unexpected price recipe")
    requested = defaultdict(set)
    keys = {}
    for case, state in accounts.items():
        name = "early" if case.method == "early" or t < train.CUT else "later"
        method = case.method if case.method in ("rule", "learned") else "agreement"
        key = (name, "quartile." + method)
        keys[case] = key
        requested[key].add(state.bank.pending["capital"])
    sets = {n: list(funding.indexes(offers, n)) for n in set().union(*requested.values())}
    pairs = sorted(set().union(*sets.values()))
    tickets = [checkins.ticket(entries[i], qty) for i, qty in pairs]
    index = {}
    caps = {i: q * visit_sizes.windows(GAP) for i, q in limits.items()}
    for model_key in sorted({k for k, _ in requested}):
        methods = [p for k, p in requested if k == model_key]
        rankings = replay.rankings(tickets, t, methods, models[model_key])
        for p in methods:
            key = (model_key, p)
            cache = {(o.ticket.item_id, o.ticket.qty): o for o in rankings[p]}
            tables = {
                n: sorted((cache[k] for k in sets[n] if k in cache), key=visit_rank.ordering)
                for n in requested[key]
            }
            index[key] = funding.Bids(entries, limits, caps, GAP, tables)
    return {key: index[which] for key, which in keys.items()}


def load_models(root, temporary, token):
    models = {}
    proofs = {}
    for k, path, cut in (
        ("early", temporary / "early.json", early.CUT),
        ("later", root / "pair.json", train.CUT),
    ):
        prior = json.loads(path.with_suffix(".receipt.json").read_bytes())
        model = json.loads(path.read_bytes())
        visit_rank.validate(model)
        if (
            prior["market"] != token
            or prior["model"] != digest(path)
            or model["fit"]["cutoff"] != cut
            or model["fit"]["options"] != train.OPTIONS
            or k == "early"
            and prior["source"] != digest(Path(early.__file__))
        ):
            raise ValueError("Unexpected or premature model", k)
        proofs[k] = dict(sha256=digest(path), fit=model["fit"])
        models[k] = model
    return models, proofs


def run(study, root, temporary, capital, control=None):
    if control:
        if capital != MID:
            raise ValueError("Control requires 28M")
        starts = [train.CUT + 8 * HOUR + d * DAY for d in range(11)]
        terms, methods, scenarios, days = ("control",), (PRIMARY, "all"), STANDARD, 14
    else:
        starts = early.STARTS
        terms = ("single", "bundle")
        methods = (PRIMARY, *CONTROLS)
        scenarios = choices(capital)
        days = 45
    expected = len(starts) * len(terms) * len(scenarios) * len(methods)
    token = digest(study / "tape/manifest.json")
    models, proofs = load_models(root, temporary, token)
    first = Market(study / "tape")
    if (
        first.meta["reconstruct_before"] != early.MISSING - HOUR * 8
        or min(first.catalogues) != early.FIRST_CATALOGUE
    ):
        raise ValueError("Different availability limits")
    exchange = Exchange(Tape(first), Tape(Market(study / "fwd-a")))
    banks = {}
    rows = []
    records = []
    sources = {}
    for t in range(starts[0], starts[-1] + days * DAY + GAP, GAP):
        if t in starts:
            for rate in scenarios:
                for method in methods:
                    for bill in terms:
                        case = Case(t, rate, method, bill)
                        banks[case] = Cycle(capital, case)
        for key, state in list(banks.items()):
            result = state.advance(exchange, t)
            if result is not None:
                rows.append(result)
                records.append(dict(**key.info(), clocks=state.bank.log))
                del banks[key]
        if not banks:
            continue
        offers, sources[t] = charts_at(root, temporary, t, token)
        options = boards(offers, banks, t, models)
        for key, state in banks.items():
            state.place(options[key])
        print(t, len(offers), len(banks), len(rows), flush=True)
    if banks or len(rows) != expected or len(records) != expected:
        raise ValueError("Missing or repeated accounts")
    if control:
        original = json.loads(control.read_bytes())
        check_control(original, rows, records)
        proofs["reference"] = dict(sha256=digest(control), wallets=len(rows))
    return dict(
        source=dict(
            charts=sources,
            market=token,
            later=digest(study / "fwd-a/manifest.json"),
            models=proofs,
            code=digest(Path(__file__)),
        ),
        capital=capital,
        rows=rows,
        records=records,
    )


def check_control(previous, rows, records):
    def lookup(r):
        return r["start"], r["better"], r["buy"], r["sell"], r["mode"]

    want = {lookup(r): r for r in previous["rows"] if r["mode"] in ("auto", "all")}
    original = {lookup(r): r["clocks"] for r in previous["records"] if r["mode"] in ("auto", "all")}
    for row, record in zip(rows, records, strict=True):
        key = lookup(row)
        before = want.pop(key)
        actual = json.loads(json.dumps(row))
        if before != actual or original.pop(key) != record["clocks"]:
            raise ValueError(
                "Different 14-day control", key, [k for k in before if before[k] != actual.get(k)]
            )
    if want or original:
        raise ValueError("Missing reference cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "root", "temporary", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--capital", type=int, default=MID)
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose an unused output path")
    data = run(args.study, args.root, args.temporary, args.capital, args.control)
    write_json(args.out, data)
    print("Accounts", len(data["rows"]), digest(args.out), flush=True)


if __name__ == "__main__":
    main()
