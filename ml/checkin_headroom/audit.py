"""Reissue hindsight schedules, verify certificates and audit all realized wallets."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from ml.checkin_cycle import replay as cycle
from ml.checkin_cycle.audit import Raw, credit, require
from ml.checkin_fraction.audit import Independent, confirm
from ml.checkin_headroom import picker, validate
from ml.checkin_headroom.packing import formulate
from ml.checkin_headroom.panel import CASES, HORIZON, STARTS, filename, inputs, load, stakes
from ml.checkin_headroom.solve import bounds_file
from ml.checkin_study.wallet import Bid
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import digest


def short_trial(source, row):
    """Some selectors have fewer than ten eligible one-GP observations by the end."""
    actual = row["result"]["observed"]
    visits = [*row["orders"], dict(fills=row["result"]["last_fills"])]
    samples = []
    for j, tick in enumerate(row["orders"]):
        for f, i, b, _, q, t, ask, _ in tick["orders"]:
            if ask is not None or len(samples) == 10 or credit(i, source.menu(t)[i][3]) - b != 1:
                continue
            bought = dict(visits[j + 1]["fills"])[f]
            listed = sold = None
            if j + 2 < len(visits):
                sold = 0
                if bought:
                    (stock,) = [v for v in visits[j + 1]["orders"] if v[0] == f]
                    require(
                        stock[1] == i and stock[2] == b and stock[4] == bought,
                        "Unlinked trial sale",
                    )
                    listed = stock[6]
                    sold = dict(visits[j + 2]["fills"])[f]
            samples.append(
                dict(
                    at=t, family=f, item=i, bid=b, requested=q, bought=bought, ask=listed, sold=sold
                )
            )
    done = [r for r in samples if r["sold"] is not None]
    require(len(done) < 10, "Completed trials require the ordinary verifier")
    expected = dict(
        at=None,
        step_down=False,
        count=len(done),
        entries=samples,
        requested=sum(q["requested"] for q in done),
        bought=sum(q["bought"] for q in done),
        sold=sum(q["sold"] for q in done),
        profit=sum(q["sold"] * (credit(q["item"], q["ask"]) - q["bid"]) for q in done if q["sold"]),
    )
    require(actual == expected, "Incomplete trial or premature change")
    # Having proved the price filter never activated, verify all cash and
    # volume calculations with the unrestricted branch of the old verifier.
    return {**row, "result": {**row["result"], "observed": None}}


def reconcile(reader, capital, method, row):
    observed = row["result"]["observed"]
    if method != "all" and observed["count"] < 10:
        return confirm(reader, 14, capital, "all", short_trial(reader.raw, row))
    return confirm(reader, 14, capital, method, row)


@dataclass
class Issued:
    limits: dict
    caps: dict
    bids: list

    def choose(self, *args):
        return self.bids


def follow(key, at, capital, request, exchange, menus):
    setting = CASES[key]
    case = cycle.Case(at, setting, "all", "control")
    account = cycle.Cycle(capital, case)
    orders = defaultdict(list)
    for t, i, n in request:
        require(type(n) is int and n > 0, "Invalid whole order")
        orders[t].append((i, n))
    for t in range(at, at + HORIZON, cycle.GAP):
        require(account.advance(exchange, t) is None, "Unexpected stop")
        menu = {o.item_id: o for o in menus[t]}
        bids = []
        limits = {}
        for i, n in orders.pop(t, []):
            o = menu[i]
            limits[i] = o.limit
            bids.append(Bid(i, o.family, o.bid, o.ask, n, o.recipe))
        account.place(Issued(limits, {i: 3 * q for i, q in limits.items()}, bids))
    result = account.advance(exchange, at + HORIZON)
    issued = [[r["t"], z[1], z[4]] for r in account.bank.log for z in r["orders"] if z[6] is None]
    require(
        not orders
        and issued == request
        and result["basis"] == 0
        and result["cash"] == capital + result["gp"],
        "Missing order or unsettled assets",
    )
    return dict(
        at=at,
        better=setting.better,
        equal=setting.buy,
        treatment=setting.treatment,
        result=result,
        orders=account.bank.log,
    )


def upper(panels, receipt):
    at = receipt["at"]
    program = formulate(panels, at, at + HORIZON, receipt["capital"])
    require(
        (len(program.rows), len(program.offers)) == (receipt["rows"], receipt["columns"]),
        "Changed mathematical program",
    )
    multipliers = [0] * len(program.rows)
    for j, u in receipt["multipliers"]:
        require(
            type(j) is int and 0 <= j < len(multipliers) and not multipliers[j] and u > 0,
            "Invalid multiplier index or value",
        )
        multipliers[j] = u
    ceiling = program.certificate(multipliers)
    require(ceiling == receipt["upper"], "Invalid upper proof")
    return ceiling


def verify(key, capital, reader, folder, fractions, panels, exchange, menus, *, ranking_only=False):
    totals = Counter()
    source = filename(folder, key)
    evidence = digest(source)
    rawcheck = folder / f"valid-{key}.json"
    logs = json.loads(rawcheck.read_bytes())
    require(
        logs["source"] == evidence
        and logs["code"] == digest(Path(validate.__file__))
        and logs["curves"] == sum(map(len, panels.values())),
        "Missing independent profile validation",
    )
    ranks = picker.path(folder, key, capital)
    issued = json.loads(ranks.read_bytes())
    history = fractions / f"14-{capital}-auto.json"
    setting = CASES[key]
    require(
        issued["profiles"] == evidence
        and issued["capital"] == capital
        and issued["key"] == key
        and issued["code"] == digest(Path(picker.__file__))
        and issued["reference"] == digest(history),
        "Wrong panel, ranking, account or history",
    )
    reference = {
        r["at"]: r
        for r in json.loads(history.read_bytes())["records"]
        if (r["treatment"], r["better"], r["equal"])
        == (setting.treatment, setting.better, setting.buy)
    }
    ledger = []
    records = {}
    for row in issued["records"]:
        method = row["result"]["mode"]
        at = row["at"]
        require(method in picker.POLICIES and (at, method) not in records, "Repeated ranking")
        if method == "auto":
            require(row == reference.pop(at), "Unexpected Auto history")
        else:
            require(row["orders"][-1]["bids"] == 0, "New bid without resale time")
        records[at, method] = row
    require(
        not reference and len(records) == len(STARTS) * len(picker.POLICIES), "Incomplete controls"
    )
    certificates = {}
    for at in STARTS:
        if ranking_only:
            ceiling = None
        else:
            path = bounds_file(folder, key, capital, at)
            d = json.loads(path.read_bytes())
            require(
                (d["source"], d["capital"], d["key"], d["at"]) == (evidence, capital, key, at),
                "Unexpected certificate",
            )
            ceiling = upper(panels, d)
            projected = follow(key, at, capital, d["orders"], exchange, menus)
            require(projected["result"]["gp"] == d["planned"], "Unrealized schedule")
            certificates[str(at)] = dict(source=digest(path), ceiling=ceiling, gain=d["planned"])
            records[at, "all"] = projected
        methods = picker.POLICIES if ranking_only else (*picker.POLICIES, "all")
        for method in methods:
            row = records.pop((at, method))
            r = row["result"]
            require(
                (row["better"], row["equal"], row["treatment"])
                == (setting.better, setting.buy, setting.treatment),
                "Unknown scenario",
            )
            require(ceiling is None or r["gp"] <= ceiling, "Exceeded upper bound")
            totals.update(reconcile(reader, capital, method, row))
            counts = r["counts"]
            ledger.append(
                dict(
                    key=key,
                    capital=capital,
                    at=at,
                    policy="flexible" if method == "all" else method,
                    gp=r["gp"],
                    realized=r["realized"],
                    cash=r["cash"],
                    basis=r["basis"],
                    marked=r["marked"],
                    bill=r["bond"],
                    covered=r["covers"],
                    drawdown=r["drawdown"],
                    hours=counts.get("occupied_hours", 0),
                    bids=counts["bids"],
                    sales=counts["listings"],
                    purchases=counts["filled"],
                    ceiling=ceiling,
                )
            )
    require(not records, "Unaccounted picker outcomes")
    return dict(
        rows=ledger,
        counts=dict(totals),
        certificates=certificates,
        validation=digest(rawcheck),
        source=digest(ranks),
        code=digest(Path(__file__)),
    )


def path(folder, key, capital):
    return folder / f"verified-{key}-{capital}.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "folder", "fractions"):
        parser.add_argument(name, type=Path)
    parser.add_argument("keys", nargs="+", choices=CASES)
    parser.add_argument("--ranking-only", action="store_true")
    parser.add_argument("--capital", type=int)
    args = parser.parse_args()
    exchange, menus, source, _ = inputs(args.work, args.root, args.extra)
    reader = Independent(Raw(args.work, args.root, args.extra))
    for key in args.keys:
        panels, original = load(args.folder, key)
        require(original == source, "Wrong input data")
        for capital in stakes(key):
            if args.capital is not None and capital != args.capital:
                continue
            data = verify(
                key,
                capital,
                reader,
                args.folder,
                args.fractions,
                panels,
                exchange,
                menus,
                ranking_only=args.ranking_only,
            )
            if not args.ranking_only:
                out = path(args.folder, key, capital)
                if out.exists():
                    require(json.loads(out.read_bytes()) == data, "Unexpected audit change")
                else:
                    write_json(out, data)
            print(key, capital, data["counts"], len(data["certificates"]), flush=True)


if __name__ == "__main__":
    main()
