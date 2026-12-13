"""Continuous manual visits with one new or retained ask per holding."""

import argparse
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from ml.checkin_exit import book, execution, funding, paired, pricing
from ml.checkin_study import replay as standard
from ml.checkin_study.wallet import Account
from ml.roundtrip.market import HOUR, Market, digest, midnight

SPLICE = midnight("2026-12-11") + 12 * HOUR
HORIZONS = standard.HORIZONS | {"full": standard.HORIZONS["rolling"]}


@dataclass(frozen=True)
class Experiment:
    phase: str
    layout: str
    capital: int
    policies: tuple = book.PROFILES
    settings: tuple = execution.SETTINGS
    static: bool = False
    higher: bool = False

    def __post_init__(self):
        if (
            self.phase not in HORIZONS
            or not self.policies
            or not self.settings
            or not set(self.policies) <= set(book.PROFILES)
            or len(set(self.policies)) != len(self.policies)
            or len(set(self.settings)) != len(self.settings)
            or self.capital <= 0
        ):
            raise ValueError("Invalid study controls")

    def periods(self):
        day, stop = map(midnight, HORIZONS[self.phase])
        clocks = standard.charts.schedule(day, stop, self.layout)
        offset = clocks[0][0] - day
        spans = standard.periods(day, stop, self.phase == "rolling")
        return clocks, {a + offset: b + offset for a, b in spans}


def capital_at(account, static):
    if static:
        return account.capital
    total = account.cash + sum(stock.units * stock.order.bid for stock in account.hold.values())
    if total != account.capital + sum(account.pnl.values()):
        raise ValueError("Future sale proceeds in sizing")
    return total


class Visit:
    """Supply only already-decided prices, then expose future volume for settlement."""

    def __init__(self, trades, rate, policy, account, listings):
        if account.capture != 10 or account.strict or account.floor or account.stale:
            raise ValueError("Unexpected wallet configuration")
        self.trades = trades
        self.rate = rate
        self.policy = policy
        self.at = listings.t
        self.mark = trades.tape.mark
        self.bond = trades.tape.bond
        self.priced = {
            stock.order.item_id: listings.quote(
                stock.order.item_id, stock.order.bid, stock.units, stock.listed
            )
            for stock in account.hold.values()
        }

    def prices(self, t, item):
        if t != self.at:
            raise ValueError("Wrong sale clock")
        return {book.BASE: self.priced[item].quotes[self.policy]}

    def volume(self, t, end, item, price, buy, strict):
        if strict or t != self.at:
            raise ValueError("Unexpected execution inputs")
        match = self.trades.buy if buy else self.trades.sell
        # The unchanged check-in wallet multiplies by its fixed 10% after this call.
        # Apply the two participation rates, rounding and limit rules only once.
        return 10 * match(t, end, item, price, self.rate)


def run(w, root, model_path, config):
    fit = standard.read(model_path)
    pricing.validate(fit)
    ranking = standard.read(root / "pair.json")
    standard.rank.validate(ranking)
    old = standard.Tape(Market(w / "tape"))
    new = standard.Tape(Market(w / "fwd-a"))
    token = digest(w / "tape/manifest.json")
    clocks, ends = config.periods()
    open_banks = {}
    paired_windows = {}
    final = []
    windows = []
    charts = {}
    diagnostics = dict(decisions=0, unsupported=0, latest=0, lookups=0, distinct_balances=0)
    for t, b, s in clocks:
        if t in ends:
            for rate in config.settings:
                for profile in config.policies:
                    open_banks[t, rate, profile] = Account(config.capital, 10, False)
                if book.BASE in config.policies:
                    paired_windows[t, rate] = []
        tape = old if t < SPLICE else new
        end = t + b * HOUR
        offers = [
            o
            for o in standard.read_charts(root, t, b, s, token)
            if o.recipe == book.BASE and (not config.higher or o.bid >= 50)
        ]
        charts[standard.charts.name(t, b, s)] = digest(
            standard.charts.chart_files(root / "charts", t, b, s)[1]
        )
        balances = {k: capital_at(v, config.static) for k, v in open_banks.items()}
        boards = funding.prepare(offers, balances.values(), b, t, ranking)
        trades = execution.Trades(tape, boards.limits)
        listings = pricing.Listings(tape, fit, t, b)
        diagnostics["distinct_balances"] += len(boards.tables)
        for key, account in list(open_banks.items()):
            start, rate, profile = key
            visit = Visit(trades, rate, profile, account, listings)
            held_before = account.hold
            diagnostics["lookups"] += len(held_before)
            for verdict in visit.priced.values():
                diagnostics["unsupported"] += int(verdict.fallback)
                diagnostics["latest"] = max(diagnostics["latest"], verdict.last)
            account.step(visit, t, end, partial(boards.choose, account, balances[key]), boards.caps)
            if profile == book.BASE:
                # The alternative fills can never influence this or a later wallet decision.
                paired_windows[start, rate].extend(
                    paired.observe(held_before, visit.priced, trades, t, end, rate)
                )
            if end == ends[start]:
                result = account.finish(visit, end)
                final.append(dict(start=start, rate=rate.key, policy=profile, **result))
                if profile == book.BASE:
                    data = paired_windows.pop((start, rate))
                    outcome = paired.summary(data)
                    if outcome[book.BASE]["realized"] != result["realized"]:
                        raise ValueError(
                            "Repeated isolated windows must book every sale exactly once"
                        )
                    windows.append(
                        dict(
                            start=start,
                            rate=rate.key,
                            summary=outcome,
                            details=data if config.phase != "rolling" else [],
                        )
                    )
                del open_banks[key]
        diagnostics["decisions"] += listings.quote.cache_info().misses
        if t // HOUR % 24 == 20:
            print(
                t,
                len(boards.tables),
                len(open_banks),
                len(final),
                diagnostics["decisions"],
                flush=True,
            )
    if (
        open_banks
        or paired_windows
        or len(final) != len(ends) * len(config.settings) * len(config.policies)
    ):
        raise ValueError("Missing or repeated accounts")
    return dict(
        experiment=dict(
            phase=config.phase,
            capital=config.capital,
            layout=config.layout,
            policies=config.policies,
            settings=[z.key for z in config.settings],
            static=config.static,
            higher=config.higher,
        ),
        source=dict(
            old=token,
            extra=digest(w / "fwd-a/manifest.json"),
            charts=charts,
            bids=digest(root / "pair.json"),
            exits=digest(model_path),
        ),
        diagnostics=diagnostics,
        rows=final,
        paired=windows,
    )


def fixed_winner(data):
    config = data["experiment"]
    if (
        config["phase"] != "select"
        or config["layout"] != "twice"
        or config["capital"] != 28_000_000
        or config["static"]
        or config["higher"]
    ):
        raise ValueError("Use the designated selection period and schedule")
    values = {}
    for policy in pricing.SIMPLE:
        scores = []
        for rate in (execution.MAIN, execution.CROWDED):
            rows = [x for x in data["rows"] if x["policy"] == policy and x["rate"] == rate.key]
            if len(rows) != 1:
                raise ValueError("Selection requires both volume assumptions")
            scores.append(rows[0]["gp"])
        values[policy] = sum(scores)
    # First in the declared order on ties, beginning with the current price.
    return dict(rule=max(values, key=values.get), sum_gp=values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "root", "model", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("phase", choices=list(HORIZONS))
    parser.add_argument("--layout", default="twice")
    parser.add_argument("--capital", type=int, default=28_000_000)
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--higher", action="store_true")
    parser.add_argument("--policies", nargs="+", default=book.PROFILES, choices=book.PROFILES)
    options = {x.key: x for x in execution.SETTINGS}
    parser.add_argument("--settings", nargs="+", default=list(options), choices=list(options))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    config = Experiment(
        args.phase,
        args.layout,
        args.capital,
        tuple(args.policies),
        tuple(options[k] for k in args.settings),
        args.static,
        args.higher,
    )
    result = run(args.work, args.root, args.model, config)
    if (
        config.phase == "select"
        and not config.static
        and config.capital == 28_000_000
        and config.layout == "twice"
        and not config.higher
        and set(pricing.SIMPLE) <= set(config.policies)
        and {execution.MAIN, execution.CROWDED} <= set(config.settings)
    ):
        result["choice"] = fixed_winner(result)
        print(result["choice"], flush=True)
    standard.write_json(args.output, result)
    print(digest(args.output), result["diagnostics"], flush=True)


if __name__ == "__main__":
    main()
