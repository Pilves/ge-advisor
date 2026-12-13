"""Reissue only today's funded tickets using the registered two-visit forecasts."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ml.checkin_cycle import replay as cycle
from ml.checkin_headroom.panel import CASES, HORIZON, STARTS, STOP, TIMES, inputs
from ml.checkin_lunch.wallet import Wallet
from ml.checkin_queue.paths import Archive
from ml.checkin_turnover import features as f
from ml.checkin_turnover import rank
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, digest

LATE = STARTS[0] + HORIZON
CORE = ("original-10", "original-100")
GRID = {
    "main": (cycle.MID, CORE),
    "sensitivity": (cycle.MID, ("original-0", "original-22", "gradual-10", "gradual-22")),
    "small": (7_200_000, ("original-10",)),
    "large": (100_000_000, ("original-10",)),
    "remove1": (cycle.MID, ("original-10",)),
    "remove10": (cycle.MID, ("original-100",)),
}


def previous(folder, capital, keys):
    path = folder / f"14-{capital}-auto.json"
    setting = {(CASES[key].treatment, CASES[key].buy): key for key in keys}
    before = {}
    for row in json.loads(path.read_bytes())["records"]:
        key = setting.get((row["treatment"], row["equal"]))
        if row["better"] == 100 and key:
            before[key, row["at"]] = row
    if len(before) != len(STARTS) * len(keys):
        raise ValueError("Missing controls")
    return before, digest(path)


def concentration(records, key):
    totals = Counter()
    for (setting, _), row in records.items():
        if setting == key:
            totals.update({int(i): n for i, n in row["result"]["by_item"].items()})
    return min(totals, key=lambda i: (-totals[i], i))


def cases_at(t, keys, methods, capital, later):
    for key in keys:
        for method in methods:
            c = cycle.Case(t, CASES[key], method, "control")
            state = cycle.Cycle(capital, c)
            if later:
                state.bank = Wallet(capital, "twice", LATE, STOP)
            yield c, state


def score_at(snapshot, active, models, model, t):
    boards = cycle.boards(snapshot.menu.offers, active, t, models)
    board = next(iter(boards.values()))
    if any(other is not board for other in boards.values()):
        raise ValueError("Multiple underlying ranking methods")
    ranking = rank.Ranking(model, snapshot, board)
    for c, account in active.items():
        working = account.bank.pending["capital"]
        account.place(ranking.revise(working, c.method))
    return ranking


def save_predictions(active, snapshot, ranking, model, predictions):
    """Save both probabilities after funding at the exact submitted quantity."""
    selected = defaultdict(list)
    for c, account in active.items():
        if (
            c.at not in (STARTS[0], LATE)
            or c.method != "auto"
            or snapshot.t + DAY > account.bank.stop
        ):
            continue
        selected[c] = [(o.item, o.qty) for o in account.bank.orders.values() if o.buying]
    pairs = set(x for orders in selected.values() for x in orders)
    missing = pairs - ranking.forecasts.keys()
    additional = rank.predict(model, snapshot, missing)
    for c, orders in selected.items():
        for key in orders:
            pred = ranking.forecasts.get(key) or additional[key]
            predictions[c].append([snapshot.t, *key, list(pred.probability), list(pred.frequency)])


def issue(work, root, extra, folder, fractions, name):
    capital, keys = GRID[name]
    model_path = folder / "first.json"
    model = rank.read(model_path)
    exchange, menus, source, models = inputs(work, root, extra)
    archive = Archive(exchange.early.market, exchange.later.market)
    controls, receipt = previous(fractions, capital, keys)
    removed = concentration(controls, keys[0]) if name.startswith("remove") else None
    methods = ("auto", rank.PRIMARY) if removed else rank.METHODS
    if removed:
        controls = {}
    active = {}
    output = []
    matches = 0
    predicted = defaultdict(list)
    lookup = {CASES[key]: key for key in keys}
    for t in (*TIMES, STOP):
        if t in STARTS or t == LATE and name == "main":
            active.update(cases_at(t, keys, methods, capital, t == LATE))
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
            if c.method == "auto" and c.at in STARTS and not removed:
                if json.loads(json.dumps(row)) != controls.pop((key, c.at)):
                    raise ValueError("Changed original Auto offers", key, c.at)
                matches += 1
            output.append(dict(key=key, wallet=row, predictions=predicted.pop(c, [])))
            del active[c]
        if not active:
            continue
        menu = [o for o in menus[t] if o.item_id != removed]
        stamp, _ = archive.early.catalogue(t + f.OFFSET)
        if stamp >= t + f.OFFSET:
            raise ValueError("Reconstructed catalogue in grading")
        snapshot = f.Snapshot.create(archive, t, menu, stamp)
        ranking = score_at(snapshot, active, models, model, t)
        if name == "main":
            save_predictions(active, snapshot, ranking, model, predicted)
        print(
            name,
            t,
            len(menu),
            len(ranking.forecasts),
            len(active),
            len(output),
            matches,
            flush=True,
        )
    windows = len(STARTS) + (name == "main")
    if active or predicted or controls or len(output) != len(methods) * len(keys) * windows:
        raise ValueError("Unsettled balances or predictions")
    return dict(
        name=name,
        capital=capital,
        methods=methods,
        keys=keys,
        removed=removed,
        source=source,
        signal=digest(model_path),
        verified=matches,
        reference=receipt,
        records=output,
        code={k: digest(Path(__file__).with_name(k)) for k in ("rank.py", "replay.py")},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "folder", "fractions"):
        parser.add_argument(name, type=Path)
    parser.add_argument("names", nargs="+", choices=GRID)
    args = parser.parse_args()
    for name in args.names:
        out = args.folder / (name + ".json")
        if out.exists():
            parser.error("Choose an unused path")
        data = issue(args.work, args.root, args.extra, args.folder, args.fractions, name)
        write_json(out, data)
        for key in data["keys"]:
            for method in data["methods"]:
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
