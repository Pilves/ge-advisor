"""Simulate continuous custody, account limits and sale timing on recorded markets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor.engine import checkins as rules
from ge_advisor.engine import visit_rank as rank
from ml.checkin_study import charts, train
from ml.checkin_study.tape import SETTINGS, Tape
from ml.checkin_study.wallet import Account, Bid
from ml.exported_trees import raw_score
from ml.merchant_rules import compare
from ml.ranker_refit_build import write_json
from ml.roundtrip import selection
from ml.roundtrip.market import DAY, HOUR, Market, digest, midnight
from ml.roundtrip.quotes import path_for

HORIZONS = {
    "select": ("2026-11-18", "2026-12-02"),
    "later": ("2026-12-02", "2026-12-12"),
    "last": ("2026-11-28", "2026-12-12"),
    "rolling": ("2026-11-18", "2026-12-12"),
}
ACTIVE = ("native", "repeat", "flow", "public", "repriced")
SEEDS = 32
SCORERS = [f"{recipe}.{method}" for recipe in (*rules.RECIPES, "any") for method in rank.METHODS]
DEFAULT = (
    *ACTIVE,
    "native.refresh",
    *SCORERS,
    *(f"any.{m}.{n}" for m in ("rule", "learned", "agreement") for n in ("one", "floor")),
    *(f"random-{i}" for i in range(SEEDS)),
)


def read(path):
    return json.loads(path.read_bytes())


def options(policy):
    stale = policy in ACTIVE
    floor = 1 if policy.endswith(".one") else 1000 if policy.endswith(".floor") else 0
    return policy.rsplit(".", 1)[0] if floor else policy, floor, stale


def menu(w, t):
    path = path_for(w / "dense", t // DAY * DAY)
    frame = pd.read_parquet(path, filters=[("ts", "=", t + 30)]).reset_index(drop=True)
    if not frame.empty and (frame.item_id.duplicated().any() or (frame.ts != t + 30).any()):
        raise ValueError("Check original quote time")
    return frame


def variant(offer, recipe="middle"):
    return Bid(offer.item_id, offer.family, offer.bid, offer.ask, offer.qty, recipe)


def sources(w):
    return read(w / "dev-stage.json"), read(w / "transfer/early-model.json")


def traditional(market, w, frame, at, capital, models, policies, folder):
    """Use one screen just before a visit. Never launch new orders between visits."""

    def native(cash, free, blocked):
        return [variant(o) for o in selection.baseline(frame, cash, free, blocked, {})]

    result = {"native": native, "native.refresh": native}
    if set(ACTIVE[1:]) & set(policies):
        path = folder / f"active-{at}-{capital}.parquet"
        meta = path.with_suffix(".json")
        if not path.exists() or not meta.exists():
            actions = compare.direct(market, frame, capital, *models)
            tmp = path.with_suffix(".tmp")
            actions.to_parquet(tmp, index=False)
            tmp.replace(path)
            write_json(
                meta,
                dict(
                    at=at,
                    capital=capital,
                    scores=digest(path),
                    source=digest(path_for(w / "dense", at // DAY * DAY)),
                    market=digest(w / "tape/manifest.json"),
                    models=[digest(w / "dev-stage.json"), digest(w / "transfer/early-model.json")],
                ),
            )
        stamp = read(meta)
        if stamp != dict(
            at=at,
            capital=capital,
            scores=digest(path),
            source=digest(path_for(w / "dense", at // DAY * DAY)),
            market=digest(w / "tape/manifest.json"),
            models=[digest(w / "dev-stage.json"), digest(w / "transfer/early-model.json")],
        ):
            raise ValueError("Stale active control")
        actions = pd.read_parquet(path)
        for key in ACTIVE[1:]:

            def pick(cash, free, blocked, k=key):
                return [variant(o) for o in selection.choose(actions, cash, free, blocked, {}, k)]

            result[key] = pick
    return result


def read_charts(root, t, b, s, market_sha):
    path, source = charts.chart_files(root / "charts", t, b, s)
    meta = read(source)
    if (
        meta["proof"]
        != {
            "engine": digest(Path(rules.__file__)),
            "tape": market_sha,
            "source": digest(Path(charts.__file__)),
        }
        or meta["sha256"] != digest(path)
        or meta["window"] != [t, b, s]
        or meta["clock"]["training_catalogue"]
        or meta["clock"]["last"] >= t + charts.OFFSET
        or meta["clock"]["catalogue"] >= t + charts.OFFSET
    ):
        raise ValueError("A quote would use unavailable information")
    return charts.load(path)


def forecasts(orders, model):
    if not orders:
        return []
    x = np.array([o.features for o in orders], dtype=float)
    values = np.column_stack([raw_score(model["heads"][name], x) for name in rank.HEADS])
    predictions = [rank.Forecast(*line) for line in values.tolist()]
    for i in {0, len(orders) // 2, len(orders) - 1}:
        if predictions[i] != rank.estimate(orders[i], model):
            raise ValueError("Scalar and matrix portable predictions differ")
    return predictions


def rankings(orders, at, policies, model):
    required = set(policies)
    if not required:
        return {}
    result = {}
    if any(p.split(".")[-1] in rank.LEARNED for p in required):
        if model["fit"]["cutoff"] > at:
            raise ValueError("Cannot predict before fitting")
        pred = forecasts(orders, model)
    else:
        pred = [None] * len(orders)
    for method in rank.METHODS:
        keys = {k for k in required if k.endswith("." + method)}
        if not keys:
            continue
        ranked = []
        for o, estimate in zip(orders, pred, strict=True):
            score = rank.rate(o, method, estimate)
            if score > 0:
                ranked.append(rank.Choice(o, score, estimate))
        ranked.sort(key=rank.ordering)
        for key in keys:
            recipe = key.split(".")[0]
            result[key] = (
                ranked if recipe == "any" else [r for r in ranked if r.ticket.recipe == recipe]
            )
    return result


def controllers(orders, at, model, policies, allowances):
    tables = rankings(orders, at, policies, model)
    result = {}
    for policy, ranking in tables.items():

        def pick(cash, free, blocked, board=ranking):
            return [
                variant(r.ticket, r.ticket.recipe)
                for r in rank.fund(board, cash, free, blocked, allowances)
            ]

        result[policy] = pick
    # Draw without replacement from the identical ticket pool. Family, limit
    # and budget checks still apply to every random allocation.
    base = [rank.Choice(o, 1, None) for o in orders]
    for policy in policies:
        if not policy.startswith("random-"):
            continue
        seed = int(policy.split("-")[-1])
        rng = np.random.default_rng([train.SEED, at, seed])
        perm = rng.permutation(len(base)).tolist()

        def draw(cash, free, blocked, indices=perm):
            return [
                variant(r.ticket, r.ticket.recipe)
                for r in rank.fund((base[i] for i in indices), cash, free, blocked, allowances)
            ]

        result[policy] = draw
    return result


def periods(start, stop, rolling):
    if rolling:
        return [(s, s + 14 * DAY) for s in range(start, stop - 14 * DAY + 1, DAY)]
    return [(start, stop)]


def score(args):
    w, root = args.work, args.root
    model = read(args.model)
    rank.validate(model)
    capital = args.capital
    start, stop = map(midnight, HORIZONS[args.phase])
    settings = SETTINGS if not args.quick else ((10, False),)
    policies = args.policies
    if len(set(policies)) != len(policies):
        raise ValueError("Repeated policy")
    recipes = {options(k)[0] for k in policies}
    earlier = Market(w / "tape")
    extra = Market(w / "fwd-a")
    history = Tape(earlier)
    ending = Tape(extra)
    face = sources(w)
    active = root / "active"
    active.mkdir(exist_ok=True)
    if read(w / "dense/quotes.json") != {"market": digest(w / "tape/manifest.json"), "stride": 300}:
        raise ValueError("Unexpected archived panel")
    offset = charts.schedule(start, stop, args.layout)[0][0] - start
    periods_at = [
        (a + offset, z + offset) for a, z in periods(start, stop, args.phase == "rolling")
    ]
    banks = {}
    output = []
    stamps = {}
    for t, b, s in charts.schedule(start, stop, args.layout):
        date = t // DAY * DAY
        end = t + b * HOUR
        tape = ending if t >= midnight("2026-12-11") + 12 * HOUR else history
        for first, last in periods_at:
            if first == t:
                for pct, strict in settings:
                    for p in policies:
                        key, floor, stale = options(p)
                        banks[first, last, pct, strict, p] = Account(
                            capital, pct, strict, floor, stale
                        )
        eligible = read_charts(root, t, b, s, digest(w / "tape/manifest.json"))
        limits = {o.item_id: o.limit for o in eligible}
        orders = list(rank.tickets(eligible, capital))
        picks = controllers(orders, t, model, recipes, limits)
        if set(ACTIVE + ("native.refresh",)) & recipes:
            original = menu(w, t)
            for i, n in zip(original.item_id, original.buy_limit, strict=True):
                if limits.setdefault(i, n) != n:
                    raise ValueError("Mismatched buying allowance")
            picks.update(traditional(earlier, w, original, t, capital, face, recipes, active))
        stamps[charts.name(t, b, s)] = digest(charts.chart_files(root / "charts", t, b, s)[1])
        if not recipes <= set(picks):
            raise ValueError(f"Unknown strategy {recipes - set(picks)}")
        for code, account in list(banks.items()):
            first, last, pct, strict, policy = code
            account.step(tape, t, end, picks[options(policy)[0]], limits)
            if end == last:
                outcome = account.finish(tape, last)
                output.append(
                    dict(
                        start=first, end=last, capture=pct, strict=strict, policy=policy, **outcome
                    )
                )
                del banks[code]
        if t == date + 20 * HOUR:
            print(t, len(eligible), len(orders), len(banks), len(output), flush=True)
    if banks or len(output) != len(settings) * len(policies) * len(periods_at):
        raise ValueError("Unfinished visits")
    return dict(
        capital=capital,
        layout=args.layout,
        phase=args.phase,
        policies=list(policies),
        settings=settings,
        model=digest(args.model),
        tapes=[digest(w / k / "manifest.json") for k in ("tape", "fwd-a")],
        clocks=stamps,
        code={
            p.name: digest(p)
            for p in [
                *Path(__file__).parent.glob("*.py"),
                Path(rank.__file__),
                Path(rules.__file__),
            ]
        },
        rows=output,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "root", "model", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--phase", choices=HORIZONS, required=True)
    parser.add_argument("--layout", choices=(*charts.LAYOUTS, "optional"), required=True)
    parser.add_argument("--capital", type=int, default=28_000_000)
    parser.add_argument("--policies", nargs="+", default=DEFAULT)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose an unused output path")
    data = score(args)
    write_json(args.out, data)
    print("wallets", len(data["rows"]), flush=True)


if __name__ == "__main__":
    main()
