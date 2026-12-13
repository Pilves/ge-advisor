"""Reissue the identical check-in strategy at different hypothetical queue responses."""

import argparse
import json
from pathlib import Path

from ml.checkin_cycle import early
from ml.checkin_cycle import replay as cycle
from ml.checkin_fraction.settlement import TREATMENTS, Exchange, Setting
from ml.checkin_pilot.replay import STANDARD
from ml.checkin_study import train
from ml.checkin_study.tape import Tape
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, HOUR, Market, digest

FUNDS = {7_200_000: "small", 28_000_000: "rolling", 100_000_000: "hundred"}
METHODS = ("auto", "rule", "learned")


def periods(days, capital, method):
    if capital not in FUNDS or method not in METHODS:
        raise ValueError("Check scenario")
    if capital != cycle.MID and (days != 14 or method != "auto"):
        raise ValueError("Alternative stakes use the main short comparison")
    if days == 45:
        return early.STARTS
    if days == 14:
        return tuple(train.CUT + 8 * HOUR + d * DAY for d in range(11))
    raise ValueError("Invalid horizon")


def prior(root, extra, capital, method, days):
    """Match complete histories where the original reference panel is available."""
    if days == 14:
        if method != "auto":
            return {}, None
        p = root / "step-down" / (FUNDS[capital] + ".json")
    else:
        p = extra / f"{capital}.json"
    data = json.loads(p.read_bytes())
    original = {}
    for result, record in zip(data["rows"], data["records"], strict=True):
        if days == 14:
            if result["mode"] != method:
                continue
            t = result["start"]
        else:
            if (
                result["method"] != method
                or result["cycle"] != "bundle"
                or result["buy"] != result["sell"]
            ):
                continue
            t = result["at"]
        key = (t, result["better"], result["buy"])
        original[key] = (result, record["clocks"])
    return original, digest(p)


def run(work, root, extra, days, capital, method):
    starts = periods(days, capital, method)
    token = digest(work / "tape/manifest.json")
    models, proofs = cycle.load_models(root, extra, token)
    exchange = Exchange(Tape(Market(work / "tape")), Tape(Market(work / "fwd-a")))
    old, reference = prior(root, extra, capital, method, days)
    expected = len(starts) * len(STANDARD)
    if reference and len(old) != expected:
        raise ValueError("Missing controls")
    active = {}
    output = []
    checked = twins = 0
    inputs = {}
    for t in range(starts[0], starts[-1] + DAY * days + cycle.GAP, cycle.GAP):
        if t in starts:
            for share in STANDARD:
                for treatment in TREATMENTS:
                    setting = Setting(share.better, share.buy, share.sell, treatment)
                    case = cycle.Case(t, setting, method, "control" if days == 14 else "bundle")
                    active[case] = cycle.Cycle(capital, case)
        original = {}
        for case, account in list(active.items()):
            result = account.advance(exchange, t)
            if result is None:
                continue
            s = case.scenario
            key = (case.at, s.better, s.buy)
            records = (result, account.bank.log)
            if s.treatment == "original":
                if reference:
                    expected_row, history = old.pop(key)
                    if (
                        expected_row != json.loads(json.dumps(result))
                        or history != account.bank.log
                    ):
                        raise ValueError("Changed benchmark", key)
                    checked += 1
                original[key] = records
            if s.better == s.buy and s.treatment in ("cautious", "whole"):
                if original[key] != records:
                    raise ValueError("Equal-rate treatments should be identical", key)
                twins += 1
            output.append(
                dict(
                    at=case.at,
                    better=s.better,
                    equal=s.buy,
                    treatment=s.treatment,
                    result=result,
                    orders=account.bank.log,
                )
            )
            del active[case]
        if not active:
            continue
        offers, inputs[t] = cycle.charts_at(root, extra, t, token)
        boards = cycle.boards(offers, active, t, models)
        for case, account in active.items():
            account.place(boards[case])
        if t % DAY == 20 * HOUR:
            print(t, len(active), len(output), checked, twins, flush=True)
    if active or old or len(output) != expected * len(TREATMENTS) or twins != len(starts) * 6:
        raise ValueError("Incomplete simulation")
    return dict(
        days=days,
        capital=capital,
        method=method,
        records=output,
        verified=checked,
        equal_controls=twins,
        sources=dict(
            models=proofs,
            first=token,
            last=digest(work / "fwd-a/manifest.json"),
            charts=inputs,
            control=reference,
            code={k: digest(Path(__file__).with_name(k)) for k in ("settlement.py", "replay.py")},
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "root", "extra", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("days", type=int)
    parser.add_argument("capital", type=int)
    parser.add_argument("method", choices=METHODS)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output")
    data = run(args.work, args.root, args.extra, args.days, args.capital, args.method)
    write_json(args.out, data)
    print(
        "Accounts",
        len(data["records"]),
        "original",
        data["verified"],
        "equal",
        data["equal_controls"],
        digest(args.out),
    )


if __name__ == "__main__":
    main()
