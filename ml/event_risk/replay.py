"""Dated case study on the fixed October resale ranker, including reconstructed history."""

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from ml.event_risk import rules, signals
from ml.merchant import replay
from ml.resale import model
from ml.roundtrip import grade, managed
from ml.roundtrip.market import DAY, EPOCH, STEP, Market, digest, midnight
from ml.roundtrip.quotes import path_for, read_day
from ml.roundtrip.score import check_pair

START = midnight("2026-10-15")
STOP = midnight("2026-11-11")
MONDAY = midnight("2026-10-19")
LAST = MONDAY + 49 * DAY
CAPITAL, SLOTS = 100_000_000, 8
ARMS = ("native", "frequency", "repriced")
FILLS = ("0.5", "1.0")


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def period(label):
    if label == "main":
        return START, STOP, rules.RAID, rules.MAIN
    if label in {f"week{n}" for n in range(7)}:
        n = int(label[-1])
        first = MONDAY + 7 * n * DAY
        return first, first + 7 * DAY, rules.RAID + timedelta(weeks=n), rules.WEEK
    raise ValueError(f"Unknown period {label}")


def assets(market, folder):
    base = load(folder / "queue.json")
    fit = load(folder / "repriced.json")
    model.validate(fit)
    if (
        base["fit"]["cutoff"] != START
        or base["fit"]["last_receipt"] >= START
        or fit["fit"]["cutoff"] != START
        or base["sources"] != fit["sources"]
        or fit["sources"]["market"] != digest(market / "manifest.json")
        or not 0 < EPOCH <= load(market / "manifest.json")["start"] < START
    ):
        raise ValueError("Check the dated October fitted model and market")
    freq = {int(i): v for i, v in base["frequency"].items()}
    if 0 not in freq or not all(0 <= p <= 1 for p in freq.values()):
        raise ValueError("Invalid reference probabilities")
    cfg = {
        "market": fit["sources"]["market"],
        "model": digest(folder / "repriced.json"),
        "capital": CAPITAL,
        "slots": SLOTS,
    }
    return cfg, freq, {**fit, "variant": "repriced"}


def quotes_for(day, folders, market_sha):
    paths = [path_for(f, day) for f in folders if path_for(f, day).exists()]
    if len(paths) != 1 or load(paths[0].parent / "quotes.json") != {
        "market": market_sha,
        "stride": STEP,
    }:
        raise ValueError(f"Supply a unique five-minute quote panel on {day}")
    return paths[0]


def score(market, frame, estimator):
    pieces = []
    for _, batch in frame.groupby(frame.ts // 7200, sort=True):
        table = model.options(market, batch, estimator, CAPITAL, SLOTS)
        if not table.empty:
            pieces.append(table.rename(columns={"priority": "repriced"}))
    if not pieces:
        raise ValueError("No scoring opportunities all day")
    return pd.concat(pieces, ignore_index=True)


def prepare(tape, folder, folders, start, stop, coarse=None):
    """Keep provenance checks for both reconstructed and observed panels."""
    if not START <= start < stop <= LAST or start % DAY or stop % DAY:
        raise ValueError("Use full days in the study period")
    cfg, _, estimator = assets(tape, folder)
    market = Market(tape)
    (folder / "scores").mkdir(exist_ok=True)
    for day in range(start, stop, DAY):
        source = quotes_for(day, folders, cfg["market"])
        target = path_for(folder / "scores", day)
        if not target.with_suffix(".json").exists():
            frame = read_day(source, day, STEP)
            if coarse is not None and path_for(coarse, day).exists():
                reference = read_day(path_for(coarse, day), day, 1800)
                pd.testing.assert_frame_equal(
                    reference.reset_index(drop=True),
                    frame.loc[frame.ts % 1800 == 30].reset_index(drop=True),
                    check_exact=True,
                )
            table = score(market, frame, estimator)
            tmp = target.with_suffix(".partial")
            table.to_parquet(tmp, index=False)
            tmp.replace(target)
            save(
                target.with_suffix(".json"),
                {**cfg, "quotes": digest(source), "scores": digest(target)},
            )
            print(target.name, len(frame), len(table), flush=True)
        check_pair(source, target, cfg)


def build_signals(tape, folder):
    market = Market(tape)
    result = signals.compute(market, START, LAST)
    result["market"] = digest(tape / "manifest.json")
    result["code"] = digest(Path(signals.__file__))
    save(folder / "signals.json", result)


def accounts(market, stop, launch, modes, evidence, arms=ARMS):
    first = {int(key): v for key, v in evidence["first"].items()}
    alerts = frozenset(evidence["alerts"])
    factory = managed.wrapper(market, stop)
    cls = rules.guarded(factory.keywords["live"].Account)
    books = {}
    for fill in FILLS:
        for mode in modes:
            for arm in arms:
                book = factory(CAPITAL, SLOTS, fill)
                # Only this wallet receives the mixin. Other jobs keep the exact scorer.
                book.account.__class__ = cls
                book.account.rule = rules.Rule(mode, launch=launch, first=first, alerts=alerts)
                books[(fill, mode), arm] = book
    return books


def finish(book, daily, market, stop):
    result = book.result(daily)
    result["closing_sale"] = grade.closing_sale(market, book, stop)
    result["control"] = rules.audit(book.account)
    if (
        result["gp"] != sum(result["daily_gp"])
        or result["gp"] != sum(result["by_item"].values())
        or result["gp"] != result["cash"] + result["escrow"] + result["marked"] - CAPITAL
        or result["control"]["placed"] != result["bids"]
        or not 0 <= result["occupied_s"] <= len(daily) * DAY * SLOTS
    ):
        raise ValueError("Inconsistent terminal, daily or order ledger")
    return result


def play(tape, folder, folders, label):
    """Never use reconstructed data for prospective claims. This is the named case study."""
    start, stop, launch, modes = period(label)
    cfg, frequency, _ = assets(tape, folder)
    market = Market(tape)
    evidence = load(folder / "signals.json")
    if (
        evidence["market"] != cfg["market"]
        or evidence["code"] != digest(Path(signals.__file__))
        or stop + 1800 > market.stop
        or start < EPOCH
    ):
        raise ValueError("Signals or market coverage mismatch")
    books = accounts(market, stop, launch, modes, evidence)
    history = {key: [] for key in books}
    panels = {}
    for day in range(start, stop, DAY):
        source = quotes_for(day, folders, cfg["market"])
        table = path_for(folder / "scores", day)
        check_pair(source, table, cfg)
        panels[source.stem] = digest(table.with_suffix(".json"))
        menus, offered = replay.group(
            read_day(source, day, STEP), pd.read_parquet(table), ("repriced",)
        )
        grade._run(books, market, menus, offered, day, day + DAY, stop, frequency)
        for key, book in books.items():
            state = book.equity(market, day + DAY + 30)
            history[key].append({**state, "drawdown": book.drawdown})
        print(label, source.name, len(books), flush=True)
    rows = []
    for ((fill, mode), arm), book in books.items():
        result = finish(book, history[(fill, mode), arm], market, stop)
        rows.append(dict(fill=fill, mode=mode, arm=arm, **result))
    return {
        **cfg,
        "queue": digest(folder / "queue.json"),
        "signals": digest(folder / "signals.json"),
        "rules": digest(Path(rules.__file__)),
        "replay": digest(Path(__file__)),
        "panels": panels,
        "label": label,
        "launch": launch.isoformat(),
        "start": datetime.fromtimestamp(start, UTC).date().isoformat(),
        "stop": datetime.fromtimestamp(stop, UTC).date().isoformat(),
        "reconstructed_until": market.meta["reconstruct_before"],
        "wallets": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=["signals", "score", "main", *(f"week{i}" for i in range(7))]
    )
    parser.add_argument("tape", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--quotes", type=Path, nargs="+")
    parser.add_argument("--coarse", type=Path)
    parser.add_argument("--start", type=midnight, default=START)
    parser.add_argument("--stop", type=midnight, default=LAST)
    args = parser.parse_args()
    if args.task == "signals":
        build_signals(args.tape, args.folder)
    elif not args.quotes:
        parser.error("Supply quote panels")
    elif args.task == "score":
        prepare(args.tape, args.folder, args.quotes, args.start, args.stop, args.coarse)
    else:
        result = play(args.tape, args.folder, args.quotes, args.task)
        save(args.folder / f"{args.task}.json", result)


if __name__ == "__main__":
    main()
