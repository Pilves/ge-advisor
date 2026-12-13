"""Generate candidate sale labels only from completed visits before the training cutoff."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor.engine import checkins, visit_sizes
from ml.checkin_exit import book, execution
from ml.checkin_study import charts
from ml.checkin_study.tape import Tape
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import HOUR, Market, digest, midnight

START = midnight("2026-10-18")
CUTOFF = midnight("2026-11-18")
SEED = 28
MAX_POSITIONS = 350
SIZES = (7_200_000, 14_000_000, 28_000_000, 43_000_000, 100_000_000)
COLUMNS = ("t", "listing", "end", "position", "weight", "sold", "loss", *book.FEATURES)


def windows():
    requests = {x for k in ("twice", "lunch") for x in charts.schedule(START, CUTOFF, k)}
    return sorted((t, b, s) for t, b, s in requests if t + (b + s) * HOUR + charts.OFFSET < CUTOFF)


def supported(market):
    """Use only the clocks where the original entry and sale charts would be available."""
    keep = []
    missing = []
    for t, b, s in windows():
        issue = t + charts.OFFSET
        if market.meta["reconstruct_before"] <= issue <= min(market.catalogues):
            missing.append([t, b, s, "catalogue"])
            continue
        for name, at in (("buy", t), ("sell", t + b * HOUR)):
            last = market.hour.index(at)
            seen = market.hour.seen[last - 24 : last]
            ok = (seen > 0) & (seen < at + charts.OFFSET)
            if ok.sum() < 20 or not ok[-3:].any():
                missing.append([t, b, s, name])
                break
        else:
            keep.append((t, b, s))
    return keep, missing


def examples(tape, offers, t, b):
    """Sample before seeing sales. A purchased unit is mandatory for every price ladder."""
    end = t + b * HOUR
    rng = np.random.default_rng(t + SEED)
    by_capital = {cash: visit_sizes.capacities(offers, cash, b * HOUR, "spare") for cash in SIZES}
    result = []
    for i in rng.permutation(len(offers)):
        o = offers[i]
        cash = SIZES[int(rng.integers(len(SIZES)))]
        regular = min(cash // 4 // o.bid, o.limit_qty)
        if not regular:
            continue
        _, maximum = by_capital[cash][o.item_id, o.recipe]
        large = maximum if regular == o.limit else regular
        small = min(regular, max(1, cash // 8 // o.bid))
        path = execution.purchase_path(*execution.rows_for(tape, t, end, o.item_id), o.bid)
        if not path:
            continue
        other = (execution.SLOW, execution.FAST, execution.CROWDED)[int(rng.integers(3))]
        first = min(large, execution.supply(path, o.limit, execution.MAIN))
        second = min(small, execution.supply(path, o.limit, other))
        for qty in sorted({first, second} - {0}):
            result.append((o, qty))
    if len(result) > MAX_POSITIONS:
        selected = sorted(rng.choice(len(result), size=MAX_POSITIONS, replace=False))
        return [result[i] for i in selected]
    return result


def build_one(tape, offers, t, b, s):
    listing = t + b * HOUR
    close = listing + s * HOUR
    last = close + charts.OFFSET
    if t < START or last >= CUTOFF:
        raise ValueError("Outcome beyond cutoff")
    records = []
    latest = positions = 0
    for offer, qty in examples(tape, offers, t, b):
        item = offer.item_id
        existing = tape.prices(listing, item)
        bars, seen = book.readings(tape.market, listing, item, listing + charts.OFFSET)
        panel = book.make(
            bars,
            base=existing.get(book.BASE),
            middle=existing.get("middle"),
            hours=s,
            hour=listing // HOUR % 24,
            bid=offer.bid,
            qty=qty,
            exempt=offer.exempt,
        )
        if panel is None:
            continue
        latest = max(seen, latest)
        if seen >= listing + charts.OFFSET:
            raise ValueError("Listing includes future prices")
        # From this line onward, the remaining data are outcomes, never inputs.
        volumes = execution.interest(*execution.rows_for(tape, listing, close, item), panel.prices)
        mark = tape.mark(close, item)
        sold, loss = execution.targets(volumes, qty, offer.bid, mark)
        if not positions:
            for n, ask in enumerate(panel.prices):
                direct = tape.volume(listing, close, item, ask, False, False)
                strict = tape.volume(listing, close, item, ask, False, True)
                if (strict, direct - strict) != (volumes[0][n], volumes[1][n]):
                    raise ValueError("Two sale-volume methods disagree")
        positions += 1
        weight = 1 / len(panel.prices)
        for q, damage, x in zip(sold, loss, panel.features, strict=True):
            records.append((t, listing, last, positions, weight, q, damage, *x))
    if not positions or not latest:
        raise ValueError("Empty listing sample")
    return pd.DataFrame.from_records(records, columns=COLUMNS), dict(
        latest=latest, positions=positions, rows=len(records), listing=listing, end=last
    )


def proof(market):
    from ml.checkin_study import tape
    from ml.roundtrip import wallet

    return dict(
        tape=digest(market / "manifest.json"),
        code={
            Path(path).name: digest(Path(path))
            for path in (
                checkins.__file__,
                visit_sizes.__file__,
                charts.__file__,
                book.__file__,
                execution.__file__,
                tape.__file__,
                wallet.__file__,
                __file__,
            )
        },
    )


def build(market, folder, chart_dir, *, index=0, parts=1, first=False):
    if not 0 <= index < parts:
        raise ValueError("Invalid split")
    folder.mkdir(parents=True, exist_ok=True)
    tape = Tape(Market(market))
    expected = proof(market)
    requests, missing = supported(tape.market)
    print("Unavailable charts", missing, flush=True)
    for t, b, s in requests[index::parts]:
        source, meta = charts.chart_files(chart_dir, t, b, s)
        input_data = json.loads(meta.read_bytes())
        clock = input_data["clock"]
        if (
            input_data["window"] != [t, b, s]
            or input_data["sha256"] != digest(source)
            or clock["at"] != t
            or not 0 < clock["last"] < t + charts.OFFSET
            or not 0 < clock["catalogue"] < CUTOFF
            or input_data["proof"]
            != dict(
                engine=expected["code"]["checkins.py"],
                source=expected["code"]["charts.py"],
                tape=expected["tape"],
            )
        ):
            raise ValueError("Unexpected order source")
        target = folder / source.name
        receipt = target.with_suffix(".json")
        trace = dict(**expected, source=digest(meta), window=[t, b, s], clock=clock)
        if receipt.exists():
            saved = json.loads(receipt.read_bytes())
            if saved["inputs"] != trace or saved["sha256"] != digest(target):
                raise ValueError("Dataset changed")
        else:
            offers = [o for o in charts.load(source) if o.recipe == book.BASE]
            rows, stats = build_one(tape, offers, t, b, s)
            temp = target.with_suffix(".tmp")
            rows.to_parquet(temp, index=False)
            temp.replace(target)
            saved = dict(stats=stats, inputs=trace, sha256=digest(target))
            write_json(receipt, saved)
        print(source.name, saved["stats"]["positions"], saved["stats"]["rows"], flush=True)
        if first:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("market", "folder", "charts"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--first", action="store_true")
    args = parser.parse_args()
    build(
        args.market, args.folder, args.charts, index=args.part, parts=args.parts, first=args.first
    )


if __name__ == "__main__":
    main()
