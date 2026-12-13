"""Rebuild every opportunity directly from the archived market and chart rows."""

import argparse
from pathlib import Path

from ml.checkin_cycle.audit import GAP, Raw, credit, require
from ml.checkin_fraction.audit import Independent
from ml.checkin_headroom.panel import CASES, STOP, TIMES, filename, load
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import digest


def compare(reader, key, panels):
    setting = CASES[key]
    count = events = 0
    for t in TIMES:
        source = reader.raw
        menu = source.menu(t)
        require(panels[t].keys() == menu.keys(), "Different eligible items")
        for i, (family, limit, price, _, cap, depth) in menu.items():
            c = panels[t][i]
            require(
                price == source.prices(t, i)[0]
                and (c.bid, c.family) == (price, family)
                and cap == min(limit, depth // 10),
                "Different price, family or depth",
            )
            bought = reader.available(
                t, i, price, limit, setting.treatment, setting.better, setting.buy
            )
            left = min(bought, 3 * limit if cap == limit else cap, depth // 10)
            require(left == c.capacity, "Incorrect successful bid size")
            ask = 0
            actual = []
            for posted in range(t + GAP, STOP, GAP):
                if not left:
                    break
                ask = source.prices(posted, i)[1] or ask
                if ask:
                    available = reader.available(
                        posted, i, ask, 0, setting.treatment, setting.better, setting.sell
                    )
                    n = min(available, left)
                    if n:
                        actual.append((posted + GAP, n, credit(i, ask) - price))
                        left -= n
            require(
                actual == [(z.end, z.qty, z.margin) for z in c.sales], "Different sales or gain"
            )
            events += len(actual)
            count += 1
    return dict(curves=count, sales=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("keys", nargs="+", choices=CASES)
    args = parser.parse_args()
    reader = Independent(Raw(args.work, args.root, args.extra))
    for key in args.keys:
        panels, _ = load(args.folder, key)
        result = compare(reader, key, panels)
        out = args.folder / f"valid-{key}.json"
        data = dict(
            **result, source=digest(filename(args.folder, key)), code=digest(Path(__file__))
        )
        if out.exists():
            import json

            require(json.loads(out.read_bytes()) == data, "Profile check changed")
        else:
            write_json(out, data)
        print(key, result, flush=True)


if __name__ == "__main__":
    main()
