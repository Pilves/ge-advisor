"""Generate offline profiles for the fixed set of recorded check-in opportunities."""

import argparse
import json
from pathlib import Path

from ml.checkin_cycle import replay as cycle
from ml.checkin_fraction.replay import periods
from ml.checkin_fraction.settlement import Exchange, Setting
from ml.checkin_headroom.curves import Curve, Lot, curve
from ml.checkin_study.tape import Tape
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, Market, digest

STARTS = periods(14, cycle.MID, "auto")
HORIZON = 14 * DAY
STOP = STARTS[-1] + HORIZON
TIMES = range(STARTS[0], STOP, cycle.GAP)
CASES = {
    f"{kind}-{e}": Setting(100, e, e, kind)
    for kind, levels in (("original", (10, 0, 22, 100)), ("gradual", (10, 22)))
    for e in levels
}


def stakes(key):
    if key not in CASES:
        raise ValueError("Check scenario")
    return (cycle.MID, 7_200_000, 100_000_000) if key == "original-10" else (cycle.MID,)


def inputs(work, root, extra):
    token = digest(work / "tape/manifest.json")
    models, proofs = cycle.load_models(root, extra, token)
    exchange = Exchange(Tape(Market(work / "tape")), Tape(Market(work / "fwd-a")))
    source = dict(
        tape=token,
        later=digest(work / "fwd-a/manifest.json"),
        model=proofs["later"]["sha256"],
        charts={},
    )
    menus = {}
    for t in TIMES:
        menu, info = cycle.charts_at(root, extra, t, token)
        if not menu or info["projected"] or len({o.item_id for o in menu}) != len(menu):
            raise ValueError("Incomplete or reconstructed opportunities")
        source["charts"][str(t)] = info["proof"]
        menus[t] = menu
    return exchange, menus, source, models


def pack(c):
    return [
        c.start,
        c.item,
        c.family,
        c.bid,
        c.capacity,
        [[s.end, s.qty, s.margin] for s in c.sales],
    ]


def unpack(rows):
    panels = {t: {} for t in TIMES}
    for t, i, f, b, n, events in rows:
        if i in panels[t]:
            raise ValueError("Duplicate opportunity")
        panels[t][i] = Curve(t, i, f, b, n, tuple(Lot(*lot) for lot in events))
    return panels


def filename(folder, key):
    return folder / f"profiles-{key}.json"


def load(folder, key):
    data = json.loads(filename(folder, key).read_bytes())
    if data["key"] != key:
        raise ValueError("Wrong profile")
    return unpack(data["profiles"]), data["source"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("keys", nargs="+", choices=CASES)
    args = parser.parse_args()
    exchange, menus, source, _ = inputs(args.work, args.root, args.extra)
    for key in args.keys:
        out = filename(args.folder, key)
        if out.exists():
            parser.error("Choose an unused path")
        rows = [
            pack(curve(o, t, STOP, exchange, CASES[key]))
            for t, offers in menus.items()
            for o in offers
        ]
        write_json(out, dict(source=source, key=key, profiles=rows))
        print(key, len(rows), sum(len(x[-1]) for x in rows), digest(out), flush=True)


if __name__ == "__main__":
    main()
