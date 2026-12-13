"""Reissue every original board, verify sizing decisions and repeat order accounting."""

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import isotonic_regression

from ml.checkin_cycle.audit import GAP, Raw, credit, require
from ml.checkin_exit import funding
from ml.checkin_fraction.audit import Independent, confirm
from ml.checkin_headroom import panel
from ml.checkin_headroom.audit import short_trial
from ml.checkin_pilot.replay import higher
from ml.checkin_queue.paths import Archive
from ml.checkin_resize import replay, selection
from ml.checkin_turnover import features, rank
from ml.checkin_turnover.audit import result
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, digest


def alternatives(reader, t, i, full):
    """Build the available sizes and margins from individual public prices and volumes."""
    source = reader.raw
    _, limit, bid, ask, _, _ = source.menu(t)[i]
    options = {limit}
    options.update((full * k + 7) // 8 for k in range(1, 9))
    curves = []
    for level in (100, 10):
        history = []
        for d in range(1, 15):
            date = t - d * DAY
            low, high = source.prices(date, i)
            price = source.prices(date + GAP, i)[1]
            take = reader.available(date, i, low if high else 0, limit, "original", 100, level)
            sell = reader.available(date + GAP, i, price, 0, "original", 100, level)
            history.append((take, sell))
        levels = sorted(s for _, s in history)
        options.update(levels[j] for j in (3, 6, 9))
        curves.append(history)
    sizes = sorted(n for n in options if 1 <= n <= full)
    buys = [[sum(min(n, b) for b, _ in h) for h in curves] for n in sizes]
    sales = [[sum(min(n, b, s) for b, s in h) for h in curves] for n in sizes]
    chance = [[sum(0 < min(n, b) <= s for b, s in h) / 14 for h in curves] for n in sizes]
    return sizes, buys, sales, chance, credit(i, ask) - bid


def best(spot, options, method):
    """Independent constrained least squares on the probability for each quantity."""
    slow = method == "slow"
    kind = "prior" if method == "frequency" else "forecast"
    p = np.asarray(options[kind])
    raw = p[:, 1] if slow else p.mean(axis=1)
    prob = isotonic_regression(raw, increasing=False).x
    reward = 2 if method == "double" else 1
    units = options["sold"] if method == "sold" else options["buy"]
    scores = []
    for j, q in enumerate(options["sizes"]):
        volume = units[j][1] * 2 if slow else sum(units[j])
        scores.append((8 * volume * options["margin"] + prob[j] * spot * reward, q))
    return max(scores)[1]


def ultimate(profile, full, stop, raw):
    """Check hindsight scores by enumerating the ends of each possible holding time."""
    stock = min(full, profile.capacity)
    if not stock:
        return full
    results = []
    profit = done = 0
    for lot in profile.sales:
        if lot.end > stop or done == stock:
            break
        take = min(lot.qty, stock - done)
        for n in {1, take}:
            gp = profit + lot.margin * n
            amount = full if done + n == stock else done + n
            results.append((Fraction(gp, lot.end - profile.start), amount))
        done += take
        profit += lot.margin * take
    if done < stock:
        loss = max(0, profile.bid - raw.mark(stop, profile.item))
        for n in {1, stock - done}:
            amount = full if done + n == stock else done + n
            results.append((Fraction(profit - loss * n, stop - profile.start), amount))
    return max(results)[1]


def used(profile, n, stop):
    left = min(n, profile.capacity)
    if not left:
        return 1
    for lot in profile.sales:
        if lot.end > stop:
            break
        left -= lot.qty
        if left <= 0:
            return (lot.end - profile.start) // GAP
    return (stop - profile.start) // GAP


def check_trace(reader, options, t, menu, archive, model):
    require(options["spot"] == reader.raw.bond(t)[0], "Unobserved slot price")
    out = {}
    keys = set()
    for i, full, row in options["options"]:
        require((i, full) not in out, "Repeated funded size")
        sizes, buys, sales, prior, margin = alternatives(reader, t, i, full)
        require(
            (row["sizes"], row["buy"], row["sold"], row["prior"], row["margin"])
            == (sizes, buys, sales, prior, margin),
            "Invalid capacity history or options",
        )
        out[i, full] = row
        keys.update((i, n) for n in sizes)
    stamp, _ = archive.early.catalogue(t + 120)
    selected = {i for i, _ in keys}
    if selected:
        history = features.Snapshot.create(
            archive, t, [o for o in menu if o.item_id in selected], stamp
        )
        scores = rank.predict(model, history, keys)
        for (i, _), row in out.items():
            require(
                [list(scores[i, n].probability) for n in row["sizes"]] == row["forecast"],
                "Changed completion prediction",
            )
    return out


def checks(data, signals, headroom, reader, inputs):
    exchange, menus, source, models = inputs
    archive = Archive(exchange.early.market, exchange.later.market)
    name = data["name"]
    capital, keys = replay.GRID[name]
    controls, receipt = replay.histories(signals, name, keys)
    model = rank.read(signals / "first.json")
    require(
        data["reference"] == receipt
        and data["sources"] == source
        and data["capital"] == capital
        and data["modeled"] == digest(signals / "first.json")
        and data["code"]
        == {k: digest(Path(replay.__file__).with_name(k)) for k in ("selection.py", "replay.py")},
        "Changed inputs",
    )
    curves = {}
    for key in keys:
        curves[key], proof = panel.load(headroom, key)
        require(
            data["proofs"][key] == digest(panel.filename(headroom, key)) and proof == source,
            "Unknown future volume",
        )
    want = {(key, t, method) for key, t in controls for method in selection.POLICIES}
    actions = defaultdict(list)
    totals = Counter()
    summary = []
    for item in data["records"]:
        key = item["key"]
        w = item["wallet"]
        r = w["result"]
        method = r["mode"]
        at = w["at"]
        want.remove((key, at, method))
        if method == "auto":
            require(w == controls.pop((key, at)), "Control changed")
            totals["controls"] += 1
        require(
            r["days"] == (10 if at == replay.LATE else 14)
            and (w["better"], w["equal"], w["treatment"])
            == (100, panel.CASES[key].buy, panel.CASES[key].treatment),
            "Wrong scenario",
        )
        if r["observed"]["count"] < 10:
            counts = confirm(reader, r["days"], capital, "all", short_trial(reader.raw, w))
        else:
            counts = confirm(reader, r["days"], capital, method, w)
        totals.update(counts)
        entry = result(key, capital, w, None)
        actions_per_time = defaultdict(list)
        for t, i, n in item["funded"]:
            actions_per_time[t].append((i, n))
        changes = reserved = altered = saved = waiting = relists = 0
        for tick in w["orders"]:
            t = tick["t"]
            requests = actions_per_time.pop(t, [])
            reduced = [(o[1], o[4]) for o in tick["orders"] if o[6] is None]
            require(len(reduced) == len(requests), "Slot count changed")
            gate = r["observed"]["step_down"] and t >= r["observed"]["at"]
            actions[t].append((tick, gate, requests, reduced, method, key, r["t"]))
            for (i, q), (j, n) in zip(requests, reduced, strict=True):
                require(i == j and 0 < n <= q, "Replacement bid")
                if q > n:
                    profile = curves[key][t][i]
                    changes += 1
                    reserved += (q - n) * profile.bid
                    altered += int(n < min(q, profile.capacity))
                    elapsed = used(profile, q, r["t"]) - used(profile, n, r["t"])
                    require(elapsed >= 0, "Smaller request took longer")
                    saved += elapsed
            relists += sum(o[6] is not None and o[7] >= 1 for o in tick["orders"])
            waiting += sum(o[6] is not None for o in tick["orders"])
        require(not actions_per_time and waiting == counts["sales"], "Invalid sale count")
        entry.update(
            reduced=changes, unreserved=reserved, affected=altered, earlier=saved, relisted=relists
        )
        summary.append(entry)
    require(not want and not controls and set(actions) == set(panel.TIMES), "Missing steps")
    for t, events in sorted(actions.items()):
        menu = menus[t]
        options = data["trace"][str(t)]
        records = check_trace(reader, options, t, menu, archive, model)
        board = funding.prepare(menu, {r[0]["capital"] for r in events}, 12, t, models["later"])
        high = higher(board)
        used_pairs = set()
        for tick, gate, requests, reduced, method, key, stop in events:
            locked = {v[0] for v in tick["orders"] if v[6] is not None}
            pool = high if gate else board
            bids = pool.choose(
                SimpleNamespace(cnt=Counter()),
                tick["capital"],
                tick["cash"],
                8 - len(locked),
                locked,
            )
            require(requests == [(x.item_id, x.qty) for x in bids], "Changed funding or ranking")
            for (i, q), (_, n) in zip(requests, reduced, strict=True):
                used_pairs.add((i, q))
                if method == "perfect":
                    expected = ultimate(curves[key][t][i], q, stop, reader.raw)
                elif method == "auto":
                    expected = q
                else:
                    expected = best(options["spot"], records[i, q], method)
                require(expected == n, "Wrong quantity or score")
        require(used_pairs == set(records), "Unused alternatives")
        totals["options"] += len(records)
        if t % DAY == 8 * 3600:
            print(t, len(events), len(records), flush=True)
    return dict(counts=dict(totals), rows=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "extra", "signals", "headroom", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("names", nargs="+", choices=replay.GRID)
    args = parser.parse_args()
    inputs = panel.inputs(args.work, args.root, args.extra)
    reader = Independent(Raw(args.work, args.root, args.extra))
    for name in args.names:
        file = args.folder / (name + ".json")
        d = checks(json.loads(file.read_bytes()), args.signals, args.headroom, reader, inputs)
        d.update(name=name, code=digest(Path(__file__)), source=digest(file))
        out = file.with_suffix(".audit.json")
        if out.exists():
            require(json.loads(out.read_bytes()) == d, "Different results")
        else:
            write_json(out, d)
        print(name, d["counts"], flush=True)


if __name__ == "__main__":
    main()
