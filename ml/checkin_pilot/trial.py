"""Feed isolated events into the real first-ten measurement without any account access."""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from ge_advisor import checkin_trial, db, ge_events
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, HOUR, digest

WINDOW = 12 * HOUR


def events(start, end, position, slot, buy, item, price, qty, n):
    """Use ordered synthetic timestamps strictly inside the respective windows."""
    side = "buy" if buy else "sell"
    active = "BUYING" if buy else "SELLING"
    closed = (
        ("BOUGHT" if buy else "SOLD")
        if n == qty
        else ("CANCELLED_BUY" if buy else "CANCELLED_SELL")
    )

    def event(t, kind, done, state, **extra):
        return dict(
            t=t * 1000,
            type=kind,
            slot=slot,
            itemId=item,
            side=side,
            state=state,
            price=price,
            total=qty,
            done=done,
            spent=done * price,
            **extra,
        )

    yield event(start + 30 + position, "placed", 0, active)
    if n:
        yield event(end - 120, "fill", n, active, qty=n, gp=n * price)
    yield event(end - 90, "completed" if n == qty else "cancelled", n, closed)
    yield event(end - 60, "cleared", n, active)


def sequence(entries, clocks, stop, reverse):
    """Include all intermediate listings, even after the time limit on an earlier bid.

    The real ledger links each sale to the earliest unclosed lot. Omitting a later
    completion of a partial sale would silently assign the next lot's proceeds to it.
    """
    groups = defaultdict(list)
    for e in entries:
        groups[e["at"]].append((e["item"], e["bid"], e["requested"]))
    timeline = []
    active = [clock for clock in clocks if clock["t"] <= stop]
    if not active or active[-1]["t"] != stop:
        raise ValueError("Missing second return")
    for clock, following in zip(active, active[1:], strict=False):
        at = clock["t"]
        end = following["t"]
        fills = dict(following["fills"])
        if end != at + WINDOW or len(fills) != len(clock["orders"]) or len(fills) > 8:
            raise ValueError("Wrong offer count or timing")
        orders = clock["orders"][::-1] if reverse else clock["orders"]
        for pos, (family, item, bid, _, qty, opened, ask, _) in enumerate(orders):
            if opened != at:
                raise ValueError("An ongoing bid survived a regular visit")
            n = fills[family]
            if ask == 0:
                if n:
                    raise ValueError("Unpriced holding sold")
                continue
            buying = ask is None
            timeline.extend(events(at, end, pos, pos, buying, item, bid if buying else ask, qty, n))
    return groups, sorted(timeline, key=lambda e: e["t"])


def check(template, expected, clocks, reverse):
    entries = expected["entries"]
    if not entries or any(e["sold"] is None for e in entries):
        raise ValueError("This verification requires complete windows")
    first, stop = clocks[0]["t"], max(e["at"] for e in entries) + DAY
    groups, stream = sequence(entries, clocks, stop, reverse)
    offset = 0
    steps = 0
    with closing(db.connect(":memory:")) as conn:
        template.backup(conn)
        db.upsert_items(
            conn,
            [(i, "Test item", True, 1, None, None, None) for i in {e["itemId"] for e in stream}],
            first - 1,
        )
        for t in range(first, stop + 1, WINDOW):
            now = t + 10
            login = dict(t=(t + 2) * 1000, type="login")
            sent = [e for e in stream if e["t"] <= now * 1000] + [login]
            stream = stream[len(sent) - 1 :]
            end = offset + 100 * len(sent)
            signal = ge_events.save(
                conn,
                dict(
                    events=sent,
                    anchor="ab" * 32,
                    eof=True,
                    read_at=now * 1000,
                    skipped=0,
                    to=end,
                    **{"from": offset},
                ),
                now,
            )
            if signal["dropped"] or signal["inserted"] != len(sent) or not ge_events.active(conn):
                raise ValueError("Synthetic event did not reach the measurement")
            offset = end
            view = checkin_trial.view(conn, now)
            known = [e for e in entries if e["at"] + DAY <= t]
            if (
                view["count"] != len(known)
                or view["requested"] != sum(e["requested"] for e in known)
                or view["sold"] != sum(e["sold"] for e in known)
                or view["unclear"]
                or view["decided"] != (len(known) == 10)
                or view["step_down"] != (expected["step_down"] and t >= expected["at"])
            ):
                raise ValueError(
                    "Live decision differs at visit",
                    t,
                    len(known),
                    view["count"],
                    view["sold"],
                    view["step_down"],
                )
            if t in groups and not checkin_trial.save(
                conn, now, now + 170, t + DAY, groups[t], view["version"]
            ):
                raise ValueError("Could not save an eligible synthetic plan")
            steps += 1
        if (
            stream
            or (expected["at"] is not None and stop != expected["at"])
            or view["profit"] != expected["profit"]
        ):
            raise ValueError("Unreconciled events, profit or decision time")
        for actual, entry in zip(view["rows"], entries, strict=True):
            if (actual["qty"], actual["bought"], actual["sold"], actual["deadline"]) != (
                entry["requested"],
                entry["bought"],
                entry["sold"],
                entry["at"] + DAY,
            ):
                raise ValueError("Individual measured bid differs")
    return steps, offset // 100


def verify(inputs, output):
    totals = Counter()
    refs = {}
    with closing(db.connect(":memory:")) as base:
        db.migrate(base)
        for path in inputs:
            refs[path.name] = digest(path)
            raw = json.loads(path.read_bytes())

            def key(row):
                return tuple(row[k] for k in ("start", "mode", "better", "buy", "sell"))

            clocks = {key(r): r["clocks"] for r in raw["records"]}
            for row in raw["rows"]:
                expected = row["observed"]
                if not expected:
                    continue
                steps, cur = check(base, expected, clocks[key(row)], row["mode"] == "reverse")
                totals["tests"] += 1
                totals["switches"] += int(expected["step_down"])
                totals["checks"] += steps
                totals["events"] += cur
                totals["orders"] += len(expected["entries"])
            print(path.name, dict(totals), flush=True)
    write_json(
        output,
        dict(
            checks=totals,
            inputs=refs,
            tracker=digest(Path(checkin_trial.__file__)),
            events=digest(Path(ge_events.__file__)),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    if args.output.exists() or len({p.name for p in args.inputs}) != len(args.inputs):
        parser.error("Use a new receipt path and uniquely named input files")
    verify(args.inputs, args.output)


if __name__ == "__main__":
    main()
