"""Verify the two Check-ins decisions using only published orders and market observations."""

import hashlib
import json
import sqlite3
import statistics
from collections import defaultdict
from contextlib import closing
from pathlib import Path

CAPITAL = 28_000_000
HOUR = 3600
STEP = 300
SHARES = {(100, n) for n in (0, 10, 22, 50, 100)} | {(20, 20), (200, 200)}
PRIMARY = "agreement.spare"
LABELS = {f"{a}.{s}" for a in ("agreement", "learned", "rule") for s in ("single", "spare")}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def net(price, exempt):
    return price if exempt else price - min(price // 50, 5_000_000)


def receipt(path, proof, at):
    """Check all six funded boards, including the terms shared by the two sizes."""
    check(proof["digest"] == digest(path), "Original receipt changed")
    doc = read(path)
    window = doc["hours"]
    check(at == window["at"] and window["deadline"] == at + HOUR * window["buy"], "Clock")
    check(at <= doc["market"]["at"] <= proof["issued"] < at + STEP, "Late issue")
    check(set(doc["boards"]) == LABELS, "Incomplete receipt")
    for label, orders in doc["boards"].items():
        simple = doc["boards"][label.split(".")[0] + ".single"]
        check(len(orders) == len({o["family"] for o in orders}) <= 8, "Buy-limit families")
        check(sum(o["cost"] for o in orders) <= CAPITAL, "Overfunded board")
        for one, order in zip(simple, orders, strict=True):
            check(one["lot"] == one["qty"] <= one["limit"], "Single purchase limit")
            for key in ("item", "name", "family", "price", "ask", "lot", "limit", "exempt"):
                check(one[key] == order[key], "Order changed between sizes")
            check(0 < one["qty"] <= order["qty"] <= order["limit"] * (window["buy"] // 4), "Size")
            check(order["qty"] == one["qty"] or one["qty"] == one["limit"], "Scaled partial lot")
            check(0 < order["cost"] == order["qty"] * order["price"] <= CAPITAL // 4, "Cost")
            check(net(order["ask"], order["exempt"]) > order["price"], "Nonpositive spread")
    return doc


def extract(database, info, end, items):
    """Export a small market-only extract. The source must be a closed SQLite backup."""
    source = Path(database).resolve()
    check(info["sha256"] == digest(source), "Wrong market archive")
    check(end < info["at"] < end + HOUR, "Archive outside visit")
    past = end - 24 * HOUR
    with closing(sqlite3.connect(source.as_uri() + "?immutable=1&mode=ro", uri=True)) as conn:
        receipts = conn.execute(
            """SELECT ts,fetched_at,n_items FROM fetch_log
               WHERE endpoint='5m' AND http_status=200 AND n_items>0
               AND ts>=? AND ts<? AND fetched_at<? ORDER BY ts""",
            (past - 24 * STEP, end, info["at"]),
        ).fetchall()
        bars = conn.execute(
            """SELECT item_id,ts,avg_low,low_vol,avg_high,high_vol FROM bucket_5m
               WHERE ts>=? AND ts<? AND item_id IN (SELECT value FROM json_each(?))
               ORDER BY item_id,ts""",
            (past, end, json.dumps(sorted(set(items)))),
        ).fetchall()
    return dict(archive=info, end=end, receipts=receipts, bars=bars)


def hourly_extract(database, record, prior=None):
    """Keep the original hourly receipt counts and just the prices used for quoting."""
    source = Path(database).resolve()
    info = record["market"]
    check(info["sha256"] == digest(source), "Wrong quote archive")
    stop = record["hours"]["at"]
    check(stop < info["at"] < stop + STEP, "Archive outside visit")
    sample = [record] if prior is None else [record, prior]
    ids = {o["item"] for d in sample for b in d["boards"].values() for o in b}
    with closing(sqlite3.connect(source.as_uri() + "?immutable=1&mode=ro", uri=True)) as conn:
        receipts = conn.execute(
            """SELECT ts,fetched_at,n_items FROM fetch_log
               WHERE endpoint='1h' AND http_status=200 AND n_items>0
               AND ts>=? AND ts<? AND fetched_at<? ORDER BY ts""",
            (stop - 18 * 24 * HOUR, stop, info["at"]),
        ).fetchall()
        bars = conn.execute(
            """SELECT item_id,ts,avg_low,low_vol,avg_high,high_vol FROM bucket_1h
               WHERE ts>=? AND ts<? AND item_id IN (SELECT value FROM json_each(?))
               ORDER BY item_id,ts""",
            (stop - 24 * HOUR, stop, json.dumps(sorted(ids))),
        ).fetchall()
    return dict(archive=info, end=stop, receipts=receipts, bars=bars)


def supported(observations, step=STEP):
    """Reconstruct the trailing item-count screen at the time each receipt appeared."""
    result = {}
    for t, stamp, count in observations:
        if t % step or stamp < t + step or count <= 0:
            continue
        previous = [
            result[u][1]
            for u in range(t - 24 * step, t, step)
            if u in result and result[u][0] <= stamp
        ]
        trailing = []
        for n in previous:
            if len(trailing) < 3 or 2 * n >= statistics.median(trailing[-12:]):
                trailing.append(n)
        if len(trailing) < 3 or 2 * count >= statistics.median(trailing[-12:]):
            result[t] = stamp, count
    return result


def quartiles(bars, exempt):
    """Verify both integer order statistics. Lower an ask only at equal after-tax value."""
    lows = sorted(int(low) for low, lv, _, _ in bars if low and lv and int(low) > 0)
    highs = sorted(int(high) for _, _, high, hv in bars if high and hv and int(high) > 0)
    if min(len(lows), len(highs)) < 12:
        return 0, 0
    bid = lows[(len(lows) - 1) // 4]
    ask = highs[3 * (len(highs) - 1) // 4]
    if net(ask, exempt) == net(ask - 1, exempt):
        ask -= 1
    return bid, ask


def check_quotes(rows, record, prior=None):
    """Rebuild the order prices and the sale prices of earlier holdings independently."""
    end = rows["end"]
    check(rows["archive"] == record["market"] and end == record["hours"]["at"], "Quote tape")
    check(
        all(
            end - 18 * 24 * HOUR <= t < end and stamp < record["market"]["at"]
            for t, stamp, _ in rows["receipts"]
        ),
        "Information after decision",
    )
    clocks = supported(rows["receipts"], HOUR)
    check(sum(t >= end - 17 * 24 * HOUR for t in clocks) == record["hour_count"], "Chart count")
    seen = set()
    available = defaultdict(list)
    for item, t, low, lv, high, hv in rows["bars"]:
        check(end - 24 * HOUR <= t < end and (item, t) not in seen, "Repeated or stale price")
        seen.add((item, t))
        if t in clocks:
            available[item].append((low, lv, high, hv))
    for board in record["boards"].values():
        for order in board:
            pair = quartiles(available[order["item"]], order["exempt"])
            check(pair == (order["price"], order["ask"]), "Indicative price")
    sales = {}
    if prior is not None:
        for board in prior["boards"].values():
            for order in board:
                item = order["item"]
                sales[str(item)] = quartiles(available[item], order["exempt"])[1]
    check(sales == record["sales"], "Updated sale price")


class Window:
    """Keep mark availability separate from whether a bar can support a fill."""

    def __init__(self, rows, begin, end):
        check(rows["end"] == end and begin < end and begin % STEP == end % STEP == 0, "Window")
        check(end < rows["archive"]["at"] < end + HOUR, "Archive time")
        check(
            all(stamp < rows["archive"]["at"] for _, stamp, _ in rows["receipts"]),
            "Unavailable quote",
        )
        clocks = supported(rows["receipts"])
        expected = set(range(begin, end, STEP))
        missing = sorted(t for t in expected if t not in clocks or clocks[t][0] >= t + STEP + 30)
        valid = expected.difference(missing)
        self.support = dict(
            first=begin,
            stop=end,
            available=len(valid),
            expected=len(expected),
            missing=missing,
        )
        self.bids = defaultdict(list)
        self.asks = defaultdict(list)
        self.marks = {}
        previous = {}
        for item, t, low, lv, high, hv in rows["bars"]:
            check(end - 24 * HOUR <= t < end and previous.get(item, -1) < t, "Bar sequence")
            previous[item] = t
            if t in clocks and low and lv and clocks[t][0] < end + 120:
                self.marks[item] = int(low)
            if t in valid:
                if low and lv:
                    self.bids[item].append((t, low, lv))
                if high and hv:
                    self.asks[item].append((high, hv))

    def buy(self, order, rates):
        """Count whole units at each eligible clock. A capped order waits for its reset."""
        check(rates in SHARES, "Unknown participation setting")
        bid, limit = order["price"], order["limit"]
        open_units = order["qty"]
        windows = []
        credit = 0
        for t, price, volume in self.bids[order["item"]]:
            if price > bid or not open_units:
                continue
            fresh = not windows or t >= windows[-1][0] + STEP + 4 * HOUR
            available = limit if fresh else limit - windows[-1][1]
            if available == 0:
                continue
            credit += volume * rates[int(price == bid)]
            filled = min(open_units, available, credit // 1000)
            if filled:
                if fresh:
                    windows.append([t, 0])
                windows[-1][1] += filled
                open_units -= filled
                credit = credit % 1000 if filled < available else 0
        return order["qty"] - open_units, windows

    def sell(self, item, ask, qty, rates):
        check(rates in SHARES, "Unknown participation setting")
        if not ask:
            return 0
        volume = sum(n * rates[int(p == ask)] for p, n in self.asks[item] if p >= ask)
        return min(qty, volume // 1000)


def reconcile(orders, record, purchases, offers=None, sales=None):
    """Independently total the issued bids. Leave unlisted inventory outside profit."""
    rates = tuple(record["terms"])
    cash, stock, marked, realized = CAPITAL, 0, 0, 0
    for order, reported in zip(orders, record["history"], strict=True):
        item = order["item"]
        volume, tranches = purchases.buy(order, rates)
        ask = offers[str(item)] if offers is not None else None
        sold = sales.sell(item, ask, volume, rates) if sales else 0
        price, exempt = order["price"], order["exempt"]
        income = net(ask, exempt) * sold if sold else 0
        mark = min(price, net(sales.marks.get(item, 0), exempt)) if sales else None
        paid = volume * price
        check(
            reported
            == dict(
                item=item,
                bought=volume,
                orders=tranches,
                ask=ask,
                sold=sold,
                paid=paid,
                revenue=income,
                realized=income - sold * price,
                mark=mark,
            ),
            "Position does not reconcile",
        )
        cash += income - paid
        realized += income - sold * price
        stock += price * (volume - sold)
        marked += (mark or 0) * (volume - sold)
    check(cash >= 0 and cash + stock == CAPITAL + realized, "Unfunded account")
    check(record["cash"] == cash and record["stock"] == stock, "Cash or stock mismatch")
    check(record["marked"] == (marked if sales else None), "Unexpected inventory value")
    check(record["realized"] == (realized if sales else None), "Booked return")
    check(record["net"] == (cash + marked - CAPITAL if sales else None), "Marked return")
