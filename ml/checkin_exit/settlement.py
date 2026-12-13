"""Reconcile price-only alternatives without revisiting the listing decision."""

from collections import Counter

from ml.checkin_exit import book, execution, paired
from ml.roundtrip.market import HOUR, STEP


def grade(decision, sales, rate, policy, *, initial=28_000_000):
    if (
        policy not in book.PROFILES
        or not isinstance(rate, execution.Share)
        or decision["first"] != decision["t"] + STEP
        or decision["end"] != decision["t"] + HOUR * decision["hours"]
        or sales.begin != decision["first"]
        or sales.end != decision["end"]
    ):
        raise ValueError("Check pricing and sale windows")
    totals = Counter(dict(cost=0, stock=0, marked=0, revenue=0, gp=0, realized=0, markdown=0))
    rows = []
    items = set()
    for issued in decision["positions"]:
        if issued["rate"] != rate.key:
            continue
        item = issued["item"]
        qty = issued["bought"]
        bid = issued["bid"]
        ask = issued["choices"][policy]
        if (
            item in items
            or not 0 <= qty <= issued["qty"]
            or not bid > 0
            or ask < 0
            or (not qty and ask)
            or set(issued["choices"]) != set(book.PROFILES)
            or issued["latest"] >= decision["t"] + 120
        ):
            raise ValueError("Inconsistent original order or position")
        items.add(item)
        mark = sales.mark(item)
        available = sales.sell(item, ask, qty, (rate.better, rate.equal))
        if not 0 <= available <= qty or mark < 0 or (not ask and available):
            raise ValueError("Invalid sale or valuation")
        result = paired.score_position(qty, bid, item, ask, available, mark)
        left = qty - result["sold"]
        row = dict(
            item=item,
            bid=bid,
            bought=qty,
            cost=qty * bid,
            stock=left * bid,
            marked=left * min(mark, bid),
            revenue=result["realized"] + result["sold"] * bid,
            **result,
        )
        totals.update({k: row[k] for k in totals})
        rows.append(row)
    cash = initial - totals["cost"] + totals["revenue"]
    if (
        not 0 < len(items) <= 8
        or totals["cost"] > initial
        or cash + totals["stock"] != initial + totals["realized"]
        or cash + totals["marked"] != initial + totals["gp"]
        or totals["markdown"] != totals["stock"] - totals["marked"]
    ):
        raise ValueError("Unreconciled price comparison")
    return dict(policy=policy, rate=rate.key, cash=cash, rows=rows, **totals)
