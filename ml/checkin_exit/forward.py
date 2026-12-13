"""Price a paper board at a fixed morning cutoff from a local public market snapshot."""

from types import SimpleNamespace

import numpy as np

from ge_advisor import quality
from ml.checkin_exit import book, execution, pricing
from ml.checkin_study.charts import OFFSET
from ml.checkin_study.tape import Tape
from ml.roundtrip.market import BAR, DAY, HOUR, STEP, Grid, _collect, _populate
from ml.roundtrip.wallet import EXEMPT


def snapshot(path, items, t, captured):
    """Exclude any data later than the visit's clock even from a later archive."""
    if not items or t % HOUR or captured <= t:
        raise ValueError("An exact visit and a dated market snapshot are required")
    as_of = min(captured, t + OFFSET)
    seconds = (pricing.DAYS + 2) * DAY
    _, logs = _collect([path], t - seconds - 2 * quality.TRAILING_N * HOUR, t)
    index = {i: k for k, i in enumerate(sorted(set(items)))}

    def grid(period, span):
        g = Grid.recent(path, period, index, logs[period], as_of, span, defer=True)
        visible = (g.start + g.step * np.flatnonzero(g.seen)).tolist()
        g.bars = np.zeros((len(g.seen), len(index)), dtype=BAR)
        _populate(period, [path], index, logs[period], visible, g.start, g.bars, subset=True)
        if g.start + len(g.seen) * g.step != t or g.seen.max(initial=0) >= as_of:
            raise ValueError("Market information crossed the listing time")
        return g

    return Tape(SimpleNamespace(index=index, five=grid("5m", seconds), hour=grid("1h", DAY)))


def prices(tape, model, orders, *, start, t, hours, rates=execution.SETTINGS):
    """Simulate purchases of the already issued orders and price only real positive counts."""
    if (
        not 0 < len(orders) <= 8
        or len({o["family"] for o in orders}) != len(orders)
        or not 0 < t - start < DAY
        or start % STEP
        or t % HOUR
        or start - STEP < tape.market.five.start
    ):
        raise ValueError("Invalid paper orders or buy timing")
    pricing.validate(model)
    listing = pricing.Listings(tape, model, t, hours)
    first = tape.market.five.index(start)
    last = tape.market.five.index(t)
    seen = tape.market.five.seen[first:last]
    good = (seen > 0) & (seen < np.arange(start, t, STEP) + STEP + 30)
    priced = []
    for order in orders:
        i, bid, qty, limit = (order[k] for k in ("item", "price", "qty", "limit"))
        if (
            min(bid, qty, limit) < 1
            or order["exempt"] != (i in EXEMPT)
            or order["cost"] != bid * qty
            or qty > 3 * limit
        ):
            raise ValueError("Invalid order or tax status")
        rows = tape.market.five.bars[first:last, tape.market.index[i]]
        path = execution.purchase_path(rows, good, bid)
        for rate in rates:
            bought = min(qty, execution.supply(path, limit, rate))
            choice = listing.quote(i, bid, bought) if bought else None
            priced.append(
                dict(
                    rate=rate.key,
                    item=i,
                    bid=bid,
                    qty=qty,
                    bought=bought,
                    choices=choice.quotes if choice else dict.fromkeys(book.PROFILES, 0),
                    latest=choice.last if choice else 0,
                    fallback=choice.fallback if choice else False,
                )
            )
    return dict(
        start=start,
        t=t,
        hours=hours,
        first=t + STEP,
        end=t + hours * HOUR,
        valid=int(good.sum()),
        expected=len(seen),
        positions=priced,
        latest_hourly=int(tape.market.hour.seen.max(initial=0)),
        latest_five=int(tape.market.five.seen.max(initial=0)),
    )
