"""Measure the effect of slower placement, a single opening board and revised prices."""

import argparse
from pathlib import Path

from ml import bid_replay
from ml.merchant import forward
from ml.roundtrip import grade, managed, wallet
from ml.roundtrip.market import DAY, STEP, Market, digest, midnight
from ml.selloff_trial import seal

POLICIES = (*bid_replay.ARMS, "charts")
OFFSETS = (30, 153, 221)


class Delayed(managed.Managed):
    """Reserve cash at decision time, then shift only the arrival of newly placed bids."""

    def __init__(self, capital, slots, capture, *, delay, **options):
        if not 30 <= delay < STEP:
            raise ValueError("Placement must follow the screen in the same interval")
        self.offset = delay
        super().__init__(capital, slots, capture, **options)

    def place(self, ts, orders):
        if ts % STEP != 30:
            raise ValueError("Expected a second-30 screen")
        previous = set(self.account.open)
        super().place(ts, orders)
        new = set(self.account.open) - previous
        if len(new) != len(orders):
            raise ValueError("An offered bid did not enter the book")
        for slot in new:
            ticket = self.account.open[slot]
            if not (
                ticket.ts == ticket.buy_at == ts
                and ts - 30 == ticket.bar0 == ticket.next_bar == ticket.buy_from
            ):
                raise ValueError("Unexpected reservation clock")
            ticket.buy_at = ticket.bar0 + self.offset


def exposure(account, market, stop):
    """Return one row per paper bid, including no-fill attempts and unsold units."""
    for order in [*account.closed, *account.open.values()]:
        mark = wallet.mark_price(market, stop + 30, order.item_id) if order.held else 0
        value = min(order.held_cost, order.held * mark)
        yield dict(
            at=order.ts,
            item_id=order.item_id,
            bid=order.bid,
            ask=order.ask,
            qty=order.qty,
            raised=order.raises > 0,
            raised_units=order.raised_bought,
            final_bid=order.buy_price,
            bought=order.bought,
            sold=order.sold,
            spent=order.spent,
            proceeds=order.proceeds,
            marked=value,
            gp=order.proceeds - order.spent + value,
            minutes=((order.done_at or stop) - order.ts) // 60,
            relists=len(order.relists),
        )


def run(archive, quotes, actions, start, stop, capital, kind):
    market = Market(archive)
    models, assets = forward.bundled()
    signature = digest(archive / "manifest.json")
    if (
        start < market.meta["reconstruct_before"]
        or stop > market.stop
        or stop <= start
        or start % DAY
        or stop % DAY
        or int(market.five.seen.max()) < stop
        or kind not in ("sessions", "continuous", "risk")
    ):
        raise ValueError("Choose complete UTC days with supported outcomes")
    if start < max(models[0]["fit"]["cutoff"], models[1]["cutoff"]):
        raise ValueError("Use dates after the bundled models")
    make = managed.wrapper(market, stop)
    if make.func is not managed.Managed or make.args:
        raise ValueError("Unexpected account adapter")
    options = make.keywords
    short = kind == "sessions"

    def initialize():
        if kind == "risk":
            modes = ("g0b", "0.5", "1.0") if capital == 100_000_000 else ("g0b",)
            return {(m, k): make(capital, 8, m) for m in modes for k in bid_replay.ARMS}, {}
        books = {
            (str(s), k): Delayed(capital, 8, "g0b", delay=s, **options)
            for s in OFFSETS
            for k in POLICIES
        }
        only = {("opening", k): make(capital, 8, "g0b") for k in POLICIES} if short else {}
        return books, only

    result = []
    books, single = initialize()
    width = grade.SESSION if short else DAY
    for at in range(start, stop, DAY):
        menus, scored = bid_replay.cached(quotes, actions, at, signature, assets, capital)
        for t in range(at, at + DAY, width):
            end = t + width
            if short:
                books, single = initialize()
            grade._run(books, market, menus, scored, t, end, end if short else stop, {})
            if single:
                first = {t + 30: menus[t + 30]} if t + 30 in menus else {}
                chosen = {t + 30: scored[t + 30]} if t + 30 in scored else {}
                grade._run(single, market, first, chosen, t, end, end, {})
            if not short and end < stop:
                continue
            for (method, k), w in {**books, **single}.items():
                row = grade.single_session(w, market, t if short else start, end)
                orders = list(exposure(w.account, market, end))
                if (
                    len(orders) != row["bids"]
                    or sum(o["gp"] for o in orders) != row["gp"]
                    or (method == "opening" and len(orders) > 8)
                ):
                    raise ValueError("Orders do not reconcile with the wallet")
                result.append(
                    dict(
                        start=t if short else start,
                        stop=end,
                        ranker=k,
                        method=method,
                        balance=row,
                        offers=orders,
                    )
                )
        print(at, flush=True)
    return dict(models=assets, archive=signature, kind=kind, capital=capital, results=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--start", type=midnight, default=midnight("2026-12-02"))
    parser.add_argument("--stop", type=midnight, default=midnight("2026-12-12"))
    parser.add_argument("--capital", type=int, default=100_000_000)
    parser.add_argument("--kind", choices=("sessions", "continuous", "risk"), required=True)
    args = parser.parse_args()
    result = run(
        args.archive, args.quotes, args.actions, args.start, args.stop, args.capital, args.kind
    )
    seal(args.out, result)


if __name__ == "__main__":
    main()
