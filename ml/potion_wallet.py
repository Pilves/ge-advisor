"""Fund the three predeclared potion sale-window policies on the archived native screen."""

import argparse
import bisect
import heapq
import math
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

from ge_advisor import reference_data, screener
from ge_advisor.engine import max_order
from ge_advisor.engine.model import Context
from ge_advisor.engine.tax import net_proceeds
from ml import potion_patience_labels as labels
from ml.potion_catalogue import finished_potion_ids
from ml.ranker_refit_build import write_json
from ml.selloff_execution import _records
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

START = 1796428800  # Dec 5 00:00 UTC
STOP = START + 2 * 86400
FINAL = STOP + labels.HORIZON
CAPITAL = 100_000_000
SLOTS = 8
ARMS = ("native_short", "reserved_short", "reserved_patient")


class Ticket(NamedTuple):
    ts: int
    item_id: int
    bid: int
    ask: int
    qty: int


class Leg(NamedTuple):
    when: int  # First integer second the venue event and its preceding receipts are available.
    venue: int
    action: str
    qty: int
    gp: int


def receipt_clock(start, end, receipts):
    width = labels.BUCKET_5M
    grid = range((start // width + 1) * width, end - width + 1, width)
    # Even absent item rows require an available bulk receipt.
    seen = [start - 1]
    for g in grid:
        seen.append(max(seen[-1], receipts[g], g + width))

    def visible(at):
        n = bisect.bisect_right(grid, at - width)
        return max(at, seen[n] + 1)

    return grid, visible


def legs(row, records, receipts, *, patient, exempt, bank_at_short=False):
    """Settle prefixes with the paired labeler's own rules. Future events stay in the queue."""
    width = labels.BUCKET_5M
    horizon = labels.HORIZON if patient else labels.SHORT_WINDOW
    end = row.ts + horizon + (0 if patient or bank_at_short else labels.CLEARANCE_WINDOW)
    grid, visible = receipt_clock(row.ts, end, receipts)

    bars = [(g, records[row.item_id, g]) for g in grid if (row.item_id, g) in records]
    bought, bid_release = labels._bid(row, bars)
    prior_buy = 0
    events = []
    for i, (start, _) in enumerate(bars):
        venue = start + width
        if venue > bid_release:
            break
        cumulative, _ = labels._bid(row, bars[: i + 1])
        added = cumulative - prior_buy
        if added:
            events.append(Leg(visible(venue), venue, "buy", added, added * row.bid))
        prior_buy = cumulative
    events.append(Leg(visible(bid_release), bid_release, "refund", 0, (row.qty - bought) * row.bid))
    old_sold = old_proceeds = 0
    outcome = labels._sell(row, [], bought, bid_release, 0, exempt, horizon)
    if bought:
        for i, (start, _) in enumerate(bars):
            if start < bid_release + labels.REACTION:
                continue
            outcome = labels._sell(row, bars[: i + 1], bought, bid_release, 0, exempt, horizon)
            if outcome["sold"] > old_sold:
                venue = start + width
                events.append(
                    Leg(
                        visible(venue),
                        venue,
                        "sell",
                        outcome["sold"] - old_sold,
                        outcome["proceeds_gp"] - old_proceeds,
                    )
                )
                old_sold, old_proceeds = outcome["sold"], outcome["proceeds_gp"]
            if old_sold == bought:
                break
    release = min(outcome["released_at"], end)
    events.append(Leg(visible(release), release, "release", 0, 0))
    return events


class Wallet:
    def __init__(self, capital=CAPITAL, slots=SLOTS):
        self.capital, self.cash, self.slots = capital, capital, slots
        self.stock = defaultdict(Counter)
        self.orders = []
        self.pending = {}
        self.debits = []
        self.queue = []
        self.serial = 0

    def place(self, row, family, limit_remaining, potion, events):
        paid = row.qty * row.bid
        unavailable = screener._expand_group_items(
            [*self.stock, *(o["item_id"] for o in self.pending.values())]
        )
        if (
            row.item_id in unavailable
            or any(o["family"] == family for o in self.pending.values())
            or len(self.pending) >= self.slots
            or not 0 < row.qty <= limit_remaining
            or paid > self.cash
            or row.bid <= 0
        ):
            raise ValueError("Unfunded, conflicting or over-limit placement")
        self.cash -= paid
        order = dict(
            ts=row.ts,
            item_id=row.item_id,
            family=family,
            bid=row.bid,
            ask=row.ask,
            qty=row.qty,
            escrow=paid,
            units=0,
            proceeds=0,
            bought=0,
            sold=0,
            potion=potion,
        )
        self._enqueue(order, events)

    def _enqueue(self, order, events):
        slot = next(s for s in range(self.slots) if s not in self.pending)
        self.pending[slot] = order
        self.orders.append(order)
        for event in events:
            self.serial += 1
            heapq.heappush(self.queue, (event.when, self.serial, slot, event))

    def _bank(self, order, when):
        self.stock[order["item_id"]].update(
            units=order["units"], cost=order["units"] * order["bid"]
        )

    def advance(self, now):
        while self.queue and self.queue[0][0] <= now:
            _, _, slot, e = heapq.heappop(self.queue)
            o = self.pending[slot]
            if e.action == "buy":
                o["bought"] += e.qty
                o["units"] += e.qty
                o["escrow"] -= e.gp
                expires = e.venue + 14400
                if expires > e.when:
                    self.debits.append(
                        (slot, o["ts"], o["item_id"], e.qty, e.venue, e.when, expires)
                    )
            elif e.action == "refund":
                if o["escrow"] != e.gp:
                    raise ValueError("Escrow differs from unspent bid")
                self.cash += e.gp
                o["escrow"] = 0
            elif e.action == "sell":
                self.cash += e.gp
                o["proceeds"] += e.gp
                o["sold"] += e.qty
                o["units"] -= e.qty
            elif e.action == "release":
                if o["escrow"] or o["bought"] - o["sold"] != o["units"]:
                    raise ValueError("Unreconciled release")
                if o["units"]:
                    self._bank(o, e.when)
                o["released"] = e.venue
                o["observable_release"] = e.when
                self.pending.pop(slot)
            else:
                raise ValueError(f"Unknown event {e.action}")
            if min(self.cash, o["units"], o["escrow"]) < 0:
                raise ValueError("Negative custody balance")
        self.debits = [d for d in self.debits if d[-1] > now]

    def state(self, now):
        self.advance(now)
        excluded = screener._expand_group_items(
            [*self.stock, *(o["item_id"] for o in self.pending.values())]
        )
        escrow = sum(o["escrow"] for o in self.pending.values())
        cost = sum(s["cost"] for s in self.stock.values()) + sum(
            o["units"] * o["bid"] for o in self.pending.values()
        )
        return self.cash, escrow, cost, self.slots - len(self.pending), excluded, tuple(self.debits)


def scope(conn):
    names = dict(conn.execute("SELECT item_id,name FROM items"))
    ids = finished_potion_ids(names)
    if names.get(24598) != "Blighted super restore(4)" or 24598 not in ids or len(ids) != 233:
        raise ValueError("Archived potion class changed")
    return ids


def select(arm, rank, state, now, params, potions):
    if arm == "native_short":
        return [c for c in rank if c.selected and c.qty > 0]
    cash, escrow, cost, free, _, _ = state
    pool = max_order.top_offers(rank, len(rank))
    potion = next((c for c in pool if c.item_id in potions), None)
    picks = [potion] if potion is not None else []
    picks.extend([c for c in pool if c.item_id not in potions][: free - len(picks)])
    ctx = Context(now=now, bankroll=cash + escrow + cost, liquid=cash, slots=free)
    planned, _ = max_order.plan(picks, params, ctx, slots=free)
    return [c for c in planned if c.selected and c.qty > 0]


def value(wallet, conn, receipts, exempt, *, final=FINAL):
    wallet.advance(final)
    if wallet.pending or wallet.queue:
        raise ValueError("Open orders at common valuation")
    ids = list(wallet.stock)
    records = _records(conn, ids, final - 86400, final) if ids else {}
    marked = unpriced = 0
    for item, s in wallet.stock.items():
        ticks = [
            (ts, bar.low.price)
            for (i, ts), bar in records.items()
            if i == item
            and bar.low
            and ts + labels.FIVE_KNOWN_S < final
            and receipts.get(ts, final) < final
        ]
        if ticks:
            _, low = max(ticks)
            marked += min(s["cost"], s["units"] * net_proceeds(math.floor(low), item in exempt))
        else:
            unpriced += s["cost"]
    cost = sum(s["cost"] for s in wallet.stock.values())
    realized = sum(o["proceeds"] - o["sold"] * o["bid"] for o in wallet.orders)
    if wallet.cash + cost - wallet.capital != realized:
        raise ValueError("Cash, inventory and sale accounting disagree")

    def stats(orders):
        return dict(
            orders=len(orders),
            filled=sum((o["sold"] if "origin_ts" in o else o["bought"]) > 0 for o in orders),
            realized_gp=sum(o["proceeds"] - o["sold"] * o["bid"] for o in orders),
            occupied_hours=sum(o["released"] - o["ts"] for o in orders) / 3600,
        )

    return dict(
        cash_gp=wallet.cash,
        stock_basis_gp=cost,
        stock_mark_gp=marked,
        unpriced_basis_gp=unpriced,
        ending_marked_gp=wallet.cash + marked,
        marked_gain_gp=wallet.cash + marked - wallet.capital,
        all=stats(wallet.orders),
        potion=stats([o for o in wallet.orders if o["potion"]]),
        other=stats([o for o in wallet.orders if not o["potion"]]),
    )


def historical_screen():
    # These imports are supplied only in the pinned historical wallet research environment.
    from research.engine_lab import account, market, path, speed

    pinned = {
        account: "97a43d0a484d179526e1ee4c8d7c38d932782df1668e6b76ac502506f55a54b7",
        path: "4d69f3844ae48b86ed41760054cab885776081b0db1d0c5e5ed7c450800011e9",
        market: "129f6e4bdbb94e7afd6b1f91290e9312d950efc01ea501f09102f0c08663f15b",
        speed: "31834d459c960cdb2d40ca368dcd5e4549bd00b3e8377a55445e11839ab629a0",
        screener: "8378ef31605d7112c10422064e69229ea0dad16a325071ac80fd3e258584684a",
        max_order: "18fd083eb685ec77a8a9efa363b45e35ccaf472dfae3611642fe89602167eb07",
    }
    for module, expected in pinned.items():
        if digest(Path(module.__file__)) != expected:
            raise ValueError(f"Archived native component changed: {module.__name__}")
    return account, market, path, speed


def run(source, stage):
    account, market, path, speed = historical_screen()
    params = path.session_params({})
    wallets = {arm: Wallet() for arm in ARMS}
    exempt = reference_data.load_tax_exempt()
    diagnostics = {arm: Counter() for arm in ARMS}
    firsts = {arm: [] for arm in ARMS}
    clocks = range(START + 30, STOP, 1800)
    with (
        open_snapshot(source, market_only=True) as conn,
        closing(
            market.Market(
                source,
                stage,
                clocks[0],
                clocks[-1],
                receipts="auto",
                dated=False,
                until=FINAL,
                baseline_days=params.baseline_days,
            )
        ) as sim,
    ):
        potions = scope(conn)
        receipts = labels._receipts(conn, FINAL)
        speed.install()
        for ts in clocks:
            if not sim.advance(ts):
                raise ValueError("No dated screen available")
            screens, batches = {}, {}
            for arm, wallet in wallets.items():
                state = wallet.state(ts)
                if state[0] == 0 or state[3] == 0:
                    batches[arm] = []
                    continue
                if state not in screens:
                    ranked, meta = account.screen(state, ts, params, sim.cfg)
                    if meta.get("stale"):
                        raise ValueError(f"Stale screen {ts}")
                    screens[state] = ranked
                batches[arm] = select(arm, screens[state], state, ts, params, potions)
                diagnostics[arm]["clocks_with_free_cash_and_slots"] += 1
            ids = sorted({c.item_id for batch in batches.values() for c in batch})
            records = _records(conn, ids, ts, ts + labels.HORIZON) if ids else {}
            for arm, picks in batches.items():
                if picks:
                    diagnostics[arm]["active_clocks"] += 1
                if any(c.item_id in potions for c in picks):
                    diagnostics[arm]["potion_clocks"] += 1
                for c in picks:
                    row = Ticket(ts, c.item_id, c.bid, c.ask, c.qty)
                    potion = c.item_id in potions
                    events = legs(
                        row,
                        records,
                        receipts,
                        patient=potion and arm == "reserved_patient",
                        exempt=c.item_id in exempt,
                    )
                    wallets[arm].place(
                        row,
                        max_order.selection_key(c),
                        c.numbers["limit_remaining"],
                        potion,
                        events,
                    )
                if ts == clocks[0]:
                    firsts[arm] = [(c.item_id, c.bid, c.ask, c.qty) for c in picks]
            if (ts - clocks[0]) % (6 * 3600) == 0:
                print(f"Completed issue clock {ts}", flush=True)
        if firsts["reserved_short"] != firsts["reserved_patient"]:
            raise ValueError("Paired initial placements differ")
        results = {
            arm: dict(**value(w, conn, receipts, exempt), **diagnostics[arm])
            for arm, w in wallets.items()
        }
    return dict(
        issue_start=START,
        issue_stop=STOP,
        valuation=FINAL,
        issue_clocks=len(clocks),
        capital_gp=CAPITAL,
        slots=SLOTS,
        results=results,
        market_sha256=digest(source),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--market", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.resolve() == args.market.resolve():
        p.error("Choose an output path distinct from the market checkpoint")
    with tempfile.TemporaryDirectory() as tmp:
        result = run(args.market, Path(tmp))
    write_json(args.out, result)


if __name__ == "__main__":
    main()
