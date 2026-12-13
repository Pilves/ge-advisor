"""Account with standing bids and sale orders that can survive an optional visit."""

from collections import Counter
from dataclasses import dataclass

from ge_advisor.engine.tax import net_proceeds
from ml.roundtrip.market import DAY, HOUR
from ml.roundtrip.wallet import EXEMPT

SLOTS = 8
RULES = ("twice", "optional", "opposite", "daily", "four", "list")
PRIMARY = "optional"


def regular(t):
    return t % DAY in (8 * HOUR, 20 * HOUR)


def visits(policy, t):
    """The two anchor visits do not change with the decision to check at lunch."""
    if policy not in RULES or t % HOUR:
        raise ValueError("Invalid visit")
    if regular(t):
        return True
    if t % DAY == 16 * HOUR:
        return policy == "four"
    if t % DAY != 12 * HOUR:
        return False
    if policy in ("optional", "opposite", "list"):
        return (t // DAY) % 2 == int(policy != "opposite")
    return policy in ("daily", "four")


@dataclass(frozen=True, slots=True)
class Order:
    item: int
    family: int
    bid: int
    limit: int
    qty: int
    at: int
    ask: int | None = None
    age: int = 0

    @property
    def buying(self):
        return self.ask is None

    @property
    def basis(self):
        return self.qty * self.bid

    def listed(self, t, price, qty, age):
        if not 0 < qty <= self.qty or price < 0 or t < self.at or age < 0:
            raise ValueError("Invalid new listing")
        return Order(self.item, self.family, self.bid, self.limit, qty, t, price, age)

    def record(self):
        return [self.family, self.item, self.bid, self.limit, self.qty, self.at, self.ask, self.age]


class Wallet:
    def __init__(self, capital, policy, start, stop, payment=False):
        if capital <= 0 or not regular(start) or policy not in RULES or stop <= start:
            raise ValueError("Check opening balance, schedule and strategy")
        if (stop - start) % DAY or start % DAY != HOUR * 8:
            raise ValueError("Use full days starting in the morning")
        if payment and stop - start < 15 * DAY:
            raise ValueError("The continuation needs at least one post-payment day")
        self.start, self.stop = start, stop
        self.policy = policy
        self.initial = self.cash = capital
        self.payment = payment
        self.withdrawn = 0
        self.last = None
        self.orders = {}
        self.progress = {}
        self.latest_buy = {}
        self.pnl = Counter()
        self.cnt = Counter()
        self.history = []
        self.log = []
        self.peak = 0
        self.drawdown = 0
        self.renewal = None
        self.pending = None

    def _value(self):
        return self.initial + sum(self.pnl.values()) - self.withdrawn

    def reconcile(self):
        amount = self.cash + sum(o.basis for o in self.orders.values())
        if self.cash < 0 or len(self.orders) > SLOTS or amount != self._value():
            raise ValueError("Unfunded, overcrowded or unreconciled account")
        if any(f != o.family or o.qty < 1 for f, o in self.orders.items()):
            raise ValueError("Lost a buy-limit group")
        if not self.progress.keys() <= self.orders.keys():
            raise ValueError("Progress without its originating offer")

    def snapshot(self, t, tape):
        """Mark at the regular returns. No sold or purchased units remain uncollected."""
        self.reconcile()
        if not regular(t) or self.progress or any(o.buying for o in self.orders.values()):
            raise ValueError("Incomplete regular collection")
        marked = 0
        gains = self.pnl.copy()
        for o in self.orders.values():
            value = o.qty * min(o.bid, tape.mark(t, o.item))
            marked += value
            gains[o.item] += value - o.basis
        basis = sum(o.basis for o in self.orders.values())
        gp = self.cash + marked - self.initial + self.withdrawn
        if sum(gains.values()) != gp or not 0 <= marked <= basis:
            raise ValueError("Unexpected liquidation")
        self.peak = max(self.peak, gp)
        self.drawdown = max(self.drawdown, self.peak - gp)
        return dict(
            t=t,
            cash=self.cash,
            basis=basis,
            marked=marked,
            gp=gp,
            realized=sum(self.pnl.values()),
            slots=len(self.orders),
            unsold=sum(o.qty for o in self.orders.values()),
            aged=sum(o.age > 0 for o in self.orders.values()),
            old=sum(o.age > 1 for o in self.orders.values()),
        ), gains

    def _collect(self, t, o, filled):
        if o.buying:
            self.cash += (o.qty - filled) * o.bid
            if filled:
                self.latest_buy[o.family] = t
                self.cnt["filled"] += 1
                self.cnt["purchase_gp"] += o.bid * filled
                return o.listed(t, 0, filled, 0)
        else:
            if filled:
                price = net_proceeds(o.ask, o.item in EXEMPT)
                self.cash += price * filled
                self.pnl[o.item] += (price - o.bid) * filled
            if filled < o.qty:
                if o.age <= 1:
                    self.cnt[f"remained_{o.age + 1}"] += 1
                return o.listed(t, o.ask, o.qty - filled, o.age + 1)
            self.cnt["completed"] += 1
        return None

    def arrive(self, t, tape, fill):
        """Settle through t only. Retained slots keep the original start and fill clock."""
        if (
            self.pending is not None
            or not self.start <= t <= self.stop
            or not visits(self.policy, t)
            or (self.last is None and t != self.start)
            or (self.last is not None and not 4 * HOUR <= t - self.last <= 12 * HOUR)
        ):
            raise ValueError("Unexpected arrival")
        if self.last is not None:
            self.cnt["occupied_hours"] += len(self.orders) * ((t - self.last) // HOUR)
        self.last = t
        self.reconcile()
        main = regular(t)
        filled_orders = []
        kept = {}
        waiting = []
        hidden = 0
        sales = buys = 0
        progress = {}
        for family, order in self.orders.items():
            n = fill(order, t)
            if type(n) is not int or not self.progress.get(family, 0) <= n <= order.qty:
                raise ValueError("Cumulative fills moved backwards or exceeded the order")
            if n and not order.buying and not order.ask:
                raise ValueError("Cannot fill an unpriced holding")
            filled_orders.append([family, n])
            if not main and n < order.qty:
                kept[family] = order
                progress[family] = n
                hidden += n * order.bid
                continue
            if order.buying:
                buys += 1
            else:
                sales += 1
            stock = self._collect(t, order, n)
            if stock is not None:
                kept[family] = stock
                waiting.append(stock)
        self.orders = kept
        self.progress = progress
        self.reconcile()
        if main:
            same, gains = self.snapshot(t, tape)
            if t == self.stop:
                return self.finish(t, tape, same, gains, filled_orders)
            if t == self.start + 14 * DAY:
                price = tape.bond(t)[0]
                eligible = min(self.cash, same["gp"]) >= price
                if self.payment and eligible:
                    self.cash -= price
                    self.withdrawn = price
                self.renewal = dict(price=price, eligible=eligible, **same)
            self.history.append(same)
        else:
            self.cnt["extra"] += 1
            self.cnt["extra_buys_collected"] += buys
            self.cnt["extra_sales_collected"] += sales
            self.cnt["extra_retained"] += len(progress)
            self.cnt["extra_partial"] += sum(bool(n) for n in progress.values())
            self.cnt["extra_active"] += int(bool(buys or sales))
        for o in waiting:
            quote = tape.prices(t, o.item).get("quartile") or o.ask
            self.orders[o.family] = o.listed(t, quote, o.qty, o.age)
        self.reconcile()
        self.cnt["visits"] += 1
        self.cnt["offers"] += len(waiting)
        self.cnt["listings"] += len(waiting)
        free = SLOTS - len(kept)
        if not main:
            free = 0 if self.policy == "list" else min(free, sales)
        capital = self._value() - hidden
        if not self.cash <= capital <= self._value():
            raise ValueError("Uncollected assets affected spending")
        blocked = set(kept) | {f for f, at in self.latest_buy.items() if at + 4 * HOUR > t}
        self.pending = dict(
            t=t,
            fills=filled_orders,
            spendable=self.cash,
            hidden=hidden,
            capital=capital,
            free=free,
            blocked=blocked,
        )
        return None

    def place(self, board):
        d = self.pending
        if d is None:
            raise ValueError("Place after collection")
        t = d["t"]
        bids = []
        if d["free"] and self.cash:
            bids = board.choose(self, d["capital"], self.cash, d["free"], d["blocked"])
        if len(bids) > d["free"] or sum(o.bid * o.qty for o in bids) > self.cash:
            raise ValueError("Infeasible bid board")
        for bid in bids:
            if (
                bid.family in self.orders
                or bid.family in d["blocked"]
                or not 0 < bid.qty <= board.caps[bid.item_id]
                or bid.bid <= 0
                or bid.bid >= bid.ask
                or bid.qty * bid.bid > d["capital"] // 4
            ):
                raise ValueError("Invalid bid, limit or repeat family")
            order = Order(bid.item_id, bid.family, bid.bid, board.limits[bid.item_id], bid.qty, t)
            self.cash -= order.basis
            self.orders[bid.family] = order
        self.cnt["bids"] += len(bids)
        self.cnt["offers"] += len(bids)
        if not regular(t):
            self.cnt["extra_bids"] += len(bids)
        self.reconcile()
        self.log.append(
            dict(
                t=t,
                fills=d["fills"],
                cash=d["spendable"],
                capital=d["capital"],
                free=d["free"],
                hidden=d["hidden"],
                bids=len(bids),
                orders=[o.record() for o in self.orders.values()],
            )
        )
        self.pending = None

    def finish(self, t, tape, state, gains, last_fills):
        if self.cnt["completed"] + len(self.orders) != self.cnt["filled"]:
            raise ValueError("Unaccounted purchases")
        if len(self.history) != 2 * ((self.stop - self.start) // DAY):
            raise ValueError("Missing regular snapshots")
        series = [r["gp"] for r in [*self.history, state] if r["t"] % DAY == 8 * HOUR]
        daily = [z - a for a, z in zip(series, series[1:], strict=False)]
        bond, vwap = tape.bond(t)
        saved = state["gp"] - self.withdrawn
        if sum(daily) != state["gp"] or state["cash"] + state["marked"] != saved + self.initial:
            raise ValueError("Daily or paid balance mismatch")
        return dict(
            **state,
            policy=self.policy,
            start=self.start,
            by_item=dict(gains),
            daily_gp=daily,
            days=len(daily),
            bond=bond,
            vwap=vwap,
            counts=dict(self.cnt),
            drawdown=self.drawdown,
            covers=min(state["cash"], saved) >= bond,
            visit_history=self.history,
            first=self.renewal,
            attempted=self.payment,
            withdrawn=self.withdrawn,
            saved=saved,
            last_fills=last_fills,
        )
